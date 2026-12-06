"""FastAPI route definitions delegating all domain logic to ``bondengine`` (SPEC §16)."""

from __future__ import annotations

from datetime import date
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
import tempfile
import time

from fastapi import APIRouter, Request

from bondengine.batch import build_schedule_cache, price_batch
from bondengine.daycount import year_fraction
from bondengine.errors import MarketDataError, TermSheetError
from bondengine.io import load_bonds, load_curve, load_holidays, load_quotes
from bondengine.models import (
    VALID_FREQUENCIES,
    BusinessDayConvention,
    DayCount,
    PricingResult,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)
from bondengine.pricer import (
    dirty_price_from_yield,
    price_bond,
    remaining_cash_flows,
    stepwise_discount_times,
)
from bondengine.schedule import generate_schedule
from bondengine_api.errors import PayloadTooLargeError
from bondengine_api.schemas import (
    ConventionsResponse,
    HealthResponse,
    PriceCsvRequest,
    PriceRequest,
    PriceResponse,
    PriceSummary,
    PriceYieldPoint,
    PriceYieldRequest,
    PriceYieldResponse,
    ScheduleCashFlowItem,
    ScheduleRequest,
    ScheduleResponse,
)

router = APIRouter()


def _engine_version() -> str:
    try:
        return pkg_version("bondengine")
    except PackageNotFoundError:
        return "0.1.0"


def _sort_results(results: list[PricingResult]) -> list[PricingResult]:
    return sorted(
        results,
        key=lambda r: (r.bond_id, r.settlement_date or date.min),
    )


def _check_max_bonds(count: int, max_bonds: int) -> None:
    if count > max_bonds:
        raise PayloadTooLargeError(
            f"Requested {count} bonds exceeds configured limit of {max_bonds}"
        )


@router.get("/health", response_model=HealthResponse, tags=["meta"])
def get_health() -> HealthResponse:
    """Return service health status and installed ``bondengine`` version."""
    return HealthResponse(status="ok", version=_engine_version())


@router.get("/conventions", response_model=ConventionsResponse, tags=["meta"])
def get_conventions() -> ConventionsResponse:
    """Return accepted day counts, frequencies, BDCs, and quote types from core enums."""
    return ConventionsResponse(
        day_counts=[dc.value for dc in DayCount],
        frequencies=sorted(VALID_FREQUENCIES),
        business_day_conventions=[bdc.value for bdc in BusinessDayConvention],
        quote_types=[qt.value for qt in QuoteType],
    )


@router.post("/price", response_model=PriceResponse, tags=["pricing"])
def post_price(payload: PriceRequest, request: Request) -> PriceResponse:
    """Price a JSON batch of bonds and quotes; per-row errors return as ``status=ERROR``."""
    t0 = time.perf_counter()
    max_bonds = request.app.state.settings.max_bonds
    _check_max_bonds(len(payload.bonds), max_bonds)
    _check_max_bonds(len(payload.quotes), max_bonds)
    request.state.bond_count = len(payload.quotes) or len(payload.bonds)

    curve: ZeroCurve | None = None
    if payload.curve is not None:
        curve = ZeroCurve(points=tuple(payload.curve))

    holidays: dict[str, frozenset[date]] = {
        cal: frozenset(dates) for cal, dates in (payload.holidays or {}).items()
    }

    valid_bonds: list[TermSheet] = []
    seen_ids: set[str] = set()
    bond_err_by_id: dict[str, str] = {}
    all_results: list[PricingResult] = []

    for idx, raw_bond in enumerate(payload.bonds, start=1):
        raw_id = str(raw_bond.get("bond_id") or "").strip() or f"__ROW_{idx}__"
        try:
            bond = TermSheet.model_validate(raw_bond)
        except TermSheetError as exc:
            bond_err_by_id.setdefault(raw_id, str(exc))
            all_results.append(
                PricingResult(
                    bond_id=raw_id,
                    settlement_date=None,
                    status=ResultStatus.ERROR,
                    error=str(exc),
                )
            )
            continue

        if bond.bond_id in seen_ids:
            msg = f"Duplicate bond_id: {bond.bond_id!r}"
            all_results.append(
                PricingResult(
                    bond_id=bond.bond_id,
                    settlement_date=None,
                    status=ResultStatus.ERROR,
                    error=msg,
                )
            )
            continue

        seen_ids.add(bond.bond_id)
        valid_bonds.append(bond)

    valid_quotes: list[Quote] = []
    for idx, raw_quote in enumerate(payload.quotes, start=1):
        raw_id = str(raw_quote.get("bond_id") or "").strip() or f"__QUOTE_ROW_{idx}__"
        try:
            quote = Quote.model_validate(raw_quote)
        except MarketDataError as exc:
            all_results.append(
                PricingResult(
                    bond_id=raw_id,
                    settlement_date=None,
                    status=ResultStatus.ERROR,
                    error=str(exc),
                )
            )
            continue

        if quote.bond_id in bond_err_by_id:
            continue
        valid_quotes.append(quote)

    cache = build_schedule_cache(valid_bonds, holidays)
    batch_results = price_batch(
        valid_bonds,
        valid_quotes,
        curve=curve,
        holidays=holidays,
        cache=cache,
    )
    all_results.extend(batch_results)

    sorted_results = _sort_results(all_results)
    priced_count = sum(1 for r in sorted_results if r.status == ResultStatus.OK)
    rejected_count = sum(1 for r in sorted_results if r.status == ResultStatus.ERROR)
    elapsed_ms = (time.perf_counter() - t0) * 1_000.0

    return PriceResponse(
        results=sorted_results,
        summary=PriceSummary(
            priced=priced_count,
            rejected=rejected_count,
            elapsed_ms=elapsed_ms,
        ),
    )


@router.post("/price/csv", response_model=PriceResponse, tags=["pricing"])
def post_price_csv(payload: PriceCsvRequest, request: Request) -> PriceResponse:
    """Price CSV text payloads using ``bondengine.io`` and the vectorised batch engine."""
    t0 = time.perf_counter()
    max_bonds = request.app.state.settings.max_bonds

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        bonds_path = tmp / "bonds.csv"
        quotes_path = tmp / "quotes.csv"
        bonds_path.write_text(payload.bonds_csv, encoding="utf-8")
        quotes_path.write_text(payload.quotes_csv, encoding="utf-8")

        bonds_res = load_bonds(bonds_path)
        quotes_res = load_quotes(quotes_path, bonds=None)

        total_bonds = len(bonds_res.items) + len(bonds_res.errors)
        total_quotes = len(quotes_res.items) + len(quotes_res.errors)
        _check_max_bonds(total_bonds, max_bonds)
        _check_max_bonds(total_quotes, max_bonds)
        request.state.bond_count = total_quotes or total_bonds

        holidays: dict[str, frozenset[date]] = {}
        if payload.holidays_csv is not None:
            hol_path = tmp / "holidays.csv"
            hol_path.write_text(payload.holidays_csv, encoding="utf-8")
            hol_res = load_holidays(hol_path)
            if not hol_res.ok:
                raise hol_res.errors[0].error
            holidays = hol_res.holidays

        curve: ZeroCurve | None = None
        if payload.curve_csv is not None:
            curve_path = tmp / "curve.csv"
            curve_path.write_text(payload.curve_csv, encoding="utf-8")
            curve_res = load_curve(curve_path)
            if not curve_res.ok or curve_res.curve is None:
                if curve_res.errors:
                    raise curve_res.errors[0].error
                raise MarketDataError("Invalid zero curve")
            curve = curve_res.curve

    bond_err_by_id: dict[str, str] = {}
    all_results: list[PricingResult] = []
    for err in bonds_res.errors:
        b_id = err.identifier or f"__ROW_{err.row_number}__"
        if err.identifier and err.identifier not in bond_err_by_id:
            bond_err_by_id[err.identifier] = str(err.error)
        all_results.append(
            PricingResult(
                bond_id=b_id,
                settlement_date=None,
                status=ResultStatus.ERROR,
                error=str(err.error),
            )
        )

    for err in quotes_res.errors:
        q_id = err.identifier or f"__QUOTE_ROW_{err.row_number}__"
        all_results.append(
            PricingResult(
                bond_id=q_id,
                settlement_date=None,
                status=ResultStatus.ERROR,
                error=str(err.error),
            )
        )

    valid_quotes = [q for q in quotes_res.items if q.bond_id not in bond_err_by_id]

    cache = build_schedule_cache(bonds_res.items, holidays)
    batch_results = price_batch(
        bonds_res.items,
        valid_quotes,
        curve=curve,
        holidays=holidays,
        cache=cache,
    )
    all_results.extend(batch_results)

    sorted_results = _sort_results(all_results)
    priced_count = sum(1 for r in sorted_results if r.status == ResultStatus.OK)
    rejected_count = sum(1 for r in sorted_results if r.status == ResultStatus.ERROR)
    elapsed_ms = (time.perf_counter() - t0) * 1_000.0

    return PriceResponse(
        results=sorted_results,
        summary=PriceSummary(
            priced=priced_count,
            rejected=rejected_count,
            elapsed_ms=elapsed_ms,
        ),
    )


@router.post("/schedule", response_model=ScheduleResponse, tags=["analytics"])
def post_schedule(payload: ScheduleRequest, request: Request) -> ScheduleResponse:
    """Generate the cash-flow schedule for one term sheet."""
    request.state.bond_count = 1
    bond = payload.bond
    hol_set = frozenset(payload.holidays)
    flows = generate_schedule(bond, hol_set)

    eff_freq = bond.frequency if bond.frequency > 0 else 1
    eom_flag = False if bond.frequency == 0 else bond.end_of_month
    items: list[ScheduleCashFlowItem] = []
    n_flows = len(flows)
    for idx, cf in enumerate(flows):
        days = (cf.accrual_end - cf.accrual_start).days
        dcf = year_fraction(
            cf.accrual_start,
            cf.accrual_end,
            bond.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=eff_freq,
            issue_date=bond.issue_date,
            end_of_month=eom_flag,
        )
        unadj_end = bond.maturity_date if idx == n_flows - 1 else cf.ref_end
        items.append(
            ScheduleCashFlowItem(
                accrual_start=cf.accrual_start,
                accrual_end=cf.accrual_end,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                payment_date=cf.payment_date,
                days=days,
                day_count_fraction=dcf,
                amount=cf.amount,
                kind=cf.kind,
                holiday_shifted=(cf.payment_date != unadj_end),
            )
        )

    return ScheduleResponse(bond_id=bond.bond_id, cash_flows=items)


@router.post("/price-yield", response_model=PriceYieldResponse, tags=["analytics"])
def post_price_yield(payload: PriceYieldRequest, request: Request) -> PriceYieldResponse:
    """Compute a 61-point price-yield curve (-300 bp to +300 bp) and duration tangent."""
    request.state.bond_count = 1
    bond = payload.bond
    hol_set = frozenset(payload.holidays)
    sched = generate_schedule(bond, hol_set)
    base_quote = Quote(
        bond_id=bond.bond_id,
        settlement_date=payload.settlement_date,
        quote_type=QuoteType.YIELD,
        quote_value=payload.yield_value,
    )
    validate_quote_against_term_sheet(
        base_quote, bond, final_payment_date=sched[-1].payment_date
    )

    base_res = price_bond(bond, base_quote, holidays=hol_set)
    assert base_res.dirty_price is not None
    assert base_res.clean_price is not None
    assert base_res.modified_duration is not None
    assert base_res.convexity is not None

    rem = remaining_cash_flows(sched, payload.settlement_date)
    amounts = tuple(cf.amount for cf in rem)
    times = stepwise_discount_times(bond, rem, payload.settlement_date)
    scale = 100.0 / bond.face

    y0 = payload.yield_value
    p0 = base_res.dirty_price
    d_mod = base_res.modified_duration

    points: list[PriceYieldPoint] = []
    for shift_bp in range(-300, 301, 10):
        dy = shift_bp / 10_000.0
        y = y0 + dy
        dirty_px = dirty_price_from_yield(amounts, times, y, bond.frequency) * scale
        tangent_px = p0 - d_mod * p0 * (y - y0)
        points.append(
            PriceYieldPoint(
                shift_bp=shift_bp,
                yield_value=y,
                dirty_price=dirty_px,
                tangent_price=tangent_px,
            )
        )

    return PriceYieldResponse(
        bond_id=bond.bond_id,
        settlement_date=payload.settlement_date,
        base_yield=y0,
        base_dirty_price=p0,
        base_clean_price=base_res.clean_price,
        modified_duration=d_mod,
        convexity=base_res.convexity,
        points=points,
    )
