"""CSV loading, per-row validation, and deterministic output writing (SPEC §3, §9, §10)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import AbstractSet, Generic, Mapping, Sequence, TypeVar

from bondengine.calendar import adjust_date
from bondengine.errors import BondEngineError, MarketDataError, TermSheetError
from bondengine.models import (
    CurvePoint,
    HolidayEntry,
    PricingResult,
    Quote,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)

T = TypeVar("T")

REQUIRED_BOND_COLUMNS: frozenset[str] = frozenset(
    {
        "bond_id",
        "face",
        "coupon_rate",
        "frequency",
        "issue_date",
        "maturity_date",
        "day_count",
        "calendar",
    }
)
OPTIONAL_BOND_COLUMNS: frozenset[str] = frozenset(
    {
        "first_coupon_date",
        "coupon_bdc",
        "maturity_bdc",
        "end_of_month",
        "redemption",
    }
)
REQUIRED_QUOTE_COLUMNS: frozenset[str] = frozenset(
    {"bond_id", "settlement_date", "quote_type", "quote_value"}
)
REQUIRED_CURVE_COLUMNS: frozenset[str] = frozenset({"tenor_years", "zero_rate"})
REQUIRED_HOLIDAY_COLUMNS: frozenset[str] = frozenset({"calendar", "date"})

RESULTS_COLUMNS: tuple[str, ...] = (
    "bond_id",
    "settlement_date",
    "status",
    "error",
    "clean_price",
    "dirty_price",
    "accrued_interest",
    "ytm",
    "macaulay_duration",
    "modified_duration",
    "dv01_per_100",
    "convexity",
    "elasticity_gross_yield",
    "z_spread_bp",
    "curve_clean_price",
    "n_cashflows",
)


@dataclass(frozen=True)
class RowError:
    """Validation error captured for a single CSV row without aborting the batch.

    Attributes:
        row_number: 1-based data row index (excluding the header).
        identifier: Best-effort row identifier (e.g., ``bond_id``), if available.
        error: Typed domain exception describing the failure.
    """

    row_number: int
    identifier: str | None
    error: BondEngineError


@dataclass(frozen=True)
class LoadResult(Generic[T]):
    """Validated records and per-row errors collected while reading a CSV."""

    items: tuple[T, ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        """Return True iff zero row errors occurred."""
        return len(self.errors) == 0


@dataclass(frozen=True)
class CurveLoadResult:
    """Validated zero curve (if valid) and per-row errors from ``curve.csv``."""

    curve: ZeroCurve | None
    points: tuple[CurvePoint, ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        """Return True iff a valid ZeroCurve was constructed with zero errors."""
        return self.curve is not None and len(self.errors) == 0


@dataclass(frozen=True)
class HolidayLoadResult:
    """Validated holiday sets by calendar name and per-row errors from ``holidays.csv``."""

    holidays: dict[str, frozenset[date]]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        """Return True iff zero row errors occurred."""
        return len(self.errors) == 0


def _open_dict_reader(
    path: Path,
    required_columns: frozenset[str],
    header_error_cls: type[BondEngineError],
) -> tuple[csv.DictReader[str], object]:
    """Open CSV and validate that all required header columns are present."""
    try:
        fh = path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise header_error_cls(f"Cannot read CSV file {path}: {exc}") from exc

    reader = csv.DictReader(fh)
    if reader.fieldnames is None:
        fh.close()
        raise header_error_cls(f"CSV file {path} is empty or missing a header row")

    fieldnames = {name.strip() for name in reader.fieldnames if name is not None}
    missing = sorted(required_columns - fieldnames)
    if missing:
        fh.close()
        raise header_error_cls(f"CSV file {path} missing required columns: {missing}")
    return reader, fh


def _normalize_row_keys(raw_row: dict[str | None, str | None]) -> dict[str, str]:
    """Strip header keys and verify the row has the expected number of columns."""
    if None in raw_row:
        raise ValueError(f"Row has extra columns: {raw_row[None]!r}")
    normalized: dict[str, str] = {}
    for key, val in raw_row.items():
        if key is None:
            continue
        if val is None:
            raise ValueError(f"Row missing value for column {key!r}")
        normalized[key.strip()] = val
    return normalized


def load_bonds(path: Path) -> LoadResult[TermSheet]:
    """Load and validate bond term sheets from ``bonds.csv``.

    Collects per-row :class:`TermSheetError` instances (including duplicate
    ``bond_id`` entries) instead of crashing on the first malformed row.
    """
    reader, fh = _open_dict_reader(path, REQUIRED_BOND_COLUMNS, TermSheetError)
    items: list[TermSheet] = []
    errors: list[RowError] = []
    seen_ids: set[str] = set()

    try:
        for row_num, raw_row in enumerate(reader, start=1):
            raw_id = (raw_row.get("bond_id") or "").strip() or None
            try:
                row = _normalize_row_keys(raw_row)
            except ValueError as exc:
                errors.append(RowError(row_num, raw_id, TermSheetError(str(exc))))
                continue

            payload: dict[str, object] = {}
            for col in REQUIRED_BOND_COLUMNS:
                payload[col] = row[col]
            for col in OPTIONAL_BOND_COLUMNS:
                if col in row and row[col].strip() != "":
                    payload[col] = row[col]

            try:
                bond = TermSheet(**payload)  # type: ignore[arg-type]
            except TermSheetError as exc:
                errors.append(RowError(row_num, raw_id, exc))
                continue

            if bond.bond_id in seen_ids:
                errors.append(
                    RowError(
                        row_num,
                        bond.bond_id,
                        TermSheetError(f"Duplicate bond_id: {bond.bond_id!r}"),
                    )
                )
                continue

            seen_ids.add(bond.bond_id)
            items.append(bond)
    finally:
        fh.close()  # type: ignore[attr-defined]

    return LoadResult(items=tuple(items), errors=tuple(errors))


def load_quotes(
    path: Path,
    bonds: Mapping[str, TermSheet] | None = None,
    holidays: Mapping[str, AbstractSet[date]] | None = None,
) -> LoadResult[Quote]:
    """Load and validate market quotes from ``quotes.csv``.

    When ``bonds`` is supplied, also verifies each quote's ``bond_id`` exists and
    its ``settlement_date`` lies within ``[issue_date, final_payment_date)``.
    """
    reader, fh = _open_dict_reader(path, REQUIRED_QUOTE_COLUMNS, MarketDataError)
    items: list[Quote] = []
    errors: list[RowError] = []

    try:
        for row_num, raw_row in enumerate(reader, start=1):
            raw_id = (raw_row.get("bond_id") or "").strip() or None
            try:
                row = _normalize_row_keys(raw_row)
            except ValueError as exc:
                errors.append(RowError(row_num, raw_id, MarketDataError(str(exc))))
                continue

            payload = {col: row[col] for col in REQUIRED_QUOTE_COLUMNS}
            try:
                quote = Quote(**payload)  # type: ignore[arg-type]
                if bonds is not None:
                    bond = bonds.get(quote.bond_id)
                    if bond is None:
                        raise MarketDataError(
                            f"Unknown bond_id {quote.bond_id!r} in quotes.csv"
                        )
                    cal_holidays = (
                        holidays.get(bond.calendar, frozenset())
                        if holidays is not None
                        else frozenset()
                    )
                    final_pay = adjust_date(bond.maturity_date, bond.maturity_bdc, cal_holidays)
                    validate_quote_against_term_sheet(
                        quote, bond, final_payment_date=final_pay
                    )
            except MarketDataError as exc:
                errors.append(RowError(row_num, raw_id, exc))
                continue

            items.append(quote)
    finally:
        fh.close()  # type: ignore[attr-defined]

    return LoadResult(items=tuple(items), errors=tuple(errors))


def load_curve(path: Path) -> CurveLoadResult:
    """Load and validate a continuously compounded zero curve from ``curve.csv``."""
    reader, fh = _open_dict_reader(path, REQUIRED_CURVE_COLUMNS, MarketDataError)
    points: list[CurvePoint] = []
    errors: list[RowError] = []
    last_tenor: float | None = None

    try:
        for row_num, raw_row in enumerate(reader, start=1):
            raw_tenor = (raw_row.get("tenor_years") or "").strip() or None
            try:
                row = _normalize_row_keys(raw_row)
            except ValueError as exc:
                errors.append(RowError(row_num, raw_tenor, MarketDataError(str(exc))))
                continue

            payload = {col: row[col] for col in REQUIRED_CURVE_COLUMNS}
            try:
                point = CurvePoint(**payload)  # type: ignore[arg-type]
            except MarketDataError as exc:
                errors.append(RowError(row_num, raw_tenor, exc))
                continue

            if last_tenor is not None and point.tenor_years <= last_tenor:
                errors.append(
                    RowError(
                        row_num,
                        raw_tenor,
                        MarketDataError(
                            f"Unsorted or duplicate curve tenor {point.tenor_years} "
                            f"after {last_tenor}"
                        ),
                    )
                )
                continue

            last_tenor = point.tenor_years
            points.append(point)
    finally:
        fh.close()  # type: ignore[attr-defined]

    curve: ZeroCurve | None = None
    if len(points) < 2:
        if not errors:
            errors.append(
                RowError(
                    row_number=len(points),
                    identifier=None,
                    error=MarketDataError(
                        f"ZeroCurve requires at least 2 points, got {len(points)}"
                    ),
                )
            )
    elif not errors:
        curve = ZeroCurve(points=tuple(points))

    return CurveLoadResult(curve=curve, points=tuple(points), errors=tuple(errors))


def load_holidays(path: Path) -> HolidayLoadResult:
    """Load and validate calendar holidays from ``holidays.csv``."""
    reader, fh = _open_dict_reader(path, REQUIRED_HOLIDAY_COLUMNS, MarketDataError)
    buckets: dict[str, set[date]] = {}
    errors: list[RowError] = []

    try:
        for row_num, raw_row in enumerate(reader, start=1):
            raw_cal = (raw_row.get("calendar") or "").strip() or None
            try:
                row = _normalize_row_keys(raw_row)
            except ValueError as exc:
                errors.append(RowError(row_num, raw_cal, MarketDataError(str(exc))))
                continue

            payload = {col: row[col] for col in REQUIRED_HOLIDAY_COLUMNS}
            try:
                entry = HolidayEntry(**payload)  # type: ignore[arg-type]
            except MarketDataError as exc:
                errors.append(RowError(row_num, raw_cal, exc))
                continue

            buckets.setdefault(entry.calendar, set()).add(entry.date)
    finally:
        fh.close()  # type: ignore[attr-defined]

    frozen = {cal: frozenset(dates) for cal, dates in sorted(buckets.items())}
    return HolidayLoadResult(holidays=frozen, errors=tuple(errors))


def _format_cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10f}"
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def write_results(path: Path, results: Sequence[PricingResult]) -> None:
    """Write pricing results deterministically sorted by ``bond_id`` (SPEC §9, §10)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        results,
        key=lambda r: (r.bond_id, r.settlement_date or date.min),
    )
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(RESULTS_COLUMNS)
        for res in ordered:
            writer.writerow([_format_cell(getattr(res, col)) for col in RESULTS_COLUMNS])
