"""Seeded synthetic term-sheet and quote generator (SPEC §2, §9, §10, §12)."""

from __future__ import annotations

import calendar as std_calendar
import csv
from datetime import date, timedelta
from pathlib import Path
import random

from bondengine.errors import TermSheetError
from bondengine.models import (
    BusinessDayConvention,
    CurvePoint,
    DayCount,
    Quote,
    QuoteType,
    TermSheet,
    ZeroCurve,
    _is_month_end,
    _step_months,
)

_ALL_DAY_COUNTS: tuple[DayCount, ...] = tuple(DayCount)
_ALL_BDCS: tuple[BusinessDayConvention, ...] = tuple(BusinessDayConvention)
_ALL_FREQS: tuple[int, ...] = (0, 1, 2, 4, 12)
_ALL_CALENDARS: tuple[str, ...] = ("IN_NSE", "US_NYSE", "TARGET")

_DEFAULT_CURVE: ZeroCurve = ZeroCurve(
    points=(
        CurvePoint(tenor_years=0.25, zero_rate=0.0520),
        CurvePoint(tenor_years=0.50, zero_rate=0.0545),
        CurvePoint(tenor_years=1.00, zero_rate=0.0580),
        CurvePoint(tenor_years=2.00, zero_rate=0.0610),
        CurvePoint(tenor_years=5.00, zero_rate=0.0645),
        CurvePoint(tenor_years=10.00, zero_rate=0.0675),
    )
)

_DEFAULT_HOLIDAYS: tuple[tuple[str, str], ...] = (
    ("IN_NSE", "2025-08-15"),
    ("IN_NSE", "2025-10-02"),
    ("IN_NSE", "2025-12-25"),
    ("IN_NSE", "2026-01-26"),
    ("IN_NSE", "2026-08-15"),
    ("IN_NSE", "2026-10-02"),
    ("IN_NSE", "2026-12-25"),
    ("IN_NSE", "2027-01-26"),
    ("US_NYSE", "2025-01-01"),
    ("US_NYSE", "2025-07-04"),
    ("US_NYSE", "2025-12-25"),
    ("US_NYSE", "2026-01-01"),
    ("US_NYSE", "2026-07-03"),
    ("US_NYSE", "2026-12-25"),
    ("TARGET", "2025-01-01"),
    ("TARGET", "2025-05-01"),
    ("TARGET", "2025-12-25"),
    ("TARGET", "2026-01-01"),
    ("TARGET", "2026-05-01"),
    ("TARGET", "2026-12-25"),
)


def generate_bonds_and_quotes(
    n: int,
    seed: int = 42,
    *,
    quote_mode: str = "MIXED",
) -> tuple[list[TermSheet], list[Quote]]:
    """Generate ``n`` deterministic valid :class:`TermSheet` and :class:`Quote` pairs.

    Args:
        n: Number of bonds/quotes to generate (``>= 1``).
        seed: Explicit PRNG seed for byte-identical reproducibility (SPEC §9).
        quote_mode: ``"MIXED"`` (~50/50 YIELD/CLEAN_PRICE), ``"YIELD"``, or
            ``"CLEAN_PRICE"``.
    """
    if n < 1:
        raise TermSheetError(f"n must be >= 1, got {n}")
    if quote_mode not in {"MIXED", "YIELD", "CLEAN_PRICE"}:
        raise TermSheetError(f"Invalid quote_mode {quote_mode!r}")

    rng = random.Random(seed)
    bonds: list[TermSheet] = []
    quotes: list[Quote] = []

    for idx in range(n):
        dc = _ALL_DAY_COUNTS[idx % len(_ALL_DAY_COUNTS)]
        freq = _ALL_FREQS[(idx // len(_ALL_DAY_COUNTS)) % len(_ALL_FREQS)]
        coupon_bdc = _ALL_BDCS[(idx // (len(_ALL_DAY_COUNTS) * len(_ALL_FREQS))) % len(_ALL_BDCS)]
        maturity_bdc = _ALL_BDCS[
            (idx // (len(_ALL_DAY_COUNTS) * len(_ALL_FREQS) * len(_ALL_BDCS))) % len(_ALL_BDCS)
        ]
        cal = _ALL_CALENDARS[idx % len(_ALL_CALENDARS)]

        face = rng.choice((100.0, 1000.0, 10000.0, 100000.0))
        redemption = rng.choice((100.0, 100.0, 100.0, 102.5, 98.0))
        eom = (idx % 5) == 0

        base_year = rng.randint(2019, 2025)
        base_month = rng.randint(1, 12)
        tenor_years = rng.randint(2, 10)
        mat_year = base_year + tenor_years
        mat_last = std_calendar.monthrange(mat_year, base_month)[1]
        base_day = mat_last if eom else rng.randint(1, mat_last)
        maturity = date(mat_year, base_month, base_day)

        if freq == 0:
            coupon_rate = 0.0
            issue = date(base_year, base_month, min(base_day, 28))
            first_coupon = None
        else:
            coupon_rate = round(rng.uniform(0.02, 0.11), 4)
            step = 12 // freq
            total_months = tenor_years * 12
            n_periods = max(3, total_months // step)
            eom_rule = eom and _is_month_end(maturity)
            grid_start = _step_months(maturity, -n_periods * step, eom_rule)

            stub_selector = idx % 8
            if stub_selector == 1 and n_periods >= 4:
                first_coupon = _step_months(maturity, -(n_periods - 1) * step, eom_rule)
                span_days = (first_coupon - grid_start).days
                issue = grid_start + timedelta(days=rng.randint(5, max(5, span_days - 5)))
            elif stub_selector == 2 and n_periods >= 5:
                first_coupon = _step_months(maturity, -(n_periods - 2) * step, eom_rule)
                issue = grid_start - timedelta(days=rng.randint(5, 25))
            else:
                issue = grid_start
                first_coupon = None

        bond = TermSheet(
            bond_id=f"BOND_{idx:06d}",
            face=face,
            coupon_rate=coupon_rate,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            first_coupon_date=first_coupon,
            day_count=dc,
            coupon_bdc=coupon_bdc,
            maturity_bdc=maturity_bdc,
            end_of_month=eom,
            calendar=cal,
            redemption=redemption,
        )

        # Keep settlement >= 10 days before maturity so PRECEDING adjustments stay valid.
        span = max(1, (maturity - issue).days - 10)
        settle = issue + timedelta(days=rng.randint(0, span))

        use_yield = (
            quote_mode == "YIELD"
            or (quote_mode == "MIXED" and (idx % 2 == 0))
        )
        if use_yield:
            q_type = QuoteType.YIELD
            q_val = round(rng.uniform(-0.005, 0.12), 6)
        else:
            q_type = QuoteType.CLEAN_PRICE
            rem_yrs = max(10.0 / 365.0, (maturity - settle).days / 365.0)
            y_est = rng.uniform(0.005, 0.11)
            if freq == 0:
                q_val = round(redemption * ((1.0 + y_est) ** (-rem_yrs)), 4)
            else:
                r = y_est / freq
                n_rem = rem_yrs * freq
                c_per = 100.0 * coupon_rate / freq
                clean_est = (
                    c_per * ((1.0 - (1.0 + r) ** (-n_rem)) / r)
                    + redemption * ((1.0 + r) ** (-n_rem))
                )
                q_val = round(max(1.0, clean_est), 4)

        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=settle,
            quote_type=q_type,
            quote_value=q_val,
        )
        bonds.append(bond)
        quotes.append(quote)

    return bonds, quotes


def generate_dataset(n: int, seed: int, out_dir: Path) -> None:
    """Generate ``n`` synthetic bonds, matching quotes, curve, and holidays CSVs (SPEC §10)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds, quotes = generate_bonds_and_quotes(n=n, seed=seed, quote_mode="MIXED")

    bonds_path = out_dir / "bonds.csv"
    with bonds_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "bond_id",
                "face",
                "coupon_rate",
                "frequency",
                "issue_date",
                "maturity_date",
                "first_coupon_date",
                "day_count",
                "coupon_bdc",
                "maturity_bdc",
                "end_of_month",
                "calendar",
                "redemption",
            ]
        )
        for b in bonds:
            writer.writerow(
                [
                    b.bond_id,
                    f"{b.face:.2f}",
                    f"{b.coupon_rate:.6f}",
                    b.frequency,
                    b.issue_date.isoformat(),
                    b.maturity_date.isoformat(),
                    b.first_coupon_date.isoformat() if b.first_coupon_date else "",
                    b.day_count.value,
                    b.coupon_bdc.value,
                    b.maturity_bdc.value,
                    "true" if b.end_of_month else "false",
                    b.calendar,
                    f"{b.redemption:.4f}",
                ]
            )

    quotes_path = out_dir / "quotes.csv"
    with quotes_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["bond_id", "settlement_date", "quote_type", "quote_value"])
        for q in quotes:
            writer.writerow(
                [
                    q.bond_id,
                    q.settlement_date.isoformat(),
                    q.quote_type.value,
                    f"{q.quote_value:.6f}",
                ]
            )

    curve_path = out_dir / "curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["tenor_years", "zero_rate"])
        for pt in _DEFAULT_CURVE.points:
            writer.writerow([f"{pt.tenor_years:.4f}", f"{pt.zero_rate:.6f}"])

    holidays_path = out_dir / "holidays.csv"
    with holidays_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["calendar", "date"])
        for cal_name, d_str in _DEFAULT_HOLIDAYS:
            writer.writerow([cal_name, d_str])
