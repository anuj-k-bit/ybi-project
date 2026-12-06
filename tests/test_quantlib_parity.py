"""QuantLib parity oracle suite (>= 200 seeded random bonds, SPEC §11)."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date, timedelta
import random
import sys

import QuantLib as ql
import pytest

from bondengine.models import (
    BusinessDayConvention,
    DayCount,
    Quote,
    QuoteType,
    TermSheet,
    _is_month_end,
    _step_months,
)
from bondengine.pricer import price_bond
from bondengine.schedule import generate_schedule

QL_DAY_COUNTS: tuple[DayCount, ...] = (
    DayCount.ACT_360,
    DayCount.ACT_365F,
    DayCount.THIRTY_360,
    DayCount.THIRTY_E_360,
    DayCount.ACT_ACT_ISDA,
    DayCount.ACT_ACT_ICMA,
)

QL_BDCS: tuple[BusinessDayConvention, ...] = (
    BusinessDayConvention.UNADJUSTED,
    BusinessDayConvention.FOLLOWING,
    BusinessDayConvention.MODIFIED_FOLLOWING,
    BusinessDayConvention.PRECEDING,
)

_BDC_MAP = {
    BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
    BusinessDayConvention.FOLLOWING: ql.Following,
    BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
    BusinessDayConvention.PRECEDING: ql.Preceding,
}

_FREQ_MAP = {
    1: ql.Annual,
    2: ql.Semiannual,
    4: ql.Quarterly,
    12: ql.Monthly,
}

_PARITY_STATS = {"passed": 0, "fallback": 0, "skipped": 0}


@pytest.fixture(scope="module", autouse=True)
def _report_parity_stats():
    _PARITY_STATS["passed"] = 0
    _PARITY_STATS["fallback"] = 0
    _PARITY_STATS["skipped"] = 0
    yield
    sys.stdout.write(
        f"\n[QuantLib parity] passed={_PARITY_STATS['passed']} "
        f"fallback={_PARITY_STATS['fallback']} skipped={_PARITY_STATS['skipped']}\n"
    )
    sys.stdout.flush()
    assert _PARITY_STATS["passed"] >= 200


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_daycounter(dc: DayCount, schedule: ql.Schedule | None = None) -> ql.DayCounter:
    if dc == DayCount.ACT_360:
        return ql.Actual360()
    if dc == DayCount.ACT_365F:
        return ql.Actual365Fixed()
    if dc == DayCount.THIRTY_360:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    if dc == DayCount.THIRTY_E_360:
        return ql.Thirty360(ql.Thirty360.European)
    if dc == DayCount.ACT_ACT_ISDA:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if dc == DayCount.ACT_ACT_ICMA:
        if schedule is not None:
            return ql.ActualActual(ql.ActualActual.ISMA, schedule)
        return ql.ActualActual(ql.ActualActual.ISMA)
    raise ValueError(f"No QuantLib oracle for {dc}")


def _build_ql_schedule(
    bond: TermSheet, cal: ql.Calendar
) -> ql.Schedule:
    issue_ql = _to_ql_date(bond.issue_date)
    maturity_ql = _to_ql_date(bond.maturity_date)
    tenor = ql.Period(_FREQ_MAP[bond.frequency])
    first_ql = (
        _to_ql_date(bond.first_coupon_date)
        if bond.first_coupon_date is not None
        else ql.Date()
    )
    base_sched = ql.Schedule(
        issue_ql,
        maturity_ql,
        tenor,
        cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        bond.end_of_month,
        first_ql,
    )

    adj_maturity = cal.adjust(maturity_ql, _BDC_MAP[bond.maturity_bdc])
    if (
        bond.maturity_bdc == BusinessDayConvention.PRECEDING
        and adj_maturity < maturity_ql
    ):
        # Model SPEC §5 PRECEDING-maturity accrual-end rule in the QuantLib oracle
        # via an explicit-date schedule. This verifies our arithmetic under the
        # documented SPEC §5 convention, not the convention choice itself.
        dates = list(base_sched)
        n = len(dates) - 1
        is_regular = [base_sched.isRegular(i + 1) for i in range(n - 1)] + [False]
        eom_flag = bond.end_of_month or _is_month_end(bond.maturity_date)
        return ql.Schedule(
            ql.DateVector(dates[:-1] + [adj_maturity]),
            cal,
            ql.Unadjusted,
            ql.Unadjusted,
            tenor,
            ql.DateGeneration.Backward,
            eom_flag,
            is_regular,
        )

    return base_sched


def _generate_seeded_cases(
    n: int = 260, seed: int = 20260401
) -> list[tuple[TermSheet, Quote]]:
    rng = random.Random(seed)
    cases: list[tuple[TermSheet, Quote]] = []

    for i in range(n):
        dc = QL_DAY_COUNTS[i % len(QL_DAY_COUNTS)]
        bdc = QL_BDCS[(i // len(QL_DAY_COUNTS)) % len(QL_BDCS)]
        freq = (0, 1, 2, 4, 12)[(i // (len(QL_DAY_COUNTS) * len(QL_BDCS))) % 5]

        face = rng.choice([100.0, 1000.0, 10000.0, 250000.0])
        redemption = rng.choice([100.0, 100.0, 100.0, 102.5, 98.0])
        eom = rng.choice([False, True])

        base_year = rng.randint(2018, 2025)
        base_month = rng.randint(1, 12)
        if eom:
            base_day = std_calendar.monthrange(base_year, base_month)[1]
        else:
            base_day = rng.randint(1, std_calendar.monthrange(base_year, base_month)[1])
        mat_year = base_year + rng.randint(2, 12)
        mat_last = std_calendar.monthrange(mat_year, base_month)[1]
        maturity = date(mat_year, base_month, mat_last if eom else min(base_day, mat_last))

        if freq == 0:
            coupon_rate = 0.0
            issue = date(base_year, base_month, min(base_day, 28))
            first_coupon = None
        else:
            coupon_rate = round(rng.uniform(0.01, 0.12), 4)
            step = 12 // freq
            n_periods = rng.randint(4, 20)
            eom_rule = eom and _is_month_end(maturity)
            grid_start = _step_months(maturity, -n_periods * step, eom_rule)

            stub_kind = i % 4
            if stub_kind == 1 and n_periods >= 3:
                first_coupon = _step_months(maturity, -(n_periods - 1) * step, eom_rule)
                span_days = (first_coupon - grid_start).days
                offset = rng.randint(5, max(5, span_days - 5))
                issue = grid_start + timedelta(days=offset)
            elif stub_kind == 2 and n_periods >= 4:
                first_coupon = _step_months(maturity, -(n_periods - 2) * step, eom_rule)
                issue = grid_start + timedelta(days=rng.randint(1, 15))
                if issue >= first_coupon:
                    issue = grid_start - timedelta(days=10)
            else:
                issue = grid_start
                first_coupon = None

        bond = TermSheet(
            bond_id=f"QL_{i:03d}",
            face=face,
            coupon_rate=coupon_rate,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            first_coupon_date=first_coupon,
            day_count=dc,
            coupon_bdc=bdc,
            maturity_bdc=bdc,
            end_of_month=eom,
            calendar="WEEKEND_ONLY",
            redemption=redemption,
        )

        total_days = (maturity - issue).days
        settle_offset = rng.randint(0, max(0, total_days - 5))
        settle = issue + timedelta(days=settle_offset)

        ytm = round(rng.uniform(-0.01, 0.15), 6)
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=settle,
            quote_type=QuoteType.YIELD,
            quote_value=ytm,
        )
        cases.append((bond, quote))

    return cases


SEEDED_CASES = _generate_seeded_cases(n=260, seed=20260401)


def _evaluate_ql_oracle(
    bond: TermSheet,
    quote: Quote,
    cal: ql.Calendar,
    ql_sched: ql.Schedule | None,
    ql_dc: ql.DayCounter,
    comp_freq: int,
) -> tuple[float, float, float, float, float, float, float]:
    settle_ql = _to_ql_date(quote.settlement_date)
    issue_ql = _to_ql_date(bond.issue_date)
    maturity_ql = _to_ql_date(bond.maturity_date)
    pay_bdc_ql = _BDC_MAP[bond.coupon_bdc]

    if bond.frequency == 0:
        ql_bond: ql.Bond = ql.ZeroCouponBond(
            0,
            cal,
            bond.face,
            maturity_ql,
            pay_bdc_ql,
            bond.redemption,
            issue_ql,
        )
    else:
        assert ql_sched is not None
        ql_bond = ql.FixedRateBond(
            0,
            bond.face,
            ql_sched,
            [bond.coupon_rate],
            ql_dc,
            pay_bdc_ql,
            bond.redemption,
            issue_ql,
        )

    ql_accrued = ql_bond.accruedAmount(settle_ql)
    ql_dirty = ql_bond.dirtyPrice(quote.quote_value, ql_dc, ql.Compounded, comp_freq, settle_ql)
    ql_clean = ql_bond.cleanPrice(quote.quote_value, ql_dc, ql.Compounded, comp_freq, settle_ql)
    ql_ytm = ql_bond.bondYield(
        ql.BondPrice(ql_clean, ql.BondPrice.Clean),
        ql_dc,
        ql.Compounded,
        comp_freq,
        settle_ql,
        1e-12,
        100,
    )
    ir = ql.InterestRate(quote.quote_value, ql_dc, ql.Compounded, comp_freq)
    ql_dmac = ql.BondFunctions.duration(ql_bond, ir, ql.Duration.Macaulay, settle_ql)
    ql_dmod = ql.BondFunctions.duration(ql_bond, ir, ql.Duration.Modified, settle_ql)
    ql_conv = ql.BondFunctions.convexity(ql_bond, ir, settle_ql)
    return ql_accrued, ql_dirty, ql_clean, ql_ytm, ql_dmac, ql_dmod, ql_conv


@pytest.mark.parametrize(("bond", "quote"), SEEDED_CASES, ids=[b.bond_id for b, _ in SEEDED_CASES])
def test_quantlib_parity(bond: TermSheet, quote: Quote) -> None:
    """Compare scalar pricer against QuantLib 1.44 oracle (SPEC §11)."""
    cal = ql.WeekendsOnly()
    settle_ql = _to_ql_date(quote.settlement_date)
    ql.Settings.instance().evaluationDate = settle_ql

    if bond.frequency == 0:
        ql_sched = None
        comp_freq = ql.Annual
        ql_dc = _to_ql_daycounter(bond.day_count)
        ql_vals = _evaluate_ql_oracle(bond, quote, cal, ql_sched, ql_dc, comp_freq)
    elif bond.day_count == DayCount.ACT_ACT_ICMA:
        ql_sched = _build_ql_schedule(bond, cal)
        comp_freq = _FREQ_MAP[bond.frequency]
        # Build unadjusted reference schedule (+1 notional period) for ActualActual.ISMA
        # so month-end/anchor days and PRECEDING final reference periods stay exact.
        issue_ql = _to_ql_date(bond.issue_date)
        maturity_ql = _to_ql_date(bond.maturity_date)
        first_ql = (
            _to_ql_date(bond.first_coupon_date)
            if bond.first_coupon_date is not None
            else ql.Date()
        )
        ref_base = ql.Schedule(
            issue_ql,
            maturity_ql,
            ql.Period(comp_freq),
            cal,
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            bond.end_of_month,
            first_ql,
        )
        dates = list(ref_base)
        step = 12 // bond.frequency
        eom_rule = bond.end_of_month and _is_month_end(bond.maturity_date)
        extra_end = _to_ql_date(_step_months(bond.maturity_date, step, eom_rule))
        is_reg = [ref_base.isRegular(i + 1) for i in range(len(dates) - 1)] + [True]
        dc_sched = ql.Schedule(
            ql.DateVector(dates + [extra_end]),
            cal,
            ql.Unadjusted,
            ql.Unadjusted,
            ql.Period(comp_freq),
            ql.DateGeneration.Backward,
            eom_rule,
            is_reg,
        )
        try:
            ql_dc = ql.ActualActual(ql.ActualActual.ISMA, dc_sched)
            ql_vals = _evaluate_ql_oracle(bond, quote, cal, ql_sched, ql_dc, comp_freq)
        except RuntimeError:
            try:
                ql_dc_plain = ql.ActualActual(ql.ActualActual.ISMA)
                ql_vals = _evaluate_ql_oracle(bond, quote, cal, ql_sched, ql_dc_plain, comp_freq)
                _PARITY_STATS["fallback"] += 1
            except RuntimeError:
                _PARITY_STATS["skipped"] += 1
                pytest.skip("QuantLib ActualActual.ISMA limitation on long stub + shifted date")
    else:
        ql_sched = _build_ql_schedule(bond, cal)
        comp_freq = _FREQ_MAP[bond.frequency]
        ql_dc = _to_ql_daycounter(bond.day_count, ql_sched)
        ql_vals = _evaluate_ql_oracle(bond, quote, cal, ql_sched, ql_dc, comp_freq)

    ql_accrued, ql_dirty, ql_clean, ql_ytm, ql_dmac, ql_dmod, ql_conv = ql_vals

    res = price_bond(bond, quote)
    assert res.accrued_interest == pytest.approx(ql_accrued, abs=1e-8)
    assert res.dirty_price == pytest.approx(ql_dirty, abs=1e-8)
    assert res.clean_price == pytest.approx(ql_clean, abs=1e-8)

    clean_quote = Quote(
        bond_id=bond.bond_id,
        settlement_date=quote.settlement_date,
        quote_type=QuoteType.CLEAN_PRICE,
        quote_value=ql_clean,
    )
    y_res = price_bond(bond, clean_quote)
    assert y_res.ytm == pytest.approx(ql_ytm, abs=1e-10)

    assert res.macaulay_duration == pytest.approx(ql_dmac, abs=1e-8)
    assert res.modified_duration == pytest.approx(ql_dmod, abs=1e-8)
    assert res.convexity == pytest.approx(ql_conv, abs=1e-6)
    _PARITY_STATS["passed"] += 1


def test_golden_preceding_maturity_exception_hand_computed() -> None:
    """Hand-computed golden check for SPEC §5 PRECEDING-maturity accrual-end rule."""
    # Single remaining semi-annual period: A_last = 2027-07-31, maturity = 2028-01-31?
    # Use 2028-04-01 (Saturday) -> PRECEDING moves redemption to 2028-03-31 (Friday).
    # Unadjusted ref period = [2027-10-01, 2028-04-01) = 183 days.
    # Accrual ends at 2028-03-31 -> [2027-10-01, 2028-03-31) = 182 days.
    bond = TermSheet(
        bond_id="GOLD_PREC",
        face=1000.0,
        coupon_rate=0.06,
        frequency=2,
        issue_date=date(2027, 4, 1),
        maturity_date=date(2028, 4, 1),
        day_count=DayCount.ACT_ACT_ICMA,
        coupon_bdc=BusinessDayConvention.PRECEDING,
        maturity_bdc=BusinessDayConvention.PRECEDING,
        calendar="WEEKEND_ONLY",
    )
    sched = generate_schedule(bond)
    expected_final_cf = 1000.0 + 1000.0 * 0.06 * (182 / (2 * 183))
    assert sched[-1].payment_date == date(2028, 3, 31)
    assert sched[-1].accrual_end == date(2028, 3, 31)
    assert sched[-1].amount == pytest.approx(expected_final_cf, abs=1e-12)

    # Settle on 2028-01-01 (Saturday): remaining flow is only final flow at 2028-03-31.
    # AI = 1000 * 0.06 * (92 / (2 * 183)) per 100 face.
    # T_1 = DCF(2027-10-01, 2028-03-31) - DCF(2027-10-01, 2028-01-01) = (182 - 92)/(2*183) = 90/366.
    settle = date(2028, 1, 1)
    ytm = 0.06
    res = price_bond(
        bond,
        Quote(bond_id="GOLD_PREC", settlement_date=settle, quote_type=QuoteType.YIELD, quote_value=ytm),
    )
    expected_ai_100 = 6.0 * (92 / 366.0)
    expected_dirty_100 = (expected_final_cf / 10.0) * ((1.0 + ytm / 2.0) ** (-2.0 * (90 / 366.0)))
    assert res.accrued_interest == pytest.approx(expected_ai_100, abs=1e-12)
    assert res.dirty_price == pytest.approx(expected_dirty_100, abs=1e-12)
    assert res.clean_price == pytest.approx(expected_dirty_100 - expected_ai_100, abs=1e-12)


def test_golden_icma_long_stub_with_holiday_first_coupon() -> None:
    """Hand-computed golden check for the QuantLib-skipped shape: ICMA long front stub + shifted first coupon."""
    # issue = 2025-11-01, first_coupon = 2026-08-01 (Saturday -> paid 2026-08-03),
    # maturity = 2027-08-01 (Sunday -> paid 2027-08-02), semi-annual, ACT/ACT-ICMA.
    # Notional periods rolled back from 2026-08-01:
    #   [2025-08-01, 2026-02-01) = 184 days
    #   [2026-02-01, 2026-08-01) = 181 days
    #   [2026-08-01, 2027-02-01) = 184 days
    #   [2027-02-01, 2027-08-01) = 181 days
    bond = TermSheet(
        bond_id="GOLD_ICMA_LONG_HOL",
        face=100.0,
        coupon_rate=0.08,
        frequency=2,
        issue_date=date(2025, 11, 1),
        maturity_date=date(2027, 8, 1),
        first_coupon_date=date(2026, 8, 1),
        day_count=DayCount.ACT_ACT_ICMA,
        coupon_bdc=BusinessDayConvention.FOLLOWING,
        maturity_bdc=BusinessDayConvention.FOLLOWING,
        calendar="WEEKEND_ONLY",
    )
    sched = generate_schedule(bond)
    assert sched[0].payment_date == date(2026, 8, 3)
    cf0 = 8.0 * ((date(2026, 2, 1) - date(2025, 11, 1)).days / (2 * 184) + 0.5)
    assert sched[0].amount == pytest.approx(cf0, abs=1e-12)

    # Settle inside first notional sub-period on 2025-12-15:
    settle = date(2025, 12, 15)
    ytm = 0.07
    res = price_bond(
        bond,
        Quote(
            bond_id="GOLD_ICMA_LONG_HOL",
            settlement_date=settle,
            quote_type=QuoteType.YIELD,
            quote_value=ytm,
        ),
    )
    ai = 8.0 * (44 / (2 * 184))
    # tau_1 = DCF(2025-11-01, 2026-08-03) - DCF(2025-11-01, 2025-12-15)
    #       = [(92/(2*184) + 0.5 + 2/(2*184)) - 44/(2*184)]
    tau1 = (92 - 44) / 368.0 + 0.5 + 2 / 368.0
    # tau_2 = DCF(2026-08-01, 2027-02-01) - DCF(2026-08-01, 2026-08-03) = 0.5 - 2/368
    tau2 = 0.5 - 2 / 368.0
    # tau_3 = DCF(2027-02-01, 2027-08-02) - 0 = 0.5 + 1/(2*184)
    tau3 = 0.5 + 1 / 368.0
    t1, t2, t3 = tau1, tau1 + tau2, tau1 + tau2 + tau3
    g = 1.0 + ytm / 2.0
    dirty = cf0 * g ** (-2 * t1) + 4.0 * g ** (-2 * t2) + 104.0 * g ** (-2 * t3)

    assert res.accrued_interest == pytest.approx(ai, abs=1e-12)
    assert res.dirty_price == pytest.approx(dirty, abs=1e-12)
    assert res.clean_price == pytest.approx(dirty - ai, abs=1e-12)

    rt = price_bond(
        bond,
        Quote(
            bond_id="GOLD_ICMA_LONG_HOL",
            settlement_date=settle,
            quote_type=QuoteType.CLEAN_PRICE,
            quote_value=res.clean_price,
        ),
    )
    assert rt.ytm == pytest.approx(ytm, abs=1e-10)
