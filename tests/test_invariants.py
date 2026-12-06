"""Property-based invariant suite I1-I12 using Hypothesis (SPEC §11)."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date, timedelta
import hashlib
import math
from pathlib import Path

from hypothesis import given, settings, strategies as st
import pytest

from bondengine.batch import price_batch
from bondengine.cli import main as cli_main
from bondengine.daycount import year_fraction
from bondengine.models import (
    BusinessDayConvention,
    CashFlowKind,
    DayCount,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    _is_month_end,
    _step_months,
)
from bondengine.pricer import (
    accrued_interest,
    dirty_price_from_yield,
    price_bond,
    remaining_cash_flows,
    stepwise_discount_times,
)
from bondengine.schedule import generate_schedule

settings.register_profile(
    "bondengine_ci",
    max_examples=40,
    derandomize=True,
    deadline=None,
)
settings.load_profile("bondengine_ci")

ALL_DAY_COUNTS = tuple(DayCount)
ALL_BDCS = tuple(BusinessDayConvention)
ALL_FREQS = (0, 1, 2, 4, 12)


@st.composite
def valid_bond_and_quote(
    draw: st.DrawFn,
    *,
    allow_zero: bool = True,
    min_freq: int = 0,
    require_coupon: bool = False,
) -> tuple[TermSheet, Quote, frozenset[date]]:
    """Generate a valid TermSheet, matching YIELD Quote, and optional holiday set."""
    dc = draw(st.sampled_from(ALL_DAY_COUNTS))
    freqs = tuple(f for f in ALL_FREQS if f >= min_freq and (not require_coupon or f > 0))
    if not allow_zero:
        freqs = tuple(f for f in freqs if f > 0)
    freq = draw(st.sampled_from(freqs))
    coupon_bdc = draw(st.sampled_from(ALL_BDCS))
    maturity_bdc = draw(st.sampled_from(ALL_BDCS))
    eom = draw(st.booleans())
    face = draw(st.sampled_from([100.0, 1000.0, 10000.0, 250000.0]))
    redemption = draw(st.floats(min_value=80.0, max_value=120.0, allow_nan=False, allow_infinity=False))
    redemption = round(redemption, 4)

    base_year = draw(st.integers(min_value=2016, max_value=2026))
    base_month = draw(st.integers(min_value=1, max_value=12))
    tenor_years = draw(st.integers(min_value=2, max_value=10))
    mat_year = base_year + tenor_years
    mat_last = std_calendar.monthrange(mat_year, base_month)[1]
    base_day = mat_last if eom else draw(st.integers(min_value=1, max_value=mat_last))
    maturity = date(mat_year, base_month, base_day)

    if freq == 0:
        coupon_rate = 0.0
        issue = date(base_year, base_month, min(base_day, 28))
        first_coupon = None
    else:
        coupon_rate = round(draw(st.floats(min_value=0.01, max_value=0.12)), 4)
        step = 12 // freq
        n_periods = max(3, (tenor_years * 12) // step)
        eom_rule = eom and _is_month_end(maturity)
        grid_start = _step_months(maturity, -n_periods * step, eom_rule)
        stub_mode = draw(st.sampled_from(["regular", "short", "long"]))
        if stub_mode == "short" and n_periods >= 4:
            first_coupon = _step_months(maturity, -(n_periods - 1) * step, eom_rule)
            span = (first_coupon - grid_start).days
            issue = grid_start + timedelta(days=draw(st.integers(min_value=4, max_value=max(4, span - 4))))
        elif stub_mode == "long" and n_periods >= 5:
            first_coupon = _step_months(maturity, -(n_periods - 2) * step, eom_rule)
            issue = grid_start - timedelta(days=draw(st.integers(min_value=4, max_value=25)))
        else:
            issue = grid_start
            first_coupon = None

    bond = TermSheet(
        bond_id="HYP_001",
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
        calendar="TEST_CAL",
        redemption=redemption,
    )

    holidays = frozenset({date(maturity.year - 1, 1, 26), date(issue.year + 1, 8, 15)})
    sched = generate_schedule(bond, holidays)
    final_pay = sched[-1].payment_date
    total_days = (final_pay - issue).days
    settle_offset = draw(st.integers(min_value=0, max_value=max(0, total_days - 5)))
    settle = issue + timedelta(days=settle_offset)
    ytm = round(draw(st.floats(min_value=-0.03, max_value=0.20)), 6)

    quote = Quote(
        bond_id=bond.bond_id,
        settlement_date=settle,
        quote_type=QuoteType.YIELD,
        quote_value=ytm,
    )
    return bond, quote, holidays


class TestInvariantsI1ToI12:
    """Hypothesis property tests verifying SPEC §11 invariants I1 through I12."""

    @given(data=valid_bond_and_quote())
    def test_i1_dirty_equals_clean_plus_accrued(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        res = price_bond(bond, quote, holidays=hols)
        assert res.dirty_price is not None
        assert res.clean_price is not None
        assert res.accrued_interest is not None
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) < 1e-12

    @given(
        data=valid_bond_and_quote(),
        dy=st.floats(min_value=1e-4, max_value=0.05),
    )
    def test_i2_price_strictly_decreasing_in_yield(
        self, data: tuple[TermSheet, Quote, frozenset[date]], dy: float
    ) -> None:
        bond, quote, hols = data
        q_high = Quote(
            bond_id=quote.bond_id,
            settlement_date=quote.settlement_date,
            quote_type=QuoteType.YIELD,
            quote_value=quote.quote_value + dy,
        )
        r1 = price_bond(bond, quote, holidays=hols)
        r2 = price_bond(bond, q_high, holidays=hols)
        assert r1.dirty_price is not None and r2.dirty_price is not None
        assert r2.dirty_price < r1.dirty_price

    @given(data=valid_bond_and_quote())
    def test_i3_convexity_strictly_positive(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        res = price_bond(bond, quote, holidays=hols)
        assert res.convexity is not None
        assert res.convexity > 0.0

    @given(data=valid_bond_and_quote())
    def test_i4_yield_and_price_round_trips(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        p_res = price_bond(bond, quote, holidays=hols)
        assert p_res.clean_price is not None
        if p_res.clean_price <= 0.0:
            # Extremely negative yield/deep discount guard shouldn't occur for y <= 0.20,
            # but skip clean_price <= 0 only if quote itself is invalid.
            return

        y_res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=quote.settlement_date,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=p_res.clean_price,
            ),
            holidays=hols,
        )
        assert y_res.ytm is not None
        assert abs(y_res.ytm - quote.quote_value) < 1e-10

        p_res2 = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=quote.settlement_date,
                quote_type=QuoteType.YIELD,
                quote_value=y_res.ytm,
            ),
            holidays=hols,
        )
        assert p_res2.clean_price is not None
        assert abs(p_res2.clean_price - p_res.clean_price) < 1e-9

    @given(data=valid_bond_and_quote())
    def test_i5_accrued_interest_bounds_and_accrual_start_zero(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        sched = generate_schedule(bond, hols)
        rem = remaining_cash_flows(sched, quote.settlement_date)
        ai = accrued_interest(bond, rem, quote.settlement_date)
        first = rem[0]
        if bond.frequency == 0:
            assert ai == 0.0
        else:
            coupon_amt = (
                first.amount - bond.face * bond.redemption / 100.0
                if first.kind == CashFlowKind.COUPON_AND_PRINCIPAL
                else first.amount
            )
            assert 0.0 <= ai <= coupon_amt + 1e-12

        # AI = 0 at issue_date and at any accrual_start where prior coupons are already paid
        assert accrued_interest(bond, sched, bond.issue_date) == 0.0
        for idx in range(1, len(sched)):
            start = sched[idx].accrual_start
            if sched[idx - 1].payment_date <= start:
                rem_at_start = remaining_cash_flows(sched, start)
                assert accrued_interest(bond, rem_at_start, start) == 0.0

    @given(data=valid_bond_and_quote())
    def test_i6_schedule_structural_invariants(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, _, hols = data
        sched = generate_schedule(bond, hols)
        assert len(sched) >= 1
        for i in range(1, len(sched)):
            assert sched[i].payment_date > sched[i - 1].payment_date
            assert sched[i].accrual_start == sched[i - 1].accrual_end
        assert sched[0].accrual_start == bond.issue_date

        last = sched[-1]
        if (
            bond.maturity_bdc == BusinessDayConvention.PRECEDING
            and last.payment_date < bond.maturity_date
        ):
            assert last.accrual_end == last.payment_date
        else:
            assert last.accrual_end == bond.maturity_date

        principal_flows = [
            cf
            for cf in sched
            if cf.kind in {CashFlowKind.PRINCIPAL, CashFlowKind.COUPON_AND_PRINCIPAL}
        ]
        assert len(principal_flows) == 1
        assert principal_flows[0] == last

    @given(
        freq=st.sampled_from([1, 2, 4, 12]),
        years=st.integers(min_value=1, max_value=12),
        start_year=st.integers(min_value=2015, max_value=2025),
        start_month=st.integers(min_value=1, max_value=12),
        start_day=st.integers(min_value=1, max_value=28),
        bdc=st.sampled_from(ALL_BDCS),
    )
    def test_i7_icma_and_sebi_anniversary_sums(
        self,
        freq: int,
        years: int,
        start_year: int,
        start_month: int,
        start_day: int,
        bdc: BusinessDayConvention,
    ) -> None:
        issue = date(start_year, start_month, start_day)
        maturity = _step_months(issue, years * 12, False)

        icma_bond = TermSheet(
            bond_id="I7_ICMA",
            face=1000.0,
            coupon_rate=0.05,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=DayCount.ACT_ACT_ICMA,
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
            calendar="TEST_CAL",
        )
        icma_sched = generate_schedule(icma_bond)
        total_icma = math.fsum(
            year_fraction(
                cf.accrual_start,
                cf.accrual_end,
                DayCount.ACT_ACT_ICMA,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=freq,
            )
            for cf in icma_sched
        )
        assert total_icma == pytest.approx(float(years), abs=1e-13)

        # For SEBI, keep maturity_bdc non-PRECEDING (or check full non-shortened years)
        sebi_bdc = BusinessDayConvention.FOLLOWING if bdc == BusinessDayConvention.PRECEDING else bdc
        sebi_bond = TermSheet(
            bond_id="I7_SEBI",
            face=1000.0,
            coupon_rate=0.08,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=sebi_bdc,
            maturity_bdc=sebi_bdc,
            calendar="TEST_CAL",
        )
        sebi_sched = generate_schedule(sebi_bond)
        for yr in range(years):
            yr_flows = sebi_sched[yr * freq : (yr + 1) * freq]
            yr_dcf = math.fsum(
                year_fraction(
                    cf.accrual_start,
                    cf.accrual_end,
                    DayCount.ACT_ACT_SEBI,
                    issue_date=issue,
                )
                for cf in yr_flows
            )
            assert yr_dcf == pytest.approx(1.0, abs=1e-13)

    @given(data=valid_bond_and_quote())
    def test_i8_duration_bounds_and_modified_identity(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        sched = generate_schedule(bond, hols)
        rem = remaining_cash_flows(sched, quote.settlement_date)
        times = stepwise_discount_times(bond, rem, quote.settlement_date)
        res = price_bond(bond, quote, holidays=hols)

        eff_freq = bond.frequency if bond.frequency > 0 else 1
        g = 1.0 + quote.quote_value / eff_freq

        assert res.macaulay_duration is not None
        assert res.modified_duration is not None
        if bond.frequency == 0 or len(rem) == 1:
            assert res.macaulay_duration == pytest.approx(times[-1], abs=1e-12)
        else:
            assert res.macaulay_duration <= times[-1] + 1e-12
        assert res.modified_duration == pytest.approx(
            res.macaulay_duration / g, abs=1e-12
        )

    @given(data=valid_bond_and_quote())
    def test_i9_analytic_dv01_and_convexity_match_finite_differences(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        sched = generate_schedule(bond, hols)
        rem = remaining_cash_flows(sched, quote.settlement_date)
        amounts = [cf.amount for cf in rem]
        times = stepwise_discount_times(bond, rem, quote.settlement_date)
        res = price_bond(bond, quote, holidays=hols)

        y = quote.quote_value
        h1 = 1e-6
        h2 = 1e-4
        scale = 100.0 / bond.face
        p0 = dirty_price_from_yield(amounts, times, y, bond.frequency) * scale
        p_up1 = dirty_price_from_yield(amounts, times, y + h1, bond.frequency) * scale
        p_dn1 = dirty_price_from_yield(amounts, times, y - h1, bond.frequency) * scale
        p_up2 = dirty_price_from_yield(amounts, times, y + h2, bond.frequency) * scale
        p_dn2 = dirty_price_from_yield(amounts, times, y - h2, bond.frequency) * scale

        fd_dv01 = -(p_up1 - p_dn1) / (2.0 * h1) * 0.0001
        fd_conv = (p_up2 - 2.0 * p0 + p_dn2) / (h2 * h2 * p0)

        assert res.dv01_per_100 == pytest.approx(fd_dv01, rel=1e-6, abs=1e-9)
        assert res.convexity == pytest.approx(fd_conv, rel=1e-4, abs=1e-5)

    @given(data=valid_bond_and_quote())
    def test_i10_batch_equals_scalar(
        self, data: tuple[TermSheet, Quote, frozenset[date]]
    ) -> None:
        bond, quote, hols = data
        s_res = price_bond(bond, quote, holidays=hols)
        b_res = price_batch(
            [bond], [quote], holidays={bond.calendar: hols}
        )[0]
        assert b_res.status == ResultStatus.OK
        assert b_res.clean_price == pytest.approx(s_res.clean_price, abs=1e-10)
        assert b_res.dirty_price == pytest.approx(s_res.dirty_price, abs=1e-10)
        assert b_res.accrued_interest == pytest.approx(s_res.accrued_interest, abs=1e-10)
        assert b_res.ytm == pytest.approx(s_res.ytm, abs=1e-10)
        assert b_res.macaulay_duration == pytest.approx(s_res.macaulay_duration, abs=1e-10)
        assert b_res.modified_duration == pytest.approx(s_res.modified_duration, abs=1e-10)
        assert b_res.dv01_per_100 == pytest.approx(s_res.dv01_per_100, abs=1e-10)
        assert b_res.convexity == pytest.approx(s_res.convexity, abs=1e-10)

    def test_i11_determinism_identical_output_hashes(self, tmp_path: Path) -> None:
        sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample"
        out1 = tmp_path / "r1.csv"
        out2 = tmp_path / "r2.csv"
        for out_p in (out1, out2):
            assert (
                cli_main(
                    [
                        "price",
                        "--bonds",
                        str(sample_dir / "bonds.csv"),
                        "--quotes",
                        str(sample_dir / "quotes.csv"),
                        "--curve",
                        str(sample_dir / "curve.csv"),
                        "--holidays",
                        str(sample_dir / "holidays.csv"),
                        "--out",
                        str(out_p),
                    ]
                )
                == 0
            )
        h1 = hashlib.sha256(out1.read_bytes()).hexdigest()
        h2 = hashlib.sha256(out2.read_bytes()).hexdigest()
        assert h1 == h2

    @given(
        data=valid_bond_and_quote(),
        k=st.floats(min_value=0.05, max_value=200.0, allow_nan=False, allow_infinity=False),
    )
    def test_i12_face_scaling_homogeneity(
        self, data: tuple[TermSheet, Quote, frozenset[date]], k: float
    ) -> None:
        bond, quote, hols = data
        scaled_bond = TermSheet(
            bond_id=bond.bond_id,
            face=bond.face * k,
            coupon_rate=bond.coupon_rate,
            frequency=bond.frequency,
            issue_date=bond.issue_date,
            maturity_date=bond.maturity_date,
            first_coupon_date=bond.first_coupon_date,
            day_count=bond.day_count,
            coupon_bdc=bond.coupon_bdc,
            maturity_bdc=bond.maturity_bdc,
            end_of_month=bond.end_of_month,
            calendar=bond.calendar,
            redemption=bond.redemption,
        )

        sched1 = generate_schedule(bond, hols)
        sched2 = generate_schedule(scaled_bond, hols)
        for cf1, cf2 in zip(sched1, sched2, strict=True):
            assert cf2.amount == pytest.approx(cf1.amount * k, rel=1e-12, abs=1e-12)

        r1 = price_bond(bond, quote, holidays=hols)
        r2 = price_bond(scaled_bond, quote, holidays=hols)
        assert r2.clean_price == pytest.approx(r1.clean_price, rel=1e-12, abs=1e-12)
        assert r2.dirty_price == pytest.approx(r1.dirty_price, rel=1e-12, abs=1e-12)
        assert r2.accrued_interest == pytest.approx(r1.accrued_interest, rel=1e-12, abs=1e-12)
        assert r2.ytm == pytest.approx(r1.ytm, rel=1e-12, abs=1e-12)
        assert r2.macaulay_duration == pytest.approx(r1.macaulay_duration, rel=1e-12, abs=1e-12)
        assert r2.modified_duration == pytest.approx(r1.modified_duration, rel=1e-12, abs=1e-12)
        assert r2.dv01_per_100 == pytest.approx(r1.dv01_per_100, rel=1e-12, abs=1e-12)
        assert r2.convexity == pytest.approx(r1.convexity, rel=1e-12, abs=1e-12)
