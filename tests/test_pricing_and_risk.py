"""Unit tests for scalar pricing, curve pricing, solver, and analytic risk (SPEC §6, §7, §11)."""

from __future__ import annotations

from datetime import date
import math

import pytest

from bondengine.curve import curve_dirty_price, discount_factor, zero_rate
from bondengine.daycount import act_365f, year_fraction
from bondengine.errors import ConvergenceError
from bondengine.models import (
    BusinessDayConvention,
    CurvePoint,
    DayCount,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
)
from bondengine.pricer import (
    dirty_price_from_yield,
    price_bond,
    remaining_cash_flows,
    stepwise_discount_times,
)
from bondengine.risk import compute_risk_measures
from bondengine.schedule import generate_schedule


def _bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "bond_id": "PRICE_TEST",
        "face": 1000.0,
        "coupon_rate": 0.06,
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "first_coupon_date": None,
        "day_count": DayCount.ACT_ACT_ICMA,
        "coupon_bdc": BusinessDayConvention.UNADJUSTED,
        "maturity_bdc": BusinessDayConvention.UNADJUSTED,
        "end_of_month": False,
        "calendar": "IN_NSE",
        "redemption": 100.0,
    }
    base.update(overrides)
    return TermSheet(**base)


class TestPricingClosedForms:
    """Verify par bond = 100, zero-coupon closed form, and gap settlement."""

    @pytest.mark.parametrize("day_count", [DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA])
    @pytest.mark.parametrize("frequency", [1, 2, 4])
    def test_par_bond_prices_at_exactly_100(
        self, day_count: DayCount, frequency: int
    ) -> None:
        bond = _bond(
            day_count=day_count,
            frequency=frequency,
            coupon_rate=0.075,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
        )
        # Settle on issue date or on a coupon date
        for settle in (date(2024, 1, 15), date(2026, 1, 15)):
            quote = Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=0.075,
            )
            res = price_bond(bond, quote)
            assert res.status == ResultStatus.OK
            assert res.accrued_interest == pytest.approx(0.0, abs=1e-14)
            assert res.clean_price == pytest.approx(100.0, abs=1e-12)
            assert res.dirty_price == pytest.approx(100.0, abs=1e-12)

    @pytest.mark.parametrize("day_count", [DayCount.ACT_365F, DayCount.ACT_ACT_ICMA])
    def test_zero_coupon_matches_closed_form(self, day_count: DayCount) -> None:
        bond = _bond(
            face=5000.0,
            coupon_rate=0.0,
            frequency=0,
            day_count=day_count,
            issue_date=date(2024, 6, 1),
            maturity_date=date(2029, 6, 1),
            redemption=104.0,
        )
        settle = date(2026, 9, 10)
        ytm = 0.0625
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=settle,
            quote_type=QuoteType.YIELD,
            quote_value=ytm,
        )
        res = price_bond(bond, quote)

        t_exact = year_fraction(
            settle,
            bond.maturity_date,
            day_count,
            ref_start=date(2028, 6, 1),
            ref_end=date(2029, 6, 1),
            frequency=1,
        )
        expected = 104.0 * ((1.0 + ytm) ** (-t_exact))
        assert res.accrued_interest == 0.0
        assert res.clean_price == pytest.approx(expected, abs=1e-12)
        assert res.dirty_price == pytest.approx(expected, abs=1e-12)
        assert res.macaulay_duration == pytest.approx(t_exact, abs=1e-12)
        assert res.elasticity_gross_yield == pytest.approx(-t_exact, abs=1e-12)

    def test_settlement_between_accrual_end_and_holiday_payment(self) -> None:
        # 2017-01-01 is Sunday; 2017-01-02 is holiday -> payment moves to 2017-01-03.
        # Settle on 2017-01-02 (in the gap after unadjusted accrual end 2017-01-01).
        bond = _bond(
            face=100000.0,
            coupon_rate=0.08,
            frequency=2,
            issue_date=date(2016, 7, 1),
            maturity_date=date(2018, 7, 1),
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=BusinessDayConvention.FOLLOWING,
            maturity_bdc=BusinessDayConvention.FOLLOWING,
        )
        holidays = frozenset({date(2017, 1, 2)})
        settle = date(2017, 1, 2)
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=settle,
            quote_type=QuoteType.YIELD,
            quote_value=0.08,
        )
        res = price_bond(bond, quote, holidays=holidays)
        sched = generate_schedule(bond, holidays)
        full_first_coupon_per_100 = sched[0].amount * (100.0 / bond.face)
        assert res.n_cashflows == 4
        assert res.accrued_interest == pytest.approx(full_first_coupon_per_100, abs=1e-12)


class TestSolverAndCurve:
    """Verify safeguarded Newton solver, Z-spread, and curve interpolation."""

    @pytest.mark.parametrize("ytm", [-0.04, 0.0, 0.065, 0.25, 5.0])
    def test_yield_price_round_trip(self, ytm: float) -> None:
        bond = _bond(coupon_rate=0.065, frequency=2, day_count=DayCount.ACT_ACT_ICMA)
        settle = date(2026, 3, 18)
        p_res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=ytm,
            ),
        )
        assert p_res.clean_price is not None
        y_res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=p_res.clean_price,
            ),
        )
        assert y_res.ytm == pytest.approx(ytm, abs=1e-10)

    def test_out_of_range_implied_yield_raises_convergence_error(self) -> None:
        bond = _bond(coupon_rate=0.05, frequency=2)
        # Clean price of 0.01 implies y > 10.0; clean price of 1e25 exceeds P(-0.99*f) ~ 2.28e13
        for extreme_price in (0.01, 1e25):
            quote = Quote(
                bond_id=bond.bond_id,
                settlement_date=date(2026, 3, 15),
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=extreme_price,
            )
            with pytest.raises(ConvergenceError, match="out-of-range"):
                price_bond(bond, quote)

    def test_curve_interpolation_flat_extrapolation_and_z_spread(self) -> None:
        curve = ZeroCurve(
            points=(
                CurvePoint(tenor_years=0.5, zero_rate=0.04),
                CurvePoint(tenor_years=2.0, zero_rate=0.07),
                CurvePoint(tenor_years=5.0, zero_rate=0.085),
            )
        )
        assert zero_rate(curve, 0.1) == pytest.approx(0.04, abs=1e-15)
        assert zero_rate(curve, 1.25) == pytest.approx(0.055, abs=1e-15)
        assert zero_rate(curve, 10.0) == pytest.approx(0.085, abs=1e-15)

        bond = _bond(coupon_rate=0.06, frequency=2)
        settle = date(2026, 4, 1)
        curve_only = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=0.06,
            ),
            curve=curve,
        )
        assert curve_only.curve_clean_price is not None

        # When quoted clean price == curve clean price, Z-spread must be 0 bp
        zero_z = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=curve_only.curve_clean_price,
            ),
            curve=curve,
        )
        assert zero_z.z_spread_bp == pytest.approx(0.0, abs=1e-8)

        # Reconstruct dirty price from curve + Z-spread and verify exact match
        sched = generate_schedule(bond)
        rem = remaining_cash_flows(sched, settle)
        assert curve_only.z_spread_bp is not None
        assert curve_only.dirty_price is not None
        re_dirty = curve_dirty_price(
            rem, curve, settle, z_spread=curve_only.z_spread_bp / 10_000.0
        ) * (100.0 / bond.face)
        assert re_dirty == pytest.approx(curve_only.dirty_price, abs=1e-10)
        assert discount_factor(curve, settle, date(2026, 10, 1), 0.0) == pytest.approx(
            math.exp(-zero_rate(curve, act_365f(settle, date(2026, 10, 1))) * act_365f(settle, date(2026, 10, 1))),
            abs=1e-15,
        )


class TestRiskFiniteDifferences:
    """Verify every analytic risk measure against central finite differences (SPEC §7)."""

    @pytest.mark.parametrize("freq", [0, 1, 2, 4, 12])
    @pytest.mark.parametrize("ytm", [0.005, 0.0725, -0.01])
    def test_analytic_risks_match_finite_differences(self, freq: int, ytm: float) -> None:
        bond = _bond(
            face=2000.0,
            coupon_rate=0.0 if freq == 0 else 0.065,
            frequency=freq,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        settle = date(2026, 4, 10)
        sched = generate_schedule(bond)
        rem = remaining_cash_flows(sched, settle)
        amounts = [cf.amount for cf in rem]
        times = stepwise_discount_times(bond, rem, settle)

        risks = compute_risk_measures(amounts, times, ytm, bond.frequency, bond.face)
        eff_freq = freq if freq > 0 else 1
        g = 1.0 + ytm / eff_freq

        h = 1e-6
        h_conv = 1e-4  # Optimal 2nd-derivative step in float64 to avoid cancellation
        p0 = dirty_price_from_yield(amounts, times, ytm, freq)
        p_up = dirty_price_from_yield(amounts, times, ytm + h, freq)
        p_dn = dirty_price_from_yield(amounts, times, ytm - h, freq)
        p_up_c = dirty_price_from_yield(amounts, times, ytm + h_conv, freq)
        p_dn_c = dirty_price_from_yield(amounts, times, ytm - h_conv, freq)

        fd_dmod = -(p_up - p_dn) / (2.0 * h * p0)
        fd_conv = (p_up_c - 2.0 * p0 + p_dn_c) / (h_conv * h_conv * p0)
        fd_dv01_per_100 = -(p_up - p_dn) / (2.0 * h) * (100.0 / bond.face) * 0.0001

        assert risks["modified_duration"] == pytest.approx(fd_dmod, rel=1e-7, abs=1e-8)
        assert risks["macaulay_duration"] == pytest.approx(fd_dmod * g, rel=1e-7, abs=1e-8)
        assert risks["convexity"] == pytest.approx(fd_conv, rel=1e-5, abs=1e-6)
        assert risks["dv01_per_100"] == pytest.approx(fd_dv01_per_100, rel=1e-7, abs=1e-10)
        assert risks["elasticity_gross_yield"] == pytest.approx(
            -eff_freq * risks["macaulay_duration"], abs=1e-12
        )

        # Finite-difference check directly on gross periodic yield g
        hg = 1e-6 * g
        y_g_up = eff_freq * ((g + hg) - 1.0)
        y_g_dn = eff_freq * ((g - hg) - 1.0)
        p_g_up = dirty_price_from_yield(amounts, times, y_g_up, freq)
        p_g_dn = dirty_price_from_yield(amounts, times, y_g_dn, freq)
        fd_elasticity = (g / p0) * (p_g_up - p_g_dn) / (2.0 * hg)
        assert risks["elasticity_gross_yield"] == pytest.approx(fd_elasticity, rel=1e-7, abs=1e-8)
