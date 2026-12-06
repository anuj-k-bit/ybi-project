"""Scalar reference bond pricer (SPEC §6, §7, §9)."""

from __future__ import annotations

from datetime import date
import math
from typing import AbstractSet, Sequence

from bondengine.curve import curve_dirty_price, curve_dirty_price_and_deriv
from bondengine.daycount import year_fraction
from bondengine.errors import MarketDataError
from bondengine.models import (
    CashFlow,
    DayCount,
    PricingResult,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)
from bondengine.risk import compute_risk_measures
from bondengine.schedule import generate_schedule
from bondengine.solver import safeguarded_newton


def remaining_cash_flows(
    schedule: Sequence[CashFlow],
    settlement_date: date,
) -> tuple[CashFlow, ...]:
    """Return cash flows strictly after ``settlement_date`` (SPEC §6).

    A cash flow paid on ``settlement_date`` belongs to the seller and is excluded.
    """
    remaining = tuple(cf for cf in schedule if cf.payment_date > settlement_date)
    if not remaining:
        raise MarketDataError(
            f"No cash flows remain after settlement_date={settlement_date}"
        )
    return remaining


def accrued_interest(
    bond: TermSheet,
    remaining: Sequence[CashFlow],
    settlement_date: date,
) -> float:
    """Compute accrued interest in face currency as of ``settlement_date`` (SPEC §6).

    Formula:
        ``AI = face * coupon_rate * DCF(A, min(S, E))`` for the first remaining
        coupon ``[A, E)``, and ``0.0`` if ``S <= A`` or the bond is zero-coupon.
        When ``S`` falls between an unadjusted accrual end ``E`` and its later
        holiday-shifted payment date, ``min(S, E) == E`` gives full coupon AI.
    """
    if bond.frequency == 0 or bond.coupon_rate == 0.0:
        return 0.0

    first = remaining[0]
    if settlement_date <= first.accrual_start:
        return 0.0

    end_date = min(settlement_date, first.accrual_end)
    dcf = year_fraction(
        first.accrual_start,
        end_date,
        bond.day_count,
        ref_start=first.ref_start,
        ref_end=first.ref_end,
        frequency=bond.frequency,
        issue_date=bond.issue_date,
        end_of_month=bond.end_of_month,
    )
    return bond.face * bond.coupon_rate * dcf


def _signed_dcf(d1: date, d2: date, bond: TermSheet, cf: CashFlow) -> float:
    """Evaluate signed DCF(d1, d2) using ``cf``'s reference period.

    For 30/360 and 30E/360, SPEC §4 applies the formula directly when d1 > d2
    rather than negating DCF(d2, d1).
    """
    if d1 == d2:
        return 0.0
    eff_freq = bond.frequency if bond.frequency > 0 else 1
    if d1 < d2 or bond.day_count in {DayCount.THIRTY_360, DayCount.THIRTY_E_360}:
        return year_fraction(
            d1,
            d2,
            bond.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=eff_freq,
            issue_date=bond.issue_date,
            end_of_month=bond.end_of_month,
        )
    return -year_fraction(
        d2,
        d1,
        bond.day_count,
        ref_start=cf.ref_start,
        ref_end=cf.ref_end,
        frequency=eff_freq,
        issue_date=bond.issue_date,
        end_of_month=bond.end_of_month,
    )


def stepwise_discount_times(
    bond: TermSheet,
    remaining: Sequence[CashFlow],
    settlement_date: date,
) -> tuple[float, ...]:
    """Compute QuantLib-compatible stepwise discount times ``T_k`` in years (SPEC §6).

    Formulas:
        - Zero-coupon: ``T_1 = DCF(S, P_final)`` with reference period
          ``[P_final - 1 year, P_final)``.
        - Coupon bonds: with ``P_0 = S``,
          ``tau_k = DCF(A_k, P_k) - DCF(A_k, P_{k-1})`` (using coupon ``k``'s
          reference period) and ``T_k = sum_{j=1..k} tau_j``.
    """
    if bond.frequency == 0:
        final_cf = remaining[-1]
        t_final = year_fraction(
            settlement_date,
            final_cf.payment_date,
            bond.day_count,
            ref_start=final_cf.ref_start,
            ref_end=final_cf.ref_end,
            frequency=1,
            issue_date=bond.issue_date,
            end_of_month=False,
        )
        return (t_final,)

    prev_pay = settlement_date
    taus: list[float] = []
    times: list[float] = []
    for cf in remaining:
        tau_k = _signed_dcf(cf.accrual_start, cf.payment_date, bond, cf) - _signed_dcf(
            cf.accrual_start, prev_pay, bond, cf
        )
        taus.append(tau_k)
        times.append(math.fsum(taus))
        prev_pay = cf.payment_date
    return tuple(times)


def dirty_price_and_deriv_from_yield(
    amounts: Sequence[float],
    times: Sequence[float],
    ytm: float,
    frequency: int,
) -> tuple[float, float]:
    """Compute dirty price (in face currency) and ``dP/dy`` from yield (SPEC §6).

    Formulas:
        With ``f = frequency`` (``1`` for zero-coupon) and ``g = 1 + y / f``:
        ``P_dirty(y) = sum_k CF_k * g^(-f * T_k)``
        ``dP_dirty/dy = -(1 / g) * sum_k T_k * CF_k * g^(-f * T_k)``
    """
    eff_freq = frequency if frequency > 0 else 1
    g = 1.0 + ytm / eff_freq
    if g <= 0.0 or not math.isfinite(g):
        raise MarketDataError(
            f"Yield {ytm} makes 1 + y/f = {g} <= 0 for frequency={eff_freq}"
        )

    pv_terms: list[float] = []
    dpv_terms: list[float] = []
    for cf, t in zip(amounts, times, strict=True):
        pv = cf * (g ** (-eff_freq * t))
        pv_terms.append(pv)
        dpv_terms.append(-t * pv / g)
    return math.fsum(pv_terms), math.fsum(dpv_terms)


def dirty_price_from_yield(
    amounts: Sequence[float],
    times: Sequence[float],
    ytm: float,
    frequency: int,
) -> float:
    """Compute dirty price (in face currency) from yield (SPEC §6)."""
    price, _ = dirty_price_and_deriv_from_yield(amounts, times, ytm, frequency)
    return price


def solve_yield_from_dirty_price(
    amounts: Sequence[float],
    times: Sequence[float],
    target_dirty_currency: float,
    bond: TermSheet,
) -> float:
    """Solve ``P_dirty(y) = target_dirty_currency`` inside ``[-0.99*f, 10.0]`` (SPEC §6)."""
    eff_freq = bond.frequency if bond.frequency > 0 else 1
    scale = 100.0 / bond.face
    target_per_100 = target_dirty_currency * scale
    x0 = 0.05 if bond.frequency == 0 else bond.coupon_rate
    # Keep g^(-f * max_T) well below float64 overflow (~exp(709)) on century bonds.
    max_n = eff_freq * max(times)
    g_min = max(0.01, math.exp(-680.0 / max(max_n, 1.0)))
    lower = eff_freq * (g_min - 1.0)
    upper = 10.0

    def fn_and_deriv(y: float) -> tuple[float, float]:
        p, dp = dirty_price_and_deriv_from_yield(amounts, times, y, bond.frequency)
        return (p * scale - target_per_100), (dp * scale)

    return safeguarded_newton(fn_and_deriv, x0, lower, upper, tol=1e-10, max_iter=100)


def solve_z_spread(
    remaining: Sequence[CashFlow],
    target_dirty_currency: float,
    curve: ZeroCurve,
    settlement_date: date,
    face: float,
) -> float:
    """Solve for parallel Z-spread ``s`` (decimal) on the zero curve (SPEC §6).

    Formula:
        Solves ``sum_k CF_k * exp(-(z(t_k) + s) * t_k) = target_dirty_currency``
        with tolerance ``1e-10`` per 100 face.
    """
    scale = 100.0 / face
    target_per_100 = target_dirty_currency * scale
    max_t = max(
        (cf.payment_date - settlement_date).days / 365.0 for cf in remaining
    )
    # Keep -(z + s) * t well below float64 exp overflow (~709).
    lower = max(-2.0, -600.0 / max(max_t, 1.0))
    upper = 10.0

    def fn_and_deriv(s: float) -> tuple[float, float]:
        p, dp = curve_dirty_price_and_deriv(
            remaining, curve, settlement_date, z_spread=s
        )
        return (p * scale - target_per_100), (dp * scale)

    return safeguarded_newton(fn_and_deriv, 0.0, lower, upper, tol=1e-10, max_iter=100)


def price_bond(
    bond: TermSheet,
    quote: Quote,
    *,
    curve: ZeroCurve | None = None,
    holidays: AbstractSet[date] = frozenset(),
) -> PricingResult:
    """Price a single bond quote using the scalar reference engine (SPEC §6, §7)."""
    schedule = generate_schedule(bond, holidays)
    validate_quote_against_term_sheet(
        quote, bond, final_payment_date=schedule[-1].payment_date
    )

    remaining = remaining_cash_flows(schedule, quote.settlement_date)
    amounts = tuple(cf.amount for cf in remaining)
    times = stepwise_discount_times(bond, remaining, quote.settlement_date)

    ai_currency = accrued_interest(bond, remaining, quote.settlement_date)
    scale = 100.0 / bond.face
    ai_per_100 = ai_currency * scale

    if quote.quote_type == QuoteType.YIELD:
        ytm = quote.quote_value
        dirty_currency = dirty_price_from_yield(amounts, times, ytm, bond.frequency)
        dirty_per_100 = dirty_currency * scale
        clean_per_100 = dirty_per_100 - ai_per_100
    else:
        clean_per_100 = quote.quote_value
        dirty_per_100 = clean_per_100 + ai_per_100
        dirty_currency = dirty_per_100 / scale
        ytm = solve_yield_from_dirty_price(amounts, times, dirty_currency, bond)

    risks = compute_risk_measures(amounts, times, ytm, bond.frequency, bond.face)

    curve_clean_per_100: float | None = None
    z_spread_bp: float | None = None
    if curve is not None:
        curve_dirty = curve_dirty_price(
            remaining, curve, quote.settlement_date, z_spread=0.0
        )
        curve_clean_per_100 = (curve_dirty - ai_currency) * scale
        z_spread = solve_z_spread(
            remaining, dirty_currency, curve, quote.settlement_date, bond.face
        )
        z_spread_bp = z_spread * 10_000.0

    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=quote.settlement_date,
        status=ResultStatus.OK,
        error=None,
        clean_price=clean_per_100,
        dirty_price=dirty_per_100,
        accrued_interest=ai_per_100,
        ytm=ytm,
        macaulay_duration=risks["macaulay_duration"],
        modified_duration=risks["modified_duration"],
        dv01_per_100=risks["dv01_per_100"],
        convexity=risks["convexity"],
        elasticity_gross_yield=risks["elasticity_gross_yield"],
        z_spread_bp=z_spread_bp,
        curve_clean_price=curve_clean_per_100,
        n_cashflows=len(remaining),
    )
