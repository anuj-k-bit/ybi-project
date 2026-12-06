"""Zero curve interpolation and discount factors (SPEC §3.3, §6)."""

from __future__ import annotations

from bisect import bisect_right
from datetime import date
import math
from typing import Sequence

from bondengine.daycount import act_365f
from bondengine.errors import MarketDataError
from bondengine.models import CashFlow, ZeroCurve


def curve_time(settlement_date: date, payment_date: date) -> float:
    """Compute curve time in years using ACT/365F from ``settlement_date`` (SPEC §6).

    Assumption:
        Curve time is always ACT/365F from settlement, independent of the bond's
        accrual day-count convention (SPEC §6, §15).

    Formula:
        ``t = days(settlement_date, payment_date) / 365``
    """
    if payment_date < settlement_date:
        raise MarketDataError(
            f"Curve payment_date ({payment_date}) precedes settlement_date ({settlement_date})"
        )
    return act_365f(settlement_date, payment_date)


def zero_rate(curve: ZeroCurve, t: float) -> float:
    """Linearly interpolate continuously compounded zero rate in ``t`` with flat extrapolation (SPEC §6).

    Formula:
        - ``z(t) = z_0`` for ``t <= t_0`` (flat left extrapolation)
        - ``z(t) = z_{m-1}`` for ``t >= t_{m-1}`` (flat right extrapolation)
        - ``z(t) = z_i + ((t - t_i) / (t_{i+1} - t_i)) * (z_{i+1} - z_i)`` for ``t_i <= t <= t_{i+1}``
    """
    if not math.isfinite(t) or t < 0.0:
        raise MarketDataError(f"Curve tenor t must be finite and >= 0, got {t!r}")

    pts = curve.points
    if t <= pts[0].tenor_years:
        return pts[0].zero_rate
    if t >= pts[-1].tenor_years:
        return pts[-1].zero_rate

    tenors = [p.tenor_years for p in pts]
    idx = bisect_right(tenors, t) - 1
    p0 = pts[idx]
    p1 = pts[idx + 1]
    weight = (t - p0.tenor_years) / (p1.tenor_years - p0.tenor_years)
    return p0.zero_rate + weight * (p1.zero_rate - p0.zero_rate)


def discount_factor(
    curve: ZeroCurve,
    settlement_date: date,
    payment_date: date,
    z_spread: float = 0.0,
) -> float:
    """Compute continuous zero-curve discount factor with parallel Z-spread (SPEC §6).

    Formula:
        ``DF(S, P, s) = exp(-(z(t) + s) * t)`` where ``t = ACT/365F(S, P)``.
    """
    t = curve_time(settlement_date, payment_date)
    z = zero_rate(curve, t)
    return math.exp(-(z + z_spread) * t)


def curve_dirty_price_and_deriv(
    remaining_flows: Sequence[CashFlow],
    curve: ZeroCurve,
    settlement_date: date,
    z_spread: float = 0.0,
) -> tuple[float, float]:
    """Compute curve-implied dirty price and derivative w.r.t. Z-spread ``s`` (SPEC §6).

    Formulas:
        ``P(s) = sum_k CF_k * exp(-(z(t_k) + s) * t_k)``
        ``dP/ds = sum_k (-t_k) * CF_k * exp(-(z(t_k) + s) * t_k)``
    """
    pv_terms: list[float] = []
    dpv_terms: list[float] = []
    for cf in remaining_flows:
        t = curve_time(settlement_date, cf.payment_date)
        z = zero_rate(curve, t)
        df = math.exp(-(z + z_spread) * t)
        pv = cf.amount * df
        pv_terms.append(pv)
        dpv_terms.append(-t * pv)
    return math.fsum(pv_terms), math.fsum(dpv_terms)


def curve_dirty_price(
    remaining_flows: Sequence[CashFlow],
    curve: ZeroCurve,
    settlement_date: date,
    z_spread: float = 0.0,
) -> float:
    """Compute curve-implied dirty price in face currency (SPEC §6)."""
    pv, _ = curve_dirty_price_and_deriv(
        remaining_flows, curve, settlement_date, z_spread=z_spread
    )
    return pv
