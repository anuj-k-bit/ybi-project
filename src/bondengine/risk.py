"""Analytic yield-based risk measures (SPEC §1, §7)."""

from __future__ import annotations

import math
from typing import Sequence

from bondengine.errors import MarketDataError


def compute_risk_measures(
    cash_flows: Sequence[float],
    times: Sequence[float],
    ytm: float,
    frequency: int,
    face: float,
) -> dict[str, float]:
    """Compute analytic durations, DV01 per 100 face, convexity, and elasticity (SPEC §7).

    Notation:
        Let ``f = frequency`` (``1`` for zero-coupon bonds), ``g = 1 + y / f``,
        and ``n_k = f * T_k``.

    Formulas:
        - ``P_dirty = sum_k CF_k * g^(-n_k)``
        - Macaulay duration (years): ``D_mac = (1 / P_dirty) * sum_k T_k * CF_k * g^(-n_k)``
        - Modified duration: ``D_mod = D_mac / g``  (``= -(1 / P) * dP/dy``)
        - DV01 per 100 face: ``D_mod * (P_dirty * 100 / face) * 0.0001``
        - Convexity: ``C = (1 / P_dirty) * sum_k CF_k * T_k * (T_k + 1 / f) * g^(-n_k - 2)``
          (``= (1 / P) * d^2P/dy^2``)
        - Elasticity w.r.t. gross periodic yield: ``E = (dP/P) / (dg/g) = -f * D_mac``
    """
    if len(cash_flows) != len(times) or not cash_flows:
        raise MarketDataError("cash_flows and times must be non-empty sequences of equal length")
    if face <= 0.0 or not math.isfinite(face):
        raise MarketDataError(f"face must be > 0 and finite, got {face}")

    eff_freq = frequency if frequency > 0 else 1
    g = 1.0 + ytm / eff_freq
    if g <= 0.0 or not math.isfinite(g):
        raise MarketDataError(f"Gross periodic yield factor 1 + y/f must be > 0, got {g}")

    pv_terms: list[float] = []
    mac_terms: list[float] = []
    conv_terms: list[float] = []

    inv_f = 1.0 / eff_freq
    g2 = g * g

    for cf, t in zip(cash_flows, times, strict=True):
        pv = cf * (g ** (-eff_freq * t))
        pv_terms.append(pv)
        mac_terms.append(t * pv)
        conv_terms.append(pv * t * (t + inv_f) / g2)

    dirty_price = math.fsum(pv_terms)
    if dirty_price <= 0.0 or not math.isfinite(dirty_price):
        raise MarketDataError(f"Dirty price must be > 0 for risk calculation, got {dirty_price}")

    macaulay_duration = math.fsum(mac_terms) / dirty_price
    modified_duration = macaulay_duration / g
    dirty_per_100 = dirty_price * (100.0 / face)
    dv01_per_100 = modified_duration * dirty_per_100 * 0.0001
    convexity = math.fsum(conv_terms) / dirty_price
    elasticity_gross_yield = -float(eff_freq) * macaulay_duration

    return {
        "macaulay_duration": macaulay_duration,
        "modified_duration": modified_duration,
        "dv01_per_100": dv01_per_100,
        "convexity": convexity,
        "elasticity_gross_yield": elasticity_gross_yield,
    }
