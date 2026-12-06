"""Vectorised NumPy batch pricing engine (SPEC §8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import AbstractSet, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from bondengine.errors import BondEngineError, ConvergenceError, MarketDataError
from bondengine.models import (
    CashFlow,
    PricingResult,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)
from bondengine.pricer import (
    accrued_interest,
    remaining_cash_flows,
    stepwise_discount_times,
)
from bondengine.schedule import generate_schedule


def _term_sheet_cache_key(
    bond: TermSheet, holidays: AbstractSet[date]
) -> tuple[object, ...]:
    """Build a deterministic hashable cache key for static term-sheet + holiday data."""
    return (
        bond.face,
        bond.coupon_rate,
        bond.frequency,
        bond.issue_date,
        bond.maturity_date,
        bond.first_coupon_date,
        bond.day_count,
        bond.coupon_bdc,
        bond.maturity_bdc,
        bond.end_of_month,
        bond.redemption,
        frozenset(holidays),
    )


@dataclass
class ScheduleCache:
    """In-memory cache separating static schedule construction from dynamic pricing (SPEC §8)."""

    by_bond_id: dict[str, tuple[TermSheet, tuple[CashFlow, ...]]] = field(
        default_factory=dict
    )
    errors_by_bond_id: dict[str, BondEngineError] = field(default_factory=dict)
    _by_hash: dict[tuple[object, ...], tuple[CashFlow, ...]] = field(
        default_factory=dict
    )

    def get_or_build(
        self,
        bond: TermSheet,
        holidays: AbstractSet[date] = frozenset(),
    ) -> tuple[CashFlow, ...]:
        """Return cached schedule for ``bond`` or build and cache it."""
        key = _term_sheet_cache_key(bond, holidays)
        sched = self._by_hash.get(key)
        if sched is None:
            sched = generate_schedule(bond, holidays)
            self._by_hash[key] = sched
        self.by_bond_id[bond.bond_id] = (bond, sched)
        return sched


def build_schedule_cache(
    bonds: Sequence[TermSheet],
    holidays: Mapping[str, AbstractSet[date]] | None = None,
) -> ScheduleCache:
    """Pre-build and cache cash-flow schedules for all ``bonds`` (SPEC §8)."""
    cache = ScheduleCache()
    hol_map = holidays or {}
    for bond in bonds:
        cal_hols = hol_map.get(bond.calendar, frozenset())
        try:
            cache.get_or_build(bond, cal_hols)
        except BondEngineError as exc:
            cache.errors_by_bond_id[bond.bond_id] = exc
    return cache


@dataclass(frozen=True)
class PackedMarketBatch:
    """Flat NumPy arrays packing remaining cash flows for vectorised evaluation."""

    bond_ids: tuple[str, ...]
    settlement_dates: tuple[date, ...]
    amounts: NDArray[np.float64]
    times: NDArray[np.float64]
    cf_bond_idx: NDArray[np.int64]
    seg_starts: NDArray[np.int64]
    eff_freqs: NDArray[np.float64]
    raw_freqs: NDArray[np.int64]
    faces: NDArray[np.float64]
    coupon_rates: NDArray[np.float64]
    ai_per_100: NDArray[np.float64]
    n_cashflows: NDArray[np.int64]
    is_yield: NDArray[np.bool_]
    quote_values: NDArray[np.float64]
    curve_times: NDArray[np.float64] | None = None
    curve_zeros: NDArray[np.float64] | None = None


def _pack_valid_quotes(
    quotes: Sequence[Quote],
    cache: ScheduleCache,
    curve: ZeroCurve | None,
) -> tuple[PackedMarketBatch | None, dict[int, tuple[str, date, str]]]:
    """Validate quotes against cached schedules and pack into flat NumPy arrays."""
    row_errors: dict[int, tuple[str, date, str]] = {}

    bond_ids: list[str] = []
    settlement_dates: list[date] = []
    amounts_list: list[float] = []
    times_list: list[float] = []
    cf_bond_idx_list: list[int] = []
    seg_starts: list[int] = []
    eff_freqs: list[float] = []
    raw_freqs: list[int] = []
    faces: list[float] = []
    coupon_rates: list[float] = []
    ai_per_100_list: list[float] = []
    n_cashflows_list: list[int] = []
    is_yield_list: list[bool] = []
    quote_values_list: list[float] = []
    curve_times_list: list[float] = []

    offset = 0
    valid_idx = 0

    for q_idx, quote in enumerate(quotes):
        if quote.bond_id in cache.errors_by_bond_id:
            row_errors[q_idx] = (
                quote.bond_id,
                quote.settlement_date,
                str(cache.errors_by_bond_id[quote.bond_id]),
            )
            continue

        entry = cache.by_bond_id.get(quote.bond_id)
        if entry is None:
            row_errors[q_idx] = (
                quote.bond_id,
                quote.settlement_date,
                f"Unknown bond_id {quote.bond_id!r}",
            )
            continue

        bond, sched = entry
        try:
            validate_quote_against_term_sheet(
                quote, bond, final_payment_date=sched[-1].payment_date
            )
            rem = remaining_cash_flows(sched, quote.settlement_date)
            t_k = stepwise_discount_times(bond, rem, quote.settlement_date)
            ai_ccy = accrued_interest(bond, rem, quote.settlement_date)
        except BondEngineError as exc:
            row_errors[q_idx] = (quote.bond_id, quote.settlement_date, str(exc))
            continue

        m = len(rem)
        seg_starts.append(offset)
        offset += m

        bond_ids.append(bond.bond_id)
        settlement_dates.append(quote.settlement_date)
        eff_freqs.append(float(bond.frequency if bond.frequency > 0 else 1))
        raw_freqs.append(bond.frequency)
        faces.append(bond.face)
        coupon_rates.append(bond.coupon_rate)
        ai_per_100_list.append(ai_ccy * (100.0 / bond.face))
        n_cashflows_list.append(m)
        is_yield_list.append(quote.quote_type == QuoteType.YIELD)
        quote_values_list.append(quote.quote_value)

        for cf, t in zip(rem, t_k, strict=True):
            amounts_list.append(cf.amount)
            times_list.append(t)
            cf_bond_idx_list.append(valid_idx)
            if curve is not None:
                curve_times_list.append((cf.payment_date - quote.settlement_date).days / 365.0)

        valid_idx += 1

    if valid_idx == 0:
        return None, row_errors

    curve_times_arr: NDArray[np.float64] | None = None
    curve_zeros_arr: NDArray[np.float64] | None = None
    if curve is not None:
        curve_times_arr = np.asarray(curve_times_list, dtype=np.float64)
        tenors = np.asarray([p.tenor_years for p in curve.points], dtype=np.float64)
        rates = np.asarray([p.zero_rate for p in curve.points], dtype=np.float64)
        curve_zeros_arr = np.interp(curve_times_arr, tenors, rates)

    packed = PackedMarketBatch(
        bond_ids=tuple(bond_ids),
        settlement_dates=tuple(settlement_dates),
        amounts=np.asarray(amounts_list, dtype=np.float64),
        times=np.asarray(times_list, dtype=np.float64),
        cf_bond_idx=np.asarray(cf_bond_idx_list, dtype=np.int64),
        seg_starts=np.asarray(seg_starts, dtype=np.int64),
        eff_freqs=np.asarray(eff_freqs, dtype=np.float64),
        raw_freqs=np.asarray(raw_freqs, dtype=np.int64),
        faces=np.asarray(faces, dtype=np.float64),
        coupon_rates=np.asarray(coupon_rates, dtype=np.float64),
        ai_per_100=np.asarray(ai_per_100_list, dtype=np.float64),
        n_cashflows=np.asarray(n_cashflows_list, dtype=np.int64),
        is_yield=np.asarray(is_yield_list, dtype=np.bool_),
        quote_values=np.asarray(quote_values_list, dtype=np.float64),
        curve_times=curve_times_arr,
        curve_zeros=curve_zeros_arr,
    )
    return packed, row_errors


def _converged_mask(
    fx: NDArray[np.float64],
    dfx: NDArray[np.float64],
    tol: float,
    x_tol: float,
) -> NDArray[np.bool_]:
    valid_d = (dfx != 0.0) & np.isfinite(dfx)
    safe_d = np.where(valid_d, dfx, 1.0)
    step_ok = np.where(valid_d, np.abs(fx / safe_d) <= x_tol, True)
    return (np.abs(fx) <= tol) & step_ok


def _vectorised_safeguarded_newton(
    eval_fn: object,
    x0: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    *,
    tol: float = 1e-10,
    x_tol: float = 1e-12,
    max_iter: int = 100,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], list[str | None]]:
    """Vectorised bracketed Newton-Raphson with per-bond convergence masks (SPEC §8).

    ``eval_fn(x)`` takes a 1D ``float64`` array ``x`` of length ``K`` and returns
    ``(f(x), df/dx)`` as 1D ``float64`` arrays of length ``K``.
    """
    k_len = x0.shape[0]
    roots = np.empty(k_len, dtype=np.float64)
    ok = np.zeros(k_len, dtype=np.bool_)
    err_msgs: list[str | None] = [None] * k_len

    f_low, df_low = eval_fn(lower)  # type: ignore[operator]
    f_high, df_high = eval_fn(upper)  # type: ignore[operator]

    at_low = _converged_mask(f_low, df_low, tol, x_tol)
    at_high = (~at_low) & _converged_mask(f_high, df_high, tol, x_tol)
    roots[at_low] = lower[at_low]
    roots[at_high] = upper[at_high]
    ok |= at_low | at_high

    out_of_range = (~ok) & ((f_low * f_high) > 0.0)
    for idx in np.flatnonzero(out_of_range):
        err_msgs[int(idx)] = (
            f"Target price implies an out-of-range rate outside "
            f"[{lower[idx]:.6g}, {upper[idx]:.6g}]"
        )

    active = (~ok) & (~out_of_range)
    if not np.any(active):
        return roots, ok, err_msgs

    # Orient (lo, hi) so that f(lo) > 0 and f(hi) < 0.
    pos_low = f_low > 0.0
    lo = np.where(pos_low, lower, upper)
    hi = np.where(pos_low, upper, lower)

    x = np.where((x0 > lower) & (x0 < upper), x0, 0.5 * (lower + upper))
    fx, dfx = eval_fn(x)  # type: ignore[operator]

    init_conv = active & _converged_mask(fx, dfx, tol, x_tol)
    roots[init_conv] = x[init_conv]
    ok |= init_conv
    active &= ~init_conv

    lo = np.where(active & (fx > 0.0), x, lo)
    hi = np.where(active & (fx < 0.0), x, hi)
    prev_abs_fx = np.abs(fx)

    for _ in range(max_iter):
        if not np.any(active):
            break

        b_min = np.minimum(lo, hi)
        b_max = np.maximum(lo, hi)

        valid_deriv = active & (dfx != 0.0) & np.isfinite(dfx)
        safe_dfx = np.where(valid_deriv, dfx, 1.0)
        x_newton = np.where(valid_deriv, x - fx / safe_dfx, 0.5 * (lo + hi))
        took_newton = valid_deriv & (x_newton > b_min) & (x_newton < b_max)
        x_cand = np.where(took_newton, x_newton, 0.5 * (lo + hi))
        x_eval = np.where(active, x_cand, x)

        fx_cand, dfx_cand = eval_fn(x_eval)  # type: ignore[operator]

        newly_conv = active & _converged_mask(fx_cand, dfx_cand, tol, x_tol)
        roots[newly_conv] = x_cand[newly_conv]
        ok |= newly_conv
        active &= ~newly_conv

        lo = np.where(active & (fx_cand > 0.0), x_cand, lo)
        hi = np.where(active & (fx_cand < 0.0), x_cand, hi)

        need_bisect = active & took_newton & (np.abs(fx_cand) >= prev_abs_fx)
        if np.any(need_bisect):
            x_bis = 0.5 * (lo + hi)
            x_bis_eval = np.where(need_bisect, x_bis, x_eval)
            fx_bis, dfx_bis = eval_fn(x_bis_eval)  # type: ignore[operator]

            bis_conv = need_bisect & _converged_mask(fx_bis, dfx_bis, tol, x_tol)
            roots[bis_conv] = x_bis[bis_conv]
            ok |= bis_conv
            active &= ~bis_conv
            need_bisect &= ~bis_conv

            lo = np.where(need_bisect & (fx_bis > 0.0), x_bis, lo)
            hi = np.where(need_bisect & (fx_bis < 0.0), x_bis, hi)

            x = np.where(need_bisect, x_bis, x_cand)
            fx = np.where(need_bisect, fx_bis, fx_cand)
            dfx = np.where(need_bisect, dfx_bis, dfx_cand)
            prev_abs_fx = np.where(need_bisect, np.abs(fx_bis), np.abs(fx_cand))
        else:
            x = x_cand
            fx = fx_cand
            dfx = dfx_cand
            prev_abs_fx = np.abs(fx_cand)

    tol_only = active & (np.abs(fx) <= tol)
    roots[tol_only] = x[tol_only]
    ok |= tol_only
    active &= ~tol_only

    for idx in np.flatnonzero(active):
        err_msgs[int(idx)] = (
            f"Safeguarded Newton failed to converge within {max_iter} iterations "
            f"(last residual={fx[idx]:.3e})"
        )

    return roots, ok, err_msgs


def _price_packed_batch(
    packed: PackedMarketBatch,
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.bool_], list[str | None]]:
    """Evaluate prices, yields, risk measures, and Z-spreads on packed arrays."""
    b_len = len(packed.bond_ids)
    scale_100 = 100.0 / packed.faces

    f_cf = packed.eff_freqs[packed.cf_bond_idx]
    scale_cf = scale_100[packed.cf_bond_idx]
    amt_100 = packed.amounts * scale_cf

    def eval_yield_pv(
        y_vec: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        g = 1.0 + y_vec / packed.eff_freqs
        g_cf = g[packed.cf_bond_idx]
        pv_cf = amt_100 * np.power(g_cf, -f_cf * packed.times)
        p_100 = np.add.reduceat(pv_cf, packed.seg_starts)
        dp_100 = np.add.reduceat(-packed.times * pv_cf, packed.seg_starts) / g
        return p_100, dp_100

    ytm = np.empty(b_len, dtype=np.float64)
    dirty_per_100 = np.empty(b_len, dtype=np.float64)
    clean_per_100 = np.empty(b_len, dtype=np.float64)
    bond_ok = np.ones(b_len, dtype=np.bool_)
    bond_errs: list[str | None] = [None] * b_len

    # 1) Yield-quoted bonds
    y_mask = packed.is_yield
    if np.any(y_mask):
        y_vals = packed.quote_values.copy()
        # Keep non-yield slots safe at 0.0 during shared array evaluation
        y_safe = np.where(y_mask, y_vals, 0.0)
        p_all, _ = eval_yield_pv(y_safe)
        ytm[y_mask] = y_vals[y_mask]
        dirty_per_100[y_mask] = p_all[y_mask]
        clean_per_100[y_mask] = p_all[y_mask] - packed.ai_per_100[y_mask]

    # 2) Clean-price-quoted bonds -> vectorised safeguarded Newton
    p_mask = ~y_mask
    if np.any(p_mask):
        clean_per_100[p_mask] = packed.quote_values[p_mask]
        dirty_per_100[p_mask] = packed.quote_values[p_mask] + packed.ai_per_100[p_mask]

        # Build compact sub-batch for price-quoted bonds so Y-only batches do zero solver work
        p_indices = np.flatnonzero(p_mask)
        if p_indices.shape[0] == b_len:
            target_100 = dirty_per_100
            x0 = np.where(packed.raw_freqs == 0, 0.05, packed.coupon_rates)
            max_n = packed.eff_freqs * np.maximum.reduceat(packed.times, packed.seg_starts)
            g_min = np.maximum(0.01, np.exp(-680.0 / np.maximum(max_n, 1.0)))
            lower = packed.eff_freqs * (g_min - 1.0)
            upper = np.full(b_len, 10.0, dtype=np.float64)

            def fn_p(y_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                p, dp = eval_yield_pv(y_vec)
                return p - target_100, dp

            roots, ok_p, errs_p = _vectorised_safeguarded_newton(fn_p, x0, lower, upper)
            ytm[:] = roots
            bond_ok &= ok_p
            for idx in range(b_len):
                if not ok_p[idx]:
                    bond_errs[idx] = errs_p[idx]
        else:
            sub_map = np.full(b_len, -1, dtype=np.int64)
            sub_map[p_indices] = np.arange(p_indices.shape[0], dtype=np.int64)
            cf_keep = sub_map[packed.cf_bond_idx] >= 0
            sub_cf_idx = sub_map[packed.cf_bond_idx[cf_keep]]
            sub_amt_100 = amt_100[cf_keep]
            sub_times = packed.times[cf_keep]
            sub_eff_freqs = packed.eff_freqs[p_indices]
            sub_f_cf = sub_eff_freqs[sub_cf_idx]
            _, first_pos = np.unique(sub_cf_idx, return_index=True)
            sub_seg_starts = first_pos.astype(np.int64)
            sub_target = dirty_per_100[p_indices]

            def fn_sub(
                y_vec: NDArray[np.float64],
            ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
                g = 1.0 + y_vec / sub_eff_freqs
                pv = sub_amt_100 * np.power(g[sub_cf_idx], -sub_f_cf * sub_times)
                p = np.add.reduceat(pv, sub_seg_starts)
                dp = np.add.reduceat(-sub_times * pv, sub_seg_starts) / g
                return p - sub_target, dp

            x0_sub = np.where(
                packed.raw_freqs[p_indices] == 0, 0.05, packed.coupon_rates[p_indices]
            )
            max_n_sub = sub_eff_freqs * np.maximum.reduceat(sub_times, sub_seg_starts)
            g_min_sub = np.maximum(0.01, np.exp(-680.0 / np.maximum(max_n_sub, 1.0)))
            lower_sub = sub_eff_freqs * (g_min_sub - 1.0)
            upper_sub = np.full(p_indices.shape[0], 10.0, dtype=np.float64)
            roots_sub, ok_sub, errs_sub = _vectorised_safeguarded_newton(
                fn_sub, x0_sub, lower_sub, upper_sub
            )
            ytm[p_indices] = roots_sub
            bond_ok[p_indices] = ok_sub
            for local_i, global_i in enumerate(p_indices):
                if not ok_sub[local_i]:
                    bond_errs[int(global_i)] = errs_sub[local_i]

    # 3) Risk measures for all valid bonds (mask failed bonds to safe dummy ytm=0.05)
    safe_ytm = np.where(bond_ok, ytm, 0.05)
    g = 1.0 + safe_ytm / packed.eff_freqs
    g_cf = g[packed.cf_bond_idx]
    pv_cf_100 = amt_100 * np.power(g_cf, -f_cf * packed.times)
    pv_sum_100 = np.add.reduceat(pv_cf_100, packed.seg_starts)
    mac_num = np.add.reduceat(packed.times * pv_cf_100, packed.seg_starts)
    conv_num = np.add.reduceat(
        pv_cf_100 * packed.times * (packed.times + 1.0 / f_cf), packed.seg_starts
    )
    d_mac = mac_num / pv_sum_100
    d_mod = d_mac / g
    dv01 = d_mod * dirty_per_100 * 0.0001
    convexity = conv_num / (pv_sum_100 * g * g)
    elasticity = -packed.eff_freqs * d_mac

    outputs: dict[str, NDArray[np.float64]] = {
        "clean_price": clean_per_100,
        "dirty_price": dirty_per_100,
        "accrued_interest": packed.ai_per_100,
        "ytm": ytm,
        "macaulay_duration": d_mac,
        "modified_duration": d_mod,
        "dv01_per_100": dv01,
        "convexity": convexity,
        "elasticity_gross_yield": elasticity,
    }

    # 4) Curve pricing and vectorised Z-spread if curve is supplied
    if packed.curve_times is not None and packed.curve_zeros is not None:
        c_times = packed.curve_times
        c_zeros = packed.curve_zeros

        df0 = np.exp(-c_zeros * c_times)
        curve_dirty = np.add.reduceat(amt_100 * df0, packed.seg_starts)
        curve_clean = curve_dirty - packed.ai_per_100
        outputs["curve_clean_price"] = curve_clean

        max_t = np.maximum.reduceat(c_times, packed.seg_starts)
        z_lower = np.maximum(-2.0, -600.0 / np.maximum(max_t, 1.0))
        z_upper = np.full(b_len, 10.0, dtype=np.float64)
        z_x0 = np.zeros(b_len, dtype=np.float64)

        def fn_z(
            s_vec: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            s_cf = s_vec[packed.cf_bond_idx]
            pv = amt_100 * np.exp(-(c_zeros + s_cf) * c_times)
            p = np.add.reduceat(pv, packed.seg_starts)
            dp = np.add.reduceat(-c_times * pv, packed.seg_starts)
            return p - dirty_per_100, dp

        z_roots, z_ok, z_errs = _vectorised_safeguarded_newton(
            fn_z, z_x0, z_lower, z_upper
        )
        outputs["z_spread_bp"] = z_roots * 10_000.0
        for idx in range(b_len):
            if bond_ok[idx] and not z_ok[idx]:
                bond_ok[idx] = False
                bond_errs[idx] = z_errs[idx]

    return outputs, bond_ok, bond_errs


def price_batch(
    bonds: Sequence[TermSheet],
    quotes: Sequence[Quote],
    *,
    curve: ZeroCurve | None = None,
    holidays: Mapping[str, AbstractSet[date]] | None = None,
    cache: ScheduleCache | None = None,
) -> tuple[PricingResult, ...]:
    """Price a batch of bonds and quotes using the vectorised NumPy engine (SPEC §8).

    Never crashes on invalid bonds/quotes or solver failures: each failing item
    produces a :class:`PricingResult` with ``status = ResultStatus.ERROR``.
    """
    sched_cache = cache if cache is not None else build_schedule_cache(bonds, holidays)
    packed, pack_errors = _pack_valid_quotes(quotes, sched_cache, curve)

    results: list[PricingResult | None] = [None] * len(quotes)
    for q_idx, (b_id, s_date, err_msg) in pack_errors.items():
        results[q_idx] = PricingResult.model_construct(
            bond_id=b_id,
            settlement_date=s_date,
            status=ResultStatus.ERROR,
            error=err_msg,
        )

    if packed is not None:
        outputs, ok_mask, solver_errs = _price_packed_batch(packed)
        has_curve = "curve_clean_price" in outputs

        valid_cursor = 0
        for q_idx, quote in enumerate(quotes):
            if results[q_idx] is not None:
                continue
            i = valid_cursor
            valid_cursor += 1
            if not ok_mask[i]:
                results[q_idx] = PricingResult.model_construct(
                    bond_id=quote.bond_id,
                    settlement_date=quote.settlement_date,
                    status=ResultStatus.ERROR,
                    error=solver_errs[i] or "Pricing failed",
                )
            else:
                results[q_idx] = PricingResult.model_construct(
                    bond_id=quote.bond_id,
                    settlement_date=quote.settlement_date,
                    status=ResultStatus.OK,
                    error=None,
                    clean_price=float(outputs["clean_price"][i]),
                    dirty_price=float(outputs["dirty_price"][i]),
                    accrued_interest=float(outputs["accrued_interest"][i]),
                    ytm=float(outputs["ytm"][i]),
                    macaulay_duration=float(outputs["macaulay_duration"][i]),
                    modified_duration=float(outputs["modified_duration"][i]),
                    dv01_per_100=float(outputs["dv01_per_100"][i]),
                    convexity=float(outputs["convexity"][i]),
                    elasticity_gross_yield=float(outputs["elasticity_gross_yield"][i]),
                    z_spread_bp=(
                        float(outputs["z_spread_bp"][i]) if has_curve else None
                    ),
                    curve_clean_price=(
                        float(outputs["curve_clean_price"][i]) if has_curve else None
                    ),
                    n_cashflows=int(packed.n_cashflows[i]),
                )

    return tuple(r for r in results if r is not None)
