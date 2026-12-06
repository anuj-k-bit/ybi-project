"""Safeguarded Newton-Raphson / bisection root finder (SPEC §6)."""

from __future__ import annotations

import math
from typing import Callable

from bondengine.errors import ConvergenceError


def _is_converged(fx: float, dfx: float, tol: float, x_tol: float) -> bool:
    if abs(fx) > tol:
        return False
    if dfx != 0.0 and math.isfinite(dfx):
        return abs(fx / dfx) <= x_tol
    return True


def safeguarded_newton(
    fn_and_deriv: Callable[[float], tuple[float, float]],
    x0: float,
    lower: float,
    upper: float,
    *,
    tol: float = 1e-10,
    x_tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Solve ``fn(x) = 0`` for a monotonic function on ``[lower, upper]`` (SPEC §6).

    Method:
        Safeguarded Newton-Raphson with analytic derivative inside ``[lower, upper]``.
        Falls back to a bisection step whenever Newton steps outside the current
        bracket or fails to shrink ``|residual|``. Converges when both
        ``|residual| <= tol`` and estimated root error ``|fx / dfx| <= x_tol``.

    Raises:
        ConvergenceError: If the root is not bracketed in ``[lower, upper]`` or
            convergence is not achieved within ``max_iter`` iterations.
    """
    if lower >= upper:
        raise ConvergenceError(f"Invalid solver bracket [{lower}, {upper}]")

    f_low, df_low = fn_and_deriv(lower)
    if _is_converged(f_low, df_low, tol, x_tol):
        return lower
    f_high, df_high = fn_and_deriv(upper)
    if _is_converged(f_high, df_high, tol, x_tol):
        return upper

    if (f_low > 0.0 and f_high > 0.0) or (f_low < 0.0 and f_high < 0.0):
        raise ConvergenceError(
            f"Target price implies an out-of-range rate outside [{lower:.6g}, {upper:.6g}] "
            f"(residuals: lower={f_low:.6g}, upper={f_high:.6g})"
        )

    # Orient (lo, hi) so that fn(lo) > 0 and fn(hi) < 0.
    if f_low > 0.0:
        lo, hi = lower, upper
    else:
        lo, hi = upper, lower

    x = x0 if (lower < x0 < upper) else 0.5 * (lower + upper)
    fx, dfx = fn_and_deriv(x)
    if _is_converged(fx, dfx, tol, x_tol):
        return x

    if fx > 0.0:
        lo = x
    else:
        hi = x
    prev_abs_fx = abs(fx)

    for _ in range(max_iter):
        bracket_min = min(lo, hi)
        bracket_max = max(lo, hi)

        took_newton = False
        if dfx != 0.0 and math.isfinite(dfx):
            x_cand = x - fx / dfx
            if bracket_min < x_cand < bracket_max:
                took_newton = True
            else:
                x_cand = 0.5 * (lo + hi)
        else:
            x_cand = 0.5 * (lo + hi)

        fx_cand, dfx_cand = fn_and_deriv(x_cand)
        if _is_converged(fx_cand, dfx_cand, tol, x_tol):
            return x_cand

        if fx_cand > 0.0:
            lo = x_cand
        else:
            hi = x_cand

        if took_newton and abs(fx_cand) >= prev_abs_fx:
            # Newton failed to shrink the residual; immediately take a bisection step.
            x_bis = 0.5 * (lo + hi)
            fx_bis, dfx_bis = fn_and_deriv(x_bis)
            if _is_converged(fx_bis, dfx_bis, tol, x_tol):
                return x_bis
            if fx_bis > 0.0:
                lo = x_bis
            else:
                hi = x_bis
            x, fx, dfx = x_bis, fx_bis, dfx_bis
            prev_abs_fx = abs(fx_bis)
        else:
            x, fx, dfx = x_cand, fx_cand, dfx_cand
            prev_abs_fx = abs(fx_cand)

    if abs(fx) <= tol:
        return x

    raise ConvergenceError(
        f"Safeguarded Newton failed to converge within {max_iter} iterations "
        f"(last x={x:.10f}, residual={fx:.3e})"
    )
