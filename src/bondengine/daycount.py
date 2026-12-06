"""Day-count convention implementations (SPEC §4)."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date
import math

from bondengine.errors import TermSheetError
from bondengine.models import DayCount, _is_month_end, _step_months


def _check_date_order(d1: date, d2: date) -> None:
    if d1 > d2:
        raise TermSheetError(f"Day-count requires d1 <= d2, got d1={d1}, d2={d2}")


def act_360(d1: date, d2: date) -> float:
    """Compute ACT/360 day-count fraction (ISDA 2006 §4.16(e)).

    Formula:
        ``DCF = days(d1, d2) / 360``
    """
    _check_date_order(d1, d2)
    return (d2 - d1).days / 360.0


def act_365f(d1: date, d2: date) -> float:
    """Compute ACT/365F (Actual/365 Fixed) day-count fraction (ISDA 2006 §4.16(d)).

    Formula:
        ``DCF = days(d1, d2) / 365``
    """
    _check_date_order(d1, d2)
    return (d2 - d1).days / 365.0


def thirty_360(d1: date, d2: date) -> float:
    """Compute 30/360 Bond Basis day-count fraction (ISDA 2006 §4.16(f)).

    Formula:
        Let ``(Y1, M1, D1) = d1`` and ``(Y2, M2, D2) = d2``.
        If ``D1 == 31``, set ``D1 = 30``.
        If ``D2 == 31`` and ``D1 >= 30`` (after adjusting ``D1``), set ``D2 = 30``.
        ``DCF = [360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)] / 360``.
        If ``d1 > d2``, apply the formula directly; do not negate.
    """
    d1_day = 30 if d1.day == 31 else d1.day
    d2_day = 30 if (d2.day == 31 and d1_day >= 30) else d2.day
    days_360 = (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (d2_day - d1_day)
    )
    return days_360 / 360.0


def thirty_e_360(d1: date, d2: date) -> float:
    """Compute 30E/360 Eurobond Basis day-count fraction (ISDA 2006 §4.16(g)).

    Formula:
        Let ``(Y1, M1, D1) = d1`` and ``(Y2, M2, D2) = d2``.
        If ``D1 == 31``, set ``D1 = 30``.
        If ``D2 == 31``, set ``D2 = 30``.
        ``DCF = [360 * (Y2 - Y1) + 30 * (M2 - M1) + (D2 - D1)] / 360``.
        If ``d1 > d2``, apply the formula directly; do not negate.
    """
    d1_day = 30 if d1.day == 31 else d1.day
    d2_day = 30 if d2.day == 31 else d2.day
    days_360 = (
        360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (d2_day - d1_day)
    )
    return days_360 / 360.0


def act_act_isda(d1: date, d2: date) -> float:
    """Compute ACT/ACT-ISDA day-count fraction (ISDA 2006 §4.16(b)).

    Formula:
        Split ``[d1, d2)`` at 1 January boundaries; for each calendar year ``y``,
        divide actual days in year ``y`` by ``366`` if ``y`` is a leap year else
        ``365``, and sum across years.
    """
    _check_date_order(d1, d2)
    if d1 == d2:
        return 0.0

    parts: list[float] = []
    for year in range(d1.year, d2.year + 1):
        seg_start = max(d1, date(year, 1, 1))
        seg_end = min(d2, date(year + 1, 1, 1))
        if seg_end > seg_start:
            denom = 366.0 if std_calendar.isleap(year) else 365.0
            parts.append((seg_end - seg_start).days / denom)
    return math.fsum(parts)


def act_act_icma(
    d1: date,
    d2: date,
    *,
    ref_start: date,
    ref_end: date,
    frequency: int,
    end_of_month: bool | None = None,
) -> float:
    """Compute ACT/ACT-ICMA day-count fraction (ICMA Rule 251 / ISDA 2006 §4.16(c)).

    Formula:
        For any interval ``[d1, d2]``, split it at the notional coupon dates
        obtained by rolling the reference period ``[R1, R2)`` forward and
        backward in steps of ``12 / f`` months. Each piece contributes
        ``days_in_piece / (f * days_in_own_notional_period)``. Regular periods
        have DCF exactly ``1 / f``; short and long front stubs are handled
        identically by this splitting.
    """
    _check_date_order(d1, d2)
    if frequency not in {1, 2, 4, 12}:
        raise TermSheetError(
            f"ACT/ACT-ICMA requires coupon frequency in {{1, 2, 4, 12}}, got {frequency}"
        )
    if ref_end <= ref_start:
        raise TermSheetError(
            f"ACT/ACT-ICMA requires ref_start < ref_end, got [{ref_start}, {ref_end})"
        )
    if d1 == d2:
        return 0.0

    if ref_start <= d1 and d2 <= ref_end:
        return (d2 - d1).days / (frequency * (ref_end - ref_start).days)

    step = 12 // frequency
    eom_rule = (
        end_of_month
        if end_of_month is not None
        else (_is_month_end(ref_start) and _is_month_end(ref_end))
    )
    # Anchor on whichever endpoint was not day-clamped so month-end rolls preserve day.
    anchor = ref_end if ref_end.day >= ref_start.day else ref_start

    k = 0
    while _step_months(anchor, k * step, eom_rule) > d1:
        k -= 1
    while _step_months(anchor, (k + 1) * step, eom_rule) <= d1:
        k += 1

    parts: list[float] = []
    while True:
        p_start = _step_months(anchor, k * step, eom_rule)
        if p_start >= d2:
            break
        p_end = _step_months(anchor, (k + 1) * step, eom_rule)
        seg_start = max(d1, p_start)
        seg_end = min(d2, p_end)
        if seg_end > seg_start:
            parts.append((seg_end - seg_start).days / (frequency * (p_end - p_start).days))
        k += 1
    return math.fsum(parts)


def act_act_sebi(d1: date, d2: date, *, issue_date: date) -> float:
    """Compute ACT/ACT-SEBI day-count fraction (SEBI circular CIR/IMD/DF-1/122/2016, 11 Nov 2016).

    Formula:
        Divide the tenor into consecutive one-year periods ``[anniv_k, anniv_{k+1})``
        anchored at ``issue_date``. An accrual inside a one-year period uses
        denominator ``366`` if that period spans a 29 February (i.e. has 366 days),
        else ``365``. Accruals straddling an anniversary are split at the
        anniversary and summed: ``DCF = sum(days / denominator)``.
    """
    _check_date_order(d1, d2)
    if d1 == d2:
        return 0.0

    k = d1.year - issue_date.year - 1
    while _step_months(issue_date, 12 * (k + 1), False) <= d1:
        k += 1
    while _step_months(issue_date, 12 * k, False) > d1:
        k -= 1

    parts: list[float] = []
    while True:
        anniv_start = _step_months(issue_date, 12 * k, False)
        if anniv_start >= d2:
            break
        anniv_end = _step_months(issue_date, 12 * (k + 1), False)
        seg_start = max(d1, anniv_start)
        seg_end = min(d2, anniv_end)
        if seg_end > seg_start:
            denom = 366.0 if (anniv_end - anniv_start).days == 366 else 365.0
            parts.append((seg_end - seg_start).days / denom)
        k += 1
    return math.fsum(parts)


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    issue_date: date | None = None,
    end_of_month: bool | None = None,
) -> float:
    """Dispatch to the specified day-count convention over ``[d1, d2)`` (SPEC §4)."""
    if convention == DayCount.ACT_360:
        return act_360(d1, d2)
    if convention == DayCount.ACT_365F:
        return act_365f(d1, d2)
    if convention == DayCount.THIRTY_360:
        return thirty_360(d1, d2)
    if convention == DayCount.THIRTY_E_360:
        return thirty_e_360(d1, d2)
    if convention == DayCount.ACT_ACT_ISDA:
        return act_act_isda(d1, d2)
    if convention == DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise TermSheetError(
                "ACT/ACT-ICMA requires ref_start, ref_end, and frequency"
            )
        return act_act_icma(
            d1,
            d2,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            end_of_month=end_of_month,
        )
    if convention == DayCount.ACT_ACT_SEBI:
        if issue_date is None:
            raise TermSheetError("ACT/ACT-SEBI requires issue_date")
        return act_act_sebi(d1, d2, issue_date=issue_date)

    raise TermSheetError(f"Unsupported DayCount convention: {convention!r}")
