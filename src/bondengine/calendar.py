"""Holiday sets and business-day adjustment conventions (SPEC §3.1, §4)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import AbstractSet

from bondengine.models import BusinessDayConvention

_ONE_DAY = timedelta(days=1)


def is_business_day(d: date, holidays: AbstractSet[date] = frozenset()) -> bool:
    """Return True iff ``d`` is a weekday (Mon-Fri) and not in ``holidays``.

    Weekends (Saturday ``weekday() == 5`` and Sunday ``weekday() == 6``) are
    always non-business days regardless of ``holidays`` (SPEC §3.1).
    """
    return d.weekday() < 5 and d not in holidays


def adjust_date(
    d: date,
    convention: BusinessDayConvention,
    holidays: AbstractSet[date] = frozenset(),
) -> date:
    """Adjust ``d`` according to ``convention`` and ``holidays`` (SPEC §4).

    Conventions:
        - ``UNADJUSTED``: return ``d`` unchanged.
        - ``FOLLOWING``: first business day on or after ``d``.
        - ``PRECEDING``: first business day on or before ``d``.
        - ``MODIFIED_FOLLOWING``: ``FOLLOWING`` unless it crosses into a different
          month, in which case ``PRECEDING``.
    """
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        cur = d
        while not is_business_day(cur, holidays):
            cur += _ONE_DAY
        return cur

    if convention == BusinessDayConvention.PRECEDING:
        cur = d
        while not is_business_day(cur, holidays):
            cur -= _ONE_DAY
        return cur

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        candidate = adjust_date(d, BusinessDayConvention.FOLLOWING, holidays)
        if candidate.month != d.month or candidate.year != d.year:
            return adjust_date(d, BusinessDayConvention.PRECEDING, holidays)
        return candidate

    raise ValueError(f"Unsupported BusinessDayConvention: {convention!r}")
