"""Bond cash-flow schedule generation (SPEC §5)."""

from __future__ import annotations

from datetime import date
from typing import AbstractSet

from bondengine.calendar import adjust_date
from bondengine.daycount import year_fraction
from bondengine.errors import TermSheetError
from bondengine.models import (
    BusinessDayConvention,
    CashFlow,
    CashFlowKind,
    TermSheet,
    _is_month_end,
    _step_months,
)


def generate_schedule(
    bond: TermSheet,
    holidays: AbstractSet[date] = frozenset(),
) -> tuple[CashFlow, ...]:
    """Generate the deterministic cash-flow schedule for ``bond`` (SPEC §5).

    Rules implemented:
        - Zero-coupon (``frequency == 0``): single principal flow at adjusted
          maturity, with reference period ``[P_final - 1 year, P_final)``.
        - Coupon bonds: unadjusted coupon dates rolled backward from
          ``maturity_date`` in steps of ``12 / frequency`` months, honoring
          ``end_of_month`` when maturity is a month-end.
        - Accrual dates remain unadjusted (SEBI rule), except when
          ``maturity_bdc == PRECEDING`` moves final redemption earlier, in which
          case the final accrual ends on the actual redemption date.
        - Payment dates are adjusted by ``coupon_bdc`` (and ``maturity_bdc`` for
          the final cash flow) using weekends and ``holidays``.
    """
    if bond.frequency == 0:
        pay_date = adjust_date(bond.maturity_date, bond.maturity_bdc, holidays)
        if (
            bond.maturity_bdc == BusinessDayConvention.PRECEDING
            and pay_date < bond.maturity_date
        ):
            if pay_date <= bond.issue_date:
                raise TermSheetError(
                    f"Bond {bond.bond_id!r}: PRECEDING maturity adjustment moved "
                    f"redemption ({pay_date}) on or before issue_date ({bond.issue_date})"
                )
            accrual_end = pay_date
        else:
            accrual_end = bond.maturity_date

        ref_end = pay_date
        ref_start = _step_months(pay_date, -12, False)
        amount = bond.face * (bond.redemption / 100.0)
        return (
            CashFlow(
                accrual_start=bond.issue_date,
                accrual_end=accrual_end,
                ref_start=ref_start,
                ref_end=ref_end,
                payment_date=pay_date,
                amount=amount,
                kind=CashFlowKind.PRINCIPAL,
            ),
        )

    step = 12 // bond.frequency
    eom_rule = bond.end_of_month and _is_month_end(bond.maturity_date)

    dates_desc: list[date] = [bond.maturity_date]
    k = 0
    if bond.first_coupon_date is not None:
        while dates_desc[-1] > bond.first_coupon_date:
            k += 1
            dates_desc.append(_step_months(bond.maturity_date, -k * step, eom_rule))
        first_grid_k = k
    else:
        while True:
            next_k = k + 1
            cand = _step_months(bond.maturity_date, -next_k * step, eom_rule)
            if cand <= bond.issue_date:
                break
            dates_desc.append(cand)
            k = next_k
        first_grid_k = k

    grid_dates = [bond.issue_date, *reversed(dates_desc)]
    flows: list[CashFlow] = []
    n_periods = len(grid_dates) - 1

    for idx in range(n_periods):
        a_start = grid_dates[idx]
        a_end_unadj = grid_dates[idx + 1]
        is_final = idx == n_periods - 1

        bdc = bond.maturity_bdc if is_final else bond.coupon_bdc
        pay_date = adjust_date(a_end_unadj, bdc, holidays)

        if (
            is_final
            and bond.maturity_bdc == BusinessDayConvention.PRECEDING
            and pay_date < a_end_unadj
        ):
            if pay_date <= a_start:
                raise TermSheetError(
                    f"Bond {bond.bond_id!r}: PRECEDING maturity adjustment moved "
                    f"redemption ({pay_date}) on or before final accrual start ({a_start})"
                )
            a_end = pay_date
        else:
            a_end = a_end_unadj

        if idx == 0:
            ref_end = a_end_unadj
            ref_start = _step_months(
                bond.maturity_date, -(first_grid_k + 1) * step, eom_rule
            )
        else:
            ref_start = a_start
            ref_end = a_end_unadj

        dcf = year_fraction(
            a_start,
            a_end,
            bond.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=bond.frequency,
            issue_date=bond.issue_date,
            end_of_month=bond.end_of_month,
        )
        coupon_amt = bond.face * bond.coupon_rate * dcf

        if is_final:
            amount = coupon_amt + bond.face * (bond.redemption / 100.0)
            kind = CashFlowKind.COUPON_AND_PRINCIPAL
        else:
            amount = coupon_amt
            kind = CashFlowKind.COUPON

        if flows and pay_date <= flows[-1].payment_date:
            raise TermSheetError(
                f"Bond {bond.bond_id!r}: adjusted payment dates are not strictly "
                f"increasing ({flows[-1].payment_date} -> {pay_date})"
            )

        flows.append(
            CashFlow(
                accrual_start=a_start,
                accrual_end=a_end,
                ref_start=ref_start,
                ref_end=ref_end,
                payment_date=pay_date,
                amount=amount,
                kind=kind,
            )
        )

    return tuple(flows)
