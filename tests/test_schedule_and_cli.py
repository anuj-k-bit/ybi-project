"""Tests for schedule generation, invariants I6-I7, and `schedule` CLI (SPEC §5, §10, §11)."""

from __future__ import annotations

from datetime import date
import math
from pathlib import Path
import subprocess
import sys

import pytest

from bondengine.cli import main as cli_main
from bondengine.daycount import year_fraction
from bondengine.errors import TermSheetError
from bondengine.io import load_bonds, load_holidays
from bondengine.models import (
    BusinessDayConvention,
    CashFlow,
    CashFlowKind,
    DayCount,
    TermSheet,
)
from bondengine.schedule import generate_schedule

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def _make_bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "bond_id": "SCHED_TEST",
        "face": 1000.0,
        "coupon_rate": 0.08,
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2027, 1, 15),
        "first_coupon_date": None,
        "day_count": DayCount.ACT_ACT_ICMA,
        "coupon_bdc": BusinessDayConvention.FOLLOWING,
        "maturity_bdc": BusinessDayConvention.FOLLOWING,
        "end_of_month": False,
        "calendar": "IN_NSE",
        "redemption": 100.0,
    }
    base.update(overrides)
    return TermSheet(**base)


def _assert_invariant_i6(
    bond: TermSheet, flows: tuple[CashFlow, ...], holidays: frozenset[date] = frozenset()
) -> None:
    """Assert SPEC §11 Invariant I6 on any generated cash-flow schedule."""
    assert len(flows) >= 1
    for i in range(1, len(flows)):
        assert flows[i].payment_date > flows[i - 1].payment_date
        assert flows[i].accrual_start == flows[i - 1].accrual_end
    assert flows[0].accrual_start == bond.issue_date

    last = flows[-1]
    if (
        bond.maturity_bdc == BusinessDayConvention.PRECEDING
        and last.payment_date < bond.maturity_date
    ):
        assert last.accrual_end == last.payment_date
    else:
        assert last.accrual_end == bond.maturity_date

    principal_flows = [
        cf
        for cf in flows
        if cf.kind in {CashFlowKind.PRINCIPAL, CashFlowKind.COUPON_AND_PRINCIPAL}
    ]
    assert len(principal_flows) == 1
    assert principal_flows[0] == last
    if bond.frequency == 0:
        assert last.kind == CashFlowKind.PRINCIPAL
        assert last.amount == pytest.approx(bond.face * bond.redemption / 100.0, abs=1e-12)


class TestSchedules:
    """Verify regular, stub, EOM, zero-coupon, and SEBI holiday schedules."""

    def test_regular_semi_annual_schedule(self) -> None:
        bond = _make_bond(
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_schedule(bond)
        assert len(flows) == 4
        _assert_invariant_i6(bond, flows)
        for cf in flows[:-1]:
            assert cf.amount == pytest.approx(40.0, abs=1e-12)
            assert cf.kind == CashFlowKind.COUPON
        assert flows[-1].amount == pytest.approx(1040.0, abs=1e-12)
        assert flows[-1].kind == CashFlowKind.COUPON_AND_PRINCIPAL

    def test_short_front_stub_schedule(self) -> None:
        bond = _make_bond(
            issue_date=date(2025, 3, 10),
            maturity_date=date(2027, 1, 15),
            first_coupon_date=date(2025, 7, 15),
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_schedule(bond)
        assert len(flows) == 4
        _assert_invariant_i6(bond, flows)
        assert flows[0].accrual_start == date(2025, 3, 10)
        assert flows[0].accrual_end == date(2025, 7, 15)
        assert flows[0].ref_start == date(2025, 1, 15)
        assert flows[0].ref_end == date(2025, 7, 15)
        expected_first = 1000.0 * 0.08 * (127 / (2 * 181))
        assert flows[0].amount == pytest.approx(expected_first, abs=1e-12)

    def test_long_front_stub_schedule(self) -> None:
        bond = _make_bond(
            issue_date=date(2024, 11, 1),
            maturity_date=date(2027, 7, 15),
            first_coupon_date=date(2025, 7, 15),
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_schedule(bond)
        assert len(flows) == 5
        _assert_invariant_i6(bond, flows)
        assert flows[0].accrual_start == date(2024, 11, 1)
        assert flows[0].accrual_end == date(2025, 7, 15)
        assert flows[0].ref_start == date(2025, 1, 15)
        assert flows[0].ref_end == date(2025, 7, 15)
        expected_dcf = (date(2025, 1, 15) - date(2024, 11, 1)).days / (
            2 * (date(2025, 1, 15) - date(2024, 7, 15)).days
        ) + 0.5
        assert flows[0].amount == pytest.approx(1000.0 * 0.08 * expected_dcf, abs=1e-12)

    def test_end_of_month_schedule_and_leap_day(self) -> None:
        bond = _make_bond(
            frequency=12,
            issue_date=date(2024, 1, 31),
            maturity_date=date(2024, 5, 31),
            end_of_month=True,
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_schedule(bond)
        assert [cf.accrual_end for cf in flows] == [
            date(2024, 2, 29),
            date(2024, 3, 31),
            date(2024, 4, 30),
            date(2024, 5, 31),
        ]

        # When maturity is Feb 29 with end_of_month=True, every date snaps to month-end
        bond_feb29 = _make_bond(
            frequency=2,
            issue_date=date(2023, 8, 31),
            maturity_date=date(2028, 2, 29),
            end_of_month=True,
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows_feb29 = generate_schedule(bond_feb29)
        assert flows_feb29[0].accrual_end == date(2024, 2, 29)
        assert flows_feb29[1].accrual_end == date(2024, 8, 31)
        assert flows_feb29[2].accrual_end == date(2025, 2, 28)

    def test_zero_coupon_schedule(self) -> None:
        bond = _make_bond(
            frequency=0,
            coupon_rate=0.0,
            issue_date=date(2024, 6, 1),
            maturity_date=date(2027, 6, 1),
            redemption=105.0,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        flows = generate_schedule(bond)
        assert len(flows) == 1
        _assert_invariant_i6(bond, flows)
        cf = flows[0]
        assert cf.kind == CashFlowKind.PRINCIPAL
        assert cf.amount == pytest.approx(1050.0, abs=1e-12)
        assert cf.ref_start == date(2026, 6, 1)
        assert cf.ref_end == date(2027, 6, 1)

    def test_sebi_holiday_case_from_spec_section_11(self) -> None:
        # SPEC §11: issue 2016-07-01, maturity 2018-07-01, semi-annual —
        # 2017-01-01 (Sunday) paid 2017-01-02 while accrual stays 2017-01-01.
        bond = _make_bond(
            face=100000.0,
            coupon_rate=0.0895,
            frequency=2,
            issue_date=date(2016, 7, 1),
            maturity_date=date(2018, 7, 1),
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=BusinessDayConvention.FOLLOWING,
            maturity_bdc=BusinessDayConvention.FOLLOWING,
        )
        flows = generate_schedule(bond)
        assert len(flows) == 4
        _assert_invariant_i6(bond, flows)

        cf0, cf1 = flows[0], flows[1]
        assert cf0.accrual_start == date(2016, 7, 1)
        assert cf0.accrual_end == date(2017, 1, 1)
        assert cf0.payment_date == date(2017, 1, 2)
        assert cf1.accrual_start == date(2017, 1, 1)
        assert cf1.accrual_end == date(2017, 7, 1)
        assert cf1.payment_date == date(2017, 7, 3)  # 2017-07-01 is Saturday

        assert cf0.amount == pytest.approx(100000.0 * 0.0895 * (184 / 365.0), abs=1e-10)
        assert cf1.amount == pytest.approx(100000.0 * 0.0895 * (181 / 365.0), abs=1e-10)

    def test_preceding_maturity_exception(self) -> None:
        # 2028-04-01 is Saturday -> PRECEDING moves redemption to 2028-03-31
        bond = _make_bond(
            face=10000.0,
            coupon_rate=0.08,
            frequency=4,
            issue_date=date(2027, 4, 1),
            maturity_date=date(2028, 4, 1),
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=BusinessDayConvention.PRECEDING,
            maturity_bdc=BusinessDayConvention.PRECEDING,
        )
        flows = generate_schedule(bond)
        _assert_invariant_i6(bond, flows)
        last = flows[-1]
        assert last.payment_date == date(2028, 3, 31)
        assert last.accrual_end == date(2028, 3, 31)
        assert last.accrual_start == date(2028, 1, 1)
        expected_coupon = 10000.0 * 0.08 * (90 / 366.0)
        assert last.amount == pytest.approx(10000.0 + expected_coupon, abs=1e-10)

    def test_preceding_moving_redemption_before_start_rejected(self) -> None:
        # Issue Friday 2026-01-09, maturity Sunday 2026-01-11 with PRECEDING -> 2026-01-09 == issue
        bond = _make_bond(
            frequency=0,
            coupon_rate=0.0,
            issue_date=date(2026, 1, 9),
            maturity_date=date(2026, 1, 11),
            maturity_bdc=BusinessDayConvention.PRECEDING,
        )
        with pytest.raises(TermSheetError):
            generate_schedule(bond)

    def test_invariants_i6_and_i7_across_sample_bonds(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        assert bonds_res.ok and hol_res.ok

        for bond in bonds_res.items:
            cal_hols = hol_res.holidays.get(bond.calendar, frozenset())
            flows = generate_schedule(bond, cal_hols)
            _assert_invariant_i6(bond, flows, cal_hols)

        # Invariant I7: ACT/ACT-ICMA regular periods sum to exact number of years
        icma_bond = _make_bond(
            frequency=4,
            issue_date=date(2023, 3, 15),
            maturity_date=date(2028, 3, 15),
            day_count=DayCount.ACT_ACT_ICMA,
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
        )
        icma_flows = generate_schedule(icma_bond)
        total_icma_dcf = math.fsum(
            year_fraction(
                cf.accrual_start,
                cf.accrual_end,
                DayCount.ACT_ACT_ICMA,
                ref_start=cf.ref_start,
                ref_end=cf.ref_end,
                frequency=icma_bond.frequency,
            )
            for cf in icma_flows
        )
        assert total_icma_dcf == pytest.approx(5.0, abs=1e-15)

        # Invariant I7: ACT/ACT-SEBI accruals within each anniversary year sum to 1
        sebi_bond = _make_bond(
            frequency=4,
            issue_date=date(2016, 1, 1),
            maturity_date=date(2020, 1, 1),
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=BusinessDayConvention.FOLLOWING,
            maturity_bdc=BusinessDayConvention.FOLLOWING,
        )
        sebi_flows = generate_schedule(sebi_bond)
        for year_idx in range(4):
            year_flows = sebi_flows[year_idx * 4 : (year_idx + 1) * 4]
            year_dcf = math.fsum(
                year_fraction(
                    cf.accrual_start,
                    cf.accrual_end,
                    DayCount.ACT_ACT_SEBI,
                    issue_date=sebi_bond.issue_date,
                )
                for cf in year_flows
            )
            assert year_dcf == pytest.approx(1.0, abs=1e-15)


class TestScheduleCLI:
    """Verify `python -m bondengine schedule` prints cash-flow tables cleanly."""

    def test_cli_schedule_sample_bond(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = cli_main(
            [
                "schedule",
                "--bonds",
                str(SAMPLE_DIR / "bonds.csv"),
                "--bond-id",
                "BOND_02",
                "--holidays",
                str(SAMPLE_DIR / "holidays.csv"),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "BOND_02" in captured.out
        assert "ACT/ACT-SEBI" in captured.out
        # 2026-01-26 is an IN_NSE holiday -> payment date shifted to 2026-01-27 while accrual stays 2026-01-26
        assert "2026-01-26" in captured.out
        assert "2026-01-27" in captured.out

    def test_cli_schedule_unknown_bond_returns_nonzero(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = cli_main(
            [
                "schedule",
                "--bonds",
                str(SAMPLE_DIR / "bonds.csv"),
                "--bond-id",
                "DOES_NOT_EXIST",
            ]
        )
        assert rc == 1
        captured = capsys.readouterr()
        assert "DOES_NOT_EXIST" in captured.err

    def test_python_m_bondengine_schedule_subprocess(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "bondengine",
                "schedule",
                "--bonds",
                str(SAMPLE_DIR / "bonds.csv"),
                "--bond-id",
                "BOND_11",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "BOND_11" in proc.stdout
        assert "COUPON_AND_PRINCIPAL" in proc.stdout
