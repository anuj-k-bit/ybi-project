"""Unit tests for day-count conventions and business-day adjustments (SPEC §4, §11)."""

from __future__ import annotations

from datetime import date

import QuantLib as ql
import pytest

from bondengine.calendar import adjust_date, is_business_day
from bondengine.daycount import (
    act_360,
    act_365f,
    act_act_icma,
    act_act_isda,
    act_act_sebi,
    thirty_360,
    thirty_e_360,
    year_fraction,
)
from bondengine.errors import TermSheetError
from bondengine.models import BusinessDayConvention, DayCount


def _ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


class TestDayCountKnownValues:
    """Verify exact SPEC §4 formulas and ISDA/ICMA/SEBI reference cases."""

    def test_act_360_and_act_365f(self) -> None:
        d1, d2 = date(2024, 1, 15), date(2024, 7, 15)  # 182 days (2024 is leap)
        assert act_360(d1, d2) == pytest.approx(182 / 360.0, abs=1e-15)
        assert act_365f(d1, d2) == pytest.approx(182 / 365.0, abs=1e-15)
        assert year_fraction(d1, d1, DayCount.ACT_360) == 0.0
        assert year_fraction(d1, d1, DayCount.ACT_365F) == 0.0

    @pytest.mark.parametrize(
        ("d1", "d2", "expected_days"),
        [
            # 30/360 ISDA Bond Basis month-end cases
            (date(2023, 1, 31), date(2023, 2, 28), 28),  # D1=31->30, D2=28
            (date(2023, 1, 30), date(2023, 1, 31), 0),   # D1=30, D2=31->30
            (date(2023, 1, 31), date(2023, 1, 31), 0),
            (date(2023, 2, 28), date(2023, 3, 31), 33),  # D1=28 < 30 -> D2 stays 31!
            (date(2024, 2, 29), date(2024, 3, 31), 32),  # D1=29 < 30 -> D2 stays 31!
            (date(2023, 3, 31), date(2023, 4, 30), 30),  # D1=31->30, D2=30
            (date(2023, 3, 30), date(2023, 3, 31), 0),   # D1=30, D2=31->30
            (date(2023, 1, 31), date(2023, 7, 31), 180),
        ],
    )
    def test_thirty_360_month_end_cases(
        self, d1: date, d2: date, expected_days: int
    ) -> None:
        expected = expected_days / 360.0
        assert thirty_360(d1, d2) == pytest.approx(expected, abs=1e-15)
        ql_dc = ql.Thirty360(ql.Thirty360.BondBasis)
        assert thirty_360(d1, d2) == pytest.approx(
            ql_dc.yearFraction(_ql_date(d1), _ql_date(d2)), abs=1e-15
        )

    @pytest.mark.parametrize(
        ("d1", "d2", "expected_days"),
        [
            # 30E/360 Eurobond adjusts D2=31 unconditionally
            (date(2023, 2, 28), date(2023, 3, 31), 32),  # D1=28, D2=31->30
            (date(2024, 2, 29), date(2024, 3, 31), 31),  # D1=29, D2=31->30
            (date(2023, 1, 31), date(2023, 2, 28), 28),
            (date(2023, 1, 31), date(2023, 3, 31), 60),
        ],
    )
    def test_thirty_e_360_month_end_cases(
        self, d1: date, d2: date, expected_days: int
    ) -> None:
        expected = expected_days / 360.0
        assert thirty_e_360(d1, d2) == pytest.approx(expected, abs=1e-15)
        ql_dc = ql.Thirty360(ql.Thirty360.European)
        assert thirty_e_360(d1, d2) == pytest.approx(
            ql_dc.yearFraction(_ql_date(d1), _ql_date(d2)), abs=1e-15
        )

    def test_act_act_isda_across_leap_years(self) -> None:
        # 2019-07-01 to 2020-07-01: 184 days in 2019 (365), 182 days in 2020 (366)
        d1, d2 = date(2019, 7, 1), date(2020, 7, 1)
        expected = 184 / 365.0 + 182 / 366.0
        assert act_act_isda(d1, d2) == pytest.approx(expected, abs=1e-15)

        # Full calendar years always equal 1.0
        assert act_act_isda(date(2024, 1, 1), date(2025, 1, 1)) == pytest.approx(1.0, abs=1e-15)
        assert act_act_isda(date(2023, 1, 1), date(2024, 1, 1)) == pytest.approx(1.0, abs=1e-15)

        ql_dc = ql.ActualActual(ql.ActualActual.ISDA)
        assert act_act_isda(d1, d2) == pytest.approx(
            ql_dc.yearFraction(_ql_date(d1), _ql_date(d2)), abs=1e-15
        )

    def test_act_act_icma_regular_and_stubs(self) -> None:
        # Regular semi-annual period: exactly 0.5
        r1, r2 = date(2024, 1, 15), date(2024, 7, 15)
        assert act_act_icma(r1, r2, ref_start=r1, ref_end=r2, frequency=2) == 0.5

        # Short front stub: issue 2025-03-10, first coupon 2025-07-15, ref [2025-01-15, 2025-07-15)
        s_start, s_end = date(2025, 3, 10), date(2025, 7, 15)
        s_r1, s_r2 = date(2025, 1, 15), date(2025, 7, 15)
        expected_short = (s_end - s_start).days / (2 * (s_r2 - s_r1).days)
        assert act_act_icma(
            s_start, s_end, ref_start=s_r1, ref_end=s_r2, frequency=2
        ) == pytest.approx(expected_short, abs=1e-15)

        # Long front stub: issue 2024-11-01, first coupon 2025-07-15, ref [2025-01-15, 2025-07-15)
        l_start, l_end = date(2024, 11, 1), date(2025, 7, 15)
        l_r1, l_r2 = date(2025, 1, 15), date(2025, 7, 15)
        prev_r1 = date(2024, 7, 15)
        expected_long = (
            (l_r1 - l_start).days / (2 * (l_r1 - prev_r1).days) + 0.5
        )
        dcf_long = act_act_icma(
            l_start, l_end, ref_start=l_r1, ref_end=l_r2, frequency=2
        )
        assert dcf_long == pytest.approx(expected_long, abs=1e-15)

        ql_dc = ql.ActualActual(ql.ActualActual.ISMA)
        assert dcf_long == pytest.approx(
            ql_dc.yearFraction(_ql_date(l_start), _ql_date(l_end), _ql_date(l_r1), _ql_date(l_r2)),
            abs=1e-15,
        )

    def test_act_act_icma_eom_clamped_dates(self) -> None:
        # Monthly stepping across Jan 31 -> Feb 29 (2024) -> Mar 31
        r1, r2 = date(2024, 1, 31), date(2024, 2, 29)
        dcf = act_act_icma(
            date(2023, 12, 15),
            date(2024, 3, 15),
            ref_start=r1,
            ref_end=r2,
            frequency=12,
            end_of_month=False,
        )
        expected = (
            (date(2023, 12, 31) - date(2023, 12, 15)).days / (12 * 31)
            + 1.0 / 12.0
            + 1.0 / 12.0
            + (date(2024, 3, 15) - date(2024, 2, 29)).days / (12 * 31)
        )
        assert dcf == pytest.approx(expected, abs=1e-15)

    def test_act_act_sebi_golden_example_and_anniversary_split(self) -> None:
        # Golden test from SEBI circular CIR/IMD/DF-1/122/2016 (11 Nov 2016)
        issue = date(2016, 1, 1)
        h1 = act_act_sebi(date(2016, 1, 1), date(2016, 7, 1), issue_date=issue)
        h2 = act_act_sebi(date(2016, 7, 1), date(2017, 1, 1), issue_date=issue)
        assert h1 == pytest.approx(182 / 366.0, abs=1e-15)
        assert h2 == pytest.approx(184 / 366.0, abs=1e-15)
        assert h1 + h2 == pytest.approx(1.0, abs=1e-15)

        # Straddling an anniversary boundary between 2016 (366) and 2017 (365)
        straddle = act_act_sebi(date(2016, 10, 1), date(2017, 4, 1), issue_date=issue)
        assert straddle == pytest.approx(92 / 366.0 + 90 / 365.0, abs=1e-15)

    def test_thirty_360_and_30e_360_reversed_dates_match_quantlib(self) -> None:
        # SPEC §4: when d1 > d2, 30/360 and 30E/360 apply the formula directly (no negation)
        pairs = [
            (date(2025, 8, 31), date(2025, 8, 29)),
            (date(2026, 3, 31), date(2026, 2, 27)),
            (date(2024, 5, 31), date(2024, 2, 29)),
            (date(2025, 10, 30), date(2025, 10, 29)),
        ]
        ql_bb = ql.Thirty360(ql.Thirty360.BondBasis)
        ql_eu = ql.Thirty360(ql.Thirty360.European)
        for d1, d2 in pairs:
            assert thirty_360(d1, d2) == pytest.approx(
                ql_bb.yearFraction(_ql_date(d1), _ql_date(d2)), abs=1e-15
            )
            assert thirty_e_360(d1, d2) == pytest.approx(
                ql_eu.yearFraction(_ql_date(d1), _ql_date(d2)), abs=1e-15
            )

    def test_day_count_validation_errors(self) -> None:
        with pytest.raises(TermSheetError):
            act_360(date(2025, 2, 1), date(2025, 1, 1))
        with pytest.raises(TermSheetError):
            year_fraction(date(2025, 1, 1), date(2025, 7, 1), DayCount.ACT_ACT_ICMA)
        with pytest.raises(TermSheetError):
            year_fraction(date(2025, 1, 1), date(2025, 7, 1), DayCount.ACT_ACT_SEBI)


class TestBusinessDayConventions:
    """Verify weekend/holiday lookup and all four BDC rules (SPEC §4, §11)."""

    def test_weekends_and_holidays(self) -> None:
        holidays = frozenset({date(2026, 1, 26)})  # Monday Republic Day
        assert is_business_day(date(2026, 1, 23), holidays) is True   # Friday
        assert is_business_day(date(2026, 1, 24), holidays) is False  # Saturday
        assert is_business_day(date(2026, 1, 25), holidays) is False  # Sunday
        assert is_business_day(date(2026, 1, 26), holidays) is False  # Holiday Mon
        assert is_business_day(date(2026, 1, 27), holidays) is True   # Tuesday

        sat = date(2026, 1, 24)
        assert adjust_date(sat, BusinessDayConvention.UNADJUSTED, holidays) == sat
        assert adjust_date(sat, BusinessDayConvention.FOLLOWING, holidays) == date(2026, 1, 27)
        assert adjust_date(sat, BusinessDayConvention.PRECEDING, holidays) == date(2026, 1, 23)

    def test_modified_following_at_month_end(self) -> None:
        # 2026-01-31 is Saturday: FOLLOWING would be 2026-02-02 (next month), so PRECEDING -> 2026-01-30
        assert adjust_date(
            date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING
        ) == date(2026, 1, 30)

        # 2026-05-30 is Saturday, 2026-05-31 is Sunday: FOLLOWING -> June 1, so PRECEDING -> May 29
        assert adjust_date(
            date(2026, 5, 30), BusinessDayConvention.MODIFIED_FOLLOWING
        ) == date(2026, 5, 29)

        # 2026-01-30 (Friday) made a holiday: FOLLOWING -> Feb 2, so MODIFIED_FOLLOWING -> Jan 29
        holidays = frozenset({date(2026, 1, 30)})
        assert adjust_date(
            date(2026, 1, 30), BusinessDayConvention.MODIFIED_FOLLOWING, holidays
        ) == date(2026, 1, 29)

        # Mid-month Saturday moves forward to Monday under MODIFIED_FOLLOWING
        assert adjust_date(
            date(2026, 1, 17), BusinessDayConvention.MODIFIED_FOLLOWING
        ) == date(2026, 1, 19)
