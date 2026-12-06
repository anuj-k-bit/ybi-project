"""Tests for typed errors, frozen Pydantic models, CSV validation, and sample data (Task 1)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import ValidationError
import pytest

from bondengine.errors import BondEngineError, ConvergenceError, MarketDataError, TermSheetError
from bondengine.io import (
    load_bonds,
    load_curve,
    load_holidays,
    load_quotes,
    write_results,
)
from bondengine.models import (
    BusinessDayConvention,
    CashFlow,
    CashFlowKind,
    CurvePoint,
    DayCount,
    PricingResult,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def _valid_bond_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "bond_id": "TEST_01",
        "face": 1000.0,
        "coupon_rate": 0.065,
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "first_coupon_date": None,
        "day_count": DayCount.ACT_ACT_ICMA,
        "coupon_bdc": BusinessDayConvention.FOLLOWING,
        "maturity_bdc": BusinessDayConvention.FOLLOWING,
        "end_of_month": False,
        "calendar": "IN_NSE",
        "redemption": 100.0,
    }
    base.update(overrides)
    return base


class TestFrozenModelsAndValidCases:
    """Verify valid term sheets, quotes, curves, and model immutability."""

    @pytest.mark.parametrize("day_count", list(DayCount))
    def test_all_day_counts_accepted(self, day_count: DayCount) -> None:
        bond = TermSheet(**_valid_bond_kwargs(day_count=day_count.value))
        assert bond.day_count is day_count

    @pytest.mark.parametrize("frequency", [1, 2, 4, 12])
    def test_coupon_frequencies_accepted(self, frequency: int) -> None:
        bond = TermSheet(**_valid_bond_kwargs(frequency=frequency))
        assert bond.frequency == frequency

    def test_zero_coupon_bond_accepted(self) -> None:
        bond = TermSheet(
            **_valid_bond_kwargs(
                frequency=0,
                coupon_rate=0.0,
                first_coupon_date=None,
            )
        )
        assert bond.frequency == 0
        assert bond.coupon_rate == 0.0

    def test_short_and_long_stub_on_grid_accepted(self) -> None:
        short_stub = TermSheet(
            **_valid_bond_kwargs(
                issue_date=date(2025, 3, 10),
                maturity_date=date(2029, 1, 15),
                first_coupon_date=date(2025, 7, 15),
            )
        )
        assert short_stub.first_coupon_date == date(2025, 7, 15)

        long_stub = TermSheet(
            **_valid_bond_kwargs(
                issue_date=date(2024, 11, 1),
                maturity_date=date(2029, 7, 15),
                first_coupon_date=date(2025, 7, 15),
            )
        )
        assert long_stub.first_coupon_date == date(2025, 7, 15)

    def test_end_of_month_grid_with_leap_day(self) -> None:
        bond = TermSheet(
            **_valid_bond_kwargs(
                issue_date=date(2023, 2, 28),
                maturity_date=date(2028, 2, 29),
                first_coupon_date=date(2023, 8, 31),
                end_of_month=True,
                frequency=2,
            )
        )
        assert bond.end_of_month is True

    def test_models_are_frozen(self) -> None:
        bond = TermSheet(**_valid_bond_kwargs())
        with pytest.raises(ValidationError):
            bond.face = 2000.0  # type: ignore[misc]

        quote = Quote(
            bond_id="TEST_01",
            settlement_date=date(2026, 1, 15),
            quote_type=QuoteType.YIELD,
            quote_value=0.06,
        )
        with pytest.raises(ValidationError):
            quote.quote_value = 0.07  # type: ignore[misc]

        cf = CashFlow(
            accrual_start=date(2024, 1, 15),
            accrual_end=date(2024, 7, 15),
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            payment_date=date(2024, 7, 15),
            amount=32.5,
            kind=CashFlowKind.COUPON,
        )
        with pytest.raises(ValidationError):
            cf.amount = 0.0  # type: ignore[misc]

    def test_negative_yield_quote_accepted(self) -> None:
        bond = TermSheet(**_valid_bond_kwargs(frequency=2))
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=bond.issue_date,
            quote_type=QuoteType.YIELD,
            quote_value=-0.015,
        )
        validate_quote_against_term_sheet(quote, bond)


class TestTypedRejections:
    """Verify every invalid case in SPEC §3 and §11 raises the right typed error."""

    @pytest.mark.parametrize(
        ("issue", "maturity"),
        [
            (date(2026, 1, 15), date(2026, 1, 15)),
            (date(2027, 1, 15), date(2026, 1, 15)),
        ],
    )
    def test_maturity_le_issue_rejected(self, issue: date, maturity: date) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(issue_date=issue, maturity_date=maturity))

    def test_unknown_day_count_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(day_count="ACT/365L"))

    @pytest.mark.parametrize("bad_freq", [3, 5, 6, -1, 24, True])
    def test_invalid_frequency_rejected(self, bad_freq: object) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(frequency=bad_freq))

    @pytest.mark.parametrize("bad_face", [-100.0, 0.0, float("nan"), float("inf"), float("-inf")])
    def test_invalid_face_rejected(self, bad_face: float) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(face=bad_face))

    @pytest.mark.parametrize(
        "bad_coupon", [-0.01, float("nan"), float("inf"), float("-inf")]
    )
    def test_invalid_coupon_rejected(self, bad_coupon: float) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(coupon_rate=bad_coupon))

    def test_zero_freq_with_nonzero_coupon_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(frequency=0, coupon_rate=0.05))

    def test_zero_freq_with_first_coupon_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(
                **_valid_bond_kwargs(
                    frequency=0,
                    coupon_rate=0.0,
                    first_coupon_date=date(2025, 1, 15),
                )
            )

    @pytest.mark.parametrize("bad_redemption", [0.0, -50.0, float("nan"), float("inf")])
    def test_invalid_redemption_rejected(self, bad_redemption: float) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(redemption=bad_redemption))

    def test_first_coupon_off_grid_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(
                **_valid_bond_kwargs(
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    first_coupon_date=date(2025, 7, 16),
                    frequency=2,
                )
            )

    def test_first_coupon_outside_issue_maturity_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(
                **_valid_bond_kwargs(
                    issue_date=date(2024, 1, 15),
                    maturity_date=date(2029, 1, 15),
                    first_coupon_date=date(2024, 1, 15),
                )
            )

    def test_unknown_bdc_and_empty_ids_rejected(self) -> None:
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(coupon_bdc="NEXT_DAY"))
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(bond_id="   "))
        with pytest.raises(TermSheetError):
            TermSheet(**_valid_bond_kwargs(calendar=""))

    @pytest.mark.parametrize(
        "bad_price", [0.0, -0.01, -100.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_clean_price_le_zero_or_nonfinite_rejected(self, bad_price: float) -> None:
        with pytest.raises(MarketDataError):
            Quote(
                bond_id="TEST_01",
                settlement_date=date(2026, 1, 15),
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=bad_price,
            )

    @pytest.mark.parametrize(
        "bad_settlement",
        [date(2024, 1, 14), date(2029, 1, 15), date(2030, 1, 1)],
    )
    def test_settlement_outside_range_rejected(self, bad_settlement: date) -> None:
        bond = TermSheet(**_valid_bond_kwargs())
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=bad_settlement,
            quote_type=QuoteType.YIELD,
            quote_value=0.05,
        )
        with pytest.raises(MarketDataError):
            validate_quote_against_term_sheet(quote, bond)

    def test_yield_implying_nonpositive_gross_factor_rejected(self) -> None:
        bond = TermSheet(**_valid_bond_kwargs(frequency=2))
        quote = Quote(
            bond_id=bond.bond_id,
            settlement_date=date(2025, 1, 15),
            quote_type=QuoteType.YIELD,
            quote_value=-2.0,
        )
        with pytest.raises(MarketDataError):
            validate_quote_against_term_sheet(quote, bond)

    def test_unsorted_duplicate_and_short_curve_rejected(self) -> None:
        with pytest.raises(MarketDataError):
            ZeroCurve(points=(CurvePoint(tenor_years=1.0, zero_rate=0.05),))

        with pytest.raises(MarketDataError):
            ZeroCurve(
                points=(
                    CurvePoint(tenor_years=1.0, zero_rate=0.05),
                    CurvePoint(tenor_years=1.0, zero_rate=0.06),
                )
            )

        with pytest.raises(MarketDataError):
            ZeroCurve(
                points=(
                    CurvePoint(tenor_years=2.0, zero_rate=0.05),
                    CurvePoint(tenor_years=1.0, zero_rate=0.04),
                )
            )

        with pytest.raises(MarketDataError):
            CurvePoint(tenor_years=0.0, zero_rate=0.05)

    def test_error_hierarchy(self) -> None:
        assert issubclass(TermSheetError, BondEngineError)
        assert issubclass(MarketDataError, BondEngineError)
        assert issubclass(ConvergenceError, BondEngineError)


class TestCSVLoadingAndErrorCollection:
    """Verify per-row error collection in io.py and sample dataset validity."""

    def test_sample_dataset_loads_cleanly_and_covers_spec(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        assert bonds_res.ok, f"Unexpected bond errors: {bonds_res.errors}"
        assert len(bonds_res.items) == 15

        bonds_by_id = {b.bond_id: b for b in bonds_res.items}
        assert {b.day_count for b in bonds_res.items} == set(DayCount)
        assert {b.frequency for b in bonds_res.items} == {0, 1, 2, 4, 12}
        assert any(b.end_of_month for b in bonds_res.items)
        assert any(
            b.first_coupon_date is not None and (b.first_coupon_date - b.issue_date).days < 150
            for b in bonds_res.items
        )
        assert any(
            b.first_coupon_date is not None and (b.first_coupon_date - b.issue_date).days > 220
            for b in bonds_res.items
        )

        quotes_res = load_quotes(SAMPLE_DIR / "quotes.csv", bonds=bonds_by_id)
        assert quotes_res.ok, f"Unexpected quote errors: {quotes_res.errors}"
        assert len(quotes_res.items) == 15

        curve_res = load_curve(SAMPLE_DIR / "curve.csv")
        assert curve_res.ok, f"Unexpected curve errors: {curve_res.errors}"
        assert curve_res.curve is not None
        assert len(curve_res.curve.points) == 6

        holidays_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        assert holidays_res.ok, f"Unexpected holiday errors: {holidays_res.errors}"
        assert "IN_NSE" in holidays_res.holidays
        # Verify the ACT/ACT-SEBI bond's 2026-01-26 coupon date is in IN_NSE holidays
        assert date(2026, 1, 26) in holidays_res.holidays["IN_NSE"]

    def test_malformed_row_and_duplicate_bond_id_fail_only_bad_rows(
        self, tmp_path: Path
    ) -> None:
        bonds_csv = tmp_path / "bonds.csv"
        bonds_csv.write_text(
            "\n".join(
                [
                    "bond_id,face,coupon_rate,frequency,issue_date,maturity_date,first_coupon_date,day_count,coupon_bdc,maturity_bdc,end_of_month,calendar,redemption",
                    "OK_1,1000,0.05,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "BAD_FREQ,1000,0.05,3,2024-01-15,2029-01-15,,ACT/360,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "OK_1,1000,0.05,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "BAD_MAT,1000,0.05,2,2029-01-15,2024-01-15,,30/360,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "BAD_NAN,nan,0.05,2,2024-01-15,2029-01-15,,30/360,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "OK_2,500,0.0,0,2024-01-15,2027-01-15,,ACT/365F,UNADJUSTED,UNADJUSTED,false,US_NYSE,100",
                ]
            ),
            encoding="utf-8",
        )

        res = load_bonds(bonds_csv)
        assert [b.bond_id for b in res.items] == ["OK_1", "OK_2"]
        assert len(res.errors) == 4
        assert all(isinstance(err.error, TermSheetError) for err in res.errors)
        assert [err.row_number for err in res.errors] == [2, 3, 4, 5]
        assert "Duplicate bond_id" in str(res.errors[1].error)

    def test_quotes_csv_collects_per_row_market_data_errors(self, tmp_path: Path) -> None:
        bond = TermSheet(**_valid_bond_kwargs(bond_id="B1"))
        quotes_csv = tmp_path / "quotes.csv"
        quotes_csv.write_text(
            "\n".join(
                [
                    "bond_id,settlement_date,quote_type,quote_value",
                    "B1,2026-01-15,YIELD,0.06",
                    "B1,2026-01-15,CLEAN_PRICE,0.0",
                    "B1,2023-12-31,YIELD,0.06",
                    "MISSING,2026-01-15,YIELD,0.06",
                    "B1,2026-01-15,CLEAN_PRICE,99.5",
                ]
            ),
            encoding="utf-8",
        )

        res = load_quotes(quotes_csv, bonds={"B1": bond})
        assert len(res.items) == 2
        assert len(res.errors) == 3
        assert all(isinstance(err.error, MarketDataError) for err in res.errors)
        assert [err.row_number for err in res.errors] == [2, 3, 4]

    def test_curve_csv_collects_unsorted_and_duplicate_tenor_errors(
        self, tmp_path: Path
    ) -> None:
        curve_csv = tmp_path / "curve.csv"
        curve_csv.write_text(
            "\n".join(
                [
                    "tenor_years,zero_rate",
                    "0.5,0.05",
                    "0.5,0.055",
                    "0.25,0.04",
                    "1.0,0.06",
                ]
            ),
            encoding="utf-8",
        )

        res = load_curve(curve_csv)
        assert res.curve is None
        assert len(res.errors) == 2
        assert all(isinstance(err.error, MarketDataError) for err in res.errors)
        assert [err.row_number for err in res.errors] == [2, 3]

    def test_holidays_csv_collects_bad_rows(self, tmp_path: Path) -> None:
        holidays_csv = tmp_path / "holidays.csv"
        holidays_csv.write_text(
            "\n".join(
                [
                    "calendar,date",
                    "IN_NSE,2026-01-26",
                    "IN_NSE,not-a-date",
                    ",2026-08-15",
                ]
            ),
            encoding="utf-8",
        )
        res = load_holidays(holidays_csv)
        assert res.holidays == {"IN_NSE": frozenset({date(2026, 1, 26)})}
        assert len(res.errors) == 2
        assert all(isinstance(err.error, MarketDataError) for err in res.errors)

    def test_write_results_sorted_and_deterministic(self, tmp_path: Path) -> None:
        r_b = PricingResult(
            bond_id="B_02",
            settlement_date=date(2026, 1, 15),
            status=ResultStatus.OK,
            clean_price=100.123456789012,
            n_cashflows=6,
        )
        r_a = PricingResult(
            bond_id="A_01",
            settlement_date=date(2026, 1, 15),
            status=ResultStatus.ERROR,
            error="bad input",
        )
        out1 = tmp_path / "out1.csv"
        out2 = tmp_path / "out2.csv"
        write_results(out1, [r_b, r_a])
        write_results(out2, [r_a, r_b])
        assert out1.read_bytes() == out2.read_bytes()
        lines = out1.read_text(encoding="utf-8").splitlines()
        assert lines[1].startswith("A_01,")
        assert lines[2].startswith("B_02,2026-01-15,OK,,100.1234567890,")
