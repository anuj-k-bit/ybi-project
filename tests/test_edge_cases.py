"""Edge and adversarial test suite covering every case in SPEC §11."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from bondengine.batch import price_batch
from bondengine.errors import ConvergenceError, MarketDataError, TermSheetError
from bondengine.io import load_bonds, load_curve, load_quotes
from bondengine.models import (
    BusinessDayConvention,
    CurvePoint,
    DayCount,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
    ZeroCurve,
    validate_quote_against_term_sheet,
)
from bondengine.pricer import price_bond
from bondengine.schedule import generate_schedule


def _bond(**overrides: object) -> TermSheet:
    base: dict[str, object] = {
        "bond_id": "EDGE_1",
        "face": 1000.0,
        "coupon_rate": 0.06,
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "first_coupon_date": None,
        "day_count": DayCount.ACT_ACT_ICMA,
        "coupon_bdc": BusinessDayConvention.UNADJUSTED,
        "maturity_bdc": BusinessDayConvention.UNADJUSTED,
        "end_of_month": False,
        "calendar": "IN_NSE",
        "redemption": 100.0,
    }
    base.update(overrides)
    return TermSheet(**base)


class TestBoundarySettlementDates:
    """Settlement on issue date, coupon date, 1 day before maturity, and holiday gap."""

    def test_settlement_on_issue_date_and_coupon_date(self) -> None:
        bond = _bond(coupon_rate=0.08, frequency=2)
        for settle in (date(2024, 1, 15), date(2026, 7, 15)):
            res = price_bond(
                bond,
                Quote(
                    bond_id=bond.bond_id,
                    settlement_date=settle,
                    quote_type=QuoteType.YIELD,
                    quote_value=0.08,
                ),
            )
            assert res.accrued_interest == 0.0
            assert res.clean_price == pytest.approx(100.0, abs=1e-12)
            assert res.dirty_price == pytest.approx(100.0, abs=1e-12)

    def test_settlement_one_day_before_maturity(self) -> None:
        bond = _bond(
            day_count=DayCount.ACT_365F,
            coupon_rate=0.073,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027, 1, 15),
        )
        settle = date(2027, 1, 14)
        res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=0.06,
            ),
        )
        assert res.n_cashflows == 1
        assert res.dirty_price is not None and res.clean_price is not None
        # Round-trip clean price -> yield
        rt = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=res.clean_price,
            ),
        )
        assert rt.ytm == pytest.approx(0.06, abs=1e-10)

    def test_settlement_in_gap_between_accrual_end_and_shifted_payment(self) -> None:
        # 2017-01-01 is Sunday, paid Monday 2017-01-02 under FOLLOWING.
        # Settle on Sunday 2017-01-01 -> buyer still gets the 2017-01-02 coupon; AI = full coupon.
        bond = _bond(
            face=100000.0,
            coupon_rate=0.0895,
            frequency=2,
            issue_date=date(2016, 7, 1),
            maturity_date=date(2018, 7, 1),
            day_count=DayCount.ACT_ACT_SEBI,
            coupon_bdc=BusinessDayConvention.FOLLOWING,
            maturity_bdc=BusinessDayConvention.FOLLOWING,
        )
        settle = date(2017, 1, 1)
        res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=0.0895,
            ),
        )
        assert res.n_cashflows == 4
        expected_ai = 100.0 * 0.0895 * (184 / 365.0)
        assert res.accrued_interest == pytest.approx(expected_ai, abs=1e-12)


class TestExtremeSchedulesAndRates:
    """100-year monthly bond, 3-day stub, long first stub, extreme yields/prices, leap/EOM."""

    def test_100_year_monthly_bond_scalar_and_batch(self) -> None:
        bond = _bond(
            bond_id="CENTURY_1200",
            face=1000.0,
            coupon_rate=0.05,
            frequency=12,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2125, 1, 15),
            day_count=DayCount.ACT_ACT_ICMA,
        )
        sched = generate_schedule(bond)
        assert len(sched) == 1200

        settle = date(2025, 1, 15)
        q_y = Quote(
            bond_id=bond.bond_id,
            settlement_date=settle,
            quote_type=QuoteType.YIELD,
            quote_value=0.05,
        )
        s_res = price_bond(bond, q_y)
        b_res = price_batch([bond], [q_y])[0]
        assert s_res.clean_price == pytest.approx(100.0, abs=1e-10)
        assert b_res.clean_price == pytest.approx(s_res.clean_price, abs=1e-10)
        assert b_res.macaulay_duration == pytest.approx(s_res.macaulay_duration, abs=1e-10)

        # Yield round trip on 1,200-flow bond
        rt = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=s_res.clean_price,  # type: ignore[arg-type]
            ),
        )
        assert rt.ytm == pytest.approx(0.05, abs=1e-10)

    def test_three_day_stub_and_long_first_stub(self) -> None:
        short_3d = _bond(
            issue_date=date(2026, 7, 12),
            maturity_date=date(2029, 1, 15),
            first_coupon_date=date(2026, 7, 15),
        )
        s_flows = generate_schedule(short_3d)
        assert (s_flows[0].accrual_end - s_flows[0].accrual_start).days == 3

        long_stub = _bond(
            issue_date=date(2024, 2, 1),
            maturity_date=date(2029, 1, 15),
            first_coupon_date=date(2025, 7, 15),
        )
        l_flows = generate_schedule(long_stub)
        assert l_flows[0].accrual_start == date(2024, 2, 1)
        assert l_flows[0].accrual_end == date(2025, 7, 15)

        for b in (short_3d, long_stub):
            r = price_bond(
                b,
                Quote(
                    bond_id=b.bond_id,
                    settlement_date=b.issue_date,
                    quote_type=QuoteType.YIELD,
                    quote_value=0.06,
                ),
            )
            assert r.status == ResultStatus.OK
            rt = price_bond(
                b,
                Quote(
                    bond_id=b.bond_id,
                    settlement_date=b.issue_date,
                    quote_type=QuoteType.CLEAN_PRICE,
                    quote_value=r.clean_price,  # type: ignore[arg-type]
                ),
            )
            assert rt.ytm == pytest.approx(0.06, abs=1e-10)

    @pytest.mark.parametrize("ytm", [-0.03, -0.50, -1.90, 0.0, 9.50])
    def test_negative_and_near_bracket_edge_yields(self, ytm: float) -> None:
        bond = _bond(frequency=2, coupon_rate=0.06)
        settle = date(2026, 1, 15)
        p_res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=ytm,
            ),
        )
        assert p_res.clean_price is not None and p_res.clean_price > 0.0

        y_res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=p_res.clean_price,
            ),
        )
        assert y_res.ytm == pytest.approx(ytm, abs=1e-10)

    @pytest.mark.parametrize("clean_price", [15.0, 250.0])
    def test_deep_discount_and_premium_prices(self, clean_price: float) -> None:
        bond = _bond(frequency=2, coupon_rate=0.05)
        settle = date(2026, 4, 15)
        res = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=clean_price,
            ),
        )
        assert res.ytm is not None
        if clean_price < 100.0:
            assert res.ytm > 0.05
        else:
            assert res.ytm < 0.0

        check = price_bond(
            bond,
            Quote(
                bond_id=bond.bond_id,
                settlement_date=settle,
                quote_type=QuoteType.YIELD,
                quote_value=res.ytm,
            ),
        )
        assert check.clean_price == pytest.approx(clean_price, abs=1e-10)

    def test_feb29_issue_and_maturity_and_eom_rolls(self) -> None:
        # Leap-day issue and leap-day maturity
        feb29_both = _bond(
            issue_date=date(2020, 2, 29),
            maturity_date=date(2028, 2, 29),
            frequency=1,
            day_count=DayCount.ACT_ACT_SEBI,
            end_of_month=True,
        )
        flows = generate_schedule(feb29_both)
        assert [cf.accrual_end for cf in flows] == [
            date(2021, 2, 28),
            date(2022, 2, 28),
            date(2023, 2, 28),
            date(2024, 2, 29),
            date(2025, 2, 28),
            date(2026, 2, 28),
            date(2027, 2, 28),
            date(2028, 2, 29),
        ]

        # EOM rolls: 31 Jan -> 28/29 Feb -> 31 Mar (both leap and non-leap)
        eom_monthly = _bond(
            issue_date=date(2024, 1, 31),
            maturity_date=date(2025, 4, 30),
            frequency=12,
            end_of_month=True,
        )
        m_flows = generate_schedule(eom_monthly)
        assert [cf.accrual_end for cf in m_flows[:4]] == [
            date(2024, 2, 29),
            date(2024, 3, 31),
            date(2024, 4, 30),
            date(2024, 5, 31),
        ]
        assert [cf.accrual_end for cf in m_flows[-3:]] == [
            date(2025, 2, 28),
            date(2025, 3, 31),
            date(2025, 4, 30),
        ]


class TestAllAdversarialInvalidInputs:
    """Every invalid input in SPEC §11 is rejected with the required typed error."""

    def test_invalid_term_sheets_and_market_data_raise_typed_errors(
        self, tmp_path: Path
    ) -> None:
        # 1. maturity <= issue
        with pytest.raises(TermSheetError):
            _bond(issue_date=date(2026, 1, 15), maturity_date=date(2026, 1, 15))
        with pytest.raises(TermSheetError):
            _bond(issue_date=date(2027, 1, 15), maturity_date=date(2026, 1, 15))

        # 2. settlement outside range
        b = _bond()
        with pytest.raises(MarketDataError):
            validate_quote_against_term_sheet(
                Quote(
                    bond_id=b.bond_id,
                    settlement_date=date(2024, 1, 14),
                    quote_type=QuoteType.YIELD,
                    quote_value=0.05,
                ),
                b,
            )
        with pytest.raises(MarketDataError):
            validate_quote_against_term_sheet(
                Quote(
                    bond_id=b.bond_id,
                    settlement_date=date(2029, 1, 15),
                    quote_type=QuoteType.YIELD,
                    quote_value=0.05,
                ),
                b,
            )

        # 3. unknown day count
        with pytest.raises(TermSheetError):
            _bond(day_count="30/365")

        # 4. frequency 3
        with pytest.raises(TermSheetError):
            _bond(frequency=3)

        # 5. negative or NaN/inf face
        for bad_face in (-1.0, 0.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(TermSheetError):
                _bond(face=bad_face)

        # 6. duplicate bond_id in CSV
        b_csv = tmp_path / "bonds.csv"
        b_csv.write_text(
            "\n".join(
                [
                    "bond_id,face,coupon_rate,frequency,issue_date,maturity_date,first_coupon_date,day_count,coupon_bdc,maturity_bdc,end_of_month,calendar,redemption",
                    "DUP,1000,0.05,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "DUP,1000,0.05,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                ]
            ),
            encoding="utf-8",
        )
        b_res = load_bonds(b_csv)
        assert len(b_res.items) == 1
        assert len(b_res.errors) == 1
        assert isinstance(b_res.errors[0].error, TermSheetError)

        # 7. clean price <= 0
        for bad_px in (0.0, -50.0):
            with pytest.raises(MarketDataError):
                Quote(
                    bond_id="EDGE_1",
                    settlement_date=date(2026, 1, 15),
                    quote_type=QuoteType.CLEAN_PRICE,
                    quote_value=bad_px,
                )

        # 8. out-of-range implied yield
        with pytest.raises(ConvergenceError):
            price_bond(
                b,
                Quote(
                    bond_id=b.bond_id,
                    settlement_date=date(2026, 1, 15),
                    quote_type=QuoteType.CLEAN_PRICE,
                    quote_value=0.001,
                ),
            )

        # 9. unsorted or duplicate curve tenors
        with pytest.raises(MarketDataError):
            ZeroCurve(
                points=(
                    CurvePoint(tenor_years=1.0, zero_rate=0.05),
                    CurvePoint(tenor_years=1.0, zero_rate=0.06),
                )
            )
        c_csv = tmp_path / "curve.csv"
        c_csv.write_text("tenor_years,zero_rate\n2.0,0.05\n1.0,0.04\n", encoding="utf-8")
        c_res = load_curve(c_csv)
        assert c_res.curve is None
        assert len(c_res.errors) == 1
        assert isinstance(c_res.errors[0].error, MarketDataError)

        # 10. one malformed row in a batch fails only that bond
        q_csv = tmp_path / "quotes.csv"
        q_csv.write_text(
            "bond_id,settlement_date,quote_type,quote_value\n"
            "DUP,2026-01-15,YIELD,0.05\n"
            "DUP,2026-01-15,CLEAN_PRICE,-5\n",
            encoding="utf-8",
        )
        q_res = load_quotes(q_csv, bonds={"DUP": b_res.items[0]})
        assert len(q_res.items) == 1
        assert len(q_res.errors) == 1
        assert isinstance(q_res.errors[0].error, MarketDataError)
