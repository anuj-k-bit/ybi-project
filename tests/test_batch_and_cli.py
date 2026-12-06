"""Tests for batch engine parity (I10), determinism (I11), error isolation, and CLI (SPEC §8-§11)."""

from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from bondengine.batch import build_schedule_cache, price_batch
from bondengine.cli import main as cli_main
from bondengine.generate import _DEFAULT_CURVE, generate_bonds_and_quotes
from bondengine.io import load_bonds, load_curve, load_holidays, load_quotes
from bondengine.models import (
    BusinessDayConvention,
    DayCount,
    Quote,
    QuoteType,
    ResultStatus,
    TermSheet,
)
from bondengine.pricer import price_bond

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"

_NUMERIC_FIELDS = (
    "clean_price",
    "dirty_price",
    "accrued_interest",
    "ytm",
    "macaulay_duration",
    "modified_duration",
    "dv01_per_100",
    "convexity",
    "elasticity_gross_yield",
    "z_spread_bp",
    "curve_clean_price",
)


def _assert_matches_scalar(batch_res, scalar_res) -> None:
    assert batch_res.bond_id == scalar_res.bond_id
    assert batch_res.settlement_date == scalar_res.settlement_date
    assert batch_res.status == scalar_res.status == ResultStatus.OK
    assert batch_res.n_cashflows == scalar_res.n_cashflows
    for field in _NUMERIC_FIELDS:
        b_val = getattr(batch_res, field)
        s_val = getattr(scalar_res, field)
        if s_val is None:
            assert b_val is None
        else:
            assert b_val is not None
            tol = 1e-6 if field == "z_spread_bp" else 1e-10
            assert b_val == pytest.approx(s_val, abs=tol, rel=1e-10), (
                f"{batch_res.bond_id} {field}: batch={b_val} vs scalar={s_val}"
            )


class TestBatchScalarParity:
    """Invariant I10: batch == scalar for sample bonds and 2,000 generated bonds."""

    def test_batch_matches_scalar_on_all_sample_bonds(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        curve_res = load_curve(SAMPLE_DIR / "curve.csv")
        assert bonds_res.ok and hol_res.ok and curve_res.ok and curve_res.curve is not None

        bonds_by_id = {b.bond_id: b for b in bonds_res.items}
        quotes_res = load_quotes(
            SAMPLE_DIR / "quotes.csv", bonds=bonds_by_id, holidays=hol_res.holidays
        )
        assert quotes_res.ok

        batch_results = price_batch(
            bonds_res.items,
            quotes_res.items,
            curve=curve_res.curve,
            holidays=hol_res.holidays,
        )
        assert len(batch_results) == len(quotes_res.items)

        for b_res, quote in zip(batch_results, quotes_res.items, strict=True):
            bond = bonds_by_id[quote.bond_id]
            s_res = price_bond(
                bond,
                quote,
                curve=curve_res.curve,
                holidays=hol_res.holidays.get(bond.calendar, frozenset()),
            )
            _assert_matches_scalar(b_res, s_res)

    def test_batch_matches_scalar_on_2000_generated_bonds(self) -> None:
        bonds, quotes = generate_bonds_and_quotes(n=2000, seed=42, quote_mode="MIXED")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        assert hol_res.ok

        cache = build_schedule_cache(bonds, hol_res.holidays)
        batch_results = price_batch(
            bonds,
            quotes,
            curve=_DEFAULT_CURVE,
            holidays=hol_res.holidays,
            cache=cache,
        )
        assert len(batch_results) == 2000
        assert all(r.status == ResultStatus.OK for r in batch_results)

        for bond, quote, b_res in zip(bonds, quotes, batch_results, strict=True):
            s_res = price_bond(
                bond,
                quote,
                curve=_DEFAULT_CURVE,
                holidays=hol_res.holidays.get(bond.calendar, frozenset()),
            )
            _assert_matches_scalar(b_res, s_res)


class TestBatchErrorIsolation:
    """Verify malformed or unsolvable rows produce status=ERROR without crashing."""

    def test_bad_bond_and_out_of_range_yield_isolated_in_batch(self) -> None:
        ok_bond = TermSheet(
            bond_id="OK_1",
            face=1000.0,
            coupon_rate=0.06,
            frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count=DayCount.ACT_ACT_ICMA,
            coupon_bdc=BusinessDayConvention.UNADJUSTED,
            maturity_bdc=BusinessDayConvention.UNADJUSTED,
            calendar="IN_NSE",
        )
        bad_sched_bond = TermSheet(
            bond_id="BAD_SCHED",
            face=1000.0,
            coupon_rate=0.0,
            frequency=0,
            issue_date=date(2026, 1, 9),
            maturity_date=date(2026, 1, 11),
            day_count=DayCount.ACT_365F,
            maturity_bdc=BusinessDayConvention.PRECEDING,
            calendar="IN_NSE",
        )
        quotes = [
            Quote(
                bond_id="OK_1",
                settlement_date=date(2026, 1, 15),
                quote_type=QuoteType.YIELD,
                quote_value=0.06,
            ),
            Quote(
                bond_id="BAD_SCHED",
                settlement_date=date(2026, 1, 9),
                quote_type=QuoteType.YIELD,
                quote_value=0.05,
            ),
            Quote(
                bond_id="UNKNOWN_ID",
                settlement_date=date(2026, 1, 15),
                quote_type=QuoteType.YIELD,
                quote_value=0.05,
            ),
            Quote(
                bond_id="OK_1",
                settlement_date=date(2026, 1, 15),
                quote_type=QuoteType.CLEAN_PRICE,
                quote_value=0.01,
            ),
        ]

        res = price_batch([ok_bond, bad_sched_bond], quotes)
        assert [r.status for r in res] == [
            ResultStatus.OK,
            ResultStatus.ERROR,
            ResultStatus.ERROR,
            ResultStatus.ERROR,
        ]
        assert res[0].clean_price == pytest.approx(100.0, abs=1e-10)
        assert res[1].error and "PRECEDING" in res[1].error
        assert res[2].error and "Unknown bond_id" in res[2].error
        assert res[3].error and "out-of-range" in res[3].error


class TestCLIPriceGenerateAndDeterminism:
    """Invariant I11: byte-identical outputs across runs + CLI price/generate commands."""

    def test_cli_price_sample_byte_identical_across_two_runs(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out1 = tmp_path / "run1" / "results.csv"
        out2 = tmp_path / "run2" / "results.csv"

        for out_path in (out1, out2):
            rc = cli_main(
                [
                    "price",
                    "--bonds",
                    str(SAMPLE_DIR / "bonds.csv"),
                    "--quotes",
                    str(SAMPLE_DIR / "quotes.csv"),
                    "--curve",
                    str(SAMPLE_DIR / "curve.csv"),
                    "--holidays",
                    str(SAMPLE_DIR / "holidays.csv"),
                    "--out",
                    str(out_path),
                ]
            )
            assert rc == 0

        captured = capsys.readouterr()
        assert "Bonds priced:   15" in captured.out
        assert "Bonds rejected: 0" in captured.out
        assert "Bonds/second:" in captured.out

        h1 = hashlib.sha256(out1.read_bytes()).hexdigest()
        h2 = hashlib.sha256(out2.read_bytes()).hexdigest()
        assert h1 == h2

    def test_cli_price_isolates_malformed_csv_rows(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bonds_csv = tmp_path / "bonds.csv"
        quotes_csv = tmp_path / "quotes.csv"
        out_csv = tmp_path / "results.csv"

        bonds_csv.write_text(
            "\n".join(
                [
                    "bond_id,face,coupon_rate,frequency,issue_date,maturity_date,first_coupon_date,day_count,coupon_bdc,maturity_bdc,end_of_month,calendar,redemption",
                    "B_OK,1000,0.06,2,2024-01-15,2029-01-15,,ACT/ACT-ICMA,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                    "B_BAD,1000,0.06,3,2024-01-15,2029-01-15,,ACT/360,FOLLOWING,FOLLOWING,false,IN_NSE,100",
                ]
            ),
            encoding="utf-8",
        )
        quotes_csv.write_text(
            "\n".join(
                [
                    "bond_id,settlement_date,quote_type,quote_value",
                    "B_OK,2026-01-15,YIELD,0.06",
                    "B_BAD,2026-01-15,YIELD,0.06",
                    "Q_BAD,2026-01-15,CLEAN_PRICE,-10",
                ]
            ),
            encoding="utf-8",
        )

        rc = cli_main(
            [
                "price",
                "--bonds",
                str(bonds_csv),
                "--quotes",
                str(quotes_csv),
                "--out",
                str(out_csv),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert "Bonds priced:   1" in captured.out
        assert "Bonds rejected: 2" in captured.out
        text = out_csv.read_text(encoding="utf-8")
        assert "B_OK,2026-01-15,OK," in text
        assert "B_BAD,,ERROR," in text
        assert "Q_BAD,,ERROR," in text

    def test_cli_generate_deterministic_and_priceable(self, tmp_path: Path) -> None:
        dir1 = tmp_path / "g1"
        dir2 = tmp_path / "g2"
        assert cli_main(["generate", "--n", "50", "--seed", "42", "--out", str(dir1)]) == 0
        assert cli_main(["generate", "--n", "50", "--seed", "42", "--out", str(dir2)]) == 0

        for fname in ("bonds.csv", "quotes.csv", "curve.csv", "holidays.csv"):
            assert (dir1 / fname).read_bytes() == (dir2 / fname).read_bytes()

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "bondengine",
                "price",
                "--bonds",
                str(dir1 / "bonds.csv"),
                "--quotes",
                str(dir1 / "quotes.csv"),
                "--curve",
                str(dir1 / "curve.csv"),
                "--holidays",
                str(dir1 / "holidays.csv"),
                "--out",
                str(tmp_path / "gen_results.csv"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert "Bonds priced:   50" in proc.stdout
        assert "Bonds rejected: 0" in proc.stdout
