"""Tests for the FastAPI layer (bondengine_api) and core isolation (SPEC §16)."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from bondengine.batch import price_batch
from bondengine.io import load_bonds, load_curve, load_holidays, load_quotes
from bondengine.models import (
    VALID_FREQUENCIES,
    BusinessDayConvention,
    DayCount,
    Quote,
    QuoteType,
    ResultStatus,
)
from bondengine.pricer import price_bond
from bondengine.schedule import generate_schedule
from bondengine_api.main import create_app
from bondengine_api.settings import Settings

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def _sample_payload() -> dict[str, object]:
    bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
    hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
    curve_res = load_curve(SAMPLE_DIR / "curve.csv")
    assert bonds_res.ok and hol_res.ok and curve_res.ok and curve_res.curve is not None

    bonds_by_id = {b.bond_id: b for b in bonds_res.items}
    quotes_res = load_quotes(
        SAMPLE_DIR / "quotes.csv", bonds=bonds_by_id, holidays=hol_res.holidays
    )
    assert quotes_res.ok

    return {
        "bonds": [b.model_dump(mode="json") for b in bonds_res.items],
        "quotes": [q.model_dump(mode="json") for q in quotes_res.items],
        "curve": [p.model_dump(mode="json") for p in curve_res.curve.points],
        "holidays": {
            cal: [d.isoformat() for d in sorted(dates)]
            for cal, dates in hol_res.holidays.items()
        },
    }


def test_core_engine_never_imports_fastapi_or_streamlit() -> None:
    """Fresh subprocess importing bondengine must not load fastapi or streamlit."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import bondengine, bondengine.batch, bondengine.pricer, bondengine.cli, bondengine.io; "
                "assert 'fastapi' not in sys.modules, 'fastapi leaked into core'; "
                "assert 'streamlit' not in sys.modules, 'streamlit leaked into core'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


class TestApiEndpoints:
    """Verify all FastAPI endpoints, error mapping, OpenAPI docs, and logging."""

    def test_health_and_conventions_match_core_enums(self) -> None:
        client = TestClient(create_app())

        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert isinstance(body["version"], str) and len(body["version"]) > 0
        assert "X-Request-ID" in h.headers

        c = client.get("/conventions")
        assert c.status_code == 200
        conv = c.json()
        assert conv["day_counts"] == [dc.value for dc in DayCount]
        assert conv["frequencies"] == sorted(VALID_FREQUENCIES)
        assert conv["business_day_conventions"] == [
            bdc.value for bdc in BusinessDayConvention
        ]
        assert conv["quote_types"] == [qt.value for qt in QuoteType]

    def test_price_and_price_csv_match_batch_engine_on_sample_data(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        curve_res = load_curve(SAMPLE_DIR / "curve.csv")
        bonds_by_id = {b.bond_id: b for b in bonds_res.items}
        quotes_res = load_quotes(
            SAMPLE_DIR / "quotes.csv", bonds=bonds_by_id, holidays=hol_res.holidays
        )
        expected = sorted(
            price_batch(
                bonds_res.items,
                quotes_res.items,
                curve=curve_res.curve,
                holidays=hol_res.holidays,
            ),
            key=lambda r: (r.bond_id, r.settlement_date),
        )

        client = TestClient(create_app())

        r_json = client.post("/price", json=_sample_payload())
        assert r_json.status_code == 200
        data_json = r_json.json()
        assert data_json["summary"]["priced"] == 15
        assert data_json["summary"]["rejected"] == 0
        assert data_json["summary"]["elapsed_ms"] >= 0.0

        r_csv = client.post(
            "/price/csv",
            json={
                "bonds_csv": (SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8"),
                "quotes_csv": (SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8"),
                "curve_csv": (SAMPLE_DIR / "curve.csv").read_text(encoding="utf-8"),
                "holidays_csv": (SAMPLE_DIR / "holidays.csv").read_text(encoding="utf-8"),
            },
        )
        assert r_csv.status_code == 200
        data_csv = r_csv.json()
        assert data_csv["summary"]["priced"] == 15
        assert data_csv["summary"]["rejected"] == 0

        numeric_fields = (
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
        for exp, got_j, got_c in zip(
            expected, data_json["results"], data_csv["results"], strict=True
        ):
            assert got_j["bond_id"] == got_c["bond_id"] == exp.bond_id
            assert got_j["status"] == got_c["status"] == ResultStatus.OK.value
            assert got_j["n_cashflows"] == got_c["n_cashflows"] == exp.n_cashflows
            for field in numeric_fields:
                assert got_j[field] == pytest.approx(getattr(exp, field), abs=1e-12)
                assert got_c[field] == pytest.approx(getattr(exp, field), abs=1e-12)

    def test_one_bad_row_returns_error_for_that_bond_only(self) -> None:
        client = TestClient(create_app())
        payload = _sample_payload()
        bonds = list(payload["bonds"])  # type: ignore[arg-type]
        quotes = list(payload["quotes"])  # type: ignore[arg-type]

        bad_bond = dict(bonds[0])
        bad_bond["bond_id"] = "BAD_FREQ_ROW"
        bad_bond["frequency"] = 3
        bad_quote = dict(quotes[0])
        bad_quote["bond_id"] = "BAD_FREQ_ROW"
        bonds.append(bad_bond)
        quotes.append(bad_quote)

        resp = client.post(
            "/price",
            json={"bonds": bonds, "quotes": quotes, "holidays": payload["holidays"]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["summary"]["priced"] == 15
        assert body["summary"]["rejected"] == 1
        err_row = next(r for r in body["results"] if r["bond_id"] == "BAD_FREQ_ROW")
        assert err_row["status"] == "ERROR"
        assert "frequency" in err_row["error"]

        # Same per-row isolation via /price/csv
        bad_bonds_csv = (SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8") + (
            "BAD_FREQ_ROW,1000,0.05,3,2024-01-15,2029-01-15,,ACT/360,FOLLOWING,FOLLOWING,false,IN_NSE,100\n"
        )
        bad_quotes_csv = (SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8") + (
            "BAD_FREQ_ROW,2026-01-15,YIELD,0.05\n"
        )
        resp_csv = client.post(
            "/price/csv",
            json={"bonds_csv": bad_bonds_csv, "quotes_csv": bad_quotes_csv},
        )
        assert resp_csv.status_code == 200
        body_csv = resp_csv.json()
        assert body_csv["summary"]["priced"] == 15
        assert body_csv["summary"]["rejected"] == 1

    def test_invalid_term_sheet_and_malformed_requests_return_422(self) -> None:
        client = TestClient(create_app())
        sample = _sample_payload()
        bad_bond = dict(sample["bonds"][0])  # type: ignore[index]
        bad_bond["frequency"] = 3

        resp = client.post("/schedule", json={"bond": bad_bond, "holidays": []})
        assert resp.status_code == 422
        assert "frequency" in resp.json()["detail"]

        bad_mat_bond = dict(sample["bonds"][0])  # type: ignore[index]
        bad_mat_bond["maturity_date"] = bad_mat_bond["issue_date"]
        resp2 = client.post(
            "/price-yield",
            json={
                "bond": bad_mat_bond,
                "settlement_date": "2026-01-15",
                "yield_value": 0.06,
            },
        )
        assert resp2.status_code == 422
        assert "maturity_date" in resp2.json()["detail"]

        # Unsorted curve on /price -> 422
        resp3 = client.post(
            "/price",
            json={
                "bonds": sample["bonds"][:1],  # type: ignore[index]
                "quotes": sample["quotes"][:1],  # type: ignore[index]
                "curve": [
                    {"tenor_years": 2.0, "zero_rate": 0.05},
                    {"tenor_years": 1.0, "zero_rate": 0.04},
                ],
            },
        )
        assert resp3.status_code == 422
        assert "strictly increasing" in resp3.json()["detail"]

    def test_max_bonds_limit_returns_413(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BONDENGINE_MAX_BONDS", "2")
        client = TestClient(create_app())
        sample = _sample_payload()

        resp = client.post(
            "/price",
            json={
                "bonds": sample["bonds"][:3],  # type: ignore[index]
                "quotes": sample["quotes"][:3],  # type: ignore[index]
            },
        )
        assert resp.status_code == 413
        assert "exceeds configured limit of 2" in resp.json()["detail"]

        client_low = TestClient(create_app(Settings(max_bonds=2)))
        resp_csv = client_low.post(
            "/price/csv",
            json={
                "bonds_csv": (SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8"),
                "quotes_csv": (SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8"),
            },
        )
        assert resp_csv.status_code == 413

    def test_schedule_endpoint_matches_engine_and_flags_holiday_shifts(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        sebi_bond = next(b for b in bonds_res.items if b.bond_id == "BOND_02")
        in_hols = sorted(hol_res.holidays["IN_NSE"])

        expected = generate_schedule(sebi_bond, frozenset(in_hols))
        client = TestClient(create_app())
        resp = client.post(
            "/schedule",
            json={
                "bond": sebi_bond.model_dump(mode="json"),
                "holidays": [d.isoformat() for d in in_hols],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["bond_id"] == "BOND_02"
        assert len(body["cash_flows"]) == len(expected)

        for got, exp in zip(body["cash_flows"], expected, strict=True):
            assert got["accrual_start"] == exp.accrual_start.isoformat()
            assert got["accrual_end"] == exp.accrual_end.isoformat()
            assert got["payment_date"] == exp.payment_date.isoformat()
            assert got["amount"] == pytest.approx(exp.amount, abs=1e-12)
            assert got["kind"] == exp.kind.value
            assert got["days"] == (exp.accrual_end - exp.accrual_start).days
            assert got["holiday_shifted"] == (exp.payment_date != exp.ref_end)

        # 2026-01-26 is an IN_NSE holiday -> shifted to 2026-01-27
        jan26_row = next(
            cf for cf in body["cash_flows"] if cf["accrual_end"] == "2026-01-26"
        )
        assert jan26_row["payment_date"] == "2026-01-27"
        assert jan26_row["holiday_shifted"] is True

    def test_price_yield_endpoint_61_points_and_y0_matches_engine(self) -> None:
        bonds_res = load_bonds(SAMPLE_DIR / "bonds.csv")
        hol_res = load_holidays(SAMPLE_DIR / "holidays.csv")
        bond = next(b for b in bonds_res.items if b.bond_id == "BOND_02")
        in_hols = hol_res.holidays["IN_NSE"]
        settle = Quote(
            bond_id="BOND_02",
            settlement_date="2026-03-16",
            quote_type=QuoteType.YIELD,
            quote_value=0.081,
        )
        engine_res = price_bond(bond, settle, holidays=in_hols)

        client = TestClient(create_app())
        resp = client.post(
            "/price-yield",
            json={
                "bond": bond.model_dump(mode="json"),
                "settlement_date": "2026-03-16",
                "yield_value": 0.081,
                "holidays": [d.isoformat() for d in sorted(in_hols)],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        pts = body["points"]
        assert len(pts) == 61
        assert pts[0]["shift_bp"] == -300
        assert pts[-1]["shift_bp"] == 300

        mid = pts[30]
        assert mid["shift_bp"] == 0
        assert mid["yield_value"] == pytest.approx(0.081, abs=1e-12)
        assert mid["dirty_price"] == pytest.approx(engine_res.dirty_price, abs=1e-12)
        assert mid["tangent_price"] == pytest.approx(engine_res.dirty_price, abs=1e-12)

        p0 = body["base_dirty_price"]
        d_mod = body["modified_duration"]
        for pt in pts:
            expected_tan = p0 - d_mod * p0 * (pt["yield_value"] - 0.081)
            assert pt["tangent_price"] == pytest.approx(expected_tan, abs=1e-12)

    def test_openapi_docs_and_request_logging(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = TestClient(create_app())
        docs_resp = client.get("/docs")
        assert docs_resp.status_code == 200

        schema = client.get("/openapi.json").json()
        for schema_name in (
            "PriceRequest",
            "PriceCsvRequest",
            "ScheduleRequest",
            "PriceYieldRequest",
        ):
            assert "example" in schema["components"]["schemas"][schema_name]

        with caplog.at_level(logging.INFO, logger="bondengine_api"):
            client.post(
                "/price",
                json={
                    "bonds": _sample_payload()["bonds"][:2],  # type: ignore[index]
                    "quotes": _sample_payload()["quotes"][:2],  # type: ignore[index]
                },
                headers={"X-Request-ID": "req-test-42"},
            )
        assert any(
            "request_id=req-test-42" in rec.message
            and "bond_count=2" in rec.message
            and "elapsed_ms=" in rec.message
            for rec in caplog.records
        )
