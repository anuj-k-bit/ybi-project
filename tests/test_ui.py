"""Tests for Streamlit UI isolation, BondEngineClient (injected TestClient), and AppTest smoke tests."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import httpx
import pytest
from streamlit.testing.v1 import AppTest

from bondengine_api.main import create_app
from bondengine_ui.client import (
    ApiConnectionError,
    ApiValidationError,
    BondEngineClient,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample"
APP_FILE = str(ROOT_DIR / "src" / "bondengine_ui" / "app.py")


def test_ui_never_imports_bondengine() -> None:
    """Fresh subprocess importing bondengine_ui must never load bondengine."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import bondengine_ui, bondengine_ui.client, bondengine_ui.charts, "
                "bondengine_ui.pages_calculator, bondengine_ui.pages_portfolio, "
                "bondengine_ui.pages_schedule, bondengine_ui.pages_about, bondengine_ui.app; "
                "assert 'bondengine' not in sys.modules, 'bondengine leaked into UI'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


class TestBondEngineClientWithInjectedTestClient:
    """Verify client.py against FastAPI TestClient (an httpx.Client) with no live server."""

    def test_client_endpoints_via_injected_test_client(self) -> None:
        tc = TestClient(create_app())
        client = BondEngineClient(client=tc)

        health = client.health()
        assert health["status"] == "ok"

        conv = client.conventions()
        assert "ACT/ACT-SEBI" in conv["day_counts"]
        assert 2 in conv["frequencies"]

        csv_resp = client.price_csv(
            bonds_csv=(SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8"),
            quotes_csv=(SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8"),
            curve_csv=(SAMPLE_DIR / "curve.csv").read_text(encoding="utf-8"),
            holidays_csv=(SAMPLE_DIR / "holidays.csv").read_text(encoding="utf-8"),
        )
        assert csv_resp["summary"]["priced"] == 15
        assert csv_resp["summary"]["rejected"] == 0

        sebi_bond = {
            "bond_id": "BOND_02",
            "face": 1000.0,
            "coupon_rate": 0.0825,
            "frequency": 2,
            "issue_date": "2024-07-26",
            "maturity_date": "2029-01-26",
            "first_coupon_date": None,
            "day_count": "ACT/ACT-SEBI",
            "coupon_bdc": "FOLLOWING",
            "maturity_bdc": "FOLLOWING",
            "end_of_month": False,
            "calendar": "IN_NSE",
            "redemption": 100.0,
        }
        quote = {
            "bond_id": "BOND_02",
            "settlement_date": "2026-03-16",
            "quote_type": "YIELD",
            "quote_value": 0.081,
        }
        p_resp = client.price(
            {
                "bonds": [sebi_bond],
                "quotes": [quote],
                "holidays": {"IN_NSE": ["2026-01-26", "2027-01-26"]},
            }
        )
        assert p_resp["summary"]["priced"] == 1
        dirty = p_resp["results"][0]["dirty_price"]

        sched_resp = client.schedule(sebi_bond, holidays=["2026-01-26", "2027-01-26"])
        assert sched_resp["bond_id"] == "BOND_02"
        assert any(cf["holiday_shifted"] for cf in sched_resp["cash_flows"])

        py_resp = client.price_yield(
            sebi_bond, "2026-03-16", 0.081, holidays=["2026-01-26", "2027-01-26"]
        )
        assert len(py_resp["points"]) == 61
        assert py_resp["points"][30]["dirty_price"] == pytest.approx(dirty, abs=1e-12)

    def test_client_maps_422_and_connection_errors(self) -> None:
        tc = TestClient(create_app())
        client = BondEngineClient(client=tc)
        bad_bond = {
            "bond_id": "BAD",
            "face": 1000.0,
            "coupon_rate": 0.05,
            "frequency": 3,
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "day_count": "ACT/360",
            "calendar": "IN_NSE",
        }
        with pytest.raises(ApiValidationError) as exc_info:
            client.schedule(bad_bond)
        assert exc_info.value.status_code == 422
        assert "frequency" in exc_info.value.detail

        def _fail_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        offline_http = httpx.Client(
            base_url="http://127.0.0.1:9",
            transport=httpx.MockTransport(_fail_handler),
        )
        offline_client = BondEngineClient(client=offline_http)
        with pytest.raises(ApiConnectionError):
            offline_client.health()


class TestStreamlitAppTest:
    """Streamlit AppTest smoke tests for offline and connected UI rendering."""

    @pytest.mark.parametrize(
        "page_name",
        ["Bond Calculator", "Portfolio Pricing", "Schedule Explorer", "About"],
    )
    def test_all_pages_render_without_exception_when_api_unreachable(
        self, monkeypatch: pytest.MonkeyPatch, page_name: str
    ) -> None:
        def _offline_health(self: BondEngineClient) -> dict[str, object]:
            raise ApiConnectionError("Connection refused")

        monkeypatch.setattr(BondEngineClient, "health", _offline_health)

        at = AppTest.from_file(APP_FILE, default_timeout=10)
        at.run()
        assert not at.exception

        at.sidebar.radio(key="nav_page").set_value(page_name).run()
        assert not at.exception

        # Sidebar shows API Offline and every page shows the start instruction
        sidebar_errors = [el.value for el in at.sidebar.error]
        assert any("API Offline" in msg for msg in sidebar_errors)
        warnings = [el.value for el in at.warning]
        assert any("Start the API with `make api`" in msg for msg in warnings)

    def test_connected_pages_render_with_injected_test_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tc = TestClient(create_app())

        def _send_via_tc(
            _http: httpx.Client,
            method: str,
            path: str,
            json_body: dict[str, object] | None,
        ) -> httpx.Response:
            return tc.request(method, path, json=json_body)

        monkeypatch.setattr(BondEngineClient, "_send", staticmethod(_send_via_tc))

        at = AppTest.from_file(APP_FILE, default_timeout=15)
        at.run()
        assert not at.exception
        assert any("API Online" in el.value for el in at.sidebar.success)

        # Portfolio Pricing: click "Use sample data"
        at.sidebar.radio(key="nav_page").set_value("Portfolio Pricing").run()
        assert not at.exception
        use_sample_btn = next(b for b in at.button if b.label == "Use sample data")
        use_sample_btn.click().run()
        assert not at.exception
        assert any(m.label == "Bonds Priced" and m.value == "15" for m in at.metric)

        # Schedule Explorer & About
        at.sidebar.radio(key="nav_page").set_value("Schedule Explorer").run()
        assert not at.exception
        at.sidebar.radio(key="nav_page").set_value("About").run()
        assert not at.exception
