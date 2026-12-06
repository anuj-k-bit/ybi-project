"""HTTP client and Streamlit cache wrappers for the BondEngine API (SPEC §16)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"


class ApiConnectionError(Exception):
    """Raised when the FastAPI backend cannot be reached."""


class ApiValidationError(Exception):
    """Raised when the FastAPI backend rejects a request (4xx / 5xx)."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def get_api_url() -> str:
    """Return configured API base URL from ``API_URL`` env var."""
    return os.getenv("API_URL", DEFAULT_API_URL).strip().rstrip("/")


class BondEngineClient:
    """Thin HTTP client for ``bondengine_api``; supports injecting an ``httpx.Client``."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or get_api_url()).rstrip("/")
        self._injected_client = client
        self._timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._injected_client is not None:
            resp = self._send(self._injected_client, method, path, json_body)
        else:
            with httpx.Client(base_url=self.base_url, timeout=self._timeout) as http:
                resp = self._send(http, method, path, json_body)

        if resp.status_code >= 400:
            detail = resp.text
            try:
                body = resp.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except ValueError:
                pass
            raise ApiValidationError(resp.status_code, detail)

        return resp.json()  # type: ignore[no-any-return]

    @staticmethod
    def _send(
        http: httpx.Client,
        method: str,
        path: str,
        json_body: dict[str, Any] | None,
    ) -> httpx.Response:
        try:
            return http.request(method, path, json=json_body)
        except httpx.RequestError as exc:
            raise ApiConnectionError(
                f"Cannot reach BondEngine API at {http.base_url}: {exc}"
            ) from exc

    def health(self) -> dict[str, Any]:
        """Call ``GET /health``."""
        return self._request("GET", "/health")

    def conventions(self) -> dict[str, Any]:
        """Call ``GET /conventions``."""
        return self._request("GET", "/conventions")

    def price(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call ``POST /price``."""
        return self._request("POST", "/price", json_body=payload)

    def price_csv(
        self,
        bonds_csv: str,
        quotes_csv: str,
        curve_csv: str | None = None,
        holidays_csv: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /price/csv``."""
        payload: dict[str, Any] = {
            "bonds_csv": bonds_csv,
            "quotes_csv": quotes_csv,
            "curve_csv": curve_csv,
            "holidays_csv": holidays_csv,
        }
        return self._request("POST", "/price/csv", json_body=payload)

    def schedule(
        self,
        bond: dict[str, Any],
        holidays: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /schedule``."""
        payload = {"bond": bond, "holidays": holidays or []}
        return self._request("POST", "/schedule", json_body=payload)

    def price_yield(
        self,
        bond: dict[str, Any],
        settlement_date: str,
        yield_value: float,
        holidays: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /price-yield``."""
        payload = {
            "bond": bond,
            "settlement_date": settlement_date,
            "yield_value": yield_value,
            "holidays": holidays or [],
        }
        return self._request("POST", "/price-yield", json_body=payload)


@st.cache_data(show_spinner=False)
def cached_conventions(api_url: str) -> dict[str, Any]:
    """Cached ``GET /conventions`` lookup keyed by ``api_url``."""
    return BondEngineClient(base_url=api_url).conventions()


@st.cache_data(show_spinner=False)
def cached_price(api_url: str, payload_json: str) -> dict[str, Any]:
    """Cached ``POST /price`` call keyed by canonical JSON request."""
    return BondEngineClient(base_url=api_url).price(json.loads(payload_json))


@st.cache_data(show_spinner=False)
def cached_price_csv(
    api_url: str,
    bonds_csv: str,
    quotes_csv: str,
    curve_csv: str | None,
    holidays_csv: str | None,
) -> dict[str, Any]:
    """Cached ``POST /price/csv`` call keyed by CSV payloads."""
    return BondEngineClient(base_url=api_url).price_csv(
        bonds_csv=bonds_csv,
        quotes_csv=quotes_csv,
        curve_csv=curve_csv,
        holidays_csv=holidays_csv,
    )


@st.cache_data(show_spinner=False)
def cached_schedule(api_url: str, bond_json: str, holidays_json: str) -> dict[str, Any]:
    """Cached ``POST /schedule`` call keyed by bond and holidays JSON."""
    return BondEngineClient(base_url=api_url).schedule(
        bond=json.loads(bond_json),
        holidays=json.loads(holidays_json),
    )


@st.cache_data(show_spinner=False)
def cached_price_yield(
    api_url: str,
    bond_json: str,
    settlement_date: str,
    yield_value: float,
    holidays_json: str,
) -> dict[str, Any]:
    """Cached ``POST /price-yield`` call keyed by request parameters."""
    return BondEngineClient(base_url=api_url).price_yield(
        bond=json.loads(bond_json),
        settlement_date=settlement_date,
        yield_value=yield_value,
        holidays=json.loads(holidays_json),
    )
