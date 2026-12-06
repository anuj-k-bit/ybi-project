"""Schedule Explorer page (SPEC §16)."""

from __future__ import annotations

import csv
from datetime import date
import io
import json
from pathlib import Path
from typing import Any

import streamlit as st

from bondengine_ui.charts import render_price_yield_chart, render_schedule_table
from bondengine_ui.client import (
    ApiConnectionError,
    ApiValidationError,
    cached_price_yield,
    cached_schedule,
)

_SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "sample"


def _parse_bonds_csv(bonds_csv: str) -> dict[str, dict[str, Any]]:
    bonds: dict[str, dict[str, Any]] = {}
    for row in csv.DictReader(io.StringIO(bonds_csv)):
        b_id = (row.get("bond_id") or "").strip()
        if not b_id:
            continue
        try:
            bonds[b_id] = {
                "bond_id": b_id,
                "face": float(row["face"]),
                "coupon_rate": float(row["coupon_rate"]),
                "frequency": int(row["frequency"]),
                "issue_date": row["issue_date"].strip(),
                "maturity_date": row["maturity_date"].strip(),
                "first_coupon_date": (row.get("first_coupon_date") or "").strip() or None,
                "day_count": row["day_count"].strip(),
                "coupon_bdc": (row.get("coupon_bdc") or "FOLLOWING").strip() or "FOLLOWING",
                "maturity_bdc": (row.get("maturity_bdc") or "FOLLOWING").strip() or "FOLLOWING",
                "end_of_month": (row.get("end_of_month") or "false").strip().lower()
                in {"true", "1", "yes"},
                "calendar": row["calendar"].strip(),
                "redemption": float((row.get("redemption") or "100").strip() or "100"),
            }
        except (KeyError, ValueError):
            continue
    return bonds


def _parse_holidays_csv(holidays_csv: str | None) -> dict[str, list[str]]:
    if not holidays_csv:
        return {}
    buckets: dict[str, list[str]] = {}
    for row in csv.DictReader(io.StringIO(holidays_csv)):
        cal = (row.get("calendar") or "").strip()
        d_str = (row.get("date") or "").strip()
        if cal and d_str:
            buckets.setdefault(cal, []).append(d_str)
    return buckets


def _parse_quotes_csv(quotes_csv: str | None) -> dict[str, dict[str, str]]:
    if not quotes_csv:
        return {}
    out: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(quotes_csv)):
        b_id = (row.get("bond_id") or "").strip()
        if b_id and b_id not in out:
            out[b_id] = {
                "settlement_date": (row.get("settlement_date") or "").strip(),
                "quote_value": (row.get("quote_value") or "").strip(),
            }
    return out


def render_schedule_page(api_url: str, api_online: bool) -> None:
    """Render cash-flow schedule and price-yield explorer for portfolio bonds."""
    st.header("Schedule Explorer")
    if not api_online:
        st.warning("API is unreachable. Start the API with `make api`")
        return

    portfolio = st.session_state.get("portfolio_data")
    if portfolio is None:
        bonds_csv = (_SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8")
        quotes_csv = (_SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8")
        holidays_csv = (_SAMPLE_DIR / "holidays.csv").read_text(encoding="utf-8")
        results: list[dict[str, Any]] = []
        st.caption("Showing sample portfolio (upload your own on Portfolio Pricing).")
    else:
        bonds_csv = portfolio["bonds_csv"]
        quotes_csv = portfolio.get("quotes_csv")
        holidays_csv = portfolio.get("holidays_csv")
        results = portfolio.get("results", [])

    bonds_map = _parse_bonds_csv(bonds_csv)
    if not bonds_map:
        st.info("No valid bonds available to inspect.")
        return

    hol_map = _parse_holidays_csv(holidays_csv)
    quotes_map = _parse_quotes_csv(quotes_csv)
    results_by_id = {r["bond_id"]: r for r in results if r.get("status") == "OK"}

    selected_id = st.selectbox("Select Bond", options=list(bonds_map.keys()))
    bond = bonds_map[selected_id]
    cal_hols = hol_map.get(bond["calendar"], [])

    default_settle = date.fromisoformat(bond["issue_date"])
    default_yield = 0.06
    if selected_id in results_by_id:
        r = results_by_id[selected_id]
        if r.get("settlement_date"):
            default_settle = date.fromisoformat(r["settlement_date"])
        if r.get("ytm") is not None:
            default_yield = float(r["ytm"])
    elif selected_id in quotes_map:
        q = quotes_map[selected_id]
        if q.get("settlement_date"):
            default_settle = date.fromisoformat(q["settlement_date"])

    c1, c2 = st.columns(2)
    settle_date = c1.date_input("Settlement Date", value=default_settle, key=f"se_s_{selected_id}")
    yield_val = c2.number_input(
        "Base Yield (decimal)",
        value=default_yield,
        step=0.005,
        format="%.6f",
        key=f"se_y_{selected_id}",
    )

    try:
        sched_resp = cached_schedule(
            api_url,
            json.dumps(bond, sort_keys=True),
            json.dumps(cal_hols),
        )
        py_resp = cached_price_yield(
            api_url,
            json.dumps(bond, sort_keys=True),
            settle_date.isoformat(),
            float(yield_val),
            json.dumps(cal_hols),
        )
    except ApiConnectionError:
        st.warning("API is unreachable. Start the API with `make api`")
        return
    except ApiValidationError as exc:
        st.error(f"API error ({exc.status_code}): {exc.detail}")
        return

    st.subheader(f"Cash-Flow Schedule — {selected_id}")
    render_schedule_table(sched_resp["cash_flows"])

    st.subheader(f"Price-Yield Curve — {selected_id}")
    render_price_yield_chart(py_resp)
