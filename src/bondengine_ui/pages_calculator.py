"""Bond Calculator page (SPEC §16)."""

from __future__ import annotations

from datetime import date
import json
from typing import Any

import streamlit as st

from bondengine_ui.charts import render_price_yield_chart, render_schedule_table
from bondengine_ui.client import (
    ApiConnectionError,
    ApiValidationError,
    cached_conventions,
    cached_price,
    cached_price_yield,
    cached_schedule,
)


def render_calculator_page(api_url: str, api_online: bool) -> None:
    """Render single-bond calculator built from ``GET /conventions``."""
    st.header("Bond Calculator")
    if not api_online:
        st.warning("API is unreachable. Start the API with `make api`")
        return

    try:
        conv = cached_conventions(api_url)
    except ApiConnectionError:
        st.warning("API is unreachable. Start the API with `make api`")
        return
    except ApiValidationError as exc:
        st.error(f"Could not load conventions: {exc.detail}")
        return

    day_counts: list[str] = conv["day_counts"]
    frequencies: list[int] = conv["frequencies"]
    bdcs: list[str] = conv["business_day_conventions"]
    quote_types: list[str] = conv["quote_types"]

    with st.form("bond_calculator_form"):
        c1, c2, c3 = st.columns(3)
        bond_id = c1.text_input("Bond ID", value="CALC_01")
        face = c2.number_input("Face", min_value=0.01, value=1000.0, step=100.0)
        coupon_pct = c3.number_input(
            "Coupon (%)", min_value=0.0, value=8.25, step=0.25, format="%.4f"
        )

        c4, c5, c6 = st.columns(3)
        freq = c4.selectbox(
            "Frequency",
            options=frequencies,
            index=frequencies.index(2) if 2 in frequencies else 0,
        )
        day_count = c5.selectbox(
            "Day Count",
            options=day_counts,
            index=day_counts.index("ACT/ACT-ICMA") if "ACT/ACT-ICMA" in day_counts else 0,
        )
        redemption = c6.number_input(
            "Redemption (%)", min_value=0.01, value=100.0, step=1.0, format="%.4f"
        )

        c7, c8, c9 = st.columns(3)
        issue_date = c7.date_input("Issue Date", value=date(2024, 7, 26))
        maturity_date = c8.date_input("Maturity Date", value=date(2029, 1, 26))
        use_first_coupon = c9.checkbox("Specify First Coupon Date", value=False)
        first_coupon_date = c9.date_input(
            "First Coupon Date",
            value=date(2025, 1, 26),
            disabled=not use_first_coupon,
        )

        c10, c11, c12 = st.columns(3)
        coupon_bdc = c10.selectbox(
            "Coupon BDC",
            options=bdcs,
            index=bdcs.index("FOLLOWING") if "FOLLOWING" in bdcs else 0,
        )
        maturity_bdc = c11.selectbox(
            "Maturity BDC",
            options=bdcs,
            index=bdcs.index("FOLLOWING") if "FOLLOWING" in bdcs else 0,
        )
        calendar_name = c12.text_input("Calendar", value="IN_NSE")
        end_of_month = c12.checkbox("End of Month", value=False)

        c13, c14, c15 = st.columns(3)
        settlement_date = c13.date_input("Settlement Date", value=date(2026, 3, 16))
        quote_type = c14.selectbox("Quote Type", options=quote_types)
        quote_value = c15.number_input(
            "Quote Value (yield decimal or clean price)",
            value=0.081,
            step=0.005,
            format="%.6f",
        )

        submitted = st.form_submit_button("Calculate Price & Risk", type="primary")

    if not submitted:
        return

    bond_dict: dict[str, Any] = {
        "bond_id": bond_id,
        "face": float(face),
        "coupon_rate": 0.0 if freq == 0 else float(coupon_pct) / 100.0,
        "frequency": int(freq),
        "issue_date": issue_date.isoformat(),
        "maturity_date": maturity_date.isoformat(),
        "first_coupon_date": first_coupon_date.isoformat() if use_first_coupon else None,
        "day_count": day_count,
        "coupon_bdc": coupon_bdc,
        "maturity_bdc": maturity_bdc,
        "end_of_month": bool(end_of_month),
        "calendar": calendar_name,
        "redemption": float(redemption),
    }
    quote_dict: dict[str, Any] = {
        "bond_id": bond_id,
        "settlement_date": settlement_date.isoformat(),
        "quote_type": quote_type,
        "quote_value": float(quote_value),
    }

    try:
        price_resp = cached_price(
            api_url,
            json.dumps({"bonds": [bond_dict], "quotes": [quote_dict]}, sort_keys=True),
        )
        row = price_resp["results"][0]
        if row["status"] != "OK":
            st.error(f"Validation / pricing error: {row.get('error', 'Unknown error')}")
            return

        sched_resp = cached_schedule(
            api_url,
            json.dumps(bond_dict, sort_keys=True),
            json.dumps([]),
        )
        py_resp = cached_price_yield(
            api_url,
            json.dumps(bond_dict, sort_keys=True),
            settlement_date.isoformat(),
            float(row["ytm"]),
            json.dumps([]),
        )
    except ApiConnectionError:
        st.warning("API is unreachable. Start the API with `make api`")
        return
    except ApiValidationError as exc:
        st.error(f"API error ({exc.status_code}): {exc.detail}")
        return

    st.subheader("Pricing & Risk Metrics (per 100 face)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Clean Price", f"{row['clean_price']:.6f}")
    m2.metric("Dirty Price", f"{row['dirty_price']:.6f}")
    m3.metric("Accrued Interest", f"{row['accrued_interest']:.6f}")
    m4.metric("YTM", f"{row['ytm'] * 100:.6f}%")
    m5.metric("Cash Flows Left", f"{row['n_cashflows']}")

    m6, m7, m8, m9, m10 = st.columns(5)
    m6.metric("Macaulay Dur (yr)", f"{row['macaulay_duration']:.6f}")
    m7.metric("Modified Dur (yr)", f"{row['modified_duration']:.6f}")
    m8.metric("DV01 / 100", f"{row['dv01_per_100']:.6f}")
    m9.metric("Convexity", f"{row['convexity']:.6f}")
    m10.metric("Elasticity", f"{row['elasticity_gross_yield']:.6f}")

    st.subheader("Cash-Flow Schedule")
    render_schedule_table(sched_resp["cash_flows"])

    st.subheader("Price-Yield Profile (-300 bp to +300 bp)")
    render_price_yield_chart(py_resp)
