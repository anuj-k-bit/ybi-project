"""Shared table and Altair chart rendering helpers for the Streamlit UI (SPEC §16)."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


def render_schedule_table(cash_flows: list[dict[str, Any]]) -> None:
    """Render cash-flow table with holiday-shifted rows highlighted."""
    if not cash_flows:
        st.info("No cash flows returned.")
        return

    df = pd.DataFrame(cash_flows)

    def _highlight_shifted(row: pd.Series) -> list[str]:
        if bool(row.get("holiday_shifted", False)):
            return ["background-color: #fff3cd; color: #664d03;"] * len(row)
        return [""] * len(row)

    styled = df.style.apply(_highlight_shifted, axis=1).format(
        {"day_count_fraction": "{:.8f}", "amount": "{:,.6f}"}
    )
    st.dataframe(styled, width="stretch", hide_index=True)
    shifted_count = int(df["holiday_shifted"].sum()) if "holiday_shifted" in df else 0
    if shifted_count > 0:
        st.caption(
            f"Highlighted {shifted_count} row(s) where payment_date shifted from unadjusted coupon/maturity date."
        )


def render_price_yield_chart(py_data: dict[str, Any]) -> None:
    """Render Altair price-yield curve, duration tangent line, and current point."""
    pts = py_data.get("points", [])
    if not pts:
        st.info("No price-yield points available.")
        return

    df = pd.DataFrame(pts)
    df["yield_pct"] = df["yield_value"] * 100.0

    melted = df.melt(
        id_vars=["yield_pct", "shift_bp"],
        value_vars=["dirty_price", "tangent_price"],
        var_name="Series",
        value_name="Price",
    )
    melted["Series"] = melted["Series"].map(
        {
            "dirty_price": "Exact Dirty Price",
            "tangent_price": "Duration Tangent (P0 - D_mod*P0*(y - y0))",
        }
    )

    lines = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("yield_pct:Q", title="Yield (%)"),
            y=alt.Y("Price:Q", title="Dirty Price (per 100 face)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=[
                        "Exact Dirty Price",
                        "Duration Tangent (P0 - D_mod*P0*(y - y0))",
                    ],
                    range=["#1f77b4", "#ff7f0e"],
                ),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(
                    domain=[
                        "Exact Dirty Price",
                        "Duration Tangent (P0 - D_mod*P0*(y - y0))",
                    ],
                    range=[[1, 0], [6, 4]],
                ),
            ),
            tooltip=["Series:N", "shift_bp:Q", "yield_pct:Q", "Price:Q"],
        )
    )

    base_df = pd.DataFrame(
        [
            {
                "yield_pct": py_data["base_yield"] * 100.0,
                "Price": py_data["base_dirty_price"],
                "Label": "Current Quote (y0, P0)",
            }
        ]
    )
    point = (
        alt.Chart(base_df)
        .mark_point(size=120, filled=True, color="#d62728")
        .encode(
            x="yield_pct:Q",
            y="Price:Q",
            tooltip=["Label:N", "yield_pct:Q", "Price:Q"],
        )
    )

    chart = (lines + point).properties(height=360).interactive()
    st.altair_chart(chart, width="stretch")
