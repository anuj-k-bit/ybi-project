"""Portfolio Pricing page (SPEC §16)."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from bondengine_ui.client import (
    ApiConnectionError,
    ApiValidationError,
    cached_price_csv,
)

_SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "sample"

_RESULTS_COLUMNS = [
    "bond_id",
    "settlement_date",
    "status",
    "error",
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
    "n_cashflows",
]


def _day_counts_from_csv(bonds_csv: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    reader = csv.DictReader(io.StringIO(bonds_csv))
    for row in reader:
        b_id = (row.get("bond_id") or "").strip()
        dc = (row.get("day_count") or "").strip()
        if b_id and dc and b_id not in mapping:
            mapping[b_id] = dc
    return mapping


def _format_results_csv(results: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(_RESULTS_COLUMNS)
    for row in results:
        cells: list[str] = []
        for col in _RESULTS_COLUMNS:
            val = row.get(col)
            if val is None:
                cells.append("")
            elif isinstance(val, float):
                cells.append(f"{val:.10f}")
            else:
                cells.append(str(val))
        writer.writerow(cells)
    return buf.getvalue()


def render_portfolio_page(api_url: str, api_online: bool) -> None:
    """Render CSV portfolio upload/sample pricing view."""
    st.header("Portfolio Pricing")
    if not api_online:
        st.warning("API is unreachable. Start the API with `make api`")
        return

    c_up1, c_up2 = st.columns(2)
    bonds_file = c_up1.file_uploader("Upload bonds.csv", type=["csv"], key="pf_bonds")
    quotes_file = c_up2.file_uploader("Upload quotes.csv", type=["csv"], key="pf_quotes")
    c_up3, c_up4 = st.columns(2)
    curve_file = c_up3.file_uploader(
        "Optional curve.csv", type=["csv"], key="pf_curve"
    )
    holidays_file = c_up4.file_uploader(
        "Optional holidays.csv", type=["csv"], key="pf_holidays"
    )

    col_btn1, col_btn2 = st.columns([1, 3])
    use_sample = col_btn1.button("Use sample data", type="primary")
    price_uploaded = col_btn2.button(
        "Price Uploaded CSVs",
        disabled=(bonds_file is None or quotes_file is None),
    )

    if use_sample:
        st.session_state["pf_csv_inputs"] = {
            "bonds_csv": (_SAMPLE_DIR / "bonds.csv").read_text(encoding="utf-8"),
            "quotes_csv": (_SAMPLE_DIR / "quotes.csv").read_text(encoding="utf-8"),
            "curve_csv": (_SAMPLE_DIR / "curve.csv").read_text(encoding="utf-8"),
            "holidays_csv": (_SAMPLE_DIR / "holidays.csv").read_text(encoding="utf-8"),
        }
    elif price_uploaded and bonds_file is not None and quotes_file is not None:
        st.session_state["pf_csv_inputs"] = {
            "bonds_csv": bonds_file.getvalue().decode("utf-8"),
            "quotes_csv": quotes_file.getvalue().decode("utf-8"),
            "curve_csv": curve_file.getvalue().decode("utf-8") if curve_file else None,
            "holidays_csv": (
                holidays_file.getvalue().decode("utf-8") if holidays_file else None
            ),
        }

    inputs = st.session_state.get("pf_csv_inputs")
    if not inputs:
        st.info("Upload `bonds.csv` and `quotes.csv`, or click **Use sample data**.")
        return

    try:
        resp = cached_price_csv(
            api_url,
            inputs["bonds_csv"],
            inputs["quotes_csv"],
            inputs["curve_csv"],
            inputs["holidays_csv"],
        )
    except ApiConnectionError:
        st.warning("API is unreachable. Start the API with `make api`")
        return
    except ApiValidationError as exc:
        st.error(f"API error ({exc.status_code}): {exc.detail}")
        return

    summary = resp["summary"]
    results = resp["results"]
    total = summary["priced"] + summary["rejected"]
    elapsed_s = max(summary["elapsed_ms"] / 1_000.0, 1e-9)
    bps = total / elapsed_s

    st.session_state["portfolio_data"] = {
        "bonds_csv": inputs["bonds_csv"],
        "quotes_csv": inputs["quotes_csv"],
        "holidays_csv": inputs["holidays_csv"],
        "results": results,
    }

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Bonds Priced", f"{summary['priced']}")
    s2.metric("Bonds Rejected", f"{summary['rejected']}")
    s3.metric("Elapsed (ms)", f"{summary['elapsed_ms']:.2f}")
    s4.metric("Throughput (bonds/s)", f"{bps:,.1f}")

    dc_map = _day_counts_from_csv(inputs["bonds_csv"])
    df = pd.DataFrame(results)
    df["day_count"] = df["bond_id"].map(dc_map).fillna("UNKNOWN")

    f1, f2 = st.columns(2)
    status_filter = f1.multiselect(
        "Filter by Status",
        options=sorted(df["status"].unique().tolist()),
        default=sorted(df["status"].unique().tolist()),
    )
    dc_options = sorted(df["day_count"].unique().tolist())
    dc_filter = f2.multiselect(
        "Filter by Day Count",
        options=dc_options,
        default=dc_options,
    )

    filtered = df[df["status"].isin(status_filter) & df["day_count"].isin(dc_filter)]

    def _highlight_error_row(row: pd.Series) -> list[str]:
        if row.get("status") == "ERROR":
            return ["background-color: #f8d7da; color: #842029;"] * len(row)
        return [""] * len(row)

    st.dataframe(
        filtered.style.apply(_highlight_error_row, axis=1),
        width="stretch",
        hide_index=True,
    )

    csv_text = _format_results_csv(results)
    st.download_button(
        "Download results.csv",
        data=csv_text,
        file_name="results.csv",
        mime="text/csv",
    )
