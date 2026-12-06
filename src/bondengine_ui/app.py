"""Streamlit entry point and sidebar navigation for BondEngine UI (SPEC §16)."""

from __future__ import annotations

import streamlit as st

from bondengine_ui.client import ApiConnectionError, ApiValidationError, BondEngineClient, get_api_url
from bondengine_ui.pages_about import render_about_page
from bondengine_ui.pages_calculator import render_calculator_page
from bondengine_ui.pages_portfolio import render_portfolio_page
from bondengine_ui.pages_schedule import render_schedule_page

PAGES = (
    "Bond Calculator",
    "Portfolio Pricing",
    "Schedule Explorer",
    "About",
)


def main() -> None:
    """Render sidebar health check, navigation, and selected page."""
    st.set_page_config(page_title="BondEngine", layout="wide")

    default_url = get_api_url()
    with st.sidebar:
        st.title("BondEngine")
        api_url = st.text_input("API URL", value=default_url).strip().rstrip("/")

        api_online = False
        version_str = "unknown"
        try:
            health = BondEngineClient(base_url=api_url, timeout=2.0).health()
            api_online = health.get("status") == "ok"
            version_str = str(health.get("version", "unknown"))
        except (ApiConnectionError, ApiValidationError):
            api_online = False

        if api_online:
            st.success(f"API Online (v{version_str})")
        else:
            st.error("API Offline")
            st.caption("Start the API with `make api`")

        page = st.radio("Navigation", options=PAGES, key="nav_page")

    if page == "Bond Calculator":
        render_calculator_page(api_url, api_online)
    elif page == "Portfolio Pricing":
        render_portfolio_page(api_url, api_online)
    elif page == "Schedule Explorer":
        render_schedule_page(api_url, api_online)
    else:
        render_about_page(api_url, api_online)


if __name__ == "__main__":
    main()
