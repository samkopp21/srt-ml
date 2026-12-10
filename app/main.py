"""SRT-ML dashboard, entry point (brique 8).

Run from the project folder:
    uv run python -m streamlit run app/main.py
(`uv run streamlit run app/main.py` also works where Windows Smart App Control does not block streamlit.exe)

This file runs before every page: page config, theme (CSS of the current mode), top navigation,
fixed header strip and sidebar (closed when the app opens since 10/12 evening; the >> button opens it).
The Welcome tab is the landing tab (default page, served at /):
a short video introduction of 2 min 20 (app/static/, server.enableStaticServing in .streamlit/config.toml), then
the guided case study (brick 8e); the tabs it opens show a small "Case study · step N of 6" strip under
the header. Online (no data/raw, see lib/data.py) it reads the light
copy of the data in deploy/ and the Update data button is disabled. Each tab is a file of app/app_pages/ (not "pages/": that name
triggers Streamlit's legacy auto-discovery, which conflicts with st.navigation); shared code is in app/lib/.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import streamlit as st

# Online (Streamlit Community Cloud) the project package is not installed: import it from src/.
if importlib.util.find_spec("srt_ml") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

st.set_page_config(page_title="SRT·ML · Credit Risk Desk", page_icon=":material/stacked_bar_chart:",
                   layout="wide", initial_sidebar_state="collapsed")

from lib import case_study, components, data, sidebar, theme  # noqa: E402  (after set_page_config)

# Tab order (decision 10/12/2026): Welcome first, the pricer right after the Overview. File names keep
# their old numbers; url paths are unchanged except the landing tab (welcome).
PAGES = [
    st.Page("app_pages/0_Welcome.py", title="Welcome", icon=":material/play_circle:", url_path="welcome",
            default=True, help="Start here: a short video introduction (2 min 20), then a guided case study "
                               "(two banks, one deal) whose buttons open the other tabs."),
    st.Page("app_pages/1_Overview.py", title="Overview", icon=":material/dashboard:", url_path="overview",
            help="Current and next-year loan losses by bank size, history since 1985, map, macro."),
    st.Page("app_pages/5_SRT_pricer.py", title="SRT pricer", icon=":material/calculate:", url_path="srt_pricer",
            help="Price a first-loss SRT tranche on a bank's loan pool: fair coupon, tail risk, GO / NO-GO."),
    st.Page("app_pages/2_Bank_explorer.py", title="Bank explorer", icon=":material/account_balance:",
            url_path="bank_explorer", help="Search a bank by name or FDIC CERT: profile, forecast, risk rank."),
    st.Page("app_pages/3_Model_performance.py", title="Model performance", icon=":material/query_stats:",
            url_path="model_performance", help="Out-of-sample forecasts vs realised losses, 2000-2026."),
    st.Page("app_pages/4_Features.py", title="Features", icon=":material/tune:", url_path="features",
            help="What drives the forecasts: SHAP importance, effects, catalogue of the 52 variables."),
    st.Page("app_pages/6_Data_and_method.py", title="Data and method", icon=":material/menu_book:",
            url_path="data_method", help="Sources, cleaning funnel, panel vs Fed check, model limits."),
]

page = st.navigation(PAGES, position="top")
theme.inject()
sidebar.render()
# Fixed top-level layout: strip (tab name, (?) help, "About this view"), notices, page slot. The slot is
# always the third block and is emptied when the tab changes (components.page_slot: ghost-tile fix).
components.header_strip(page.title)
with st.container(key="srt_notices"):
    case_study.banner(page.title)      # "Case study · step N of 6" on a tab opened from the case study
    if data.snapshots_stale():
        st.warning("Prepared dashboard data predate a source change. Rebuild the dashboard snapshots before "
                   "comparing these views with current production forecasts.")
try:
    with components.page_slot(page.url_path):
        page.run()
finally:
    components.end_of_run()
