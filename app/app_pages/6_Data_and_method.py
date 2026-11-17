"""Data and method tab (brique 8). Placeholder of 8a: content in 8c."""

import streamlit as st

from lib import components, data

components.page_head("Data and method", "Where the numbers come from, how they are cleaned, and what the model "
                     "cannot do.")
if components.require_data():
    components.section("Aggregate forecast", "one definition across the dashboard")
    st.write(data.AGGREGATE_FORECAST_HELP)
    st.caption("State means use the same gross-loan weights. State medians give every bank equal weight. "
               "A bank's headquarters state is not the location of all its loans.")
    components.coming_soon("8c", [
        "Sources: FRED, FDIC BankFind, Yahoo Finance",
        "Cleaning funnel from raw call reports to the modelling panel",
        "Panel aggregates vs Federal Reserve series",
        "Model limits and guard-rails",
    ])
