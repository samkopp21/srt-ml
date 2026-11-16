"""Data and method tab (brique 8). Placeholder of 8a: content in 8c."""

from lib import components

components.page_head("Data and method", "Where the numbers come from, how they are cleaned, and what the model "
                     "cannot do.")
if components.require_data():
    components.coming_soon("8c", [
        "Sources: FRED, FDIC BankFind, Yahoo Finance",
        "Cleaning funnel from raw call reports to the modelling panel",
        "Panel aggregates vs Federal Reserve series",
        "Model limits and guard-rails",
    ])
