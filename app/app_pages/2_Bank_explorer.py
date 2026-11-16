"""Bank explorer tab (brique 8). Placeholder of 8a: content in 8b."""

from lib import components

components.page_head("Bank explorer", "Look up any FDIC-insured bank and read its one-year loss forecast in context.")
if components.require_data():
    components.coming_soon("8b", [
        "Search by name or FDIC CERT",
        "Profile: size, state, loan mix, capital, non-performing loans",
        "Past losses vs similar banks",
        "One-year forecast, total and by loan type, with SHAP explanation",
        "Risk rank in its size group and riskiest-decile alert",
    ])
