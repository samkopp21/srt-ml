"""Model performance tab (brique 8). Placeholder of 8a: content in 8b."""

from lib import components

components.page_head("Model performance", "How well the models forecast next-year losses out of sample, 2000-2026.")
if components.require_data():
    components.coming_soon("8b", [
        "Forecast vs realised, interactive, 2000-2026",
        "Model comparison by period (naive, LASSO, random forest, LightGBM)",
        "Early warning: ROC and share of 2007-11 failures in the riskiest decile",
        "Fair test in dollars vs the AR panel benchmark",
    ])
