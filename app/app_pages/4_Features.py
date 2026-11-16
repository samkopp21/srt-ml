"""Features tab (brique 8). Placeholder of 8a: content in 8b."""

from lib import components

components.page_head("Features", "What drives the loss forecasts, and how each input is built.")
if components.require_data():
    components.coming_soon("8b", [
        "Global SHAP importance, by bank size",
        "Effects of the main variables",
        "Catalogue of the 52 model inputs with publication lags",
    ])
