"""Overview tab (brique 8). Placeholder of 8a: content in 8b."""

from lib import components

components.page_head("Overview", "Where US bank loan losses stand today and where the model expects them next "
                     "year, by bank size.")
if components.require_data():
    components.coming_soon("8b", [
        "Key figures: current and next-year loss rates, top 100 vs smaller banks",
        "Loss history 1985-2026 by size with S&L, GFC and Covid highlighted",
        "US map of forecast losses by state",
        "Macro snapshot: unemployment, rates, house prices",
    ])
