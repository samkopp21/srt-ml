"""Capture the real local pricer UI in an isolated, disposable Edge test context.

Start Streamlit first, then run:
    uv run --with playwright python scripts/capture_dashboard_pricer.py
Playwright is a temporary QA tool; it is not a project dependency. No personal
browser profile is opened. Only the explicit localhost application is navigated.
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(EDGE), headless=True)
        for mode in ("dark", "light"):
            context = browser.new_context(viewport={"width": 1780, "height": 1900}, device_scale_factor=1)
            page = context.new_page()
            page.goto(f"http://localhost:8501/?theme={mode}", wait_until="domcontentloaded")
            price = page.get_by_role("button", name="Price deal", exact=True)
            price.wait_for(timeout=90_000)
            price.click()
            page.get_by_text("Fair coupon only", exact=True).wait_for(timeout=90_000)
            assert page.get_by_role("switch", name="Light mode").is_checked() == (mode == "light")
            page.locator(".js-plotly-plot").first.wait_for(timeout=30_000)
            page.evaluate("document.fonts.ready")
            # Wait for Plotly layout and Streamlit's response to settle before saving.
            page.wait_for_timeout(1500)
            path = ROOT / "docs" / "figures" / f"8b_pricer_{mode}.png"
            page.screenshot(path=str(path), full_page=True)
            print(f"{mode}: {path} ({path.stat().st_size:,} bytes)")
            context.close()
        browser.close()


if __name__ == "__main__":
    main()
