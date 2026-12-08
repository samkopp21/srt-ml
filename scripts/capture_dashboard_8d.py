"""8d : captures reelles des 6 onglets, en sombre et en clair (relecture visuelle).

Lancer d'abord le serveur local, puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/capture_dashboard_8d.py --port 8519
Navigateur : Microsoft Edge deja installe sur Windows (contexte jetable, sans profil personnel).
Playwright est un outil de test temporaire, pas une dependance du projet. Images : docs/figures/8d_*.png ;
le script s'arrete si une page affiche une erreur Streamlit ou deborde horizontalement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
PAGES = [("srt_pricer", "SRT pricer"), ("overview", "Overview"), ("bank_explorer", "Bank explorer"),
         ("model_performance", "Model performance"), ("features", "Features"), ("data_method", "Data and method")]


# WCAG contrast ratio of every visible button label against its own background (flags ratios under 2.5)
BUTTON_CONTRAST = """() => {
  const lum = c => { const v = c.match(/[\\d.]+/g).slice(0, 3).map(x => x / 255)
    .map(x => x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
  return [...document.querySelectorAll('[data-testid^=stBaseButton]')].filter(b => b.offsetParent && !b.disabled)
    .map(b => { const bg = getComputedStyle(b).backgroundColor, fg = getComputedStyle(b.querySelector('p') || b).color;
      if (bg.endsWith(', 0)')) return null;
      const [a, c] = [lum(bg), lum(fg)].sort((x, y) => y - x); return {text: b.innerText.trim(), ratio: (a + 0.05) / (c + 0.05)}; })
    .filter(r => r && r.ratio < 2.5);
}"""


def _idle(page, timeout: int = 90_000) -> None:
    """Wait until Streamlit has finished running the page script (no running indicator)."""
    page.wait_for_timeout(800)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_timeout(500)


def _check(page) -> list:
    assert not page.locator('[data-testid="stException"]').count(), page.locator("body").inner_text()[:2000]
    assert page.evaluate("[...document.querySelectorAll('style')].some(s => s.textContent.includes('--srt-bg'))"), \
        "theme CSS missing (dropped by the HTML sanitizer?)"
    low = page.evaluate(BUTTON_CONTRAST)
    assert not low, f"button label colour too close to its background: {low}"
    return page.locator(".srt-table, .js-plotly-plot").evaluate_all(
        "els => els.map(e => {const r = e.getBoundingClientRect(); return {kind: e.className, left: r.left, "
        "right: r.right};}).filter(r => r.left < 0 || r.right > window.innerWidth + 2)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8519)
    parser.add_argument("--modes", nargs="+", choices=["dark", "light"], default=["dark", "light"])
    parser.add_argument("--pages", nargs="+", choices=[p for p, _ in PAGES])
    args = parser.parse_args()
    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE, headless=True)
        for mode in args.modes:
            for path, title in PAGES:
                if args.pages and path not in args.pages:
                    continue
                context = browser.new_context(viewport={"width": 1680, "height": 3600}, device_scale_factor=1)
                page = context.new_page()
                errors = []
                page.on("pageerror", lambda err, bucket=errors: bucket.append(str(err)))
                url = "" if path == "srt_pricer" else path          # the home page (pricer) is served at /
                page.goto(f"http://localhost:{args.port}/{url}?theme={mode}", wait_until="domcontentloaded")
                page.get_by_role("heading", name=title, exact=True).wait_for(timeout=90_000)
                page.evaluate("document.fonts.ready")
                _idle(page)
                if path == "srt_pricer":
                    page.get_by_role("button", name="Price deal").click()
                    _idle(page)
                    page.get_by_text("How to read this pricing").wait_for(timeout=90_000)
                    page.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
                    page.get_by_text("How to read this pricing").click()
                else:
                    page.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
                if path == "overview":
                    page.wait_for_function("document.querySelectorAll('.choroplethlayer path').length >= 50",
                                           timeout=30_000)
                page.wait_for_timeout(1800)
                overflows = _check(page)
                shot = ROOT / "docs" / "figures" / f"8d_{path}_{mode}.png"
                page.screenshot(path=str(shot), full_page=True)
                extra = None
                if path == "bank_explorer":
                    page.get_by_text("Explain this production forecast · local SHAP", exact=True).click()
                    _idle(page)
                    page.get_by_role("button", name="Load local SHAP explanation").click()
                    _idle(page)
                    page.get_by_text("Hybrid adjustment (separate from SHAP)", exact=True).wait_for(timeout=90_000)
                    page.wait_for_timeout(1200)
                    page.get_by_role("button", name="Load local SHAP explanation").evaluate(
                        "el => el.scrollIntoView({block: 'start'})")
                    page.wait_for_timeout(600)
                    extra = ROOT / "docs" / "figures" / f"8d_{path}_{mode}_shap.png"
                    page.screenshot(path=str(extra))
                    overflows += _check(page)
                report.append({"page": path, "mode": mode, "errors": errors, "overflows": overflows,
                               "charts": page.locator(".js-plotly-plot").count(), "image": shot.name,
                               "extra": extra.name if extra else None})
                print(json.dumps(report[-1]), flush=True)
                context.close()
        browser.close()
    if any(r["errors"] or r["overflows"] for r in report):
        raise SystemExit("Review the recorded browser errors / overflows.")


if __name__ == "__main__":
    main()
