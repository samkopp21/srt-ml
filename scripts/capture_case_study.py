"""8e : captures reelles du CAS PRATIQUE guide, en sombre et en clair (relecture visuelle et rapport).

Lancer d'abord le serveur local, puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/capture_case_study.py --port 8519
Navigateur : Microsoft Edge deja installe sur Windows (contexte jetable, sans profil personnel).
Playwright est un outil de test temporaire, pas une dependance du projet.

Images (docs/figures/) : case_study_<mode>.png (l'onglet entier), puis les onglets ouverts par les
boutons « Show me », avec le bandeau « Case study · step N of 6 » : case_study_step2_<mode>.png (Bank
explorer, SHAP de la banque A), case_study_step3_<mode>.png (pricer, deal A NO-GO et comparaison A / B),
case_study_step4_<mode>.png (rejeu des crises), case_study_step6_<mode>.png (alerte precoce en premier).
Le script s'arrete si une page affiche une erreur Streamlit, perd son theme (CSS absent, ou onglet ouvert
par un bouton qui ne garde pas le mode clair / sombre) ou deborde horizontalement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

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
STEPS = [  # (button key, file suffix, tab name in the header strip, text that proves the content is there)
    ("case_show_2a", "step2", "Bank explorer", "Hybrid adjustment (separate from SHAP)"),
    ("case_show_3a", "step3", "SRT pricer", "Deal comparison"),
    ("case_show_4a", "step4", "SRT pricer", "Deterministic scenarios, not forecasts"),
    ("case_show_6", "step6", "Model performance", "Future failures in riskiest decile"),
]


def _idle(page, timeout: int = 90_000) -> None:
    """Wait until Streamlit has finished running the page script (no running indicator)."""
    page.wait_for_timeout(800)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_timeout(500)


def _check(page) -> list:
    """Streamlit error, missing theme CSS or unreadable button label: stop; returns the horizontal overflows."""
    assert not page.locator('[data-testid="stException"]').count(), page.locator("body").inner_text()[:2000]
    assert page.evaluate("[...document.querySelectorAll('style')].some(s => s.textContent.includes('--srt-bg'))"), \
        "theme CSS missing (dropped by the HTML sanitizer?)"
    low = page.evaluate(BUTTON_CONTRAST)
    assert not low, f"button label colour too close to its background: {low}"
    return page.locator(".srt-table, .js-plotly-plot").evaluate_all(
        "els => els.map(e => {const r = e.getBoundingClientRect(); return {kind: e.className, left: r.left, "
        "right: r.right};}).filter(r => r.left < 0 || r.right > window.innerWidth + 2)")


def _home(page, port: int, mode: str) -> None:
    page.goto(f"http://localhost:{port}/?theme={mode}", wait_until="domcontentloaded")
    page.locator(".srt-case-title", has_text="Which deal would you do?").first.wait_for(timeout=120_000)
    page.evaluate("document.fonts.ready")
    _idle(page, timeout=180_000)
    page.locator(".st-key-case_show_6 [data-testid^=stBaseButton]").first.wait_for(timeout=120_000)
    page.wait_for_timeout(1200)


def _mode_kept(page, mode: str) -> None:
    """The tab really shows the requested mode (a button page change once dropped light mode)."""
    rgb = page.evaluate("getComputedStyle(document.querySelector('[data-testid=stMain]')).backgroundColor")
    level = sum(int(v) for v in rgb[rgb.index("(") + 1:rgb.index(")")].split(",")[:3]) / 3
    assert (level > 128) == (mode == "light"), f"{mode} mode lost after the page change (background {rgb})"


def _content(page) -> dict:
    """Clip of the window down to the end of the page content (no empty tail in the tall window)."""
    bottom = page.evaluate("Math.max(...[...document.querySelectorAll('[data-testid=stMainBlockContainer] > div')]"
                           ".map(e => e.getBoundingClientRect().bottom))")
    size = page.viewport_size
    return {"x": 0, "y": 0, "width": size["width"], "height": min(size["height"], int(bottom) + 40)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8519)
    parser.add_argument("--modes", nargs="+", choices=["dark", "light"], default=["dark", "light"])
    args = parser.parse_args()
    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE, headless=True)
        for mode in args.modes:
            context = browser.new_context(viewport={"width": 1680, "height": 1050}, device_scale_factor=1)
            tall = {"width": 1680, "height": 2900}             # Streamlit scrolls inside its own container
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda err, bucket=errors: bucket.append(str(err)))
            _home(page, args.port, mode)
            page.set_viewport_size(tall)
            page.get_by_text("Go further (optional)").click()
            page.wait_for_timeout(1200)
            overflows = _check(page)
            shot = ROOT / "docs" / "figures" / f"case_study_{mode}.png"
            page.screenshot(path=str(shot), clip=_content(page))
            report.append({"page": "case_study", "mode": mode, "errors": list(errors), "overflows": overflows,
                           "image": shot.name})
            print(json.dumps(report[-1]), flush=True)
            for key, suffix, heading, proof in STEPS:
                # whole tab (tall window) except step 2, framed on the SHAP chart in a normal window
                page.set_viewport_size({"width": 1680, "height": 1050} if suffix == "step2" else tall)
                _home(page, args.port, mode)
                page.locator(f".st-key-{key} [data-testid^=stBaseButton]").first.click()
                page.locator(".srt-crumb", has_text=heading).first.wait_for(timeout=120_000)   # dense: no page title
                _idle(page, timeout=180_000)
                page.locator(".st-key-case_study_back").wait_for(timeout=60_000)
                page.get_by_text(proof).first.wait_for(timeout=120_000)
                page.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
                page.wait_for_timeout(1800)
                if suffix == "step2":           # SHAP chart of bank A, opened by the case study (visible at once)
                    page.get_by_text("Contributions to raw LightGBM").first.wait_for(timeout=60_000)
                    page.wait_for_timeout(800)
                overflows = _check(page)
                _mode_kept(page, mode)
                shot = ROOT / "docs" / "figures" / f"case_study_{suffix}_{mode}.png"
                if suffix == "step2":
                    page.screenshot(path=str(shot))
                else:
                    page.screenshot(path=str(shot), clip=_content(page))
                report.append({"page": suffix, "mode": mode, "errors": list(errors), "overflows": overflows,
                               "banner": page.locator(".st-key-case_study_banner").inner_text(), "image": shot.name})
                print(json.dumps(report[-1]), flush=True)
            context.close()
        browser.close()
    if any(r["errors"] or r["overflows"] for r in report):
        raise SystemExit("Review the recorded browser errors / overflows.")


if __name__ == "__main__":
    main()
