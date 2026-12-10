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

from capture_dashboard_8d import EDGE, _check, _idle

ROOT = Path(__file__).resolve().parents[1]
STEPS = [  # (button key, file suffix, heading of the opened tab, text that proves the content is there)
    ("case_show_2a", "step2", "Bank explorer", "Hybrid adjustment (separate from SHAP)"),
    ("case_show_3a", "step3", "SRT pricer", "Deal comparison"),
    ("case_show_4a", "step4", "SRT pricer", "Deterministic scenarios, not forecasts"),
    ("case_show_6", "step6", "Model performance", "Future failures in riskiest decile"),
]


def _home(page, port: int, mode: str) -> None:
    page.goto(f"http://localhost:{port}/?theme={mode}", wait_until="domcontentloaded")
    page.get_by_role("heading", name="Which deal would you do?", exact=True).wait_for(timeout=120_000)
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
                page.get_by_role("heading", name=heading, exact=True).wait_for(timeout=120_000)
                _idle(page, timeout=180_000)
                page.locator(".st-key-case_study_back").wait_for(timeout=60_000)
                page.get_by_text(proof).first.wait_for(timeout=120_000)
                page.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
                page.wait_for_timeout(1800)
                if suffix == "step2":           # SHAP chart of bank A, opened by the case study
                    page.get_by_text("Explain this production forecast · local SHAP", exact=True).evaluate(
                        "el => el.scrollIntoView({block: 'start'})")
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
