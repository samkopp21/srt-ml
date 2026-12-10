"""Retouches 10/12 : captures 1920 x 1080 des trois retouches (relecture visuelle, revue finale).

Lancer d'abord le serveur local (le relancer apres toute modification de app/lib/*.py), puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/capture_retouches.py --port 8519
Images (docs/figures/ par defaut, --out pour un autre dossier ; fenetre 1920 x 1080, zoom 100 %, sans defiler) :
  retouches_overview_<mode>.png              Overview, mini-courbes « Macro trends »
  retouches_srt_pricer_open_<mode>.png       SRT pricer, deal price, panneau « Deal setup » ouvert
  retouches_srt_pricer_collapsed_<mode>.png  meme deal apres « Hide setup » (resultats en pleine largeur)
  retouches_bank_explorer_<mode>.png         Bank explorer (JPMorgan), panneau « Peer position »
  retouches_bank_explorer_shap_<mode>.png    meme banque apres « Load local SHAP »
Le pricer est toujours pris en sombre ET en clair ; Overview et Bank explorer dans les modes de --modes
(sombre par defaut). --only overview pricer explorer : une partie seulement.
Controles : erreur Streamlit, CSS du theme absent, libelle de bouton peu lisible, debordement horizontal
(tableaux, panneau des pairs, graphiques, barre du pricer replie), saisies du pricer perdues a la reouverture.
Le script imprime les mesures (bas des graphiques en px, < 1080 = visible sans defiler) et s'arrete en erreur
si un controle echoue. Navigateur : Microsoft Edge deja installe (contexte jetable, sans profil personnel).
Playwright est un outil de test temporaire, pas une dependance du projet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
PARTS = ("overview", "pricer", "explorer")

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


def idle(page, timeout: int = 180_000) -> None:
    """Wait until Streamlit has finished running the page script (no running indicator, no stale element)."""
    page.wait_for_timeout(700)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_function("!document.querySelector('[data-stale=\"true\"]')", timeout=timeout)
    page.wait_for_timeout(600)


def ready(page, title: str) -> None:
    """The tab is drawn: its name is in the header strip and the script has finished."""
    page.locator(".srt-crumb", has_text=title).first.wait_for(timeout=180_000)
    page.evaluate("document.fonts.ready")
    idle(page)


def box(page, selector: str) -> list:
    """Position in px (from the top of the page) of every element matching the selector."""
    return page.evaluate("""s => [...document.querySelectorAll(s)].map(e => { const r = e.getBoundingClientRect();
        return {top: Math.round(r.top + window.scrollY), bottom: Math.round(r.bottom + window.scrollY),
                left: Math.round(r.left), right: Math.round(r.right), width: Math.round(r.width)}; })""", selector)


def check(page) -> dict:
    assert not page.locator('[data-testid="stException"]').count(), page.locator("body").inner_text()[:2000]
    assert page.evaluate("[...document.querySelectorAll('style')].some(s => s.textContent.includes('--srt-bg'))"), \
        "theme CSS missing (dropped by the HTML sanitizer?)"
    low = page.evaluate(BUTTON_CONTRAST)
    assert not low, f"button label colour too close to its background: {low}"
    # outside the window (any element), or content wider than its box (HTML only: a Plotly chart's
    # scrollWidth always counts its tool bar, about 10 px, without any visible overflow)
    over = page.locator(".srt-table, .srt-peer, .js-plotly-plot, .st-key-pricer_bar").evaluate_all(
        "els => els.map(e => {const r = e.getBoundingClientRect(); return {cls: e.className.slice(0, 40), "
        "left: r.left, right: r.right, sw: e.scrollWidth, cw: e.clientWidth, "
        "chart: e.classList.contains('js-plotly-plot')};})"
        ".filter(r => r.left < 0 || r.right > window.innerWidth + 2 || (!r.chart && r.sw > r.cw + 2))")
    return {"overflows": over, "height": page.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")}


def shot(page, path: Path) -> None:
    page.mouse.move(5, 1075)                          # no tooltip left open by the last click
    page.wait_for_timeout(1200)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(300)
    page.screenshot(path=str(path))
    print("saved", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8519)
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"), help="folder for the images")
    ap.add_argument("--modes", nargs="+", choices=["dark", "light"], default=["dark"],
                    help="modes for Overview and Bank explorer (the pricer is always taken in both)")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://localhost:{args.port}"
    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE, headless=True)

        def new():
            ctx = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
            pg = ctx.new_page()
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            return ctx, pg, errors

        # ---------- Overview: Macro trends ----------
        if "overview" in args.only:
            for mode in args.modes:
                ctx, page, errors = new()
                page.goto(f"{base}/overview?theme={mode}", wait_until="domcontentloaded")
                ready(page, "Overview")
                page.wait_for_function("document.querySelectorAll('.choroplethlayer path').length >= 50",
                                       timeout=60_000)
                shot(page, out / f"retouches_overview_{mode}.png")
                report[f"overview_{mode}"] = {"errors": errors, **check(page),
                                              "history": box(page, ".st-key-overview_history .js-plotly-plot"),
                                              "sparks": box(page, ".st-key-overview_sparks .js-plotly-plot"),
                                              "map": box(page, ".st-key-overview_map .js-plotly-plot")}
                ctx.close()

        # ---------- SRT pricer: open, hidden, then open again ----------
        if "pricer" in args.only:
            for mode in ("dark", "light"):
                ctx, page, errors = new()
                page.goto(f"{base}/srt_pricer?theme={mode}", wait_until="domcontentloaded")
                ready(page, "SRT pricer")
                page.get_by_role("button", name="Price deal").click()
                idle(page)
                page.locator(".js-plotly-plot").first.wait_for(timeout=120_000)
                shot(page, out / f"retouches_srt_pricer_open_{mode}.png")
                open_charts = box(page, ".js-plotly-plot")
                page.get_by_role("button", name="Hide setup").click()
                idle(page)
                page.locator(".st-key-pricer_bar").wait_for(timeout=60_000)
                page.locator(".js-plotly-plot").first.wait_for(timeout=120_000)
                shot(page, out / f"retouches_srt_pricer_collapsed_{mode}.png")
                row = {"errors": errors, **check(page), "open_charts": open_charts,
                       "collapsed_charts": box(page, ".js-plotly-plot"), "bar": box(page, ".st-key-pricer_bar")}
                page.get_by_role("button", name="Show deal setup").click()      # inputs and result kept
                idle(page)
                row["reopened_has_inputs"] = page.locator(".st-key-pool_amount").count() > 0
                report[f"pricer_{mode}"] = row
                ctx.close()

        # ---------- Bank explorer (JPMorgan by default): Peer position, then local SHAP ----------
        if "explorer" in args.only:
            for mode in args.modes:
                ctx, page, errors = new()
                page.goto(f"{base}/bank_explorer?theme={mode}", wait_until="domcontentloaded")
                ready(page, "Bank explorer")
                page.locator(".srt-peer").first.wait_for(timeout=120_000)
                page.locator(".js-plotly-plot").first.wait_for(timeout=120_000)
                shot(page, out / f"retouches_bank_explorer_{mode}.png")
                row = {"errors": errors, **check(page), "history": box(page, ".st-key-explorer_history .js-plotly-plot"),
                       "peer": box(page, ".srt-peer"), "foot": box(page, ".srt-peer-foot")}
                page.get_by_role("button", name="Load local SHAP").click()
                idle(page)
                page.locator(".st-key-explorer_shap .js-plotly-plot").wait_for(timeout=120_000)
                shot(page, out / f"retouches_bank_explorer_shap_{mode}.png")
                row["shap_view"] = {**check(page), "shap": box(page, ".st-key-explorer_shap .js-plotly-plot"),
                                    "peer": box(page, ".srt-peer"),
                                    "history": box(page, ".st-key-explorer_history .js-plotly-plot")}
                report[f"explorer_{mode}"] = row
                ctx.close()
        browser.close()
    print(json.dumps(report, indent=1))
    bad = [k for k, r in report.items() if r["errors"] or r["overflows"] or r.get("shap_view", {}).get("overflows")
           or r.get("reopened_has_inputs") is False]
    if bad:
        raise SystemExit(f"Review the recorded browser errors / overflows / lost inputs: {bad}")


if __name__ == "__main__":
    main()
