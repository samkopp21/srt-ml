"""Dashboard dense : captures 1920 x 1080 de chaque onglet (ce qu'on voit a l'ouverture, sans defiler).

Lancer d'abord le serveur local, puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/capture_dashboard_dense.py --port 8519 --prefix dense_after
Images : docs/figures/<prefix>_<onglet>_<mode>.png (onglet d'accueil : welcome, servi a /) (fenetre 1920 x 1080, zoom 100 %) ; avec --full, la page
entiere en plus dans le dossier donne. --ghost : navigation dans UNE session (Bank explorer, puis les autres
onglets par les liens du haut) et controle qu'aucun element de l'onglet precedent ne reste affiche (bug de la
tuile « Next four quarters · production »). --fold : position (en px) du bas du premier graphique de chaque
onglet, pour verifier qu'il est visible sans defiler (< 1080).
Navigateur : Microsoft Edge deja installe (contexte jetable). Playwright = outil temporaire, pas une dependance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
PAGES = [("welcome", "Welcome"), ("overview", "Overview"), ("bank_explorer", "Bank explorer"),
         ("model_performance", "Model performance"), ("features", "Features"), ("srt_pricer", "SRT pricer"),
         ("data_method", "Data and method")]
GHOST_TEXT = "Next four quarters · production"


def _idle(page, timeout: int = 120_000) -> None:
    """Wait until Streamlit has finished running the page script (no running indicator, no stale element)."""
    page.wait_for_timeout(700)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_function("!document.querySelector('[data-stale=\"true\"]')", timeout=timeout)
    page.wait_for_timeout(500)


def _ready(page, path: str, title: str) -> None:
    page.locator(".srt-crumb", has_text=title).first.wait_for(timeout=120_000)
    page.evaluate("document.fonts.ready")
    _idle(page)
    if path == "srt_pricer" and not page.locator(".js-plotly-plot").count():
        page.get_by_role("button", name="Price deal").click()
        _idle(page)
    if path == "welcome":                            # video, then the case study (no chart)
        page.get_by_text("Step 6", exact=False).first.wait_for(timeout=120_000)
    else:
        page.locator(".js-plotly-plot").first.wait_for(timeout=90_000)
    if path == "overview":
        page.wait_for_function("document.querySelectorAll('.choroplethlayer path').length >= 50", timeout=30_000)
    page.mouse.move(5, 1075)                          # no tooltip left open by the last click
    page.wait_for_timeout(1500)


def _fold(page) -> list:
    """Bottom edge (px from the top of the page) of every chart and of the KPI tiles."""
    return page.evaluate("""() => [...document.querySelectorAll('.js-plotly-plot, .srt-tiles')].map(e => {
        const r = e.getBoundingClientRect(); return {kind: e.classList.contains('srt-tiles') ? 'tiles' : 'chart',
        top: Math.round(r.top + window.scrollY), bottom: Math.round(r.bottom + window.scrollY)}; })""")


def _check(page) -> dict:
    assert not page.locator('[data-testid="stException"]').count(), page.locator("body").inner_text()[:2000]
    assert page.evaluate("[...document.querySelectorAll('style')].some(s => s.textContent.includes('--srt-bg'))"), \
        "theme CSS missing (dropped by the HTML sanitizer?)"
    over = page.locator(".srt-table, .js-plotly-plot").evaluate_all(
        "els => els.map(e => {const r = e.getBoundingClientRect(); return {kind: e.className, left: r.left, "
        "right: r.right};}).filter(r => r.left < 0 || r.right > window.innerWidth + 2)")
    return {"overflows": over}


def captures(browser, args) -> list:
    report = []
    for mode in args.modes:
        for path, title in PAGES:
            if args.pages and path not in args.pages:
                continue
            context = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda err, bucket=errors: bucket.append(str(err)))
            url = "" if path == "welcome" else path          # the landing tab is served at /
            page.goto(f"http://localhost:{args.port}/{url}?theme={mode}", wait_until="domcontentloaded")
            _ready(page, path, title)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(300)
            shot = ROOT / "docs" / "figures" / f"{args.prefix}_{path}_{mode}.png"
            page.screenshot(path=str(shot))
            if args.full:
                Path(args.full).mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(Path(args.full) / f"{args.prefix}_{path}_{mode}_full.png"), full_page=True)
            row = {"page": path, "mode": mode, "errors": errors, **_check(page), "image": shot.name,
                   "height": page.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")}
            if args.fold:
                row["fold"] = _fold(page)
            report.append(row)
            print(json.dumps(row), flush=True)
            context.close()
    return report


def ghost(browser, args) -> list:
    """One session: Bank explorer first, then every other tab through the top navigation links."""
    context = browser.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page = context.new_page()
    page.goto(f"http://localhost:{args.port}/bank_explorer", wait_until="domcontentloaded")
    _ready(page, "bank_explorer", "Bank explorer")
    out = []
    for path, title in [("features", "Features"), ("srt_pricer", "SRT pricer"), ("bank_explorer", "Bank explorer"),
                        ("overview", "Overview"), ("bank_explorer", "Bank explorer"), ("data_method", "Data and method"),
                        ("bank_explorer", "Bank explorer"), ("model_performance", "Model performance")]:
        page.locator("[data-testid=stTopNavLink]", has_text=title).first.click()
        # While the new tab's script runs (where the ghost used to show). Only samples taken once the
        # header strip already names the new tab count: before that, the old tab is legitimately on screen.
        during = []
        for i in range(max(200, args.ghost_ms // 50 + 20)):
            new_tab = page.locator(".srt-crumb", has_text=title).count() > 0
            if new_tab:
                during.append(page.get_by_text(GHOST_TEXT, exact=False).count())
            if i * 50 > args.ghost_ms and new_tab and not page.locator('[data-testid="stStatusWidget"]').count():
                break
            page.wait_for_timeout(50)
        during = during or [0]
        _ready(page, path, title)
        page.wait_for_timeout(1500)
        n = page.get_by_text(GHOST_TEXT, exact=False).count()
        where = page.evaluate("""t => [...document.querySelectorAll('.srt-tile-sub')].filter(e => e.textContent.includes(t))
            .map(e => { let p = e, chain = []; while (p && chain.length < 12) { if (p.dataset && p.dataset.testid)
            chain.push(p.dataset.testid); p = p.parentElement; } return chain.join(' < '); })""", GHOST_TEXT)
        row = {"page": path, "ghost_count": n, "expected": 1 if path == "bank_explorer" else 0, "where": where,
               "max_during_run": max(during), "samples_during_run": len(during)}
        out.append(row)
        print(json.dumps(row), flush=True)
    context.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8519)
    parser.add_argument("--prefix", default="dense_after")
    parser.add_argument("--modes", nargs="+", choices=["dark", "light"], default=["dark", "light"])
    parser.add_argument("--pages", nargs="+", choices=[p for p, _ in PAGES])
    parser.add_argument("--full", default=None, help="folder for full-page screenshots (optional)")
    parser.add_argument("--fold", action="store_true")
    parser.add_argument("--ghost", action="store_true")
    parser.add_argument("--ghost-ms", type=int, default=500,
                        help="minimum sampling time after each tab change (ms), for slow runs")
    parser.add_argument("--no-shots", action="store_true")
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE, headless=True)
        report = [] if args.no_shots else captures(browser, args)
        ghosts = ghost(browser, args) if args.ghost else []
        browser.close()
    if any(r["errors"] or r["overflows"] for r in report):
        raise SystemExit("Review the recorded browser errors / overflows.")
    if any(g["ghost_count"] != g["expected"] for g in ghosts):
        raise SystemExit("Ghost element: an element of the previous tab is still displayed.")


if __name__ == "__main__":
    main()
