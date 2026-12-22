"""Rendu : captures finales 1920 x 1080 de l'appli, barre laterale fermee (etat par defaut a l'ouverture).

Lancer d'abord le serveur local (le relancer apres toute modification de app/), puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/capture_rendu.py --port 8519
Images (docs/figures/, --out pour un autre dossier ; fenetre 1920 x 1080, zoom 100 %) :
  rendu_welcome_top_<mode>.png    Welcome, haut de page : video d'introduction (image d'accueil)
  rendu_welcome_case_<mode>.png   Welcome, cas pratique (defile jusqu'a l'ancre du cas pratique)
  rendu_overview_dark.png         Overview
  rendu_srt_pricer_dark.png       SRT pricer, EagleBank (CERT 34742) choisie puis « Price deal »
  rendu_bank_explorer_dark.png    Bank explorer (banque par defaut)
Controles (arret en erreur) : erreur Streamlit ou JavaScript, CSS du theme absent, barre laterale ouverte,
debordement horizontal, image d'accueil de la video non chargee. C'est aussi le script de capture de la
page Welcome. Navigateur : Microsoft Edge deja installe (contexte jetable, sans profil personnel).
Playwright est un outil de test temporaire, pas une dependance du projet.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
EAGLEBANK = "34742"


def idle(page, timeout: int = 180_000) -> None:
    """Wait until Streamlit has finished running the page script (no running indicator, no stale element)."""
    page.wait_for_timeout(700)
    page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_function("!document.querySelector('[data-stale=\"true\"]')", timeout=timeout)
    page.wait_for_timeout(600)


def ready(page, title: str) -> None:
    page.locator(".srt-crumb", has_text=title).first.wait_for(timeout=180_000)
    page.evaluate("document.fonts.ready")
    idle(page)


def check(page) -> dict:
    assert not page.locator('[data-testid="stException"]').count(), page.locator("body").inner_text()[:2000]
    assert page.evaluate("[...document.querySelectorAll('style')].some(s => s.textContent.includes('--srt-bg'))"), \
        "theme CSS missing (dropped by the HTML sanitizer?)"
    assert not page.get_by_text("predate a source change").count(), \
        "stale-snapshot warning shown: run scripts/build_dashboard_data.py first"
    sidebar = page.evaluate("""() => { const s = document.querySelector('[data-testid=stSidebar]');
        if (!s) return 'absent'; const r = s.getBoundingClientRect();
        return (s.getAttribute('aria-expanded') === 'false' || r.right <= 1 || r.width < 2) ? 'closed' : 'open'; }""")
    assert sidebar in ("closed", "absent"), "the sidebar is open (it must be closed by default)"
    over = page.locator(".srt-table, .srt-peer, .js-plotly-plot, .srt-welcome-video, .srt-tiles").evaluate_all(
        "els => els.map(e => {const r = e.getBoundingClientRect(); return {cls: e.className.slice(0, 40), "
        "left: r.left, right: r.right};}).filter(r => r.left < 0 || r.right > window.innerWidth + 2)")
    hscroll = page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 2")
    return {"sidebar": sidebar, "overflows": over, "horizontal_scroll": hscroll}


def shot(page, path: Path, top: bool = True) -> None:
    page.mouse.move(5, 1075)                          # no tooltip left open by the last click
    page.wait_for_timeout(1200)
    if top:
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(300)
    page.screenshot(path=str(path))
    print("saved", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path, flush=True)


SCROLL_TO_CASE = """() => { const e = document.getElementById('case-study'); let p = e.parentElement;
    while (p && !(p.scrollHeight > p.clientHeight + 1 && ['auto', 'scroll'].includes(getComputedStyle(p).overflowY)))
        p = p.parentElement;
    (p || document.scrollingElement).scrollTop += e.getBoundingClientRect().top - 110;
    return Math.round(e.getBoundingClientRect().top); }"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8519)
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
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

        for mode in ("dark", "light"):
            ctx, page, errors = new()
            page.goto(f"{base}/?theme={mode}", wait_until="domcontentloaded")
            ready(page, "Welcome")
            page.locator(".srt-welcome-video video").first.wait_for(timeout=60_000)
            page.locator(".st-key-case_show_6 [data-testid^=stBaseButton]").first.wait_for(timeout=120_000)
            poster = page.evaluate("""async () => { const v = document.querySelector('.srt-welcome-video video');
                const img = new Image(); img.src = new URL(v.getAttribute('poster'), location.href).href;
                try { await img.decode(); } catch (e) { return {poster: v.getAttribute('poster'), ok: false}; }
                return {poster: v.getAttribute('poster'), ok: img.naturalWidth > 0, width: img.naturalWidth}; }""")
            assert poster["ok"], f"video poster not loaded: {poster}"
            shot(page, out / f"rendu_welcome_top_{mode}.png")
            row = {"errors": errors, "poster": poster, **check(page)}
            row["case_anchor_top"] = page.evaluate(SCROLL_TO_CASE)
            page.wait_for_timeout(800)
            shot(page, out / f"rendu_welcome_case_{mode}.png", top=False)
            report[f"welcome_{mode}"] = row
            ctx.close()

        ctx, page, errors = new()
        page.goto(f"{base}/overview?theme=dark", wait_until="domcontentloaded")
        ready(page, "Overview")
        page.wait_for_function("document.querySelectorAll('.choroplethlayer path').length >= 50", timeout=60_000)
        shot(page, out / "rendu_overview_dark.png")
        report["overview"] = {"errors": errors, **check(page)}
        ctx.close()

        ctx, page, errors = new()
        page.goto(f"{base}/srt_pricer?theme=dark", wait_until="domcontentloaded")
        ready(page, "SRT pricer")
        page.locator(".st-key-bank_cert input").first.click()
        page.keyboard.type(EAGLEBANK)
        page.locator("[role=option]", has_text=EAGLEBANK).first.click(timeout=30_000)
        idle(page)
        chosen = page.locator(".st-key-bank_cert input").first.input_value()
        assert "eagle" in chosen.lower(), f"EagleBank not selected: {chosen!r}"
        page.get_by_role("button", name="Price deal").click()
        idle(page)
        page.locator(".js-plotly-plot").first.wait_for(timeout=120_000)
        shot(page, out / "rendu_srt_pricer_dark.png")
        tiles = page.locator(".srt-tiles").first.inner_text()
        report["srt_pricer"] = {"errors": errors, "bank": chosen.strip(), "tiles": tiles[:300],
                                **check(page)}
        ctx.close()

        ctx, page, errors = new()
        page.goto(f"{base}/bank_explorer?theme=dark", wait_until="domcontentloaded")
        ready(page, "Bank explorer")
        page.locator(".js-plotly-plot").first.wait_for(timeout=120_000)
        shot(page, out / "rendu_bank_explorer_dark.png")
        report["bank_explorer"] = {"errors": errors, **check(page)}
        ctx.close()
        browser.close()
    print(json.dumps(report, indent=1))
    bad = [k for k, r in report.items() if r["errors"] or r["overflows"] or r["horizontal_scroll"]]
    if bad:
        raise SystemExit(f"Review the recorded browser errors / overflows: {bad}")


if __name__ == "__main__":
    main()
