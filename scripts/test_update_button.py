"""8d : test de bout en bout du bouton « Update data », dans un vrai navigateur.

Lancer d'abord le serveur local, puis :
    uv run python -m streamlit run app/main.py --server.headless true --server.port 8519
    uv run --with playwright python scripts/test_update_button.py --port 8519
Le script ouvre l'appli (Edge, contexte jetable ; attend le bandeau de l'onglet d'accueil, style dense),
clique « Update data » puis « Run update », attend la fin (jusqu'a 60 min) et recopie les temps affiches
pour chaque etape. ATTENTION : c'est une vraie mise a jour
(telechargements, reconstruction du panel, reentrainement des modeles de production).
Capture : docs/figures/8d_update_button.png ; temps : outputs/dashboard_8d_update.json (non versionne).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8519)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=EDGE, headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 1600})
        page.goto(f"http://localhost:{args.port}/", wait_until="domcontentloaded")
        # dashboard dense: no page title any more, the tab name is in the header strip (landing tab = Case study)
        page.locator(".srt-crumb").first.wait_for(timeout=120_000)
        page.wait_for_function("!document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=180_000)
        page.wait_for_timeout(2000)
        page.get_by_role("button", name="Update data").click()
        dialog = page.get_by_role("dialog")
        dialog.get_by_role("button", name="Run update").click()
        t0 = time.time()
        page.get_by_text(re.compile(r"^(Update complete.*|Failed at: .*)$")).wait_for(timeout=3_600_000)
        total = time.time() - t0
        page.wait_for_timeout(1500)
        text = dialog.inner_text()
        page.screenshot(path=str(ROOT / "docs" / "figures" / "8d_update_button.png"), full_page=True)
        browser.close()
    ok = "Update complete" in text
    steps = re.findall(r"^(.*)…\s*\n\s*done in (\d+) s", text, flags=re.MULTILINE)
    result = {"ok": ok, "total_seconds": round(total), "steps": [{"step": s, "seconds": int(n)} for s, n in steps],
              "dialog_text": text[-4000:]}
    out = ROOT / "outputs" / "dashboard_8d_update.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "dialog_text"}, indent=1, ensure_ascii=False))
    if not ok:
        print(text[-3000:])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
