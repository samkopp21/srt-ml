"""8e : version PDF d'UNE page du cas pratique guide (docs/case_study.pdf, en anglais), a joindre au mail.

    uv run --with playwright python scripts/build_case_study_pdf.py
    uv run --with playwright python scripts/build_case_study_pdf.py --url https://mon-appli.streamlit.app

Les chiffres sont calcules en direct avec les memes fonctions que le cas pratique de
l'onglet Welcome (app/lib/case_study.py : facts), donc identiques au dashboard pour les donnees du moment. La page est
ecrite en HTML puis imprimee en PDF par Microsoft Edge (Playwright, outil temporaire comme pour les
captures). Le script s'arrete si le PDF ne tient pas sur une page. A relancer apres un changement de
paire ou une mise a jour des donnees, et une fois le lien de l'appli connu (--url).
"""

from __future__ import annotations

import argparse
import html
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
logging.disable(logging.WARNING)

from lib import case_study as CS  # noqa: E402
from lib import data, pricing  # noqa: E402

OUT = ROOT / "docs" / "case_study.pdf"
PLACEHOLDER = "https://TO-BE-COMPLETED.streamlit.app (link to be completed)"
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

CSS = """
@page { size: A4; margin: 13mm 14mm 12mm 14mm; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 9.2pt; color: #1d2228; line-height: 1.38; margin: 0; }
h1 { font-size: 17pt; margin: 0 0 1mm 0; color: #0f1216; font-weight: 600; }
.sub { color: #5c636d; font-size: 8.6pt; margin-bottom: 3.5mm; }
.scenario { border-left: 2.5px solid #c97d12; background: #f6f6f4; padding: 2.2mm 3.5mm; margin-bottom: 3.5mm; }
.scenario p { margin: 0; }
table { width: 100%; border-collapse: collapse; margin-bottom: 1.5mm; font-size: 8.8pt; }
th { text-align: left; font-weight: 600; color: #5c636d; font-size: 7.6pt; text-transform: uppercase; letter-spacing: 0.06em;
     border-bottom: 1px solid #c9ced4; padding: 1.2mm 2mm; }
td { padding: 1.1mm 2mm; border-bottom: 1px solid #e6e8ec; }
td.num { text-align: right; font-family: Consolas, 'Courier New', monospace; }
.terms { color: #5c636d; font-size: 8.3pt; margin-bottom: 3.5mm; }
h2 { font-size: 8.4pt; text-transform: uppercase; letter-spacing: 0.08em; color: #0f1216; margin: 0 0 1.5mm 0;
     border-bottom: 1px solid #c9ced4; padding-bottom: 1mm; }
ol { margin: 0 0 3mm 0; padding-left: 5mm; }
li { margin-bottom: 1.6mm; }
li b.t { color: #0f1216; }
.tab { color: #a0660c; font-size: 8pt; }
.lab { color: #5c636d; font-size: 7.6pt; text-transform: uppercase; letter-spacing: 0.05em; }
.go { color: #1f8f5a; font-weight: 600; } .nogo { color: #c83a3a; font-weight: 600; }
.conclusion { border-left: 2.5px solid #c97d12; padding: 2mm 3.5mm; font-size: 10.2pt; font-weight: 600; color: #0f1216;
              background: #f6f6f4; margin-bottom: 3mm; }
.foot { font-size: 8.2pt; color: #3a4048; }
.foot a { color: #a0660c; }
.small { color: #6f7680; font-size: 7.4pt; margin-top: 1.5mm; }
"""


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}%"


def verdict(v: str) -> str:
    return f"<span class='{'go' if v == 'GO' else 'nogo'}'>{html.escape(v)}</span>"


def page(f: dict, url: str) -> str:
    p, a, b, o, n, al = f["pair"], f["a"], f["b"], f["overview"], f["negotiation"], f["alerts"]
    mix = " / ".join(f"{p['mix'][k]}% {'real estate' if k == 're' else pricing.FAMILY_LABELS[k]}"
                     for k in CS.FAMILIES if p["mix"].get(k))
    tranche = (p["detach"] - p["attach"]) / 100 * p["pool_amount"]
    rows = [
        ("Offered coupon (a year)", pct(a["coupon"]), pct(b["coupon"])),
        ("Fair coupon (model)", pct(a["fair_coupon"]), pct(b["fair_coupon"])),
        ("Verdict at the offered coupon", f"{verdict(a['verdict'])} ({a['margin_bp']:+.0f} bp)",
         f"{verdict(b['verdict'])} ({b['margin_bp']:+.0f} bp)"),
        ("Risk rank among smaller banks (1 = riskiest)", f"{a['risk_rank']:,} / {a['n_group']:,}",
         f"{b['risk_rank']:,} / {b['n_group']:,}"),
        ("Next-year loss forecast (% of loans)", f"{a['loss_total']:.2f}%", f"{b['loss_total']:.2f}%"),
        ("Expected tranche loss over 5 years", pct(a["tranche_el"], 1), pct(b["tranche_el"], 1)),
        ("2007–2011 replay: tranche loss", pct(a["gfc_tranche_loss"], 0), pct(b["gfc_tranche_loss"], 0)),
    ]
    body = "".join(f"<tr><td>{html.escape(r[0])}</td><td class='num'>{r[1]}</td><td class='num'>{r[2]}</td></tr>"
                   for r in rows)

    def drivers(s):
        return "; ".join(f"{html.escape(d['label'].lower())} {html.escape(d['value'])}" for d in s["drivers"])

    gap = o["forecast"] - o["observed"]
    trend = (f"about the same ({o['forecast']:.2f}%)" if abs(gap) < 0.03 else
             f"{'a rise' if gap > 0 else 'a decline'} to {o['forecast']:.2f}%")
    steps = [
        ("Where losses stand", "Overview",
         "the three tiles at the top.",
         f"smaller banks lose {o['observed']:.2f}% of their loans a year; the model expects {trend} "
         f"next year, far below the {o['peak']:.1f}% peak of {o['peak_year']}. "
         "A calm market: the question is which bank, not when."),
        ("Meet the two banks", "Bank explorer",
         "the risk rank, then the SHAP chart (amber bars push the forecast up).",
         f"bank A is in the riskiest decile, driven by its past year: {drivers(a)}. Bank B is held down by "
         f"{drivers(b)}."),
        ("Price both deals", "SRT pricer",
         "the Decision tile and the side-by-side comparison.",
         f"A pays more but its fair coupon is {pct(a['fair_coupon'])}: NO-GO. B's fair coupon is "
         f"{pct(b['fair_coupon'])}: GO."),
        ("Stress test: replay 2007–2011", "SRT pricer · Copulas &amp; crises",
         "the crisis-replay chart.",
         f"the 2008 crisis would wipe out {pct(a['gfc_tranche_loss'], 0)} of tranche A against "
         f"{pct(b['gfc_tranche_loss'], 0)} of tranche B. An average bank would replay the crisis as it happened "
         f"({pct(a['gfc_segment_tranche_loss'], 0)} and {pct(b['gfc_segment_tranche_loss'], 0)} with these pools); "
         f"here it is scaled by each bank's risk against its peers (bounded to 0.25–3 per loan type): "
         f"{a['relative_risk']:.2g} for bank A, {b['relative_risk']:.2g} for bank B."),
        ("Negotiate", "SRT pricer",
         "the Decision tile after repricing.",
         f"bank A must pay at least its fair coupon; at {pct(n['coupon'])} the same deal turns {n['verdict']} "
         f"({n['margin_bp']:+.0f} bp)."),
        ("Why trust the model", "Model performance",
         "the Early warning block, shown first.",
         f"in out-of-sample tests on 2007–2011, {al['share']:.0%} of the reports of banks that failed within the "
         f"next year were already in the riskiest decile (naive forecast: {al['naive']:.0%})."),
    ]
    items = "".join(
        f"<li><b class='t'>{html.escape(t)}</b> <span class='tab'>· {tab}</span><br>"
        f"<span class='lab'>Look at</span> {look} <span class='lab'>Shows</span> {shows}</li>"
        for t, tab, look, shows in steps)
    link = html.escape(url)
    href = url.split(" ")[0]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Which deal would you do?</title>
<style>{CSS}</style></head><body>
<h1>Which deal would you do?</h1>
<div class="sub">SRT·ML · a five-minute guided case study of the dashboard · FDIC call reports of
{data.fmt_quarter(a['quarter'])} · Machine Learning course, emlyon business school</div>
<div class="scenario"><p>You run a fund that buys significant risk transfer (SRT) tranches from banks.</p>
<p>Two smaller US banks each offer you the first-loss tranche of a ${p['pool_amount']:,.0f}m loan pool with the
same structure; you can take only one.</p>
<p>Bank A pays more: <b>{pct(a['coupon'])}</b> a year against <b>{pct(b['coupon'])}</b> for bank B.</p></div>
<table><thead><tr><th></th><th style="text-align:right">Bank A · {html.escape(a['name'])} ({a['state']})</th>
<th style="text-align:right">Bank B · {html.escape(b['name'])} ({b['state']})</th></tr></thead>
<tbody>{body}</tbody></table>
<div class="terms">Same deal for both: first-loss tranche {p['attach']:g}–{p['detach']:g}% (${tranche:,.0f}m) of a
${p['pool_amount']:,.0f}m pool, {mix}, {p['maturity']} years, required yield {p['required_yield']:g}%, default
model settings (Gaussian one-factor Vasicek, 50,000 Monte Carlo paths).</div>
<h2>Six steps in the app · each “Show me” button opens the right tab, already filled in</h2>
<ol>{items}</ol>
<div class="conclusion">{html.escape(CS.CONCLUSION)}</div>
<div class="foot"><b>Open the app:</b> <a href="{html.escape(href)}">{link}</a> · it opens on the <b>Welcome</b>
tab: a short video introduction (2&nbsp;min&nbsp;20, sound on), then this case study; nothing to type, no key.
Locally: <code>uv sync</code>, then
<code>uv run python -m streamlit run app/main.py</code>.</div>
<div class="small">{html.escape(CS.DISCLAIMER)}</div>
</body></html>"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=PLACEHOLDER, help="link of the online app")
    args = parser.parse_args()
    f = CS.facts()
    broken = CS.story_holds(f)
    if broken:
        print("Histoire cassee pour la paire retenue : " + " ; ".join(broken))
        return 1
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=EDGE, headless=True)
        pg = browser.new_page()
        pg.set_content(page(f, args.url), wait_until="load")
        pdf = pg.pdf(path=str(OUT), format="A4", print_background=True, prefer_css_page_size=True)
        browser.close()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf))
    print(f"ecrit {OUT.relative_to(ROOT)} : {pages} page(s), {len(pdf) / 1024:.0f} Ko")
    return 0 if pages == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
