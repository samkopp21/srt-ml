"""Real-browser local QA; disposable Edge context, no personal profile.

Run the local server, then:
    uv run --with playwright python scripts/capture_dashboard_tabs.py --port 8518
Playwright is temporary test tooling, not a project dependency.
"""
from pathlib import Path
import argparse
import json

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGES = [('overview', 'Overview'), ('bank_explorer', 'Bank explorer'),
         ('model_performance', 'Model performance'), ('features', 'Features'),
         ('data_method', 'Data and method')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8518)
    parser.add_argument('--pages', nargs='+', choices=[p[0] for p in PAGES])
    parser.add_argument('--modes', nargs='+', choices=['dark', 'light'], default=['dark', 'light'])
    args = parser.parse_args()
    report = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
                                    headless=True)
        for mode in args.modes:
            for path, title in PAGES:
                if args.pages and path not in args.pages:
                    continue
                context = browser.new_context(viewport={'width': 1780, 'height': 1750}, device_scale_factor=1)
                page = context.new_page()
                errors = []
                page.on('pageerror', lambda err, bucket=errors: bucket.append(str(err)))
                page.goto(f'http://localhost:{args.port}/{path}?theme={mode}', wait_until='domcontentloaded')
                page.get_by_role('heading', name=title, exact=True).wait_for(timeout=90_000)
                page.locator('.js-plotly-plot').first.wait_for(timeout=60_000)
                page.evaluate('document.fonts.ready')
                page.wait_for_timeout(1800)
                assert not page.locator('[data-testid="stException"]').count(), page.locator('body').inner_text()
                assert page.get_by_role('switch', name='Light mode').is_checked() == (mode == 'light')
                if path == 'overview':
                    page.wait_for_function("document.querySelectorAll('.choroplethlayer path').length >= 50", timeout=30_000)
                # Report actual rendered bounds for tables, menus and graph containers.
                overflows = page.locator('.srt-table, .js-plotly-plot').evaluate_all('''els => els.map(e => {
                    const r=e.getBoundingClientRect(); return {kind:e.className,left:r.left,right:r.right,width:r.width};
                }).filter(r=>r.left < 0 || r.right > window.innerWidth + 2)''')
                figure = ROOT / 'docs/figures' / f'8c_{path}_{mode}.png'
                page.screenshot(path=str(figure), full_page=True)
                report.append({'page': path, 'mode': mode, 'errors': errors, 'horizontal_overflows': overflows,
                               'charts': page.locator('.js-plotly-plot').count(), 'image': figure.name})
                print(json.dumps(report[-1]), flush=True)
                # Supplemental capture of below-fold evidence and controls.
                if path == 'bank_explorer':
                    page.get_by_text('Explain this production forecast · local SHAP', exact=True).click()
                    page.get_by_role('button', name='Load local SHAP explanation').click()
                    page.get_by_text('Hybrid adjustment (separate from SHAP)', exact=True).wait_for(timeout=60_000)
                    page.get_by_role('button', name='Load local SHAP explanation').evaluate("el => el.scrollIntoView({block:'start'})")
                    page.wait_for_timeout(800)
                    page.screenshot(path=str(ROOT / 'docs/figures' / f'8c_{path}_{mode}_shap.png'), full_page=True)
                elif path == 'model_performance':
                    page.get_by_text('Early warning', exact=True).evaluate("el => el.scrollIntoView({block:'start'})")
                    page.wait_for_timeout(500)
                    page.screenshot(path=str(ROOT / 'docs/figures' / f'8c_{path}_{mode}_roc.png'), full_page=True)
                elif path == 'data_method':
                    page.get_by_text('Limits that affect a decision', exact=True).evaluate("el => el.scrollIntoView({block:'start'})")
                    page.wait_for_timeout(500)
                    page.screenshot(path=str(ROOT / 'docs/figures' / f'8c_{path}_{mode}_details.png'), full_page=True)
                context.close()
        browser.close()
    (ROOT / 'outputs').mkdir(exist_ok=True)
    (ROOT / 'outputs/dashboard_8c_browser.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if any(r['errors'] or r['horizontal_overflows'] for r in report):
        raise SystemExit('Review the recorded browser errors / overflows.')


if __name__ == '__main__':
    main()
