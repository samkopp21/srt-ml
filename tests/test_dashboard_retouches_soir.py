"""Retouches du 10/12 au soir : pricer allege et axe marche retire de l'affichage.

- SRT pricer : sous les tuiles du haut il n'y a plus que la bande TRANCHE RISK puis les graphiques ; les
  garde-fous (ligne rouge + « Guardrail details ») et la ligne de rappel du deal passent SOUS les graphiques,
  au-dessus de « Save this deal », panneau deplie comme replie ; la tuile Decision porte un repere
  (« ⚠ n guardrail(s) ↓ », lien vers les garde-fous) seulement s'il y a au moins une alerte ;
- aucune mention de Yahoo Finance / KRE / SPY / HYG sur les pages (la ligne de couverture est retiree
  a l'affichage, meme si un instantane ancien la contient encore, et n'est plus produite) ;
- barre laterale fermee a l'ouverture de l'appli (un seul set_page_config, initial_sidebar_state="collapsed") ;
- cas pratique de Welcome : deux tuiles (banque A, banque B), plus de tuile « Same deal for both » ; tranche
  et duree dans le paragraphe « Which deal would you do? ».
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import charts as C, data, method, pricer_page as PG  # noqa: E402

needs_dash = pytest.mark.skipif(bool(data.missing_files()), reason="data/dashboard absent")

PRICER = "app_pages/5_SRT_pricer.py"
EAGLEBANK = 34742                     # bank A of the case study: riskiest decile of the smaller banks
PAGES = ["app_pages/0_Welcome.py", "app_pages/1_Overview.py", PRICER, "app_pages/2_Bank_explorer.py",
         "app_pages/3_Model_performance.py", "app_pages/4_Features.py", "app_pages/6_Data_and_method.py"]
MARKET = re.compile(r"\b(?:Yahoo|yfinance|KRE|SPY|HYG)\b", re.IGNORECASE)


def _app(page: str | None = None, light: bool = False):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=180)
    at.session_state["light_mode"] = light
    at.run()
    if page:
        at.switch_page(page).run()
    _clean(at)
    return at


def _clean(at):
    assert not at.exception, [e.message for e in at.exception]


def _walk(node):
    """Every element of the page in display order (depth first: left column before right column)."""
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        if getattr(node, "type", "") == "expander":                   # the expander itself, then its content
            yield node
        for key in sorted(children):
            yield from _walk(children[key])
    else:
        yield node


def _layout(at) -> list[tuple[str, str]]:
    """(type, text) of each element of the main area, in order; text = HTML body or label."""
    rows = []
    for el in _walk(at.main):
        kind = getattr(el, "type", "")
        text = el.proto.body if kind == "html" else str(getattr(el, "label", "") or getattr(el, "value", ""))
        rows.append((kind, text))
    return rows


def _visible_text(at) -> str:
    """Everything a visitor can read on the page (main area and sidebar, collapsed expanders included)."""
    parts = [h.proto.body for h in at.get("html")]
    for kind in ("markdown", "caption", "text", "code", "info", "warning", "error", "success", "latex"):
        parts += [str(getattr(e, "value", "")) for e in at.get(kind)]
    for kind in ("expander", "button", "checkbox", "radio", "selectbox", "multiselect", "toggle", "slider",
                 "number_input", "text_input", "tab", "popover"):
        parts += [str(getattr(e, "label", "")) + " " + str(getattr(e, "help", "") or "") for e in at.get(kind)]
    parts += [str(getattr(e, "options", "")) for e in at.get("selectbox") + at.get("radio")]
    return "\n".join(parts)


def _price_eaglebank(at, collapse: bool = False):
    at.selectbox(key="bank_cert").set_value(EAGLEBANK).run()
    _clean(at)
    if collapse:
        at.button(key="pricer_collapse").click().run()
        _clean(at)
        assert not any(w.key == "pool_amount" for w in at.number_input)       # setup panel hidden
    at.button(key="price_deal").click().run()
    _clean(at)
    res = at.session_state["priced_result"]
    assert res.deal.cert == EAGLEBANK
    return res


def _decision_tiles(at) -> str:
    return next(h.proto.body for h in at.get("html") if "Minimum coupon for GO" in h.proto.body)


# --------------------------------------------------------------------------------------------
# Market axis: invisible on the dashboard
# --------------------------------------------------------------------------------------------
def test_visible_sources_drop_the_market_row():
    sources = pd.DataFrame({"source": ["FDIC call reports", "FRED", "Yahoo Finance: KRE / SPY / HYG",
                                       "yfinance prices", "Market ETF (hyg)"],
                            "first": pd.Timestamp("2000-01-01"), "last": pd.Timestamp("2026-01-01")})
    shown = method.visible_sources(sources)
    assert shown.source.tolist() == ["FDIC call reports", "FRED"]
    assert set(method.SOURCE_DOWNLOAD_KEY) == {"FDIC call reports", "FRED"}


@needs_dash
def test_snapshot_rows_are_filtered_even_in_an_old_snapshot():
    """data/dashboard (and deploy/) were built before the change: the row is in the file, not on the page."""
    shown = method.visible_sources(data.table("method_sources.parquet"))
    assert shown.source.tolist() == ["FDIC call reports", "FRED"]


@pytest.mark.full_data
def test_rebuilt_snapshots_no_longer_list_market_prices():
    sources = method.build_snapshots()["method_sources.parquet"]
    assert sources.source.tolist() == ["FDIC call reports", "FRED"]
    assert not sources.astype(str).apply(lambda col: col.str.contains(MARKET)).any().any()


@needs_dash
@pytest.mark.parametrize("light", [False, True])
def test_no_market_words_on_any_page(light):
    at = _app(light=light)
    for page in PAGES:
        at.switch_page(page).run()
        _clean(at)
        text = _visible_text(at)
        assert len(text) > 500, page                               # the page was really drawn
        found = sorted(set(m.group(0) for m in MARKET.finditer(text)))
        assert not found, (page, found)


@needs_dash
def test_data_and_method_lists_two_sources_with_their_download_dates():
    at = _app("app_pages/6_Data_and_method.py")
    table = next(h.proto.body for h in at.get("html") if "First observation" in h.proto.body)
    table = table.replace(" ", " ")                              # source names kept on one line
    assert "FDIC call reports" in table and "FRED" in table
    assert not MARKET.search(table) and "Trading days" not in table
    meta = data.meta()
    for key in ("fdic", "fred"):
        stamp = meta.get(key, {}).get("updated_at")
        if stamp:
            assert data.fmt_date(stamp) in table
    assert not any("market-price" in i.value for i in at.info)


# --------------------------------------------------------------------------------------------
# SRT pricer: guardrails under the charts, flag in the Decision tile
# --------------------------------------------------------------------------------------------
def test_guard_flag_only_with_guardrails():
    res = SimpleNamespace(warning_codes=["top_decile", "small_pool"])
    assert PG.guard_flag(res, []) == ""
    two = PG.guard_flag(res, ["a", "b"])
    assert f"href='#{PG.GUARD_ANCHOR}'" in two and "2 guardrails" in two and "↓" in two
    assert "riskiest decile, small pool" in two                       # hover: the guardrails in a few words
    one = PG.guard_flag(SimpleNamespace(warning_codes=["small_pool"]), ["a"])
    assert "1 guardrail " in one and "1 guardrails" not in one
    assert "⚠︎" in one                                       # warning sign as text, not as an emoji


def test_stacked_tiles_keep_the_flag_on_the_label_line():
    plain = C.kpi_tiles([C.Tile("Decision", "GO", "", "l", "+20 bp")], render=False)
    assert "srt-tiles stacked" not in plain and "srt-tile-flag" not in plain
    flagged = C.kpi_tiles([C.Tile("Decision", "GO", "", "l", "+20 bp", flag="<a href='#x'>1</a>")],
                          render=False, stacked=True)
    assert "class='srt-tiles stacked'" in flagged
    head = flagged.split("srt-tile-value")[0]
    assert "srt-tile-label" in head and "<span class='srt-tile-flag'><a href='#x'>1</a></span>" in head


def _check_layout(at, res) -> None:
    """Order of the result area: tiles, TRANCHE RISK, charts, guardrails + deal line, Save this deal."""
    rows = _layout(at)

    def first(pred):
        return next(i for i, row in enumerate(rows) if pred(row))

    def last(pred):
        return max(i for i, row in enumerate(rows) if pred(row))

    tiles = first(lambda r: r[0] == "html" and "Minimum coupon for GO" in r[1])
    risk = first(lambda r: r[0] == "html" and ">Tranche risk<" in r[1])
    chart_first = first(lambda r: r[0] == "plotly_chart")
    chart_last = last(lambda r: r[0] == "plotly_chart")
    guard = first(lambda r: r[0] == "html" and f"id='{PG.GUARD_ANCHOR}'" in r[1])
    details = first(lambda r: r[0] == "expander" and r[1].startswith("Guardrail details"))
    deal_line = first(lambda r: r[0] == "html" and "identical inputs cached" in r[1])
    save = first(lambda r: r[0] == "html" and ">Save this deal<" in r[1])
    assert tiles < risk < chart_first <= chart_last < guard < details < deal_line < save, rows
    between = rows[tiles + 1:risk]                                     # nothing left between tiles and TRANCHE RISK
    assert not any("Guardrails (" in r[1] or "identical inputs cached" in r[1] for r in between), between
    guard_html = rows[guard][1]
    assert f"Guardrails ({len(res.warning_codes)})" in guard_html and "srt-guard-line" in guard_html


@needs_dash
@pytest.mark.parametrize("collapse", [False, True])
def test_eaglebank_guardrails_sit_under_the_charts(collapse):
    at = _app(PRICER)
    res = _price_eaglebank(at, collapse=collapse)
    assert "small_pool" in res.warning_codes                          # default pool $150m < $250m
    _check_layout(at, res)
    tiles = _decision_tiles(at)
    n = len(res.warning_codes)
    assert "srt-tiles stacked" in tiles and "srt-tile-flag" in tiles
    assert f"href='#{PG.GUARD_ANCHOR}'" in tiles and f"{n} guardrail" in tiles
    decision = tiles.split(">Decision<")[1].split("srt-tile-value")[0]
    assert "srt-tile-flag" in decision                                # the flag is in the Decision tile
    assert tiles.count("srt-tile-flag") == 1


@needs_dash
def test_eaglebank_result_view_change_keeps_guardrails_under_the_charts():
    at = _app(PRICER, light=True)
    res = _price_eaglebank(at)
    at.radio(key="result_view").set_value("Cash flows").run()
    _clean(at)
    _check_layout(at, res)


@needs_dash
def test_no_flag_and_no_guardrail_block_without_alerts():
    at = _app(PRICER)
    at.radio(key="loss_source").set_value("Manual losses").run()
    at.number_input(key="pool_amount").set_value(300.0).run()       # large pool: no small-pool guardrail
    at.button(key="price_deal").click().run()
    _clean(at)
    res = at.session_state["priced_result"]
    assert res.warning_codes == []
    tiles = _decision_tiles(at)
    assert "srt-tile-flag" not in tiles and "guardrail" not in tiles.lower()
    rows = _layout(at)
    assert not any(f"id='{PG.GUARD_ANCHOR}'" in r[1] for r in rows)
    assert not any(e.label.startswith("Guardrail details") for e in at.expander)
    # the priced-deal line is still there, under the charts and above Save this deal
    kinds = [r[0] for r in rows]
    chart_last = max(i for i, k in enumerate(kinds) if k == "plotly_chart")
    deal_line = next(i for i, r in enumerate(rows) if "identical inputs cached" in r[1])
    save = next(i for i, r in enumerate(rows) if ">Save this deal<" in r[1])
    assert chart_last < deal_line < save


def test_theme_styles_the_flag_and_the_anchor():
    from lib import theme
    css = theme._CSS % {"vars": "", "sans": "", "mono": ""}
    assert ".srt-tiles.stacked .srt-tile-flag" in css and ".srt-tile-flag a" in css
    assert ".srt-guard-line { scroll-margin-top" in css and ".srt-guard-line:target" in css
    assert ".st-key-pricer_risk" in css
    assert not re.search(r"<\s*/?\s*[a-zA-Z]", css)                    # no HTML tag in the CSS (8d rule)


# --------------------------------------------------------------------------------------------
# Sidebar closed when the app opens; Welcome case study with two tiles
# --------------------------------------------------------------------------------------------
def _page_config_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))           # some page files start with a BOM
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "set_page_config"]


def test_sidebar_is_closed_when_the_app_opens():
    """One page config, in main.py, with the sidebar collapsed: no page or helper can reopen it by a second
    set_page_config (checked in a browser on 10/12: navigation, Show me, Back to case study, ?theme=light
    keep it closed; once opened by the user, Light mode, Update data and navigation keep it open)."""
    calls = {path.relative_to(APP).as_posix(): _page_config_calls(path) for path in APP.rglob("*.py")}
    calls = {name: found for name, found in calls.items() if found}
    assert list(calls) == ["main.py"] and len(calls["main.py"]) == 1, calls
    keywords = {k.arg: k.value for k in calls["main.py"][0].keywords}
    assert ast.literal_eval(keywords["initial_sidebar_state"]) == "collapsed"
    assert ast.literal_eval(keywords["layout"]) == "wide"


@needs_dash
@pytest.mark.parametrize("light", [False, True])
def test_case_study_shows_two_bank_tiles_and_the_deal_terms_in_the_text(light):
    from lib import case_study
    at = _app(light=light)                                            # landing tab: Welcome
    bodies = [h.proto.body for h in at.get("html")]
    tiles = [b for b in bodies if "srt-tiles" in b and "Bank A ·" in b]
    assert len(tiles) == 1, tiles
    assert tiles[0].count("class='srt-tile ") == 2 and "Bank B ·" in tiles[0]
    assert "Same deal for both" not in " ".join(bodies)
    assert "grid-template-columns:1.25fr 1.25fr" in tiles[0]           # two equal halves of the width
    p = case_study.pair()
    situation = next(b for b in bodies if "Which deal would you do?" in b)
    assert f"({p['attach']:g}–{p['detach']:g}%, {p['maturity']} years)" in situation
    assert f"${p['pool_amount']:,.0f}m loan pool" in situation
