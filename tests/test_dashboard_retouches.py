"""Retouches du dashboard dense (10/12/2026) : repli du panneau Deal setup du pricer, mini-courbes macro de
l'Overview, panneau Peer position du Bank explorer.

- replier puis deplier le pricer garde TOUTES les saisies (meme mecanisme pricer_inputs / INPUT_KEYS que le
  changement d'onglet) ; Price deal marche panneau replie ; le dernier resultat reste affiche ; l'etat replie
  survit aux changements d'onglet et aux boutons « Show me » du cas pratique ; des saisies invalides
  desactivent Price deal dans la barre repliee ;
- Peer position s'affiche sans SHAP (6 ratios, percentiles, bandes p10-p90), reste sous le SHAP une fois
  charge (le graphique d'historique grandit d'autant) ; un ratio absent des fichiers prepares est retire ;
- les mini-courbes de l'Overview couvrent les 10 dernieres annees des series macro en cache.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import data, explorer, pricer_page as PG  # noqa: E402

pytestmark = pytest.mark.skipif(bool(data.missing_files()), reason="data/dashboard absent")

PRICER = "app_pages/5_SRT_pricer.py"
EDITS = {"pool_amount": 275.0, "attach": 2.0, "detach": 9.0, "required_yield": 11.5, "coupon": 13.25}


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


def _html(at) -> str:
    return " ".join(str(h.proto) for h in at.get("html"))


def _chart(at, key: str):
    return next((c for c in at.get("plotly_chart") if c.proto.id.endswith(key)), None)


def _collapsed(at) -> bool:
    return not any(w.key == "pool_amount" for w in at.number_input)


def _edit_inputs(at):
    """Change inputs of every kind: numbers, slider with callback, multiselect, checkbox, advanced slider."""
    for key, value in EDITS.items():
        if key == "coupon":
            at.checkbox(key="has_coupon").set_value(True).run()
        at.number_input(key=key).set_value(value).run()
    at.slider(key="maturity").set_value(5).run()
    at.slider(key="mix_re").set_value(70).run()                  # callback: the four shares stay at 100
    at.multiselect(key="pool_states").set_value(["TX", "OK"]).run()
    at.slider(key="quality").set_value(0.8).run()                # inside "Advanced assumptions"
    _clean(at)
    return {**EDITS, "has_coupon": True, "maturity": 5, "pool_states": ["TX", "OK"], "quality": 0.8,
            **{f"mix_{f}": at.slider(key=f"mix_{f}").value for f in PG.FAMILIES}}


def _sent(widget):
    """Value Streamlit SENDS to the browser for a widget (AppTest's .value reads the server state, which can
    differ from the screen): without set_value, the browser shows the widget's default instead."""
    assert widget.proto.set_value, f"{widget.key}: the browser would show the widget's default"
    value = widget.proto.value
    return value if isinstance(value, (int, float)) else list(value)


def _values(at, keys) -> dict:
    out = {}
    for key in keys:
        for kind in ("number_input", "slider", "multiselect", "checkbox"):
            widgets = [w for w in getattr(at, kind) if w.key == key]
            if widgets:
                out[key] = widgets[0].value
                break
    return out


# ---------------------------------------------------------------- pricer: hide / show the deal setup
def test_hiding_and_showing_the_setup_keeps_every_input():
    at = _app(PRICER)
    assert not at.session_state.get(PG.COLLAPSED, False) and not _collapsed(at)     # open by default
    expected = _edit_inputs(at)
    assert sum(expected[f"mix_{f}"] for f in PG.FAMILIES) == 100 and expected["mix_re"] == 70
    at.button(key="pricer_collapse").click().run()
    _clean(at)
    assert at.session_state[PG.COLLAPSED] is True and _collapsed(at)
    recap = _html(at)
    assert "$275m" in recap and "TX, OK" in recap and "2–9%" in recap and "5 years" in recap
    assert "coupon 13.25%" in recap and "RE 70%" in recap
    at.button(key="pricer_expand").click().run()
    _clean(at)
    assert not _collapsed(at)
    assert _values(at, expected) == expected
    assert at.selectbox(key="bank_cert").value == 21074
    for key in ("pool_amount", "attach", "detach", "required_yield", "coupon"):     # what the screen shows
        assert _sent(at.number_input(key=key)) == pytest.approx(EDITS[key])
    assert _sent(at.slider(key="mix_re")) == [70]


def test_hidden_state_and_inputs_survive_a_tab_change():
    at = _app(PRICER)
    expected = _edit_inputs(at)
    at.button(key="pricer_collapse").click().run()
    at.switch_page("app_pages/1_Overview.py").run()
    at.switch_page("app_pages/4_Features.py").run()
    at.switch_page(PRICER).run()
    _clean(at)
    assert _collapsed(at) and "$275m" in _html(at)               # still hidden, same deal
    at.button(key="pricer_expand").click().run()
    _clean(at)
    assert _values(at, expected) == expected


def test_price_deal_works_while_hidden_and_the_result_stays():
    at = _app(PRICER)
    at.number_input(key="pool_amount").set_value(300.0).run()
    open_deal = PG.deal_from_inputs({k: at.session_state[k] for k in PG.INPUT_KEYS if k in at.session_state},
                                    PG.pricing.bank_prediction(21074))
    at.button(key="pricer_collapse").click().run()
    assert "priced_result" not in at.session_state and "Ready to price" in _html(at)
    assert not at.button(key="price_deal").disabled
    at.button(key="price_deal").click().run()
    _clean(at)
    res = at.session_state["priced_result"]
    assert res.deal == open_deal and res.deal.pool_notional == 300e6     # hidden bar prices the panel's deal
    assert "Fair coupon" in _html(at) and len(at.get("plotly_chart")) == 3
    assert not any("Inputs changed" in w.value for w in at.warning)
    at.radio(key="result_view").set_value("Cash flows").run()          # result views work full width
    _clean(at)
    at.button(key="pricer_expand").click().run()
    _clean(at)
    assert at.session_state["priced_result"] is res                    # the last result is still shown
    assert not any("Inputs changed" in w.value for w in at.warning)


def test_result_priced_with_the_panel_open_stays_when_hidden():
    at = _app(PRICER)
    at.radio(key="loss_source").set_value("Manual losses").run()
    at.button(key="price_deal").click().run()
    res = at.session_state["priced_result"]
    at.button(key="pricer_collapse").click().run()
    _clean(at)
    assert at.session_state["priced_result"] is res and "Fair coupon only" in _html(at)
    assert "Manual losses" in _html(at)
    assert not any("Inputs changed" in w.value for w in at.warning)


def test_invalid_inputs_disable_price_deal_in_the_hidden_bar():
    at = _app(PRICER)
    at.number_input(key="attach").set_value(12.0).run()              # attach above detach (10%)
    at.button(key="pricer_collapse").click().run()
    _clean(at)
    assert at.button(key="price_deal").disabled
    assert "Cannot price these inputs" in _html(at) and "Detachment must be above attachment" in _html(at)


def test_case_study_show_me_keeps_the_hidden_layout():
    from lib import case_study as CS
    at = _app(PRICER)
    at.button(key="pricer_collapse").click().run()
    at.switch_page("app_pages/0_Case_study.py").run()
    _clean(at)
    at.button(key="case_show_3a").click().run()
    _clean(at)
    assert _collapsed(at)                                             # the choice survives st.switch_page
    p = CS.pair()
    res = at.session_state["priced_result"]
    assert res.deal == CS.deal(p, "a") and res.verdict == "NO-GO"
    assert f"CERT {p['bank_a']}" in _html(at)
    assert not any("Inputs changed" in w.value for w in at.warning)   # bar deal = case-study deal
    # AppTest reruns the page it last switched to (the case study), not the one opened by st.switch_page.
    at.switch_page(PRICER)
    at.button(key="pricer_expand").click().run()
    _clean(at)
    assert at.selectbox(key="bank_cert").value == p["bank_a"]
    assert at.number_input(key="coupon").value == p["coupon_a"]
    # Regression (found in the browser): values written by "Show me" while the panel was hidden must reach
    # the screen when it reopens, not only the server state.
    assert at.selectbox(key="bank_cert").proto.set_value
    assert _sent(at.number_input(key="pool_amount")) == p["pool_amount"]
    assert _sent(at.number_input(key="coupon")) == p["coupon_a"]
    assert _sent(at.slider(key="mix_re")) == [p["mix"]["re"]]
    assert not any("Inputs changed" in w.value for w in at.warning)


def test_hide_toggle_renders_in_light_mode():
    at = _app(PRICER, light=True)
    at.button(key="pricer_collapse").click().run()
    _clean(at)
    assert _collapsed(at) and at.button(key="pricer_expand").label == "Show deal setup"
    assert at.button(key="price_deal").label == "Price deal"


# ---------------------------------------------------------------- bank explorer: peer position
def test_peer_position_is_shown_without_shap():
    at = _app("app_pages/2_Bank_explorer.py")
    assert at.selectbox(key="explorer_cert").value == 628
    text = _html(at)
    assert "srt-peer" in text and text.count("<tr title") == 6
    assert _chart(at, "explorer_shap") is None                       # SHAP not loaded
    spec = json.loads(_chart(at, "explorer_history").proto.spec)
    assert spec["layout"]["height"] == explorer.HISTORY_HEIGHT


def test_peer_position_stays_under_the_shap_chart():
    at = _app("app_pages/2_Bank_explorer.py")
    at.button(key="explorer_explain").click().run()
    _clean(at)
    assert _chart(at, "explorer_shap") is not None and "srt-peer" in _html(at)
    spec = json.loads(_chart(at, "explorer_history").proto.spec)
    assert spec["layout"]["height"] == explorer.HISTORY_HEIGHT + explorer.PEER_PANEL_HEIGHT


def test_peer_rows_match_the_prepared_files():
    b = data.banks_latest()
    jpm = b[b.CERT.eq(628)].iloc[0]
    peer = explorer.peer_rows(628, jpm.REPDTE, jpm.group)
    rows = {r.label: r for r in peer["rows"]}
    assert list(rows) == ["Net charge-offs, last 4Q", "NPL / loans", "Equity / assets", "Loan growth, 1 year",
                          "CRE share of loans", "Forecast loss, next 4Q"]
    assert rows["NPL / loans"].value == pytest.approx(jpm.npl_ratio)
    assert rows["Forecast loss, next 4Q"].value == pytest.approx(jpm.loss_total)
    peers = b[b.group.eq(jpm.group) & b.in_total.fillna(False).astype(bool) & b.CERT.ne(628)]
    assert peer["n_peers"] == len(peers)
    assert rows["Equity / assets"].median == pytest.approx(peers.equity_ratio.median())
    for r in rows.values():
        assert 0 <= r.percentile <= 100 and r.p10 <= r.median <= r.p90
    assert explorer.peer_rows(628, "2008-06-30", "top100") is None   # old report: no peer view


def test_a_ratio_missing_from_the_prepared_files_is_removed(monkeypatch, tmp_path):
    """Without explorer_features.parquet: loan growth disappears, CRE share falls back to the real-estate
    share and trailing-year charge-offs to the latest quarter, all from banks_latest (never data/processed)."""
    shutil.copy(data.DASH / "banks_latest.parquet", tmp_path / "banks_latest.parquet")
    monkeypatch.setattr(data, "DASH", tmp_path)
    b = data.banks_latest()
    jpm = b[b.CERT.eq(628)].iloc[0]
    labels = [r.label for r in explorer.peer_rows(628, jpm.REPDTE, jpm.group)["rows"]]
    assert labels == ["Net charge-offs, last quarter", "NPL / loans", "Equity / assets",
                      "Real-estate share of loans", "Forecast loss, next 4Q"]


def test_peer_position_html_in_both_modes():
    from lib import charts as C
    row = C.PeerRow("NPL / loans", 5.0, 97.0, 0.1, 0.5, 1.2)
    html = C.peer_position([row], render=False)
    assert "srt-peer-dot pinned" in html and "extreme" in html       # far outside the band: pinned at the edge
    inside = C.peer_position([C.PeerRow("NPL / loans", 0.6, 55.0, 0.1, 0.5, 1.2)], render=False)
    assert "pinned" not in inside and "extreme" not in inside


# ---------------------------------------------------------------- overview: macro sparklines
def test_overview_macro_sparklines():
    at = _app("app_pages/1_Overview.py")
    chart = _chart(at, "overview_sparks")
    assert chart is not None
    spec = json.loads(chart.proto.spec)
    lines = [t for t in spec["data"] if t.get("mode") == "lines"]
    assert len(lines) == 6                                            # 5 FRED series + 10y-2y spread
    labels = " ".join(a["text"] for a in spec["layout"]["annotations"])
    for name in ("UNEMPLOYMENT", "FED FUNDS", "HOUSE PRICES", "2-YEAR TREASURY", "10-YEAR TREASURY", "SPREAD"):
        assert name in labels
    macro = data.macro()
    last = macro.date.max()
    first = min(pd.Timestamp(x) for t in lines for x in t["x"])
    assert first >= last - pd.DateOffset(years=10) and first <= last - pd.DateOffset(years=9)
    assert "Macro trends" in _html(at)
