"""Tests legers du dashboard (brique 8a).

1. les fichiers de data/dashboard/ se construisent (dans un dossier temporaire) et sont petits ;
2. chaque page s'execute sans erreur (AppTest de Streamlit, comme un vrai navigateur sans affichage) ;
3. le theme existe en sombre et en clair (memes jetons, gabarits Plotly) et chaque type de graphique
   se construit dans les deux modes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

PAGES = ["app_pages/0_Welcome.py", "app_pages/1_Overview.py", "app_pages/2_Bank_explorer.py",
         "app_pages/3_Model_performance.py", "app_pages/4_Features.py", "app_pages/5_SRT_pricer.py",
         "app_pages/6_Data_and_method.py"]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dashboard")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dashboard_data.py"), "--out", str(out)],
                          check=False, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return out


@pytest.mark.full_data
def test_dashboard_files_build(built):
    from lib import data
    for name in data.REQUIRED:
        assert (built / name).exists(), name
    total = sum(p.stat().st_size for p in built.iterdir())
    assert total < 10 * 1024 ** 2                       # petits fichiers : moins de 10 Mo en tout
    meta = json.loads((built / "meta.json").read_text(encoding="utf-8"))
    for k in ("fdic", "fred", "model", "panel", "built_at"):
        assert k in meta
    g = pd.read_parquet(built / "group_forecast.parquet").set_index("group")
    assert set(g.index) == {"top100", "hors_top100", "toutes"}
    assert 0 < g.loc["toutes", "forecast"] < 5        # % annualise plausible
    b = pd.read_parquet(built / "banks_latest.parquet")
    assert b["CERT"].is_unique and len(b) > 3000
    assert {"loss_total", "loss_re", "loss_ci", "loss_con", "loss_other", "NAME", "STALP"} <= set(b.columns)
    h = pd.read_parquet(built / "losses_history.parquet")
    assert h["date"].min() <= pd.Timestamp("1985-03-31")
    s = pd.read_parquet(built / "state_forecast.parquet")
    assert s[s.scope != "top100"].groupby("scope")["STALP"].nunique().min() >= 50
    valid_top = b[b.in_total.fillna(False) & b.LNLSGR.gt(0) & b.loss_total.notna() & b.group.eq("top100")]
    assert s[s.scope == "top100"].n_banks.sum() == len(valid_top)
    assert not (built / "example_deal_paths.parquet").exists()          # page Style preview retiree (8d)
    hist = pd.read_parquet(built / "explorer_bank_history.parquet")
    assert set(hist["CERT"]) <= set(b["CERT"]) and not hist.duplicated(["CERT", "REPDTE"]).any()
    feats = pd.read_parquet(built / "explorer_features.parquet")
    assert len(feats) == len(b) and feats["REPDTE"].nunique() == 1


def test_theme_dark_and_light():
    from lib import charts, theme
    assert set(theme.TOKENS) == {"dark", "light"}
    assert set(theme.TOKENS["dark"]) == set(theme.TOKENS["light"])
    assert theme.TOKENS["dark"]["bg"] == "#0b0d10" and theme.TOKENS["dark"]["amber"] == "#f2a541"
    import plotly.io as pio
    assert "srt_dark" in pio.templates and "srt_light" in pio.templates
    for fam in ("re", "ci", "con", "other"):                       # couleurs fixes par type de pret
        assert theme.family_color(fam, "dark") == theme.TOKENS["dark"][theme.FAMILY_COLOR_KEY[fam]]
    for mode in ("dark", "light"):
        assert theme.FAMILY_COLOR_KEY["ci"] == "terracotta"
        assert theme.family_color("ci", mode) not in (theme.TOKENS[mode]["amber"], theme.TOKENS[mode]["red"])
    assert charts._spread_labels([1.0, 1.01], 0.5)[1] - charts._spread_labels([1.0, 1.01], 0.5)[0] >= 0.5


@pytest.mark.parametrize("m", ["dark", "light"])
def test_every_chart_builds(m):
    from lib import charts as C
    df = pd.DataFrame({"date": pd.date_range("1985-01-01", periods=80, freq="QS"),
                       "a": np.linspace(0.5, 2, 80), "b": np.linspace(1, 0.4, 80)})
    figs = [
        C.line_chart(df, "date", [C.Series("a", "A", emphasis=True), C.Series("b", "B", "gray", dash="dash")],
                     title="t", subtitle="s", source="x", crises=True, m=m),
        C.bar_chart(["x", "y"], [1.0, 2.0], title="t", highlight="y", m=m),
        C.bar_chart(["x", "y"], {"A": [1, 2], "B": [2, 1]}, orientation="h", m=m),
        C.histogram_with_markers(np.r_[np.random.default_rng(0).uniform(0, 1, 500), np.ones(20)],
                                 markers=[C.Marker(0.3, "EL", "accent")], wipeout_at=1.0, m=m),
        C.heatmap(pd.DataFrame([[1, 2], [3, 4]], index=["r1", "r2"], columns=["c1", "c2"]), m=m),
        C.heatmap(pd.DataFrame([[-1, 2], [3, -4]]), diverging=True, m=m),
        C.choropleth_us(pd.DataFrame({"st": ["NY", "TX", "CA"], "v": [0.2, 0.5, 0.3]}), "st", "v", m=m),
    ]
    for f in figs:
        assert f.layout.template.layout.paper_bgcolor == "rgba(0,0,0,0)"
        assert f.to_json()                                   # serialisable (ce que Streamlit envoie)
    html = C.kpi_tiles([C.Tile("Label", "1.23", "%", "xl", tone="accent")], render=False)
    assert "srt-tile xl accent" in html


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("light", [False, True])
def test_pages_run(page, light):
    from lib import data
    from streamlit.testing.v1 import AppTest
    if data.missing_files():
        pytest.skip("data/dashboard absent : lancer scripts/build_dashboard_data.py")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=60)
    at.session_state["light_mode"] = light
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def _assert_clean(at):
    assert not at.exception, [e.message for e in at.exception]


def _pricer_app(*, manual=False, light=False):
    from lib import data
    from streamlit.testing.v1 import AppTest
    if data.missing_files():
        pytest.skip("data/dashboard absent : lancer scripts/build_dashboard_data.py")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=60)
    at.session_state["light_mode"] = light
    at.run()                                   # landing tab: Welcome (video + guided case study)
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    _assert_clean(at)
    if manual:
        at.radio(key="loss_source").set_value("Manual losses").run()
        _assert_clean(at)
    return at


def test_pricer_prices_fdic_example_with_optional_tail_off():
    at = _pricer_app()
    assert at.selectbox(key="bank_cert").value == 21074
    assert at.select_slider(key="n_sims").value == 50_000
    assert at.checkbox(key="tail_enabled").value is False
    assert at.number_input(key="loss_re").value >= 0
    assert not at.button(key="price_deal").disabled
    at.button(key="price_deal").click().run()
    _assert_clean(at)
    result = at.session_state["priced_result"]
    assert result.deal.cert == 21074 and result.bank["risk_rank"] is not None
    assert result.tail_enabled is False and result.tail_coupon > 0
    assert result.verdict == "Fair coupon only"
    assert result.margin_bp is None and result.go is None
    assert any("Fair coupon only" in str(item.proto) for item in at.get("html"))


def test_pricer_manual_coupon_switches_verdict_and_margin_in_light_mode():
    at = _pricer_app(manual=True, light=True)
    at.button(key="price_deal").click().run()
    _assert_clean(at)
    assert at.session_state["priced_result"].verdict == "Fair coupon only"
    assert at.session_state["priced_result"].deal.cert is None
    at.checkbox(key="has_coupon").set_value(True).run()
    at.number_input(key="coupon").set_value(50.0).run()
    at.button(key="price_deal").click().run()
    _assert_clean(at)
    result = at.session_state["priced_result"]
    assert result.verdict == "GO" and result.margin_bp > 0
    assert result.margin_bp == pytest.approx((0.5 - result.fair_coupon) * 10_000)
    at.number_input(key="coupon").set_value(0.0).run()
    at.button(key="price_deal").click().run()
    _assert_clean(at)
    assert at.session_state["priced_result"].verdict == "NO-GO"
    assert at.session_state["priced_result"].margin_bp < 0


def test_pricer_allocation_callbacks_keep_100_and_reject_invalid_tranche():
    at = _pricer_app(manual=True)
    for family in ("re", "ci", "con", "other"):
        at.slider(key=f"mix_{family}").set_value(100).run()
        _assert_clean(at)
        values = {f: at.slider(key=f"mix_{f}").value for f in ("re", "ci", "con", "other")}
        assert values[family] == 100 and sum(values.values()) == 100
    at.slider(key="mix_re").set_value(33).run()
    assert sum(at.slider(key=f"mix_{f}").value for f in ("re", "ci", "con", "other")) == 100
    at.number_input(key="attach").set_value(10.0).run()
    _assert_clean(at)
    assert at.button(key="price_deal").disabled
    assert any("Detachment must be above attachment" in item.value for item in at.error)


def test_pricer_cashflows_sensitivities_and_crises_render():
    at = _pricer_app(manual=True)
    at.button(key="price_deal").click().run()
    _assert_clean(at)
    expected = at.session_state["priced_result"].fair_coupon
    for view in ("Cash flows", "Sensitivities", "Copulas & crises"):
        at.radio(key="result_view").set_value(view).run()
        _assert_clean(at)
        assert at.session_state["priced_result"].fair_coupon == expected
        assert len(at.get("plotly_chart")) > 0
    at.checkbox(key="replay_lead").set_value(True).run()
    _assert_clean(at)
    assert any("against its peers today" in c.value for c in at.caption)
    at.checkbox(key="replay_segment").set_value(True).run()
    _assert_clean(at)
    assert any("the same for every bank" in c.value for c in at.caption)


def test_pricer_comparison_survives_edits_and_preserves_last_price():
    at = _pricer_app(manual=True)
    at.button(key="price_deal").click().run()
    at.button(key="add_comparison").click().run()
    _assert_clean(at)
    first = at.session_state["priced_result"]
    assert len(at.session_state["compared_deals"]) == 1
    at.number_input(key="pool_amount").set_value(250.0).run()
    _assert_clean(at)
    assert at.session_state["priced_result"].deal.pool_notional == first.deal.pool_notional == 150e6
    assert any("last priced deal" in item.value for item in at.warning)
    assert len(at.session_state["compared_deals"]) == 1
    at.button(key="price_deal").click().run()
    at.button(key="add_comparison").click().run()
    _assert_clean(at)
    assert at.session_state["priced_result"].deal.pool_notional == 250e6
    assert len(at.session_state["compared_deals"]) == 2
    at.radio(key="result_view").set_value("Cash flows").run()
    assert len(at.session_state["compared_deals"]) == 2
    at.button(key="add_comparison").click().run()
    assert len(at.session_state["compared_deals"]) == 2  # identical snapshot is not duplicated


def test_pricer_forecasts_and_overrides_survive_page_navigation():
    at = _pricer_app()
    original_forecast = at.number_input(key="loss_re").value
    at.switch_page("app_pages/1_Overview.py").run()
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    _assert_clean(at)
    assert at.selectbox(key="bank_cert").value == 21074
    assert at.number_input(key="loss_re").value == original_forecast
    assert at.checkbox(key="override_losses").value is False
    at.checkbox(key="override_losses").set_value(True).run()
    at.number_input(key="loss_re").set_value(0.123).run()
    at.button(key="price_deal").click().run()
    result = at.session_state["priced_result"]
    at.switch_page("app_pages/6_Data_and_method.py").run()
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    _assert_clean(at)
    assert at.checkbox(key="override_losses").value is True
    assert at.number_input(key="loss_re").value == 0.123
    assert at.session_state["priced_result"].fair_coupon == result.fair_coupon
    assert at.session_state["priced_result"].deal.el_year1["re"] == pytest.approx(0.00123)


@pytest.mark.full_data
def test_state_map_defaults_to_bank_median_and_keeps_weighted_option(built, monkeypatch):
    from lib import data
    banks = pd.read_parquet(built / "banks_latest.parquet")
    states = pd.read_parquet(built / "state_forecast.parquet")
    monkeypatch.setattr(data, "table", lambda name: states.copy())
    median = data.state_forecast("toutes").set_index("STALP")
    weighted = data.state_forecast("toutes", "weighted").set_index("STALP")
    valid = banks[banks.in_total.fillna(False) & banks.LNLSGR.gt(0) & banks.loss_total.notna()]
    expected_median = valid.groupby("STALP").loss_total.median()
    expected_weighted = valid.assign(numerator=valid.loss_total * valid.LNLSGR).groupby("STALP")
    expected_weighted = expected_weighted.numerator.sum() / expected_weighted.LNLSGR.sum()
    assert np.allclose(median.forecast, expected_median.reindex(median.index))
    assert np.allclose(weighted.forecast, expected_weighted.reindex(weighted.index))
    assert (weighted.forecast - median.forecast).abs().max() > 0.1
    with pytest.raises(ValueError, match="aggregation"):
        data.state_forecast(aggregation="unsupported")
