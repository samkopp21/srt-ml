"""Brique 8e : cas pratique guide (onglet Case study, onglet d'accueil du dashboard).

- la paire retenue (app/case_study.yaml) raconte bien l'histoire : A dans le decile le plus risque,
  risquee sur l'annee (SHAP sur des variables annuelles), NO-GO a son coupon propose ; B GO ; A paie plus ;
  coupons entre 10 et 16 % ; rejeu 2007-2011 (a partir de la prevision de chaque banque) nettement pire
  pour A ; A GO au coupon renegocie ; explications SHAP dans le bon sens ;
- l'onglet s'execute (sombre et clair) et c'est l'onglet d'accueil ;
- chaque bouton « Show me » ouvre la bonne page avec les bons reglages (rien a taper), avec le bandeau
  « Case study · step N of 6 » et un retour au cas pratique ; le pricer pre-rempli donne NO-GO pour A et GO
  pour B, avec EXACTEMENT le deal du cas pratique (pas d'avertissement « Inputs changed ») ;
- si une banque disparait des donnees (apres une mise a jour), l'onglet affiche un message, pas une erreur.
La version en ligne (deploy/) est testee dans tests/test_dashboard_online.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import case_study as CS  # noqa: E402
from lib import data, pricer_page as PG  # noqa: E402

pytestmark = pytest.mark.skipif(bool(data.missing_files()), reason="data/dashboard absent")


def _app(light: bool = False):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=180)
    at.session_state["light_mode"] = light
    return at.run()


def _clean(at):
    assert not at.exception, [e.message for e in at.exception]


def _html(at) -> str:
    return " ".join(str(h.proto) for h in at.get("html"))


@pytest.fixture(scope="module")
def facts():
    return CS.facts()


def test_selected_pair_is_a_valid_deal_structure():
    cfg = CS.config()
    p = CS.pair(cfg)
    assert {q["id"] for q in cfg["pairs"]} >= {1, 2, 3}                    # trois paires candidates
    assert sum(p["mix"].values()) == 100 and set(p["mix"]) == {"re", "ci", "con", "other"}
    assert p["required_yield"] == 10.0 and 4 <= p["maturity"] <= 6 and p["attach"] < p["detach"]
    assert 10 <= p["coupon_b"] < p["coupon_a"] <= 16
    assert (ROOT / "docs" / "case_study.md").exists()


def test_the_pair_tells_the_story(facts):
    assert CS.story_holds(facts) == []
    a, b = facts["a"], facts["b"]
    assert a["top_decile"] and a["risk_rank"] <= a["n_group"] / 10
    assert b["risk_percentile"] <= 0.15                                     # parmi les plus sures
    assert a["warnings"] == ["top_decile"] and b["warnings"] == []          # aucun autre garde-fou
    assert a["coupon"] < a["fair_coupon"] and b["coupon"] > b["fair_coupon"]
    assert -250 <= a["margin_bp"] <= -75 and 25 <= b["margin_bp"] <= 100   # net, pas caricatural
    assert a["gfc_tranche_loss"] > b["gfc_tranche_loss"] + 0.25
    assert len(a["drivers"]) == 3 and all(d["contribution"] > 0 for d in a["drivers"])
    assert len(b["drivers"]) == 3 and all(d["contribution"] < 0 for d in b["drivers"])
    features = yaml.safe_load((ROOT / "config" / "features.yaml").read_text(encoding="utf-8"))["features"]
    assert {features[d["feature"]]["group"] for d in a["drivers"]} <= {
        "qualite", "pertes_passees", "capital", "rentabilite", "croissance"}  # variables bancaires parlantes
    # A risquee sur l'ANNEE (decision 10/12) : la plus forte contribution et 2 des 3 sur des variables annuelles
    assert CS.annual_drivers(a["drivers"]) and a["drivers"][0]["feature"] in CS.ANNUAL_VARS
    # rejeu par banque (defaut du pricer) : il part de la prevision de chaque banque
    assert a["relative_risk"] > 1 > b["relative_risk"]
    assert a["gfc_tranche_loss"] - b["gfc_tranche_loss"] > a["gfc_segment_tranche_loss"] - b["gfc_segment_tranche_loss"]
    n = facts["negotiation"]
    assert n["verdict"] == "GO" and 0 <= n["margin_bp"] < 25 and n["coupon"] == CS.negotiated_coupon(a["fair_coupon"]) / 100
    assert facts["further"]["quality"]["verdict"] == "GO"                   # pool selectionne : A devient GO
    assert facts["further"]["student"]["fair_coupon"] < a["fair_coupon"]    # premiere perte : coupon plus bas
    assert facts["further"]["yield"]["fair_coupon"] > a["fair_coupon"]


def test_negotiated_coupon_rounds_up_to_a_quarter_point():
    assert CS.negotiated_coupon(0.151631) == 15.25
    assert CS.negotiated_coupon(0.1525) == 15.25
    assert CS.negotiated_coupon(0.15001) == 15.25


def test_default_inputs_match_a_fresh_pricer_page():
    at = _app()
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    _clean(at)
    defaults = PG.default_inputs()
    for key, value in defaults.items():
        if key != "manual_group":                               # only shown with manual losses
            assert at.session_state[key] == value, key
    at.radio(key="loss_source").set_value("Manual losses").run()
    assert at.selectbox(key="manual_group").value == defaults["manual_group"]


@pytest.mark.parametrize("light", [False, True])
def test_case_study_is_the_landing_tab_and_runs(light, facts):
    at = _app(light)
    _clean(at)
    text = _html(at)
    assert "Which deal would you do?" in text and CS.CONCLUSION in text
    for n in range(1, 7):
        assert f"Step {n} · " in text
    assert facts["a"]["name"] in text and facts["b"]["name"] in text
    keys = {b.key for b in at.button}
    assert {"case_show_1", "case_show_2a", "case_show_2b", "case_show_3a", "case_show_3b", "case_show_4a",
            "case_show_4b", "case_show_5", "case_show_6"} <= keys
    assert {"case_try_student", "case_try_yield", "case_try_quality"} <= keys
    assert "Go further (optional)" in [e.label for e in at.expander]
    assert "case_study_back" not in keys                                     # pas de bandeau ici
    assert at.session_state[CS.STATE] is None


def _open(key):
    at = _app()
    at.button(key=key).click().run()
    _clean(at)
    assert [b.key for b in at.button if b.key == "case_study_back"] == ["case_study_back"]
    return at


def test_step_1_opens_the_overview():
    at = _open("case_show_1")
    assert at.selectbox(key="overview_group").value == "hors_top100"
    assert at.session_state[CS.STATE]["step"] == 1 and at.session_state[CS.STATE]["page"] == "Overview"
    assert "step 1 of 6" in _html(at)


@pytest.mark.parametrize("side", ["a", "b"])
def test_step_2_opens_the_bank_explorer_with_its_shap_chart(side, facts):
    at = _open(f"case_show_2{side}")
    assert at.selectbox(key="explorer_cert").value == facts[side]["cert"]
    assert at.selectbox(key="explorer_shap_target").value == "total"
    assert any("Contributions to raw LightGBM" in c.proto.spec for c in at.get("plotly_chart"))
    assert any(e.label.startswith("Explain this production forecast") for e in at.expander)


@pytest.mark.parametrize("side, verdict, view", [("a", "NO-GO", "Distributions"), ("b", "GO", "Distributions"),
                                                 ("a", "NO-GO", "Copulas & crises"), ("b", "GO", "Copulas & crises")])
def test_steps_3_and_4_prefill_the_pricer(side, verdict, view, facts):
    at = _open(f"case_show_{3 if view == 'Distributions' else 4}{side}")
    p = facts["pair"]
    assert at.selectbox(key="bank_cert").value == p[f"bank_{side}"]
    assert at.number_input(key="coupon").value == p[f"coupon_{side}"] and at.checkbox(key="has_coupon").value
    assert at.number_input(key="pool_amount").value == p["pool_amount"]
    assert at.number_input(key="detach").value == p["detach"] and at.slider(key="maturity").value == p["maturity"]
    assert {f: at.slider(key=f"mix_{f}").value for f in CS.FAMILIES} == p["mix"]
    assert at.checkbox(key="override_losses").value is False                 # previsions du modele
    res = at.session_state["priced_result"]
    assert res.verdict == verdict and res.deal == CS.deal(p, side)
    assert res.fair_coupon == pytest.approx(facts[side]["fair_coupon"])
    assert not any("Inputs changed" in w.value for w in at.warning)          # deal de la page = deal du cas
    assert at.radio(key="result_view").value == view
    names = [r["Deal"] for r in at.session_state["compared_deals"]]
    assert names[:2] == ["Case study · A", "Case study · B"]
    text = _html(at)
    assert "Case study · A" in text and "GFC 2007–11 replay · tranche loss" in text
    if view == "Copulas & crises":
        assert len(at.get("plotly_chart")) >= 2                              # copules + rejeu des crises


def test_step_5_reprices_deal_a_at_the_negotiated_coupon(facts):
    at = _open("case_show_5")
    new = facts["negotiation"]["coupon"]
    assert at.number_input(key="coupon").value == facts["negotiation"]["coupon_pct"]
    res = at.session_state["priced_result"]
    assert res.verdict == "GO" and res.deal.cert == facts["a"]["cert"] and res.deal.coupon == pytest.approx(new)
    assert [r["Deal"] for r in at.session_state["compared_deals"]][:3] == [
        "Case study · A", "Case study · B", "Case study · A renegotiated"]
    assert not any("Inputs changed" in w.value for w in at.warning)


def test_step_6_shows_the_early_warning_first(facts):
    at = _open("case_show_6")
    assert at.selectbox(key="performance_period").value == "crise 2007-10"
    text = _html(at)
    assert text.index("Future failures in riskiest decile") < text.index("Retained · dollar RMSE")
    assert f"{facts['alerts']['share']:.0%}" in text


@pytest.mark.parametrize("variant, key, value", [("student", "copula", "student"), ("yield", "required_yield", 12.0),
                                                 ("quality", "quality", 0.5)])
def test_go_further_opens_the_pricer_with_one_setting_changed(variant, key, value, facts):
    at = _open(f"case_try_{variant}")
    assert at.session_state[key] == value
    res = at.session_state["priced_result"]
    assert res.fair_coupon == pytest.approx(facts["further"][variant]["fair_coupon"])
    assert not any("Inputs changed" in w.value for w in at.warning)


def test_light_mode_survives_the_show_me_buttons():
    """st.switch_page resets the widget state of the Light mode toggle: theme.mode() restores it."""
    from lib import theme
    at = _app(light=True)
    at.button(key="case_show_3a").click().run()
    _clean(at)
    assert at.session_state[theme.MODE_KEY] is True and at.session_state[theme.SAVED_KEY] is True
    at.button(key="case_study_back").click().run()
    _clean(at)
    assert at.session_state[theme.MODE_KEY] is True


def test_back_to_case_study_and_banner_only_on_the_opened_tab():
    at = _open("case_show_3a")
    at.switch_page("app_pages/1_Overview.py").run()                          # autre onglet : pas de bandeau
    _clean(at)
    assert "case_study_back" not in {b.key for b in at.button}
    at.switch_page("app_pages/5_SRT_pricer.py").run()
    at.button(key="case_study_back").click().run()
    _clean(at)
    assert "Which deal would you do?" in _html(at) and at.session_state[CS.STATE] is None
    assert "case_study_back" not in {b.key for b in at.button}


def test_own_compared_deals_are_kept():
    at = _open("case_show_3a")
    own = {"Deal": None, "Bank / CERT": "my deal"}
    at.session_state["compared_deals"] = [*at.session_state["compared_deals"], own]
    at.switch_page("app_pages/0_Case_study.py").run()
    at.button(key="case_show_3b").click().run()
    _clean(at)
    rows = at.session_state["compared_deals"]
    assert [r.get("Deal") for r in rows] == ["Case study · A", "Case study · B", None]


def test_missing_bank_gives_a_message_not_an_error(tmp_path, monkeypatch):
    cfg = CS.config()
    broken = {"selected": 1, "pairs": [{**CS.pair(cfg), "id": 1, "bank_a": 99999999}]}
    path = tmp_path / "case_study.yaml"
    path.write_text(yaml.safe_dump(broken), encoding="utf-8")
    monkeypatch.setattr(CS, "CONFIG_FILE", path)
    at = _app()
    _clean(at)
    assert "The case study is unavailable" in _html(at) and "99999999" in _html(at)
