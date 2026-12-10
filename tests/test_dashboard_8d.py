"""Brique 8d : finitions du dashboard et preparation de la mise en ligne.

- la lecture rapide des previsions (banks_latest.parquet) rend EXACTEMENT production.predict_bank ;
- le pricer du dashboard donne le meme prix que le moteur seul, et predict_bank est restaure apres ;
- en ligne, une banque disparue renvoie un message clair (pas de panel) ;
- chaque saisie de l'appli a une bulle d'aide ; la page Style preview n'existe plus ;
- couleurs SHAP fixes (ambre = augmente la perte prevue, bleu acier = la diminue) et decomposition
  |SHAP| = poussee vers le haut + poussee vers le bas ;
- etapes du bouton Update data ; requirements.txt conforme a uv.lock.
"""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

from lib import charts as C  # noqa: E402
from lib import data, pricer_page, pricing, sidebar, update  # noqa: E402

WIDGETS = {"selectbox", "radio", "slider", "select_slider", "checkbox", "toggle", "text_input", "number_input",
           "multiselect", "segmented_control", "button", "download_button"}


def test_share_columns_match_production():
    from srt_ml import families
    assert pricing.SHARE_COLUMNS == families.SHARE_COLUMNS


@pytest.mark.full_data
def test_fast_bank_lookup_is_identical_to_predict_bank():
    from srt_ml import production
    if data.missing_files() or data.snapshots_stale():
        pytest.skip("data/dashboard absent ou perime : lancer scripts/build_dashboard_data.py")
    b = data.banks_latest()
    sample = [628, 21074, 9396]
    sample += b.loc[b["group"].eq("top100"), "CERT"].head(3).astype(int).tolist()
    sample += b.loc[~b["in_total"].fillna(False).astype(bool), "CERT"].head(3).astype(int).tolist()
    sample += b["CERT"].sample(10, random_state=8).astype(int).tolist()
    for cert in sample:
        assert pricing.bank_prediction(cert) == production.predict_bank(cert), cert


@pytest.mark.full_data
def test_dashboard_pricing_equals_engine_and_restores_predict_bank():
    from srt_ml import pricer as PX
    from srt_ml import production
    if data.missing_files() or data.snapshots_stale():
        pytest.skip("data/dashboard absent ou perime")
    original = production.predict_bank
    deal = PX.Deal(cert=21074, pool_notional=150e6, shares={"re": 0.6, "ci": 0.3, "con": 0.1},
                   attach=0.0, detach=0.10, maturity=4, n_sims=4_000, seed=3)
    pricing._price.clear()
    fast = pricing.price(deal)
    assert production.predict_bank is original
    ref = PX.price_deal(deal, sensitivities=False, replays=False)
    assert fast.fair_coupon == ref.fair_coupon and fast.warning_codes == ref.warning_codes
    assert fast.bank == ref.bank


def test_former_bank_online_has_a_clear_message(monkeypatch):
    index = data.bank_index()
    former = int(index.loc[~index["in_latest"], "CERT"].iloc[0])
    monkeypatch.setattr(data, "ONLINE", True)
    pricing._snapshot_prediction.clear()
    with pytest.raises(pricing.LocalDataRequired, match="run the app locally"):
        pricing.bank_prediction(former)
    assert pricing.bank_prediction(628)["cert"] == 628          # derniere banque : fichier prepare


def test_every_input_has_a_help_bubble():
    missing = []
    for f in sorted(APP.rglob("*.py")):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8-sig"))):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in WIDGETS and not any(k.arg == "help" for k in node.keywords)):
                missing.append(f"{f.relative_to(ROOT)}:{node.lineno} {node.func.attr}")
    assert missing == []


def test_required_yield_help_and_reading_guide_are_explicit():
    from lib import pricer_page
    text = pricer_page.HELP["required_yield"]
    assert "risk-free rate plus a risk premium" in text and "does not change the loss distribution" in text
    for word in ("Fair coupon", "VaR", "Wipeout", "IRR", "LGD"):
        assert word in pricer_page.HOW_TO_READ


def test_style_preview_page_is_removed():
    assert not (APP / "app_pages" / "0_Style_preview.py").exists()
    assert "Style_preview" not in (APP / "main.py").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "figures" / "8a_style_dark.png").exists()      # captures gardees


def test_shap_colours_have_a_fixed_meaning():
    assert C.shap_colors([0.2, -0.1, 0.0]) == ["amber", "blue", "amber"]
    for m in ("dark", "light"):
        fig = C.shap_split_bars(["a", "b"], [0.3, 0.0], [0.1, 0.2], title="t", m=m)
        up, down = fig.data[0], fig.data[1]
        assert up.marker.color == C.theme.TOKENS[m]["amber"] and down.marker.color == C.theme.TOKENS[m]["blue"]
        assert list(down.x) == [-0.1, -0.2]
        assert C.shap_hex([1, -1], m) == [C.theme.TOKENS[m]["amber"], C.theme.TOKENS[m]["blue"]]


def test_importance_split_adds_up_to_mean_abs_shap():
    if not (data.DASH / "feature_importance.parquet").exists():
        pytest.skip("data/dashboard absent")
    imp = data.table("feature_importance.parquet")
    assert {"mean_up_shap", "mean_down_shap"} <= set(imp.columns)
    assert np.allclose(imp["mean_up_shap"] + imp["mean_down_shap"], imp["mean_abs_shap"])
    assert (imp[["mean_up_shap", "mean_down_shap"]] >= 0).all().all()


def test_update_pipeline_steps():
    labels = [label for label, _ in update.STEPS]
    assert labels[0] == "FRED series" and labels[1].startswith("FDIC")
    assert labels.index("Rebuild panel (cleaning, target, features)") < labels.index("Retrain production models")
    assert labels[-2:] == ["Dashboard files", "Online copy (deploy/)"]
    assert sidebar.UPDATE_STEPS is update.STEPS
    for _, args in update.STEPS:
        if args[0] != "-m":
            assert Path(args[0]).exists(), args


def test_requirements_match_the_lockfile():
    req = (APP / "requirements.txt").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", req, flags=re.M))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"]: p.get("version") for p in lock["package"]}
    norm = {k.lower().replace("_", "-").replace(".", "-"): v for k, v in locked.items()}
    for name, version in pins.items():
        assert norm.get(name.lower().replace("_", "-").replace(".", "-")) == version, name
    for needed in ("streamlit", "lightgbm", "pandas", "plotly", "scipy", "scikit-learn"):
        assert needed in pins
    assert pins["pyarrow"] == "26.0.0"                          # version epinglee (CLAUDE.md)
    assert not {"pytest", "jupyter", "ruff"} & set(pins)       # pas d'outils de developpement en ligne
    assert "libgomp1" in (ROOT / "packages.txt").read_text(encoding="utf-8").split()


def test_pricer_shows_the_reading_guide_after_pricing():
    from streamlit.testing.v1 import AppTest
    if data.missing_files():
        pytest.skip("data/dashboard absent")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=120)
    at.run()
    at.switch_page("app_pages/5_SRT_pricer.py").run()          # landing tab = Welcome (video + case study) since 10/12
    at.radio(key="loss_source").set_value("Manual losses").run()
    guide = pricer_page.HOW_TO_READ.strip()[:40]               # dense layout: in "About this view"
    assert not any(guide in m.value for m in at.markdown)
    at.button(key="price_deal").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(guide in m.value for m in at.markdown)
    assert "How to read this pricing" in " ".join(str(h.proto) for h in at.get("html"))
    helps = {w.label: w.help for w in at.number_input}
    assert "risk premium" in helps["Required annual yield (%)"]


def test_gitignore_keeps_secrets_and_heavy_data_out():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", "data/raw/*", "data/processed/*", "data/dashboard/*", ".venv/"):
        assert pattern in ignore
    assert not any(line.strip().startswith(("deploy", "models")) for line in ignore)
    assert pd.read_json(ROOT / "deploy" / "manifest.json", typ="series")["total_mb"] < 15


def _dialog_script(fail_at: str | None = None) -> None:
    """AppTest script: the Update dialog with instant fake steps (nothing is downloaded or retrained)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path.cwd() / "app"))
    from lib import sidebar, update

    def fake(label, args):
        return update.StepResult(label, label != fail_at, 30.0, "boom" if label == fail_at else "")

    update.run_step = fake
    sidebar._update_dialog()


@pytest.mark.parametrize("fail_at", [None, "Rebuild panel (cleaning, target, features)"])
def test_update_dialog_keeps_step_times_visible(fail_at, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(update, "fred_key_ok", lambda: True)    # etapes simulees : la cle n'est pas lue
    monkeypatch.setattr(update, "run_step", update.run_step)    # restaure apres le faux run_step du script
    at = AppTest.from_function(_dialog_script, kwargs={"fail_at": fail_at}, default_timeout=60)
    at.run()
    at.button[0].click().run()
    assert not at.exception, [e.message for e in at.exception]
    texts = [m.value for m in at.markdown]
    if fail_at is None:
        assert texts.count("done in 30 s") == len(update.STEPS)
        assert any(s.label == "Update complete in 4.0 min" for s in at.status)
    else:
        assert texts.count("done in 30 s") == 3
        assert any(s.label == f"Failed at: {fail_at}" for s in at.status)
        assert at.code[0].value == "boom"


def _no_key_dialog_script():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path.cwd() / "app"))
    from lib import sidebar

    sidebar._update_dialog()


def test_update_dialog_without_key_explains_how_to_get_one(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(update, "fred_key_ok", lambda: False)
    at = AppTest.from_function(_no_key_dialog_script, default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert not at.button                                         # rien a lancer sans cle
    text = " ".join(m.value for m in at.markdown)
    assert update.FRED_KEY_URL in text and ".env.example" in text


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_theme_css_survives_the_html_sanitizer(mode, monkeypatch):
    """st.html is cleaned by DOMPurify, which drops a <style> whose text looks like a tag ('<p', '</x'):
    a single tag in a CSS comment removed the whole theme. The CSS must contain no '<'."""
    from lib import theme
    captured = []
    monkeypatch.setattr(theme, "mode", lambda: mode)
    monkeypatch.setattr(theme.st, "html", captured.append)
    theme.inject()
    css = captured[0].removeprefix("<style>").removesuffix("</style>")
    assert "--srt-bg" in css and not re.search(r"<[/\w!]", css)


def test_backtest_last_year_tolerance_by_hand():
    """After Update data, only the last back-test year may drift, by under 1 % of its rows."""
    sys.path.insert(0, str(ROOT / "tests"))
    from backtest_vintage import check_last_year, settled
    dates = pd.Series(pd.to_datetime(["2024-12-31", "2025-03-31"]))
    assert settled(dates).tolist() == [True, False]
    assert settled(pd.DatetimeIndex(dates)).tolist() == [True, False]
    panel_rows = pd.DataFrame({"CERT": range(200), "REPDTE": pd.Timestamp("2025-06-30")})
    check_last_year(panel_rows.iloc[1:], panel_rows)                      # 1 row of 200 differs: accepted
    with pytest.raises(AssertionError):
        check_last_year(panel_rows.iloc[3:], panel_rows)                  # 3 rows of 200: rejected
