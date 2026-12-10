"""Brique 8d : version en ligne simulee (Streamlit Community Cloud).

On recopie dans un dossier temporaire SEULEMENT ce que GitHub recevra pour l'appli (app/, src/, config/,
models/, deploy/, .streamlit/) : ni data/raw ni data/processed. Puis, dans un processus Python separe ou
le paquet srt_ml installe en local est retire du chemin d'import (comme en ligne, ou il n'est pas installe),
chaque page s'execute avec AppTest : page Welcome (video d'intro servie depuis app/static, puis cas pratique
guide, 8e : deals A et B ouverts par leurs boutons, NO-GO / GO), pricer (banque FDIC et saisie manuelle),
Bank explorer avec son explication
SHAP, et les autres onglets. Le bouton Update data doit etre desactive en ligne (mode sombre :
SRT_DASHBOARD_ONLINE=1 simule Streamlit Cloud) mais actif dans une copie locale vierge (mode clair, 10/12).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ["app", "src", "config", "models", "deploy", ".streamlit"]

WORKER = r'''
import importlib.util, json, sys
from pathlib import Path

root, real_src = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != real_src]
assert importlib.util.find_spec("srt_ml") is None, "the local srt_ml package is still importable"

from streamlit.testing.v1 import AppTest

out = {"pages": {}, "missing_data": not (root / "data").exists()}
at = AppTest.from_file(str(root / "app" / "main.py"), default_timeout=120)
at.session_state["light_mode"] = sys.argv[3] == "light"
at.run()
out["srt_ml_file"] = sys.modules["srt_ml"].__file__
out["home_exceptions"] = [e.message for e in at.exception]
out["update_disabled"] = [b.disabled for b in at.sidebar.button if b.label == "Update data"]
out["case"] = {"title": any("Which deal would you do?" in str(h.proto) for h in at.get("html"))}
out["welcome_video"] = {"tag": any("<video" in str(h.proto) and "app/static/intro_poster.jpg" in str(h.proto)
                                   for h in at.get("html")),
                        "files": [(root / "app" / "static" / n).is_file() for n in ("intro.mp4", "intro_poster.jpg")]}
for key in ("case_show_3a", "case_show_3b", "case_show_2a"):
    case = AppTest.from_file(str(root / "app" / "main.py"), default_timeout=120)
    case.session_state["light_mode"] = sys.argv[3] == "light"
    case.run()
    case.button(key=key).click().run()
    out["case"][key] = {"exceptions": [e.message for e in case.exception],
                        "verdict": case.session_state["priced_result"].verdict if key != "case_show_2a" else None,
                        "banner": [b.key for b in case.button if b.key == "case_study_back"],
                        "shap": any("Contributions to raw LightGBM" in c.proto.spec for c in case.get("plotly_chart"))}
at.switch_page("app_pages/5_SRT_pricer.py").run()            # landing tab = Welcome (video + case study) since 10/12
out["bank_cert"] = at.selectbox(key="bank_cert").value
at.button(key="price_deal").click().run()
res = at.session_state["priced_result"]
out["fdic_deal"] = {"exceptions": [e.message for e in at.exception], "cert": res.deal.cert,
                    "fair_coupon": res.fair_coupon, "verdict": res.verdict}
for view in ("Cash flows", "Sensitivities", "Copulas & crises"):
    at.radio(key="result_view").set_value(view).run()
    out["pages"]["pricer " + view] = [e.message for e in at.exception]
at.radio(key="loss_source").set_value("Manual losses").run()
at.button(key="price_deal").click().run()
out["manual_deal"] = {"exceptions": [e.message for e in at.exception],
                      "cert": at.session_state["priced_result"].deal.cert}
for page in ("1_Overview", "2_Bank_explorer", "3_Model_performance", "4_Features", "6_Data_and_method"):
    at.switch_page(f"app_pages/{page}.py").run()
    out["pages"][page] = [e.message for e in at.exception]
    if page == "2_Bank_explorer":
        out["explorer_cert"] = at.selectbox(key="explorer_cert").value
        out["explorer_current_disabled"] = at.checkbox(key="explorer_current").disabled
        out["explorer_charts"] = len(at.get("plotly_chart"))
        at.button(key="explorer_explain").click().run()
        out["shap"] = {"exceptions": [e.message for e in at.exception],
                       "chart": any("Contributions to raw LightGBM" in c.proto.spec for c in at.get("plotly_chart"))}
    out[page + "_warnings"] = [w.value for w in at.warning]
print("ONLINE_RESULT=" + json.dumps(out, default=str))
'''


@pytest.fixture(scope="module")
def online_root(tmp_path_factory) -> Path:
    if not (ROOT / "deploy" / "manifest.json").exists():
        pytest.skip("deploy/ absent : lancer scripts/build_deploy.py")
    root = tmp_path_factory.mktemp("online_app")
    for name in SHIPPED:
        shutil.copytree(ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return root


def test_deploy_copy_matches_current_models_and_is_light():
    manifest = json.loads((ROOT / "deploy" / "manifest.json").read_text(encoding="utf-8"))
    model = json.loads((ROOT / "models" / "lgbm_total.json").read_text(encoding="utf-8"))
    assert manifest["model_trained_at"] == model["trained_at"], "relancer scripts/build_deploy.py"
    sizes = sum(p.stat().st_size for p in (ROOT / "deploy").rglob("*") if p.is_file())
    sizes += sum(p.stat().st_size for p in (ROOT / "models").iterdir())
    assert sizes < 15 * 1024 ** 2                      # copie en ligne + modeles : quelques Mo
    shipped = {f["path"].split("/")[-1] for f in manifest["files"]}
    assert "panel.parquet" not in shipped and "nco_quarterly.parquet" not in shipped


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_every_page_runs_online_without_local_data(online_root, mode):
    worker = online_root.parent / f"online_worker_{mode}.py"
    worker.write_text(WORKER, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "SRT_DASHBOARD_ONLINE"}
    if mode == "dark":                                           # heberge (Streamlit Cloud)
        env["SRT_DASHBOARD_ONLINE"] = "1"
    proc = subprocess.run([sys.executable, str(worker), str(online_root), str(ROOT / "src"), mode],
                          cwd=online_root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=600, check=False)
    line = next((x for x in proc.stdout.splitlines() if x.startswith("ONLINE_RESULT=")), None)
    assert line, proc.stdout[-3000:] + proc.stderr[-5000:]
    out = json.loads(line[len("ONLINE_RESULT="):])
    assert out["missing_data"]                                   # ni data/raw ni data/processed
    assert Path(out["srt_ml_file"]).resolve().is_relative_to(online_root.resolve())
    assert out["home_exceptions"] == [] and out["case"]["title"]
    assert out["welcome_video"] == {"tag": True, "files": [True, True]}   # page Welcome : video livree avec app/
    assert out["case"]["case_show_3a"] == {"exceptions": [], "verdict": "NO-GO", "banner": ["case_study_back"],
                                           "shap": False}
    assert out["case"]["case_show_3b"]["verdict"] == "GO" and out["case"]["case_show_3b"]["exceptions"] == []
    assert out["case"]["case_show_2a"] == {"exceptions": [], "verdict": None, "banner": ["case_study_back"],
                                           "shap": True}                  # SHAP ouvert d'office, aussi en ligne
    assert out["update_disabled"] == [mode == "dark"]           # grise en ligne seulement
    assert out["bank_cert"] == 21074
    assert out["fdic_deal"]["exceptions"] == [] and out["fdic_deal"]["cert"] == 21074
    assert 0 < out["fdic_deal"]["fair_coupon"] < 1 and out["fdic_deal"]["verdict"] == "Fair coupon only"
    assert out["manual_deal"] == {"exceptions": [], "cert": None}
    assert all(v == [] for v in out["pages"].values()), out["pages"]
    assert out["explorer_cert"] == 628 and out["explorer_current_disabled"] is True
    assert out["explorer_charts"] >= 2                           # portefeuille + historique observe
    assert out["shap"] == {"exceptions": [], "chart": True}
    assert not any("unavailable" in w.lower() for w in out["2_Bank_explorer_warnings"])
