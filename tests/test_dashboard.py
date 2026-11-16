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

PAGES = ["app_pages/0_Style_preview.py", "app_pages/1_Overview.py", "app_pages/2_Bank_explorer.py",
         "app_pages/3_Model_performance.py", "app_pages/4_Features.py", "app_pages/5_SRT_pricer.py",
         "app_pages/6_Data_and_method.py"]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("dashboard")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dashboard_data.py"), "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert proc.returncode == 0, proc.stderr[-3000:]
    return out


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
    assert s.groupby("scope")["STALP"].nunique().min() >= 50
    paths = pd.read_parquet(built / "example_deal_paths.parquet")
    assert paths["tranche_loss"].between(0, 1).all()


def test_theme_dark_and_light():
    from lib import charts, theme
    assert set(theme.TOKENS) == {"dark", "light"}
    assert set(theme.TOKENS["dark"]) == set(theme.TOKENS["light"])
    assert theme.TOKENS["dark"]["bg"] == "#0b0d10" and theme.TOKENS["dark"]["amber"] == "#f2a541"
    import plotly.io as pio
    assert "srt_dark" in pio.templates and "srt_light" in pio.templates
    for fam in ("re", "ci", "con", "other"):                       # couleurs fixes par type de pret
        assert theme.family_color(fam, "dark") == theme.TOKENS["dark"][theme.FAMILY_COLOR_KEY[fam]]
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
    from streamlit.testing.v1 import AppTest
    from lib import data
    if data.missing_files():
        pytest.skip("data/dashboard absent : lancer scripts/build_dashboard_data.py")
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=60)
    at.session_state["light_mode"] = light
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
