"""Tests de l'assemblage (src/srt_ml/panel.py) et du controle 3f sur la serie « toutes banques »."""

import pandas as pd
import pytest

from srt_ml import panel as P

pytestmark = pytest.mark.skipif(not P.OUT_FILE.exists(),
                                reason="panel.parquet absent : uv run python -m srt_ml.panel build")


@pytest.fixture(scope="module")
def full():
    return P.load(eligible_only=False)


def test_same_rows_as_targets(full):
    n_targets = pd.read_parquet(P.TARGETS_FILE, columns=["CERT"]).shape[0]
    assert len(full) == n_targets


def test_no_duplicate_keys(full):
    assert not full.duplicated(["CERT", "REPDTE"]).any()


def test_feature_columns_clean():
    cols = P.feature_columns()
    assert len(cols) > 0
    assert not [c for c in cols if c.startswith(("eval_", "target_"))]
    assert not set(cols) & {"eligible", "exclusion_reason", "weight_quarter"}


def test_feature_columns_in_panel(full):
    assert set(P.feature_columns()) <= set(full.columns)


def test_load_eligible_only(full):
    el = P.load()
    assert el["eligible"].all()
    assert len(el) == int(full["eligible"].sum())


def test_eligible_share_per_quarter(full):
    """Garde-fou (3f, trou du CPI d'octobre 2025) : >= 80 % de lignes eligibles a chaque trimestre
    depuis 1990, sauf les 2 derniers (pas assez de futur pour une cible : no_future attendu)."""
    share = full.groupby("REPDTE")["eligible"].mean()
    share = share[share.index >= "1990-01-01"].iloc[:-2]
    bad = share[share < 0.80]
    assert bad.empty, f"Trimestres avec moins de 80 % d'eligibles : {bad.round(3).to_dict()}"


def test_no_feature_empty_on_a_quarter(full):
    """Garde-fou : aucune variable vide a plus de 50 % (lignes eligibles) sur un trimestre a partir
    de sa first_year (config/features.yaml). Exception : tier1_rwa, total_rwa en 2020-2026 (CBLR)."""
    import yaml
    with open(P.CONFIG_FILE, encoding="utf-8") as f:
        cat = yaml.safe_load(f)["features"]
    el = full[full["eligible"]]
    miss = el[P.feature_columns()].isna().groupby(el["REPDTE"]).mean()
    year = miss.index.year
    bad = {}
    for v in P.feature_columns():
        m = miss[v][year >= int(cat[v]["first_year"])]
        # decalage de k trimestres : les k premiers trimestres du panel (1985) n'ont pas de t-k
        m = m[m.index >= miss.index[int(cat[v]["lag"])]]
        if v in ("tier1_rwa", "total_rwa"):
            m = m[m.index.year < 2020]
        over = m[m > 0.50]
        if not over.empty:
            bad[v] = [str(pd.Period(d, "Q")) for d in over.index]
    assert not bad, f"Variables vides a plus de 50 % : {bad}"


def test_all_banks_matches_fed():
    """Controle 3f, etape 1 : taux agrege des banques commerciales vs CORALACBN."""
    s = P.compare_stats(P.commercial_rates("t")["all"], P.fed_rates()["all"])
    assert s["n"] >= 160
    assert s["corr"] > 0.95
    assert s["mae"] < 0.15
