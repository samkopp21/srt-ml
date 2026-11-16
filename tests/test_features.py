"""Tests des variables d'entree (brique 3e).

Necessitent data/processed/features.parquet (`uv run python -m srt_ml.features build`) et
data/processed/targets.parquet (3d). Les tests de troncature reconstruisent les variables avec
asof = 2010-12-31 et 1995-12-31 (une dizaine de secondes chacun)."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import data_fdic, data_fred, features

pytestmark = pytest.mark.skipif(not (features.OUT_FILE.exists() and features.TARGETS_FILE.exists()),
                                reason="features.parquet absent : lancer srt_ml.features build")


@pytest.fixture(scope="module")
def f() -> pd.DataFrame:
    return features.load()


def row(df: pd.DataFrame, cert: int, date: str) -> pd.Series:
    r = df[(df["CERT"] == cert) & (df["REPDTE"] == pd.Timestamp(date))]
    assert len(r) == 1
    return r.iloc[0]


def test_same_rows_as_targets(f):
    t = pd.read_parquet(features.TARGETS_FILE, columns=["CERT", "REPDTE"])
    assert not f.duplicated(["CERT", "REPDTE"]).any()
    assert len(f) == len(t)
    a = f[["CERT", "REPDTE"]].sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    b = t.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_decision_date(f):
    assert ((f["decision_date"] - f["REPDTE"]).dt.days == 60).all()


@pytest.mark.parametrize("asof", ["2010-12-31", "1995-12-31"])
def test_truncation(f, asof):
    """Variables construites comme si les donnees s'arretaient a asof : les lignes REPDTE <= asof
    doivent etre identiques a la version complete (sinon une variable utilise le futur)."""
    trunc = features.compute_features(asof=asof)
    assert trunc["REPDTE"].max() == pd.Timestamp(asof)
    full = f[f["REPDTE"] <= pd.Timestamp(asof)]
    a = full.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    b = trunc.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)
    assert len(a) == len(b)
    for c in a.columns:
        pd.testing.assert_series_equal(a[c], b[c], check_dtype=False, check_exact=True, obj=c)


def test_no_forbidden_columns_and_catalogue_matches(f):
    assert not any(c.startswith(features.FORBIDDEN_PREFIXES) for c in f.columns)
    assert not {"eligible", "exclusion_reason", "weight_quarter", "status"} & set(f.columns)
    variables = [c for c in f.columns if c not in features.KEY_COLUMNS]
    cat = features.catalogue()
    assert set(variables) == set(cat)
    for name, spec in cat.items():
        assert {"group", "definition", "source", "lag", "first_year"} <= set(spec), name


def test_jpmorgan_npl_ratio_2023q1(f):
    p = data_fdic.load(["NCLNLS", "LNLSGR"], start="2023-03-31", end="2023-03-31")
    j = p[p["CERT"] == 628].iloc[0]
    expected = j["NCLNLS"] / j["LNLSGR"] * 100
    assert abs(row(f, 628, "2023-03-31")["npl_ratio"] - expected) < 1e-9


def test_new_variables_in_catalogue_and_file(f):
    for c in ("provision_rate_4q", "roa_4q", "quarter", "loan_growth_3y"):
        assert c in features.catalogue() and c in f.columns
    assert set(f["quarter"].unique()) == {1, 2, 3, 4}
    assert (f["quarter"] == f["REPDTE"].dt.quarter).all()


def test_jpmorgan_provision_rate_4q_2023q1(f):
    p = data_fdic.load(["ELNATQ", "LNLSGR"], start="2022-03-31", end="2023-03-31")
    j = p[p["CERT"] == 628].sort_values("REPDTE").set_index("REPDTE")
    prov = j.loc["2022-06-30":"2023-03-31", "ELNATQ"]
    loans = j.loc["2022-03-31":"2023-03-31", "LNLSGR"]
    assert len(prov) == 4 and len(loans) == 5
    expected = prov.sum() / loans.mean() * 100
    assert abs(row(f, 628, "2023-03-31")["provision_rate_4q"] - expected) < 1e-9


def test_jpmorgan_loan_growth_3y_nan_after_merger(f):
    assert np.isnan(row(f, 628, "2023-06-30")["loan_growth_3y"])


def test_jpmorgan_first_republic_quarter_growth_is_nan(f):
    assert np.isnan(row(f, 628, "2023-06-30")["loan_growth_yoy"])
    assert np.isnan(row(f, 628, "2023-06-30")["asset_growth_yoy"])
    assert not np.isnan(row(f, 628, "2023-03-31")["loan_growth_yoy"])


def test_shares_sum_to_100(f):
    s = f[["share_re", "share_ci", "share_con", "share_other"]].dropna()
    assert len(s) > 1_000_000
    assert np.allclose(s.sum(axis=1), 100, atol=1e-6)


def test_texas_bank_2009q4_state_macro(f):
    tx = f[(f["STALP"] == "TX") & (f["REPDTE"] == pd.Timestamp("2009-12-31"))]
    assert len(tx) > 100
    w = data_fred.load(["TXUR", "TXSTHPI"], wide=True)
    ur_dec = w.loc[pd.Timestamp("2009-12-01"), "TXUR"]
    hpi = (w.loc[pd.Timestamp("2009-07-01"), "TXSTHPI"] / w.loc[pd.Timestamp("2008-07-01"), "TXSTHPI"]
           - 1) * 100
    assert np.allclose(tx["ur_level"], ur_dec)
    assert np.allclose(tx["hpi_growth_yoy"], hpi)
    assert np.allclose(tx["ur_change_yoy"], ur_dec - w.loc[pd.Timestamp("2008-12-01"), "TXUR"])
    assert (tx["region"] == "west_south_central").all()


def test_territories_have_no_state_macro(f):
    terr = f[f["STALP"].isin(["PR", "GU", "VI"])]
    assert len(terr) > 0
    assert terr[["ur_level", "ur_change_yoy", "hpi_growth_yoy"]].isna().all().all()
    assert (terr["region"] == "other").all()


def test_no_infinite_values(f):
    num = f.select_dtypes("number").to_numpy(float)
    assert not np.isinf(num).any()


def test_subtype_shares_nan_before_1991(f):
    early = f[f["REPDTE"].dt.year < 1991]
    assert early[["share_re_res", "share_re_cre", "share_re_cons"]].isna().all().all()
