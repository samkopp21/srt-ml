"""Tests de la brique 4 (src/srt_ml/agg_model.py) : pas de fuite, trou de 4 trimestres, naif, valeurs finies."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import agg_model as A
from srt_ml import data_fred


@pytest.fixture(scope="module")
def full():
    return A.build_dataset()


def decision(q: str) -> pd.Timestamp:
    return pd.Period(q, "Q").end_time.normalize() + pd.Timedelta(days=60)


# ---------------------------------------------------------------- fuite : troncature
@pytest.mark.full_data
@pytest.mark.parametrize("q", ["1999Q4", "2008Q3", "2020Q2"])
def test_truncation_features(full, q):
    """Les variables d'une ligne t ne changent pas si les donnees s'arretent a la date de decision
    de t (fin de t + 60 j), ni meme a la fin du trimestre t."""
    cols = ["quarter", "group", *A.FEATURES, *A.AR_LAGS[1:], "naive"]
    for asof in (decision(q), pd.Period(q, "Q").end_time.normalize()):
        trunc = A.build_dataset(asof=asof)
        trunc = trunc[trunc["decision_date"] <= decision(q)]
        ref = full[full["quarter"].isin(trunc["quarter"])]
        a = trunc[cols].sort_values(["group", "quarter"]).reset_index(drop=True)
        b = ref[cols].sort_values(["group", "quarter"]).reset_index(drop=True)
        assert len(a) == len(b) and a["quarter"].max() == pd.Period(q, "Q")
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.full_data
@pytest.mark.parametrize("q", ["2008Q3", "2020Q2"])
def test_truncation_forecast(full, q):
    """La prevision faite en t (tous modeles) est identique avec des donnees tronquees a la date de
    decision de t : ni l'entrainement ni la prevision n'utilisent une donnee publiee plus tard."""
    origin = pd.Period(q, "Q")
    trunc = A.build_dataset(asof=decision(q))
    kw = dict(groups=["hors_top100"], first=origin, last=origin)
    f_full, _ = A.backtest(full, **kw)
    f_trunc, _ = A.backtest(trunc, **kw)
    assert len(f_full) == len(A.MODELS)
    np.testing.assert_allclose(f_full["forecast"].to_numpy(), f_trunc["forecast"].to_numpy(),
                               rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------- trou de 4 trimestres
@pytest.mark.full_data
def test_gap_train_rows(full):
    d = full[full["group"] == "toutes"]
    for q in ["2000Q1", "2008Q3", "2020Q2", "2025Q2"]:
        origin = pd.Period(q, "Q")
        tr = A.train_rows(d, origin)
        assert tr["quarter"].max() == origin - A.GAP - 1
        # la cible de la derniere ligne d'entrainement (taux t-4..t-1) est publiee en t (decalage 1)
        assert tr["quarter"].max() + A.HORIZON <= origin - A.group_lags()[0]


@pytest.mark.full_data
def test_gap_in_saved_forecasts():
    fc = A.load()
    q = fc["quarter"].dt.to_period("Q")
    te = fc["train_end"].dt.to_period("Q")
    assert ((q - te).apply(lambda x: x.n) == A.GAP + 1).all()
    assert fc["quarter"].min() == pd.Timestamp("2000-03-31")


# ---------------------------------------------------------------- naif et cible a la main
def test_target_and_naive_by_hand():
    idx = pd.period_range("2000Q1", periods=10, freq="Q")
    rate = pd.Series(np.arange(1.0, 11.0), index=idx)           # 1, 2, ..., 10
    t = A.target_mean(rate)
    assert t.iloc[0] == pytest.approx((2 + 3 + 4 + 5) / 4)      # cible en 2000Q1 = moyenne 2000Q2..2001Q1
    assert t.iloc[5] == pytest.approx((7 + 8 + 9 + 10) / 4)
    assert t.iloc[6:].isna().all()                               # futur incomplet : pas de cible
    known = pd.DataFrame({"nco_lag1": [5.0], "nco_lag2": [4.0], "nco_lag3": [3.0], "nco_lag4": [np.nan]})
    assert np.isnan(A.naive_forecast(known).iloc[0])
    known["nco_lag4"] = 2.0
    assert A.naive_forecast(known).iloc[0] == pytest.approx(3.5)


@pytest.mark.full_data
def test_naive_real_example(full):
    """Prevision naive en 2009Q1 (toutes banques) = moyenne de CORALACBS 2008Q1..2008Q4 (taux 2009Q1
    pas encore publie a la date de decision) ; realise = moyenne 2009Q2..2010Q1."""
    raw = data_fred.load(["CORALACBS"], wide=True)["CORALACBS"]
    raw.index = raw.index.to_period("Q")
    row = full[(full["group"] == "toutes") & (full["quarter"] == pd.Period("2009Q1", "Q"))].iloc[0]
    assert row["naive"] == pytest.approx(raw["2008Q1":"2008Q4"].mean())
    assert row["target"] == pytest.approx(raw["2009Q2":"2010Q1"].mean())
    fc = A.load()
    saved = fc[(fc["group"] == "toutes") & (fc["model"] == "naif")
               & (fc["quarter"] == pd.Timestamp("2009-03-31"))]["forecast"].iloc[0]
    assert saved == pytest.approx(row["naive"])


# ---------------------------------------------------------------- valeurs finies, structure
@pytest.mark.full_data
def test_no_infinite(full):
    assert not np.isinf(full.select_dtypes("number").to_numpy(float)).any()
    fc = A.load()
    assert not np.isinf(fc[["forecast", "realized"]].to_numpy(float)).any()
    assert fc["forecast"].notna().all()
    assert (fc["forecast"] >= 0).all()                           # plancher a 0
    assert (fc["floored"] == (fc["forecast_raw"] < 0)).all()


def test_no_usrec():
    """USREC (dates NBER annoncees apres coup) n'est plus une variable ; Sahm la remplace."""
    assert "recession" not in A.FEATURES and {"sahm", "sahm_flag"} <= set(A.FEATURES)
    assert "USREC" not in A.fred_ids()


@pytest.mark.full_data
def test_saved_forecasts_structure():
    fc = A.load()
    assert set(fc["group"]) == set(A.GROUPS) and set(fc["model"]) == set(A.MODELS)
    assert not fc.duplicated(["quarter", "group", "model"]).any()
    # realise connu jusqu'a la derniere cible complete, NaN ensuite (previsions futures)
    assert fc.loc[fc["quarter"] <= pd.Timestamp("2025-06-30"), "realized"].notna().all()
