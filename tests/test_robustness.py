"""Tests de la brique 5c (src/srt_ml/robustness.py, production.py, parametres ajoutes a evaluation.py
et target.py). Necessitent data/processed/panel.parquet ; les tests « fichier » sont sautes tant que
les commandes `srt_ml.robustness ...` n'ont pas ete lancees."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import evaluation as E
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import production as PROD
from srt_ml import robustness as R
from srt_ml import target as T

needs_panel = pytest.mark.skipif(not P.OUT_FILE.exists(),
                                 reason="panel.parquet absent : uv run python -m srt_ml.panel build")
QUICK = {"num_leaves": 7, "min_data_in_leaf": 50, "learning_rate": 0.1, "feature_fraction": 0.8}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return P.load(eligible_only=True)


@pytest.fixture(scope="module")
def sample(panel) -> pd.DataFrame:
    return panel.sample(20_000, random_state=5)


@pytest.fixture(scope="module")
def quick_model(sample) -> M.LgbmModel:
    """Petit LightGBM a reglages fixes (pas de recherche d'hyperparametres) sur 20 000 lignes."""
    X, y, w = sample[P.feature_columns()], sample["target_total"].clip(-2, 15).to_numpy(), sample["weight_quarter"]
    return M.LgbmModel(params=QUICK, n_trees=30, use_stalp=False).fit(X, y, w.to_numpy())


# ---------------------------------------------------------------- 1. AR panel
def test_seasonal_factors_by_hand():
    """Serie = niveau constant x facteur du trimestre : on retrouve les facteurs (moyenne 1)."""
    idx = pd.period_range("1990Q1", "1999Q4", freq="Q")
    true = {1: 0.8, 2: 1.0, 3: 0.9, 4: 1.3}
    r = pd.Series([2.0 * true[q] for q in idx.quarter], index=idx)
    s = R.seasonal_factors(r)
    assert s.mean() == pytest.approx(1.0)
    assert np.allclose(s.to_numpy(), [0.8, 1.0, 0.9, 1.3])
    assert np.allclose((r / r.index.quarter.map(s).to_numpy()).to_numpy(), 2.0)       # serie corrigee : plate


def test_lag_table_alignment():
    """rate_lag0 = taux du trimestre t - info_lag, rate_lag1 celui d'avant, etc."""
    idx = pd.period_range("2000Q1", "2002Q4", freq="Q")
    r = pd.Series(np.arange(12.0), index=idx)
    target = pd.Series(100 + np.arange(12.0), index=idx.end_time.normalize())
    t0 = R.lag_table(r, target, 0).set_index("REPDTE")
    t1 = R.lag_table(r, target, 1).set_index("REPDTE")
    d = pd.Timestamp("2001-06-30")                                         # 2001T2 = position 5
    assert t0.loc[d, R.RATE_LAGS].tolist() == [5.0, 4.0, 3.0, 2.0] and t0.loc[d, "target"] == 105.0
    assert t1.loc[d, R.RATE_LAGS].tolist() == [4.0, 3.0, 2.0, 1.0]
    assert t0.loc[pd.Timestamp("2000-06-30"), R.RATE_LAGS].isna().sum() == 2    # pas de taux avant 2000T1


@pytest.fixture(scope="module")
def ar_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    return R.panel_rates(), R.panel_realized()


@needs_panel
def test_ar_panel_uses_only_published_information(ar_inputs):
    """AR panel SANS FUITE, pli 2008 : (1) la derniere ligne d'entrainement est le 31 mars 2007 ;
    (2) on change tous les realises posterieurs a cette date et, pour chaque trimestre teste t, tous
    les taux inconnus a la date de decision de t (trimestres > t - info_lag) : la prevision de t et
    des trimestres precedents ne bouge pas (regression, nombre de retards et facteurs saisonniers
    n'utilisent donc que le passe publie) ; celles des trimestres suivants, elles, changent."""
    rates, realized = ar_inputs
    year, limit = 2008, pd.Timestamp("2007-03-31")
    for lag, seasonal in ((0, True), (1, True), (0, False)):
        base = R.ar_panel_forecasts(rates, realized, "x", lag, seasonal, years=[year])
        assert (base["train_limit"] == limit).all() and set(base["n_lags"]) <= {1, 2, 4}
        assert len(base) == 12 and np.isfinite(base["forecast"]).all()
        real2 = realized.copy()
        real2.loc[real2["REPDTE"] > limit, "realized"] = 99.0
        for q in (1, 2, 3, 4):
            cut = pd.Period(f"{year}Q{q}", "Q")
            r2 = rates.copy()
            r2.loc[r2.index > cut - lag] *= 3.0
            alt = R.ar_panel_forecasts(r2, real2, "x", lag, seasonal, years=[year])
            assert alt[["group", "REPDTE"]].equals(base[["group", "REPDTE"]])
            known = (base["REPDTE"] <= cut.end_time.normalize()).to_numpy()
            assert np.abs(alt["forecast"] - base["forecast"])[known].max() < 1e-12, (lag, seasonal, q)
            assert (alt.loc[known, "n_lags"] == base.loc[known, "n_lags"]).all()
            if q < 4:
                assert (np.abs(alt["forecast"] - base["forecast"])[~known] > 1e-6).all(), (lag, seasonal, q)


@needs_panel
def test_ar_panel_training_limits_and_rate_definition(ar_inputs):
    """Toutes les annees : date limite d'entrainement = 31 mars Y-1 (comme les modeles par banque) ;
    le taux du panel d'un trimestre se recalcule a la main depuis les seules donnees de ce trimestre."""
    rates, realized = ar_inputs
    fc = R.ar_panel_forecasts(rates, realized, "x", 0, False)
    lim = fc.groupby("test_year")["train_limit"].agg(["min", "max"])
    assert (lim["min"] == lim["max"]).all()
    assert (lim["max"] == [pd.Timestamp(year=y - 1, month=3, day=31) for y in lim.index]).all()
    f = P.commercial_frame()
    q = f[(f["REPDTE"] == "2009-12-31") & f["nco_total"].notna()]
    assert rates.loc[pd.Period("2009Q4", "Q"), "toutes"] == pytest.approx(
        q["nco_total"].sum() * 4 / q["loans_total"].sum() * 100)


@pytest.mark.skipif(not (R.AR_PANEL_FILE.exists() and E.FORECAST_FILE.exists()), reason="lancer robustness ar")
def test_ar_panel_judged_on_same_realized_as_bank_models():
    ar = pd.read_parquet(R.AR_PANEL_FILE)
    assert set(ar["model"]) == set(R.AR_MODELS) and not ar.duplicated(["model", "group", "REPDTE"]).any()
    bank = E.dollar_series(E.load_forecasts(["naive"])).set_index(["group", "REPDTE"])["realized"]
    a = ar[ar["model"] == "ar_panel"].set_index(["group", "REPDTE"])["realized"]
    assert len(a) == 3 * 104
    # exact on the settled test years; the last one moves with each data update (tests/backtest_vintage.py)
    from backtest_vintage import settled
    a = a[settled(a.index.get_level_values("REPDTE"))]
    assert np.allclose(a.to_numpy(), bank.reindex(a.index).to_numpy())


# ---------------------------------------------------------------- 2. ens
def test_ensemble_by_hand():
    d = pd.Timestamp("2010-03-31")
    base = pd.DataFrame({"CERT": [2, 1], "REPDTE": [d, d], "test_year": 2010, "realized": [0.6, 0.5]})
    fc = pd.concat([base.assign(model="lgbm", forecast=[1.0, 2.0]),
                    base.iloc[::-1].assign(model="rf", forecast=[4.0, 3.0]),        # autre ordre des lignes
                    base.assign(model="autre", forecast=[9.0, 9.0])])
    ens = R.make_ensemble(fc).set_index("CERT")
    assert ens["forecast"].to_dict() == {1: 3.0, 2: 2.0}                       # (2 + 4) / 2 et (1 + 3) / 2
    assert ens["realized"].to_dict() == {1: 0.5, 2: 0.6}
    with pytest.raises(ValueError):                                             # lignes differentes : refuse
        R.make_ensemble(pd.concat([fc, base.assign(CERT=[7, 8], model="rf", forecast=[1.0, 1.0])]))


@pytest.mark.skipif(not E.FORECAST_FILE.exists(), reason="lancer srt_ml.evaluation run puis robustness ens")
def test_ensemble_in_forecast_file():
    fc = pd.read_parquet(E.FORECAST_FILE)
    if R.ENS_NAME not in set(fc["model"]):
        pytest.skip("lancer srt_ml.robustness ens")
    w = fc[fc["model"].isin([R.ENS_NAME, *R.ENS_MEMBERS])].pivot(index=["CERT", "REPDTE"], columns="model")
    assert len(w) > 700_000 and not w.isna().any().any()
    assert np.abs(w[("forecast", "ens")] - (w[("forecast", "lgbm")] + w[("forecast", "rf")]) / 2).max() < 1e-12
    assert (w[("realized", "ens")] == w[("realized", "lgbm")]).all()


# ---------------------------------------------------------------- 3. colonnes eval_ : jamais des variables
class QuickLgbm:
    """LightGBM a reglages fixes, sans tune() : le protocole l'entraine directement."""

    def __init__(self):
        self.m = M.LgbmModel(params=QUICK, n_trees=20, use_stalp=False)

    def fit(self, X, y, w):
        self.columns = list(X.columns)
        self.m.fit(X, y, w)
        return self

    def predict(self, X):
        return self.m.predict(X)


@needs_panel
def test_eval_columns_never_reach_the_model(panel):
    """(1) Aucune variable du catalogue n'est une colonne eval_, target_ ou de selection ; (2) le
    protocole ne passe au modele QUE les variables du catalogue ; (3) si l'on brouille toutes les
    colonnes eval_ du panel, entrainement et previsions sont identiques."""
    feats = P.feature_columns()
    evals = [c for c in panel.columns if c.startswith("eval_")]
    assert len(evals) == 4
    assert not [c for c in feats if c.startswith(("eval_", "target_")) or c in P.NOT_FEATURES]
    pred, _ = E.run_fold(panel, QuickLgbm(), 2010, train_start="2004-01-01")
    model, _ = E.fit_fold(panel, QuickLgbm(), 2010, train_start="2004-01-01")
    assert model.columns == feats and model.m._matrix(panel.head(5)[feats], False)[1][:-1] == model.m.num_cols_
    scrambled = panel.assign(eval_failure_within_4q=~panel["eval_failure_within_4q"],
                             eval_n_future=4 - panel["eval_n_future"], eval_exit_within_4q="failure",
                             eval_merger_in_window=~panel["eval_merger_in_window"])
    pred2, _ = E.run_fold(scrambled, QuickLgbm(), 2010, train_start="2004-01-01")
    assert pred["forecast"].std() > 0.1 and np.array_equal(pred["forecast"].to_numpy(), pred2["forecast"].to_numpy())


def test_alert_stats_by_hand():
    """20 banques, un trimestre ; les deux futures faillites ont les deux previsions les plus hautes."""
    d = pd.Timestamp("2009-03-31")
    fc = pd.DataFrame({"CERT": range(20), "REPDTE": d, "test_year": 2009, "model": "lgbm",
                       "forecast": np.arange(1.0, 21.0), "realized": np.arange(1.0, 21.0)})
    flags = pd.DataFrame({"CERT": range(20), "REPDTE": d, "eval_failure_within_4q": [False] * 18 + [True] * 2})
    a = R.alert_stats(R.alert_frame(fc, flags=flags))["lgbm"]
    assert a["n_fail"] == 2 and a["auc_fail"] == 1.0 and a["auc_top"] == 1.0
    assert a["fail_top_decile"] == 1.0 and a["rank_fail_median"] == pytest.approx(0.975)
    assert a["fail_by_decile"].tolist() == [0.0] * 9 + [1.0]
    flags["eval_failure_within_4q"] = [True] * 2 + [False] * 18             # faillites classees les MOINS risquees
    b = R.alert_stats(R.alert_frame(fc, flags=flags))["lgbm"]
    assert b["auc_fail"] == 0.0 and b["fail_top_decile"] == 0.0 and b["fail_by_decile"][0] == 1.0


# ---------------------------------------------------------------- 4. SHAP
@needs_panel
def test_shap_contributions_sum_to_forecast(sample, quick_model):
    """Somme des contributions + valeur de base = prevision ; une colonne par variable utilisee."""
    X = sample[P.feature_columns()].head(3000)
    c, base = R.contributions(quick_model, X)
    assert list(c.columns) == quick_model.num_cols_ + ["region"]
    assert np.abs(c.sum(axis=1).to_numpy() + base - quick_model.predict(X)).max() < 1e-9
    assert np.ptp(base) == 0 and c.abs().to_numpy().sum() > 0


def test_feature_families_cover_all_features():
    fam = R.feature_family()
    assert set(fam) == set(P.feature_columns()) and set(fam.values()) == set(R.FAMILY_ORDER)
    assert fam["ur_level"] == "macro de l'Etat" and fam["fedfunds"] == "macro nationale"
    assert fam["quarter"] == "calendrier" and fam["npl_ratio"] == fam["region"] == "banque"


def test_decile_profile_by_hand():
    x = pd.Series(np.arange(100.0))
    p = R.decile_profile(x, 2 * x)                                          # D1 = 0..9, D10 = 90..99
    assert p == pytest.approx({"d1": 9.0, "d5": 89.0, "d10": 189.0, "rho": 1.0})


# ---------------------------------------------------------------- 5. poids par l'age, periodes
def test_age_weights_by_hand():
    d = pd.Timestamp("2020-06-30")
    rep = pd.Series(pd.to_datetime(["2020-06-30", "2010-06-30", "2000-06-30"]))
    assert np.allclose(E.age_weights(rep, d, 10.0), [1.0, 0.5, 0.25], atol=1e-3)


class WeightRecorder:
    def tune(self, X_tr, y_tr, w_tr, X_val, y_val, w_val):
        self.w_tr, self.w_val = w_tr, w_val

    def fit(self, X, y, w):
        self.w = w
        return self

    def predict(self, X):
        return np.zeros(len(X))


@needs_panel
def test_age_weighting_in_protocol(panel):
    """age_half_life : poids d'entrainement = weight_quarter x 0,5^(age / demi-vie) ; la validation
    interne garde weight_quarter seul ; sans le parametre, rien ne change."""
    year, date = 2012, E.fold_decision_date(2012)
    plain, info0 = E.fit_fold(panel, WeightRecorder(), year, train_start="2000-01-01")
    aged, info1 = E.fit_fold(panel, WeightRecorder(), year, train_start="2000-01-01", age_half_life=10.0)
    assert info0 == info1                                                    # memes lignes, meme plafond
    train = panel[E.train_mask(panel, date, train_start="2000-01-01")].sort_values(["REPDTE", "CERT"])
    assert np.array_equal(plain.w, train["weight_quarter"].to_numpy())
    age = (date - train["REPDTE"]).dt.days.to_numpy() / 365.25
    assert np.allclose(aged.w, train["weight_quarter"].to_numpy() * 0.5 ** (age / 10.0))
    assert aged.w.max() < plain.w.max() and (aged.w / plain.w).min() < 0.45  # les lignes de 2000 pesent < moitie
    assert np.array_equal(aged.w_val, plain.w_val) and not np.array_equal(aged.w_tr, plain.w_tr)


def test_custom_periods_in_metrics():
    d = pd.Timestamp("2010-03-31")
    fc = pd.DataFrame({"CERT": [1, 1], "REPDTE": [d, d], "test_year": 2010, "model": ["naive", "x"],
                       "forecast": [1.0, 2.0], "realized": [2.0, 2.0]})
    w = pd.DataFrame({"CERT": [1], "REPDTE": [d], "weight_quarter": [1.0]})
    m = E.bank_metrics(fc, w, periods={"ma periode": (2010, 2010), "vide": (2011, 2012)})
    assert set(m["period"]) == {"ma periode"} and m.set_index("model").loc["x", "r2_vs_naive"] == 1.0


@pytest.mark.skipif(not R.FC_5C_FILE.exists(), reason="lancer srt_ml.robustness periods / survivor")
def test_variant_forecast_file(panel):
    fc = pd.read_parquet(R.FC_5C_FILE)
    assert not fc.duplicated(["model", "CERT", "REPDTE"]).any() and np.isfinite(fc["forecast"]).all()
    from backtest_vintage import check_last_year, settled                  # see tests/backtest_vintage.py
    test = panel[panel["REPDTE"].dt.year.isin(R.PERIOD_YEARS)]
    expected = int(settled(test["REPDTE"]).sum())
    for name in R.PERIOD_VARIANTS:
        if name in set(fc["model"]):
            assert ((fc["model"] == name) & settled(fc["REPDTE"])).sum() == expected
            check_last_year(fc[fc["model"] == name], test)
    if R.MIN1_NAME in set(fc["model"]):                                      # variante : plus de lignes de test
        assert (fc["model"] == R.MIN1_NAME).sum() > int(panel["REPDTE"].dt.year.between(2000, 2025).sum())


# ---------------------------------------------------------------- 6. min_future
@pytest.fixture(scope="module")
def target_inputs() -> pd.DataFrame:
    return T.load_inputs()


@pytest.mark.skipif(not T.OUT_FILE.exists(), reason="targets.parquet absent")
def test_min_future_default_changes_nothing(target_inputs):
    """Sans le parametre (ou avec 2), compute() redonne exactement targets.parquet."""
    stored = T.load()
    default, _ = T.compute(target_inputs)
    pd.testing.assert_frame_equal(default.reset_index(drop=True), stored, check_exact=True)
    explicit, _ = T.compute(target_inputs, min_future=T.MIN_FUTURE_QUARTERS)
    pd.testing.assert_frame_equal(explicit, default, check_exact=True)


@pytest.mark.skipif(not T.OUT_FILE.exists(), reason="targets.parquet absent")
def test_min_future_one(target_inputs):
    """Variante min_future = 1 : memes cibles pour les lignes a 2 trimestres de futur ou plus ; les
    lignes a 1 trimestre gagnent une cible (pertes de t+1 x 4 / encours moyen t, t+1) ; toujours
    aucune cible sans futur ; la regle vaut pour toutes les banques (fusions comprises)."""
    stored = T.load()
    v, _ = T.compute(target_inputs, min_future=1)
    v = v.reset_index(drop=True)
    assert v[["CERT", "REPDTE"]].equals(stored[["CERT", "REPDTE"]])
    two = stored["eval_n_future"] >= 2
    pd.testing.assert_series_equal(v.loc[two, "target_total"], stored.loc[two, "target_total"])
    assert (stored.loc[two & stored["eligible"], "eligible"] == v.loc[two & stored["eligible"], "eligible"]).all()
    one = v["eval_n_future"] == 1
    assert stored.loc[one, "target_total"].isna().all() and not stored.loc[one, "eligible"].any()
    assert v.loc[one, "eligible"].sum() > 15_000
    assert v.loc[v["eval_n_future"] == 0, "target_total"].isna().all()
    assert not v.loc[v["eval_n_future"] == 0, "eligible"].any()
    gained = v[one & v["eligible"]]
    assert set(gained["eval_exit_within_4q"].dropna().unique()) >= {"failure", "merger"}
    assert np.allclose(v[v["eligible"]].groupby("REPDTE")["weight_quarter"].sum(), 1.0)
    # a la main : Silicon Valley Bank (CERT 24735), dernier rapport 2022T4 -> ligne 2022T3
    r = v[(v["CERT"] == 24735) & (v["REPDTE"] == "2022-09-30")].iloc[0]
    b = target_inputs[target_inputs["CERT"] == 24735].set_index("REPDTE")
    q3, q4 = pd.Timestamp("2022-09-30"), pd.Timestamp("2022-12-31")
    expected = b.loc[q4, "nco_total"] * 4 / ((b.loc[q3, "loans_total"] + b.loc[q4, "loans_total"]) / 2) * 100
    assert r["eval_n_future"] == 1 and bool(r["eligible"]) and r["target_total"] == pytest.approx(expected)


# ---------------------------------------------------------------- modele de production
@needs_panel
def test_production_model_roundtrip(tmp_path, sample, quick_model):
    """Sauvegarde (texte LightGBM + JSON) puis relecture : memes previsions, y compris pour une
    region jamais vue ou une valeur manquante."""
    X = sample[P.feature_columns()].head(2000)
    meta = {"name": "essai", "params": quick_model.params, "n_trees": quick_model.n_trees,
            "use_stalp": quick_model.use_stalp, "num_cols": quick_model.num_cols_, "levels": quick_model.levels_}
    PROD.save_model(quick_model, meta, tmp_path)
    loaded, meta2 = PROD.load("essai", tmp_path)
    assert meta2["levels"] == quick_model.levels_ and meta2["num_cols"] == quick_model.num_cols_
    assert np.abs(loaded.predict(X) - quick_model.predict(X)).max() < 1e-9
    odd = X.head(50).assign(region="ailleurs", npl_ratio=np.nan)
    assert np.abs(loaded.predict(odd) - quick_model.predict(odd)).max() < 1e-9


@pytest.mark.skipif(not (PROD.MODEL_DIR / f"{PROD.PRODUCTION['name']}.json").exists(),
                    reason="lancer srt_ml.production train")
@pytest.mark.full_data
def test_production_model_trained_on_published_targets(panel):
    """Le modele sauvegarde : entraine jusqu'a la derniere cible ENTIEREMENT publiee a la date de
    decision du dernier call report, pas au-dela ; ses variables sont celles du catalogue."""
    model, meta = PROD.load()
    last, date = PROD.latest_decision_date()
    limit = pd.Timestamp(meta["train_limit"])
    assert pd.Timestamp(meta["decision_date"]) == date
    assert (limit.to_period("Q") + 4).end_time.normalize() + pd.Timedelta(days=60) <= date
    assert (limit.to_period("Q") + 5).end_time.normalize() + pd.Timedelta(days=60) > date
    assert meta["n_train"] == int(E.train_mask(panel, date, train_start=meta["train_start"]).sum())
    assert set(meta["num_cols"]) | {"region", "STALP"} == set(P.feature_columns())
    rows = panel[panel["REPDTE"] == limit].head(500)
    assert np.isfinite(model.predict(rows[P.feature_columns()])).all()
