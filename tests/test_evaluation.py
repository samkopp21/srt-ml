"""Tests du protocole de la brique 5 (src/srt_ml/evaluation.py) et des modeles 5a et 5b (models.py).

Necessitent data/processed/panel.parquet. Les tests de troncature reconstruisent (une seule fois) le
panel comme si les donnees s'arretaient au 31 mars 2008 (une trentaine de secondes)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso

from srt_ml import evaluation as E
from srt_ml import models as M
from srt_ml import panel as P

needs_panel = pytest.mark.skipif(not P.OUT_FILE.exists(),
                                 reason="panel.parquet absent : uv run python -m srt_ml.panel build")
LAG = pd.Timedelta(days=60)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return P.load(eligible_only=True)


# ---------------------------------------------------------------- dates des plis
def test_fold_dates_by_hand():
    t = E.fold_table().set_index("test_year")
    assert len(t) == 26
    assert t.loc[2000, "decision_date"] == pd.Timestamp("2000-05-30")
    assert t.loc[2000, "train_limit"] == pd.Timestamp("1999-03-31")
    assert t.loc[2008, "decision_date"] == pd.Timestamp("2008-05-30")
    assert t.loc[2008, "train_limit"] == pd.Timestamp("2007-03-31")
    assert t.loc[2025, "train_limit"] == pd.Timestamp("2024-03-31")


@needs_panel
def test_no_training_row_with_unpublished_target(panel):
    """Pour CHAQUE pli : toute ligne d'entrainement a sa fenetre de cible (t+1..t+4) publiee (fin de
    t+4 + 60 j) au plus tard a la date de decision du premier trimestre teste. Dates recalculees ici
    independamment d'evaluation.py ; la date de decision est lue dans le panel (colonne de la 3e)."""
    q = pd.Series(np.sort(panel["REPDTE"].unique()))
    window_end = (q.dt.to_period("Q") + 4).dt.end_time.dt.normalize()   # fin du trimestre t+4
    published = dict(zip(q, window_end + LAG))
    for year in range(E.FIRST_YEAR, E.LAST_YEAR + 1):
        first_test = pd.Timestamp(year=year, month=3, day=31)
        decision = panel.loc[panel["REPDTE"] == first_test, "decision_date"].iloc[0]
        assert decision == first_test + LAG == E.fold_decision_date(year)
        mask = E.train_mask(panel, E.fold_decision_date(year))
        train_q = pd.Series(np.sort(panel.loc[mask, "REPDTE"].unique()))
        assert (train_q.map(published) <= decision).all(), year
        assert train_q.max() == pd.Timestamp(year=year - 1, month=3, day=31), year
        assert train_q.max() < first_test                               # aucune ligne de test
        # le trimestre suivant la date limite n'etait PAS publiable : la regle n'est pas trop large
        nxt = (train_q.max().to_period("Q") + 1).end_time.normalize()
        assert published[nxt] > decision, year
        # toutes les lignes eligibles jusqu'a la date limite sont bien utilisees (fenetre croissante)
        assert mask.sum() == (panel["REPDTE"] <= train_q.max()).sum(), year


class Recorder:
    """Faux modele : enregistre ce que le protocole lui donne (montre aussi l'interface minimale)."""

    def tune(self, X_tr, y_tr, w_tr, X_val, y_val, w_val):
        self.tr_quarters = np.sort(X_tr["quarter_end"].unique()) if "quarter_end" in X_tr else None
        self.n_tr, self.n_val, self.y_tr_max, self.y_val_max = len(X_tr), len(X_val), y_tr.max(), y_val.max()

    def fit(self, X, y, w):
        self.n_fit, self.y_fit_min, self.y_fit_max = len(X), y.min(), y.max()
        return self

    def predict(self, X):
        return np.zeros(len(X))


@needs_panel
def test_inner_validation_split(panel):
    """Validation interne = 12 derniers trimestres de la fenetre ; entrainement interne = lignes dont
    la cible etait publiee a la date de decision du premier trimestre de validation (meme trou)."""
    year = 2010
    m, info = E.fit_fold(panel, Recorder(), year)
    limit = pd.Timestamp("2009-03-31")
    first_val = pd.Timestamp("2006-06-30")                               # 12 trimestres : 2006T2..2009T1
    inner_limit = pd.Timestamp("2005-06-30")                             # 2006T2 moins 4 trimestres
    assert info["train_limit"] == limit
    assert m.n_val == ((panel["REPDTE"] >= first_val) & (panel["REPDTE"] <= limit)).sum()
    assert m.n_tr == (panel["REPDTE"] <= inner_limit).sum()
    assert m.n_fit == (panel["REPDTE"] <= limit).sum() == info["n_train"]
    # cible d'entrainement plafonnee, cible de validation non plafonnee
    assert m.y_fit_max == pytest.approx(info["cap_high"]) and m.y_fit_min == pytest.approx(info["cap_low"])
    assert m.y_val_max > info["cap_high"]


# ---------------------------------------------------------------- plafond
@needs_panel
def test_cap_computed_on_training_rows_only(panel):
    year = 2009
    pred, info = E.run_fold(panel, M.NaiveModel(), year)
    y_train = panel.loc[panel["REPDTE"] <= pd.Timestamp("2008-03-31"), "target_total"]
    lo, hi = np.percentile(y_train, [0.1, 99.9])
    assert info["cap_low"] == pytest.approx(lo) and info["cap_high"] == pytest.approx(hi)
    # on change toutes les cibles posterieures a la date limite (dont le test) : ni le plafond ni les
    # previsions ne bougent ; le realise enregistre, lui, est bien la cible NON plafonnee du test
    later = panel["REPDTE"] > pd.Timestamp("2008-03-31")
    changed = panel.assign(target_total=panel["target_total"].where(~later, panel["target_total"] * 1000 + 50))
    pred2, info2 = E.run_fold(changed, M.NaiveModel(), year)
    assert (info2["cap_low"], info2["cap_high"]) == (info["cap_low"], info["cap_high"])
    assert np.array_equal(pred2["forecast"].to_numpy(), pred["forecast"].to_numpy())
    assert pred["realized"].max() > info["cap_high"]
    assert np.allclose(pred2["realized"], pred["realized"] * 1000 + 50)


# ---------------------------------------------------------------- troncature
ASOF_2008 = pd.Timestamp("2008-03-31")


@pytest.fixture(scope="module")
def trunc_2008() -> pd.DataFrame:
    """Panel reconstruit comme si FDIC et FRED s'arretaient au 31 mars 2008 (partage par les tests)."""
    return E.panel_asof(ASOF_2008)


@needs_panel
def test_fold_identical_on_panel_truncated_at_decision_date(panel, trunc_2008):
    """Pli 2008 refait avec un panel reconstruit comme si FDIC et FRED s'arretaient au 31 mars 2008
    (dernier trimestre publie a la date de decision, 30 mai 2008) : memes lignes d'entrainement, meme
    plafond, memes hyperparametres, memes coefficients et EXACTEMENT les memes previsions pour le
    trimestre teste (egalite bit a bit, a lot de lignes identique).
    Contre les previsions du pli complet (calculees par lot de 4 trimestres), la tolerance est de
    1e-12 : le produit matriciel n'arrondit pas pareil selon la taille du lot (ecart mesure 4e-16)."""
    year, asof, trunc = 2008, ASOF_2008, trunc_2008
    assert trunc["REPDTE"].max() == asof
    feats = P.feature_columns()
    for cls in (M.NaiveModel, M.LassoModel):
        pred, info = E.run_fold(panel, cls(), year)
        q1 = pred[pred["REPDTE"] == asof].sort_values("CERT")
        assert len(q1) > 7000
        full_model, _ = E.fit_fold(panel, cls(), year)
        model, info_t = E.fit_fold(trunc, cls(), year)
        for k in ("train_limit", "n_train", "cap_low", "cap_high"):
            assert info_t[k] == info[k], (cls.__name__, k)
        rows = trunc[trunc["REPDTE"] == asof].set_index("CERT").loc[q1["CERT"]]
        rows_full = panel[panel["REPDTE"] == asof].set_index("CERT").loc[q1["CERT"]]
        forecast = model.predict(rows[feats])
        assert np.array_equal(forecast, full_model.predict(rows_full[feats])), cls.__name__
        assert np.abs(forecast - q1["forecast"].to_numpy()).max() < 1e-12, cls.__name__
        if cls is M.LassoModel:
            assert model.info() == full_model.info()                      # alpha et coefficients
            assert model.info()["alpha"] == info["model_info"]["alpha"]


def _same(a, b, tol: float = 1e-12) -> bool:
    """Egalite de deux journaux de pli (dictionnaires, listes) : nombres decimaux a 1e-12 pres (comme les
    previsions en 5a), tout le reste (entiers, dates, textes, nombre d'arbres) exactement."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return bool(np.isclose(a, b, rtol=0.0, atol=tol)) or (np.isnan(a) and np.isnan(b))
    return a == b


class QuickForest(M.RandomForestModel):
    """Le random forest de 5b, meme code, avec moins d'arbres (pour que le test reste court)."""
    N_TREES, TUNE_TREES = 30, 10


@needs_panel
@pytest.mark.parametrize("cls", [M.LgbmModel, M.LgbmHuberModel, M.LgbmResidModel, QuickForest],
                         ids=["lgbm", "lgbm_huber", "lgbm_resid", "rf"])
def test_tree_models_identical_on_truncated_panel(panel, trunc_2008, cls):
    """Chaque modele de 5b, pli 2008, refait sur le panel tronque au 31 mars 2008 : memes lignes
    d'entrainement, meme plafond, memes hyperparametres (dont le nombre d'arbres) et memes previsions
    pour le trimestre teste. Pour garder un test court, la fenetre d'entrainement commence en 2000
    (train_start) ; l'egalite des variables sur TOUTE la fenetre depuis 1985 est verifiee a part
    (test suivant). Tolerance 1e-9 sur les previsions et 1e-12 sur les nombres decimaux du journal (RMSE
    de validation...) : la foret additionne ses arbres dans un ordre qui depend des processeurs (ecart
    d'arrondi de l'ordre de 1e-16, vu le 10/12/2026 sur val_rmse_leaf_100) ; entiers et textes exacts."""
    year, start, feats = 2008, "2000-01-01", P.feature_columns()
    full_model, info = E.fit_fold(panel, cls(), year, train_start=start)
    model, info_t = E.fit_fold(trunc_2008, cls(), year, train_start=start)
    assert _same(info_t, info), (info_t, info)
    assert info["train_limit"] == pd.Timestamp("2007-03-31")
    assert _same(model.info(), full_model.info()), (model.info(), full_model.info())
    rows_full = panel[panel["REPDTE"] == ASOF_2008].sort_values("CERT")
    rows = trunc_2008[trunc_2008["REPDTE"] == ASOF_2008].set_index("CERT").loc[rows_full["CERT"]]
    assert len(rows) > 7000
    forecast = model.predict(rows[feats])
    assert np.isfinite(forecast).all() and forecast.std() > 0.1
    assert np.abs(forecast - full_model.predict(rows_full[feats])).max() < 1e-9


@needs_panel
def test_training_features_identical_on_truncated_panel(panel, trunc_2008):
    """Les variables des lignes d'entrainement du pli 2008 (toute la fenetre depuis 1985) et celles
    du trimestre teste sont identiques dans le panel complet et dans le panel tronque : un modele
    deterministe ne peut donc pas voir le futur par ses variables."""
    cols = ["CERT", "REPDTE", *P.feature_columns()]
    date = E.fold_decision_date(2008)
    a = panel.loc[E.train_mask(panel, date), cols].sort_values(["REPDTE", "CERT"]).reset_index(drop=True)
    b = trunc_2008.loc[E.train_mask(trunc_2008, date), cols].sort_values(["REPDTE", "CERT"]).reset_index(drop=True)
    assert len(a) > 900_000
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    # trimestre teste : dans le panel tronque ces lignes n'ont pas encore de cible (donc pas « eligibles »),
    # on les retrouve par leur CERT
    a = panel.loc[panel["REPDTE"] == ASOF_2008, cols].sort_values("CERT").reset_index(drop=True)
    b = trunc_2008[trunc_2008["REPDTE"] == ASOF_2008].set_index("CERT").loc[a["CERT"]].reset_index()[cols]
    assert len(a) > 7000
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# ---------------------------------------------------------------- modeles 5b
def test_stratified_subsample_by_hand():
    """Un quart des lignes de CHAQUE trimestre (reconnu a son poids), tirage reproductible."""
    w = np.array([0.125] * 8 + [0.25] * 4 + [0.125] * 8)                 # 16 lignes d'un trimestre, 4 d'un autre
    keep = M.stratified_subsample(w, 0.25)
    assert len(keep) == 5 and (np.diff(keep) > 0).all()
    assert (w[keep] == 0.125).sum() == 4 and (w[keep] == 0.25).sum() == 1
    assert np.array_equal(keep, M.stratified_subsample(w, 0.25))
    assert np.array_equal(M.stratified_subsample(w, 1.0), np.arange(20))


@needs_panel
def test_lgbm_resid_is_naive_plus_predicted_gap(panel):
    """lgbm_resid : prevision = naif + sortie des arbres ; les arbres sont entraines sur (cible -
    naif ramene aux bornes de la cible recue) ; une valeur manquante ou un Etat inconnu ne bloque pas."""
    s = panel.sample(20_000, random_state=2)
    feats = P.feature_columns()
    X, y, w = s[feats], s["target_total"].clip(-2, 15).to_numpy(), s["weight_quarter"].to_numpy()
    params = {"num_leaves": 7, "min_data_in_leaf": 50, "learning_rate": 0.1, "feature_fraction": 0.8}
    m = M.LgbmResidModel(params=params, n_trees=20, use_stalp=True).fit(X, y, w)
    naive = M.NaiveModel().fit(X, y).predict(X)
    assert naive.max() > y.max()                                          # le bornage du naif sert a quelque chose
    assert np.array_equal(m._learn_target(X, y), y - np.clip(naive, y.min(), y.max()))
    gap = m.booster_.predict(m._matrix(X, True)[0])
    assert np.allclose(m.predict(X), naive + gap)
    assert np.abs(gap).max() < 17                                         # ecart borne comme la cible
    odd = X.head(50).assign(STALP="ZZ", npl_ratio=np.nan)                 # Etat jamais vu, variable manquante
    assert np.isfinite(m.predict(odd)).all()
    assert m._matrix(X, True)[1][-2:] == ["region", "STALP"] and "STALP" not in m._matrix(X, False)[1]


@needs_panel
def test_forest_preparation(panel):
    """Random forest : STALP ecarte, region en indicatrices, valeurs manquantes acceptees."""
    s = panel.sample(5_000, random_state=3)
    X, y, w = s[P.feature_columns()], s["target_total"].clip(-2, 15).to_numpy(), s["weight_quarter"].to_numpy()
    assert X.isna().any().any()
    m = QuickForest(min_samples_leaf=25).fit(X, y, w)
    assert "STALP" not in m.names_ and sum(n.startswith("region_") for n in m.names_) == s["region"].nunique()
    pred = m.predict(X)
    assert np.isfinite(pred).all() and y.min() <= pred.min() and pred.max() <= y.max()   # moyenne de cibles


# ---------------------------------------------------------------- naif
def test_naive_by_hand():
    train = pd.DataFrame({"nco_rate_4q": [0.0] * 5, "nco_rate_q": [0.0] * 5})
    m = M.NaiveModel().fit(train, np.array([0.1, 0.2, 0.3, 5.0, -1.0]), None)   # mediane = 0,2
    X = pd.DataFrame({"nco_rate_4q": [1.2, np.nan, np.nan, -0.4],
                      "nco_rate_q": [9.9, 0.8, np.nan, np.nan]})
    assert m.predict(X).tolist() == [1.2, 0.8, 0.2, -0.4]
    assert m.info() == {"median": 0.2, "n_nco_rate_4q": 2, "n_nco_rate_q": 1, "n_mediane": 1}


@needs_panel
def test_naive_on_a_real_bank(panel):
    """JPMorgan (CERT 628), 2023T1 : la prevision naive du pli 2023 est son nco_rate_4q."""
    pred, _ = E.run_fold(panel, M.NaiveModel(), 2023)
    row = panel[(panel["CERT"] == 628) & (panel["REPDTE"] == "2023-03-31")].iloc[0]
    got = pred[(pred["CERT"] == 628) & (pred["REPDTE"] == "2023-03-31")].iloc[0]
    assert got["forecast"] == row["nco_rate_4q"] and got["realized"] == row["target_total"]


# ---------------------------------------------------------------- LASSO
@needs_panel
def test_lasso_matches_sklearn(panel):
    """Le LASSO resolu sur le resume (G, q) donne les memes coefficients que sklearn.Lasso pondere
    sur les lignes, et la preparation fait ce qui est annonce."""
    s = panel.sample(20_000, random_state=1)
    X, y, w = s[P.feature_columns()], s["target_total"].clip(-2, 15).to_numpy(), s["weight_quarter"].to_numpy()
    m = M.LassoModel(alpha=0.02).fit(X, y, w)
    Xs = m._standardized(X)
    ref = Lasso(alpha=0.02, tol=1e-10, max_iter=100_000).fit(Xs, y, sample_weight=w / w.sum() * len(w))
    assert np.abs(ref.coef_ - m.coef_).max() < 1e-6
    assert ref.intercept_ == pytest.approx(m.intercept_)
    assert np.allclose(m.predict(X), ref.predict(Xs))
    names = m.names_
    assert "STALP" not in names and "ur_level_x_change" in names
    assert {"miss_rwa", "miss_loan_growth_3y", "miss_share_re_sub"} <= set(names)
    assert sum(n.startswith("region_") for n in names) == s["region"].nunique()
    assert not np.isnan(Xs).any()
    D = m._design(X, learn=False)
    i = names.index("npl_ratio")                                          # plafonnee aux centiles 0,5 / 99,5
    lo, hi = np.nanpercentile(s["npl_ratio"], [0.5, 99.5])
    assert D[:, i].min() == pytest.approx(lo) and D[:, i].max() == pytest.approx(hi)
    j = names.index("miss_loan_growth_3y")
    assert np.array_equal(D[:, j] == 1, s["loan_growth_3y"].isna().to_numpy())


# ---------------------------------------------------------------- metriques
def test_bank_metrics_by_hand():
    d = pd.Timestamp("2010-03-31")
    fc = pd.DataFrame({"CERT": [1, 2, 1, 2], "REPDTE": [d] * 4, "test_year": 2010,
                       "model": ["naive", "naive", "x", "x"],
                       "forecast": [1.0, 0.0, 2.0, 1.0], "realized": [2.0, 2.0, 2.0, 2.0]})
    w = pd.DataFrame({"CERT": [1, 2], "REPDTE": [d, d], "weight_quarter": [0.75, 0.25]})
    m = E.bank_metrics(fc, w).set_index(["period", "model"])
    # naive : erreurs -1 et -2 -> MSE = 0,75 x 1 + 0,25 x 4 = 1,75 ; MAE = 0,75 + 0,5 = 1,25
    assert m.loc[("2000-2025", "naive"), "rmse"] == pytest.approx(np.sqrt(1.75))
    assert m.loc[("2000-2025", "naive"), "mae"] == pytest.approx(1.25)
    # x : erreurs 0 et -1 -> MSE = 0,25 ; R2 vs naif = 1 - 0,25 / 1,75
    assert m.loc[("crise 2007-10", "x"), "rmse"] == pytest.approx(0.5)
    assert m.loc[("crise 2007-10", "x"), "r2_vs_naive"] == pytest.approx(1 - 0.25 / 1.75)


def test_dollar_metrics_by_hand():
    d1, d2 = pd.Timestamp("2010-03-31"), pd.Timestamp("2010-06-30")
    frame = pd.DataFrame({
        "CERT": [1, 2, 3, 1, 2, 3], "REPDTE": [d1] * 3 + [d2] * 3,
        "group": ["top100", "hors_top100", "hors_top100"] * 2,
        "loans_total": [1000.0, 100.0, 300.0, 1000.0, 100.0, 300.0],          # encours connu en t
        "target_avg_loans": [1200.0, 100.0, 100.0, 1000.0, 200.0, 200.0]})    # encours moyen de la cible
    fc = pd.DataFrame({
        "CERT": [1, 2, 3, 1, 2, 3, 99], "REPDTE": [d1] * 3 + [d2] * 3 + [d1], "test_year": 2010,
        "model": "naive", "forecast": [1.0, 2.0, 4.0, 2.0, 0.0, 4.0, 50.0],
        "realized": [2.0, 1.0, 3.0, 1.0, 2.0, 4.0, 50.0]})                    # CERT 99 hors perimetre
    s = E.dollar_series(fc, frame).set_index(["group", "REPDTE"])
    # hors top 100, d1 : prevision (2x100 + 4x300) / 400 = 3,5 ; realise (1x100 + 3x100) / 200 = 2
    assert s.loc[("hors_top100", d1), "forecast"] == pytest.approx(3.5)
    assert s.loc[("hors_top100", d1), "realized"] == pytest.approx(2.0)
    # toutes, d1 : prevision (1000 + 200 + 1200) / 1400 ; realise (2400 + 100 + 300) / 1400 = 2
    assert s.loc[("toutes", d1), "forecast"] == pytest.approx(2400 / 1400)
    assert s.loc[("toutes", d1), "realized"] == pytest.approx(2.0)
    # hors top 100, d2 : prevision (0 + 1200) / 400 = 3 ; realise (400 + 800) / 400 = 3
    m = E.series_metrics(s.reset_index().assign(model="naive")).set_index(["period", "group", "model"])
    a = m.loc[("crise 2007-10", "hors_top100", "naive")]
    assert a["n"] == 2
    assert a["rmse"] == pytest.approx(np.sqrt((1.5 ** 2 + 0.0) / 2)) and a["mae"] == pytest.approx(0.75)
    # top 100 : erreurs -1 puis +1
    assert m.loc[("2000-2025", "top100", "naive"), "rmse"] == pytest.approx(1.0)


def test_aggregate_floor_by_hand():
    """Plancher a 0 de la prevision AGREGEE : un groupe dont la somme ponderee est negative passe a
    0 ; un groupe positif ne bouge pas, meme s'il contient une banque a prevision negative ; les
    previsions par banque ne sont jamais modifiees."""
    d1, d2 = pd.Timestamp("2005-03-31"), pd.Timestamp("2005-06-30")
    frame = pd.DataFrame({
        "CERT": [1, 2, 3, 1, 2, 3], "REPDTE": [d1] * 3 + [d2] * 3,
        "group": ["top100", "hors_top100", "hors_top100"] * 2,
        "loans_total": [1000.0, 100.0, 300.0] * 2, "target_avg_loans": [1000.0, 100.0, 300.0] * 2})
    fc = pd.DataFrame({
        "CERT": [1, 2, 3, 1, 2, 3], "REPDTE": [d1] * 3 + [d2] * 3, "test_year": 2005, "model": "naive",
        "forecast": [0.5, -2.0, 0.2, 0.5, -0.4, 0.4],          # hors top 100 : d1 negatif, d2 positif
        "realized": [0.3, 0.1, 0.1, 0.3, 0.1, 0.1]})
    before = fc.copy()
    raw = E.dollar_series(fc, frame)
    s = E.floor_aggregate(raw).set_index(["group", "REPDTE"])
    pd.testing.assert_frame_equal(fc, before)                              # previsions par banque intactes
    # hors top 100, d1 : (-2 x 100 + 0,2 x 300) / 400 = -0,35 -> 0 ; d2 : (-40 + 120) / 400 = +0,2 inchange
    assert s.loc[("hors_top100", d1), "forecast_raw"] == pytest.approx(-0.35)
    assert s.loc[("hors_top100", d1), "forecast"] == 0.0 and s.loc[("hors_top100", d1), "floored"]
    assert s.loc[("hors_top100", d2), "forecast"] == pytest.approx(0.2)
    assert not s.loc[("hors_top100", d2), "floored"]
    assert int(s["floored"].sum()) == 1                                    # top 100 et « toutes » positifs
    assert s.loc[("toutes", d1), "forecast"] == pytest.approx((500 - 200 + 60) / 1400)
    # erreurs hors top 100 (realise 0,1) : sans plancher -0,45 et +0,1 ; avec plancher -0,1 et +0,1
    m_raw = E.series_metrics(raw).set_index(["period", "group", "model"])
    m = E.series_metrics(s.reset_index()).set_index(["period", "group", "model"])
    key = ("2000-06", "hors_top100", "naive")
    assert m_raw.loc[key, "rmse"] == pytest.approx(np.sqrt((0.45 ** 2 + 0.1 ** 2) / 2))
    assert m.loc[key, "rmse"] == pytest.approx(0.1) and m.loc[key, "mae"] == pytest.approx(0.1)
    assert m.loc[("2000-06", "top100", "naive"), "rmse"] == m_raw.loc[("2000-06", "top100", "naive"), "rmse"]


# ---------------------------------------------------------------- fichier des previsions
def test_save_forecasts_keeps_other_models(tmp_path):
    path = tmp_path / "f.parquet"
    d = pd.Timestamp("2010-03-31")
    base = pd.DataFrame({"CERT": [1, 2], "REPDTE": [d, d], "test_year": 2010, "realized": [0.5, 0.6]})
    E.save_forecasts(base.assign(forecast=[1.0, 2.0]), "a", path)
    E.save_forecasts(base.assign(forecast=[3.0, 4.0]), "b", path)
    out = E.save_forecasts(base.assign(forecast=[5.0, 6.0]), "a", path)       # relance de « a »
    assert list(out.columns) == E.FORECAST_COLUMNS
    got = pd.read_parquet(path).set_index(["model", "CERT"])["forecast"]
    assert got.to_dict() == {("b", 1): 3.0, ("b", 2): 4.0, ("a", 1): 5.0, ("a", 2): 6.0}


@pytest.mark.skipif(not E.FORECAST_FILE.exists(), reason="lancer srt_ml.evaluation run --model naive")
def test_forecast_file_rows(panel):
    """Chaque modele a exactement une prevision par ligne eligible des annees de test (annees closes ;
    derniere annee a 1 % pres apres une mise a jour des donnees : voir tests/backtest_vintage.py)."""
    from backtest_vintage import check_last_year, settled
    fc = pd.read_parquet(E.FORECAST_FILE)
    test = panel[panel["REPDTE"].dt.year.between(E.FIRST_YEAR, E.LAST_YEAR)]
    expected = int(settled(test["REPDTE"]).sum())
    assert not fc.duplicated(["model", "CERT", "REPDTE"]).any()
    assert fc.groupby("model").size().nunique() == 1                       # memes lignes pour tous les modeles
    assert (fc[settled(fc["REPDTE"])].groupby("model").size() == expected).all()
    check_last_year(fc[fc["model"] == fc["model"].iloc[0]], test)
    assert (fc["test_year"] == fc["REPDTE"].dt.year).all()
    assert np.isfinite(fc["forecast"]).all()
