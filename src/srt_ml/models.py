"""Brique 5 : les MODELES par banque (5a : naif et LASSO ; 5b : random forest et trois LightGBM).

Interface commune (voir docs/protocol_5.md), utilisee par src/srt_ml/evaluation.py :
- fit(X, y, w)  : X = tableau pandas des variables brutes de panel.feature_columns(), y = cible
                  d'entrainement (deja plafonnee par le protocole), w = poids des lignes ;
- predict(X)    : une prevision par ligne (% annualise, comme la cible) ;
- tune(...)     : OPTIONNEL, choix des hyperparametres sur le decoupage interne fourni par le protocole ;
- info()        : OPTIONNEL, dictionnaire enregistre dans le journal des plis.
Toute la preparation des variables (plafonds, medianes, moyennes, ecarts-types) est apprise dans
fit / tune sur les lignes d'entrainement recues, jamais sur les lignes a prevoir.

Pour ajouter un modele : ecrire une classe avec fit et predict, puis l'ajouter a REGISTRY.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path


# ---------------------------------------------------------------------------
# Naif : les pertes passees de la banque
# ---------------------------------------------------------------------------
class NaiveModel:
    """Prevision = nco_rate_4q de la banque (pertes de ses 4 derniers trimestres) ; si absent,
    nco_rate_q (dernier trimestre annualise) ; si absent, mediane de la cible d'entrainement."""

    LEVELS = ("nco_rate_4q", "nco_rate_q", "mediane")

    def fit(self, X: pd.DataFrame, y, w=None) -> NaiveModel:
        self.median_ = float(np.median(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        r4 = X["nco_rate_4q"].to_numpy(dtype=float, na_value=np.nan)
        r1 = X["nco_rate_q"].to_numpy(dtype=float, na_value=np.nan)
        level = np.where(~np.isnan(r4), 0, np.where(~np.isnan(r1), 1, 2))
        self.fallback_counts_ = {name: int((level == i).sum()) for i, name in enumerate(self.LEVELS)}
        return np.where(level == 0, r4, np.where(level == 1, r1, self.median_))

    def info(self) -> dict:
        """Nombre de lignes du dernier predict par niveau de repli, et mediane d'entrainement."""
        return {"median": self.median_, **{f"n_{k}": v for k, v in self.fallback_counts_.items()}}


# ---------------------------------------------------------------------------
# LASSO
# ---------------------------------------------------------------------------
def weighted_gram(D: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray, yc: np.ndarray,
                  chunk: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """G = Xs' W Xs et q = Xs' W yc, ou Xs = (D - mu) / sd, calcules par blocs de lignes (memoire).
    G est la matrice des correlations ponderees des variables, q leurs covariances avec la cible."""
    p = D.shape[1]
    G, q = np.zeros((p, p)), np.zeros(p)
    for i in range(0, len(D), chunk):
        C = (D[i:i + chunk] - mu) / sd
        Cw = C * w[i:i + chunk, None]
        G += C.T @ Cw
        q += Cw.T @ yc[i:i + chunk]
    return G, q


def lasso_from_gram(G: np.ndarray, q: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Coefficients du LASSO  min_b  1/2 b'Gb - q'b + alpha |b|_1  pour chaque alpha (decroissants).

    C'est EXACTEMENT le LASSO pondere sur les n lignes (1/2 somme w_i (y_i - x_i b)^2 + alpha |b|_1,
    poids de somme 1) : ce probleme ne depend des donnees que par G et q. On le ramene a un petit
    probleme equivalent de p lignes (R'R = G, R'z = q, par valeurs propres) resolu par scikit-learn
    (lasso_path). Renvoie un tableau (p, nombre d'alphas). Verifie contre sklearn.Lasso dans les tests."""
    lam, V = np.linalg.eigh(G)
    keep = lam > lam.max() * 1e-10            # variables redondantes (indicatrices) : valeurs propres nulles
    R = np.sqrt(lam[keep])[:, None] * V[:, keep].T
    z = (V[:, keep].T @ q) / np.sqrt(lam[keep])
    k = len(z)                                # sklearn divise l'erreur par le nombre de lignes (k)
    _, coefs, _ = lasso_path(R, z, alphas=np.asarray(alphas, dtype=float) / k, tol=1e-8,
                             max_iter=200_000)
    return coefs


class LassoModel:
    """LASSO pondere sur variables standardisees.

    Preparation (apprise sur l'entrainement recu) :
    1. STALP ecarte (trop de modalites) ; region et quarter en variables indicatrices ;
    2. variables continues plafonnees aux centiles CLIP_PCT de l'entrainement ;
    3. indicateurs de valeur manquante (MISSING_FLAGS) ; valeurs manquantes -> mediane d'entrainement ;
    4. interaction ur_level x ur_change_yoy (decision 3e), calculee apres plafonnement et imputation ;
    5. standardisation (moyenne et ecart-type ponderes de l'entrainement).
    Penalite alpha choisie par tune() sur le decoupage interne du protocole (grille de N_ALPHAS
    valeurs de alpha_max a alpha_max x ALPHA_MIN_RATIO ; alpha_max = plus petite penalite qui annule
    tous les coefficients)."""

    DROP = ("STALP",)
    DUMMIES = {"region": None, "quarter": (1, 2, 3, 4)}      # None = modalites vues a l'entrainement
    NO_CLIP = ("sahm_flag",)                                 # + toutes les colonnes booleennes
    CLIP_PCT = (0.5, 99.5)
    MISSING_FLAGS = {
        "miss_rwa": ("tier1_rwa", "total_rwa"),
        "miss_loan_growth_3y": ("loan_growth_3y",),
        "miss_share_re_sub": ("share_re_res", "share_re_cre", "share_re_cons"),
    }
    INTERACTIONS = {"ur_level_x_change": ("ur_level", "ur_change_yoy")}
    N_ALPHAS = 25
    ALPHA_MIN_RATIO = 1e-4

    def __init__(self, alpha: float | None = None):
        self.alpha = alpha
        self.tuning_: dict = {}

    # ----- preparation des variables
    def _learn_columns(self, X: pd.DataFrame) -> None:
        skip = set(self.DROP) | set(self.DUMMIES)
        self.num_cols_ = [c for c in X.columns if c not in skip]
        no_clip = set(self.NO_CLIP) | {c for c in self.num_cols_ if X[c].dtype == bool}
        self.clip_idx_ = np.array([i for i, c in enumerate(self.num_cols_) if c not in no_clip])
        self.levels_ = {c: (sorted(X[c].dropna().unique()) if lv is None else list(lv))
                        for c, lv in self.DUMMIES.items()}
        self.names_ = (self.num_cols_ + list(self.MISSING_FLAGS) + list(self.INTERACTIONS)
                       + [f"{c}_{v}" for c, lv in self.levels_.items() for v in lv])

    def _design(self, X: pd.DataFrame, learn: bool) -> np.ndarray:
        """Tableau numerique (lignes x variables preparees), AVANT standardisation."""
        if learn:
            self._learn_columns(X)
        num = X[self.num_cols_].to_numpy(dtype=float, na_value=np.nan)
        ci = self.clip_idx_
        if learn:
            self.lo_, self.hi_ = np.nanpercentile(num[:, ci], self.CLIP_PCT, axis=0)
        num[:, ci] = np.clip(num[:, ci], self.lo_, self.hi_)            # NaN reste NaN
        pos = {c: i for i, c in enumerate(self.num_cols_)}
        flags = [np.isnan(num[:, [pos[c] for c in cols]]).any(axis=1).astype(float)
                 for cols in self.MISSING_FLAGS.values()]
        if learn:
            med = np.nanmedian(num, axis=0)
            self.med_ = np.where(np.isnan(med), 0.0, med)               # colonne entierement vide
        num = np.where(np.isnan(num), self.med_, num)
        inter = [num[:, pos[a]] * num[:, pos[b]] for a, b in self.INTERACTIONS.values()]
        dummies = []
        for c, lv in self.levels_.items():
            codes = pd.Categorical(X[c], categories=lv).codes           # modalite inconnue : -1
            dummies.append((codes[:, None] == np.arange(len(lv))[None, :]).astype(float))
        return np.column_stack([num, *flags, *inter, *dummies])

    def _prepare(self, X: pd.DataFrame, y, w) -> tuple[np.ndarray, np.ndarray]:
        """Apprend la preparation sur (X, w) et renvoie G, q (voir weighted_gram)."""
        D = self._design(X, learn=True)
        w = np.asarray(w, dtype=float)
        w = w / w.sum()
        y = np.asarray(y, dtype=float)
        self.mu_ = w @ D
        sd = np.sqrt(np.maximum(w @ (D - self.mu_) ** 2, 0.0))
        self.sd_ = np.where(sd < 1e-12, 1.0, sd)                        # colonne constante : coefficient 0
        self.intercept_ = float(w @ y)
        return weighted_gram(D, w, self.mu_, self.sd_, y - self.intercept_)

    def _standardized(self, X: pd.DataFrame) -> np.ndarray:
        return (self._design(X, learn=False) - self.mu_) / self.sd_

    # ----- interface
    def tune(self, X_tr, y_tr, w_tr, X_val, y_val, w_val) -> None:
        """Choisit alpha : chemin LASSO sur l'entrainement interne, erreur quadratique ponderee
        sur la validation interne (cible non plafonnee)."""
        G, q = self._prepare(X_tr, y_tr, w_tr)
        alpha_max = float(np.abs(q).max())
        alphas = alpha_max * np.logspace(0, np.log10(self.ALPHA_MIN_RATIO), self.N_ALPHAS)
        coefs = lasso_from_gram(G, q, alphas)
        pred = self.intercept_ + self._standardized(X_val) @ coefs      # (lignes, alphas)
        wv = np.asarray(w_val, dtype=float)
        err = (wv / wv.sum()) @ (pred - np.asarray(y_val, dtype=float)[:, None]) ** 2
        best = int(np.argmin(err))
        self.alpha = float(alphas[best])
        self.tuning_ = {"alpha_ratio": float(alphas[best] / alpha_max), "alpha_rank": best,
                        "alpha_at_edge": bool(best == len(alphas) - 1),
                        "val_rmse": float(np.sqrt(err[best])), "val_rmse_alpha_max": float(np.sqrt(err[0]))}

    def fit(self, X: pd.DataFrame, y, w) -> LassoModel:
        if self.alpha is None:
            raise ValueError("alpha non choisi : appeler tune() ou passer alpha au constructeur")
        G, q = self._prepare(X, y, w)
        alpha_max = float(np.abs(q).max())
        # chemin court de alpha_max vers alpha (departs a chaud), on garde le dernier
        path = np.geomspace(alpha_max, self.alpha, 8) if self.alpha < alpha_max else [self.alpha]
        self.coef_ = lasso_from_gram(G, q, np.asarray(path))[:, -1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.intercept_ + self._standardized(X) @ self.coef_

    def info(self) -> dict:
        """alpha, nombre de variables gardees, coefficients standardises non nuls (points de taux de
        pertes pour +1 ecart-type de la variable)."""
        nz = np.abs(self.coef_) > 1e-10
        return {"alpha": self.alpha, **self.tuning_, "n_variables": len(self.coef_),
                "n_nonzero": int(nz.sum()),
                "coef": {n: float(c) for n, c, k in zip(self.names_, self.coef_, nz) if k}}


# ---------------------------------------------------------------------------
# LightGBM (5b)
# ---------------------------------------------------------------------------
def category_codes(values: pd.Series, levels: list) -> np.ndarray:
    """Numero (0, 1, 2...) de la modalite de chaque ligne dans `levels` ; valeur manquante (NaN) pour
    une modalite absente de `levels` (jamais vue a l'entrainement) ou non renseignee."""
    code = {v: float(i) for i, v in enumerate(levels)}
    return np.array([code.get(v, np.nan) for v in values.to_numpy(dtype=object)], dtype=float)


def stratified_subsample(w: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Positions (triees) d'un sous-echantillon stratifie par trimestre : on garde `fraction` des
    lignes de CHAQUE trimestre. Le modele ne recoit pas la date ; les lignes d'un meme trimestre se
    reconnaissent a leur poids (weight_quarter = 1 / nombre de banques eligibles du trimestre)."""
    if fraction >= 1:
        return np.arange(len(w))
    rng = np.random.default_rng(seed)
    order = np.argsort(w, kind="stable")
    bounds = np.flatnonzero(np.diff(w[order])) + 1
    keep = [rng.choice(g, size=max(1, round(len(g) * fraction)), replace=False)
            for g in np.split(order, bounds)]
    return np.sort(np.concatenate(keep))
class LgbmModel:
    """LightGBM (arbres de decision additionnes un par un, chacun corrigeant l'erreur des precedents).

    Preparation (apprise sur l'entrainement recu) : AUCUNE imputation ni plafonnement des variables
    (LightGBM gere les valeurs manquantes et n'est pas sensible aux valeurs extremes des variables) ;
    region en categorie (modalites vues a l'entrainement, une modalite inconnue = valeur manquante) ;
    STALP (56 Etats) en categorie SEULEMENT si la validation interne est meilleure avec.
    Lignes ponderees par le poids recu (weight_quarter), ramene a une moyenne de 1.

    Hyperparametres choisis par tune() sur le decoupage interne du protocole : une configuration de
    base (BASE) et des variantes qui changent UN reglage a la fois (VARIANTS) ; pour chacune, le
    nombre d'arbres est fixe par arret precoce (on arrete quand l'erreur quadratique ponderee de la
    validation interne, cible non plafonnee, n'a plus baisse depuis PATIENCE arbres). On garde la
    meilleure, on essaie d'y ajouter STALP, puis fit() reentraine sur toute la fenetre avec ces
    reglages et ce nombre d'arbres. Calcul reproductible (graine fixe, mode deterministe).

    Temps de calcul : la recherche des hyperparametres se fait sur un SOUS-ECHANTILLON de
    l'entrainement interne, stratifie par trimestre (TUNE_FRACTION des lignes de chaque trimestre,
    tirage a graine fixe ; min_data_in_leaf reduit dans la meme proportion pour garder des feuilles
    de meme taille relative). La validation interne et l'entrainement final utilisent toutes les lignes."""

    OBJECTIVE: dict = {"objective": "regression"}            # erreur quadratique
    BASE = {"num_leaves": 31, "min_data_in_leaf": 200, "learning_rate": 0.1, "feature_fraction": 0.8}
    VARIANTS = ({}, {"num_leaves": 15}, {"num_leaves": 63}, {"min_data_in_leaf": 1000},
                {"feature_fraction": 0.5}, {"learning_rate": 0.05})
    CATEGORICAL = ("region",)
    OPTIONAL_CATEGORICAL = ("STALP",)
    MAX_TREES = 1000
    PATIENCE = 20
    TUNE_FRACTION = 0.25
    FIXED = {"max_bin": 255, "deterministic": True, "force_row_wise": True, "seed": 0,
             "feature_pre_filter": False, "verbosity": -1}

    def __init__(self, params: dict | None = None, n_trees: int | None = None, use_stalp: bool = False):
        self.params, self.n_trees, self.use_stalp = params, n_trees, use_stalp
        self.tuning_: dict = {}

    # ----- preparation
    def _learn_columns(self, X: pd.DataFrame) -> None:
        cats = self.CATEGORICAL + self.OPTIONAL_CATEGORICAL
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in cats}
        self.num_cols_ = [c for c in X.columns if c not in cats]

    def _matrix(self, X: pd.DataFrame, use_stalp: bool) -> tuple[np.ndarray, list[str], list[str]]:
        """Tableau numerique (valeurs manquantes gardees), noms des colonnes, colonnes categorielles."""
        cats = list(self.CATEGORICAL) + (list(self.OPTIONAL_CATEGORICAL) if use_stalp else [])
        cols = [X[self.num_cols_].to_numpy(dtype=float, na_value=np.nan)]
        for c in cats:
            cols.append(category_codes(X[c], self.levels_[c])[:, None])   # modalite inconnue : manquante
        return np.hstack(cols), self.num_cols_ + cats, cats

    def _dataset(self, X, label, w, use_stalp: bool, reference=None):
        import lightgbm as lgb
        A, names, cats = self._matrix(X, use_stalp)
        w = np.asarray(w, dtype=float)
        return lgb.Dataset(A, label=np.asarray(label, dtype=float), weight=w / w.mean(), feature_name=names,
                           categorical_feature=cats, reference=reference,
                           params={k: self.FIXED[k] for k in ("max_bin", "feature_pre_filter", "verbosity")})

    # ----- ce que l'on prevoit (redefini par LgbmResidModel)
    def _learn_target(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """Cible donnee aux arbres pour les lignes d'entrainement."""
        return y

    def _val_target(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return y

    def _baseline(self, X: pd.DataFrame):
        """Ce qu'on ajoute a la sortie des arbres pour obtenir la prevision."""
        return 0.0

    # ----- interface
    def tune(self, X_tr, y_tr, w_tr, X_val, y_val, w_val) -> None:
        import lightgbm as lgb
        self._learn_columns(X_tr)
        lab_tr = self._learn_target(X_tr, np.asarray(y_tr, dtype=float))      # apprise sur TOUT l'entrainement interne
        lab_val = self._val_target(X_val, np.asarray(y_val, dtype=float))
        keep = stratified_subsample(np.asarray(w_tr, dtype=float), self.TUNE_FRACTION)
        X_tr, lab_tr, w_tr = X_tr.iloc[keep], lab_tr[keep], np.asarray(w_tr, dtype=float)[keep]

        def trials(configs: list[dict], use_stalp: bool) -> list[dict]:
            dtr = self._dataset(X_tr, lab_tr, w_tr, use_stalp)
            dval = self._dataset(X_val, lab_val, w_val, use_stalp, reference=dtr)
            out = []
            for p in configs:
                leaf = max(20, round(p["min_data_in_leaf"] * self.TUNE_FRACTION))
                b = lgb.train({**self.FIXED, **self.OBJECTIVE, **p, "min_data_in_leaf": leaf, "metric": "l2"},
                              dtr, self.MAX_TREES, valid_sets=[dval],
                              callbacks=[lgb.early_stopping(self.PATIENCE, verbose=False)])
                out.append({"params": p, "use_stalp": use_stalp, "n_trees": int(b.best_iteration),
                            "val_rmse": float(np.sqrt(b.best_score["valid_0"]["l2"]))})
            return out

        res = trials([{**self.BASE, **v} for v in self.VARIANTS], use_stalp=False)
        best = min(res, key=lambda r: r["val_rmse"])
        with_stalp = trials([best["params"]], use_stalp=True)[0]
        chosen = with_stalp if with_stalp["val_rmse"] < best["val_rmse"] else best
        self.params, self.n_trees, self.use_stalp = chosen["params"], chosen["n_trees"], chosen["use_stalp"]
        self.tuning_ = {"val_rmse": chosen["val_rmse"], "val_rmse_base": res[0]["val_rmse"],
                        "val_rmse_stalp": with_stalp["val_rmse"], "val_rmse_sans_stalp": best["val_rmse"],
                        "config_rank": res.index(best), "n_trees_at_max": bool(chosen["n_trees"] >= self.MAX_TREES)}

    def fit(self, X: pd.DataFrame, y, w) -> LgbmModel:
        import lightgbm as lgb
        if self.params is None or self.n_trees is None:
            raise ValueError("hyperparametres non choisis : appeler tune() ou les passer au constructeur")
        self._learn_columns(X)
        ds = self._dataset(X, self._learn_target(X, np.asarray(y, dtype=float)), w, self.use_stalp)
        self.booster_ = lgb.train({**self.FIXED, **self.OBJECTIVE, **self.params}, ds, self.n_trees)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._baseline(X) + self.booster_.predict(self._matrix(X, self.use_stalp)[0])

    def info(self) -> dict:
        return {**self.params, "n_trees": self.n_trees, "use_stalp": bool(self.use_stalp), **self.tuning_}


class LgbmHuberModel(LgbmModel):
    """Meme modele avec une perte de Huber : quadratique tant que l'erreur est sous HUBER_DELTA
    points, lineaire au-dela (une ligne tres mal prevue pese moins sur l'entrainement). Le choix des
    hyperparametres et l'evaluation restent en erreur quadratique sur la cible non plafonnee."""

    HUBER_DELTA = 2.0                                        # points de taux de pertes
    OBJECTIVE = {"objective": "huber", "alpha": HUBER_DELTA}


class LgbmResidModel(LgbmModel):
    """LightGBM sur l'ECART au naif : les arbres prevoient (cible - naif), prevision = naif + ecart
    prevu. Naif = NaiveModel (nco_rate_4q, sinon nco_rate_q, sinon mediane d'entrainement).

    Detail : la cible d'entrainement recue est plafonnee par le protocole ; pour l'ecart
    d'entrainement, le naif est donc ramene aux MEMES bornes (min et max de la cible recue). Sans
    cela, un preteur a 80 % de pertes passees et 85 % de pertes futures (plafonnees a ~14 %) donnerait
    un ecart de -66 points, pur artefact du plafond. La prevision, elle, part du naif NON borne."""

    def _learn_target(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        self.naive_ = NaiveModel().fit(X, y)
        return y - np.clip(self.naive_.predict(X), y.min(), y.max())

    def _val_target(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return y - self.naive_.predict(X)        # erreur de (naif + ecart) contre la cible non plafonnee

    def _baseline(self, X: pd.DataFrame) -> np.ndarray:
        return self.naive_.predict(X)


# ---------------------------------------------------------------------------
# Random forest (5b)
# ---------------------------------------------------------------------------
class RandomForestModel:
    """Random forest de scikit-learn (moyenne d'arbres independants, chacun construit sur un
    echantillon de lignes et, a chaque coupure, sur un tiers des variables tire au hasard).

    Preparation : STALP ecarte, region en variables indicatrices (modalites vues a l'entrainement),
    valeurs manquantes laissees telles quelles (gerees par scikit-learn >= 1.4).
    Pour tenir le temps de calcul : chaque arbre est construit sur MAX_SAMPLES lignes tirees au
    hasard dans la fenetre d'entrainement (sous-echantillonnage par arbre), feuilles d'au moins
    min_samples_leaf lignes. Lignes ponderees par le poids recu.
    tune() choisit min_samples_leaf dans GRID sur le decoupage interne (TUNE_TREES arbres par essai,
    erreur quadratique ponderee sur la cible non plafonnee) ; fit() reentraine avec N_TREES arbres."""

    DROP = ("STALP",)
    DUMMIES = ("region",)
    GRID = (25, 100)                 # min_samples_leaf
    MAX_FEATURES = 1 / 3
    MAX_SAMPLES = 50_000
    N_TREES = 150
    TUNE_TREES = 40

    def __init__(self, min_samples_leaf: int | None = None):
        self.min_samples_leaf = min_samples_leaf
        self.tuning_: dict = {}

    def _learn_columns(self, X: pd.DataFrame) -> None:
        skip = set(self.DROP) | set(self.DUMMIES)
        self.num_cols_ = [c for c in X.columns if c not in skip]
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in self.DUMMIES}
        self.names_ = self.num_cols_ + [f"{c}_{v}" for c, lv in self.levels_.items() for v in lv]

    def _matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = [X[self.num_cols_].to_numpy(dtype=np.float32, na_value=np.nan)]
        for c, lv in self.levels_.items():
            codes = category_codes(X[c], lv)                            # modalite inconnue : que des 0
            cols.append((codes[:, None] == np.arange(len(lv))[None, :]).astype(np.float32))
        return np.ascontiguousarray(np.hstack(cols))

    def _forest(self, A: np.ndarray, y, w, leaf: int, n_trees: int):
        from sklearn.ensemble import RandomForestRegressor
        w = np.asarray(w, dtype=float)
        rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=leaf, max_features=self.MAX_FEATURES,
                                   max_samples=min(self.MAX_SAMPLES, len(A)), bootstrap=True, n_jobs=-1,
                                   random_state=0)
        return rf.fit(A, np.asarray(y, dtype=float), sample_weight=w / w.mean())

    def tune(self, X_tr, y_tr, w_tr, X_val, y_val, w_val) -> None:
        self._learn_columns(X_tr)
        A_tr, A_val = self._matrix(X_tr), self._matrix(X_val)
        wv = np.asarray(w_val, dtype=float)
        yv = np.asarray(y_val, dtype=float)
        rmse = {}
        for leaf in self.GRID:
            pred = self._forest(A_tr, y_tr, w_tr, leaf, self.TUNE_TREES).predict(A_val)
            rmse[leaf] = float(np.sqrt((wv / wv.sum()) @ (pred - yv) ** 2))
        self.min_samples_leaf = min(rmse, key=rmse.get)
        self.tuning_ = {"val_rmse": rmse[self.min_samples_leaf],
                        **{f"val_rmse_leaf_{k}": v for k, v in rmse.items()}}

    def fit(self, X: pd.DataFrame, y, w) -> RandomForestModel:
        if self.min_samples_leaf is None:
            raise ValueError("min_samples_leaf non choisi : appeler tune() ou le passer au constructeur")
        self._learn_columns(X)
        self.forest_ = self._forest(self._matrix(X), y, w, self.min_samples_leaf, self.N_TREES)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forest_.predict(self._matrix(X))

    def info(self) -> dict:
        return {"min_samples_leaf": int(self.min_samples_leaf), "max_features": self.MAX_FEATURES,
                "max_samples": self.MAX_SAMPLES, "n_trees": self.N_TREES, **self.tuning_}


REGISTRY = {"naive": NaiveModel, "lasso": LassoModel, "rf": RandomForestModel, "lgbm": LgbmModel,
            "lgbm_huber": LgbmHuberModel, "lgbm_resid": LgbmResidModel}
