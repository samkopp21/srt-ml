"""Brique 5c : TESTS DE ROBUSTESSE, importance des variables, choix du modele de production.

Commandes (dans l'ordre ; `all` les enchaine) :
    uv run python -m srt_ml.robustness ar         # 1. AR « panel » (quelques secondes)
    uv run python -m srt_ml.robustness ens        # 2. moyenne lgbm + rf, ajoutee a bank_forecasts.parquet
    uv run python -m srt_ml.robustness shap       # 4. valeurs SHAP de lgbm, plis 2008, 2015, 2025 (~2 min)
    uv run python -m srt_ml.robustness periods    # 5. lgbm depuis 2000 et lgbm pondere par l'age (~13 min)
    uv run python -m srt_ml.robustness survivor   # 6. cible avec 1 trimestre de futur minimum (~12 min)
    uv run python -m srt_ml.robustness report     # 3 + 7. alerte precoce, figures, docs/model_5c.md

Tout suit le protocole de docs/protocol_5.md (evaluation.py). Ce module ne modifie ni targets.parquet
ni panel.parquet ; les variantes partielles (plis 2010-2025, cible min 1) vont dans des fichiers a
part (bank_forecasts_5c.parquet) pour ne pas se melanger aux modeles complets.

RAPPEL : les colonnes eval_* (faillite dans les 4 trimestres...) regardent le futur. Elles servent
ici a EVALUER les previsions (point 3 et 6), jamais comme variables d'entree.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from srt_ml import agg_model as AGG
from srt_ml import evaluation as E
from srt_ml import features as F
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import target as T
from srt_ml.config import DATA_PROCESSED, ROOT

KEYS = ["CERT", "REPDTE"]
AR_PANEL_FILE = DATA_PROCESSED / "ar_panel_forecasts.parquet"
FC_5C_FILE = DATA_PROCESSED / "bank_forecasts_5c.parquet"       # variantes (plis partiels, cible min 1)
FOLDS_5C_FILE = DATA_PROCESSED / "bank_folds_5c.parquet"
SHAP_FILE = DATA_PROCESSED / "shap_values_5c.parquet"
TARGETS_MIN1_FILE = DATA_PROCESSED / "targets_min1.parquet"


def _write(df: pd.DataFrame, path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 1. AR « panel » : l'AR de la brique 4 avec la MEME information que les modeles par banque
# ---------------------------------------------------------------------------
RATE_LAGS = ["rate_lag0", "rate_lag1", "rate_lag2", "rate_lag3"]
# nom -> (retard d'information en trimestres, desaisonnalisation en temps reel)
AR_MODELS = {"ar_panel": (0, True), "ar_panel_lag1": (1, True), "ar_panel_nsa": (0, False)}


def panel_realized() -> pd.DataFrame:
    """Realise agrege du panel par groupe et trimestre t, sur TOUTE la periode (1985 ->) : meme
    definition que le realise des metriques en dollars (E.dollar_series : banques commerciales
    eligibles presentes en t, composition figee en t)."""
    p = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, "eligible", E.TARGET])
    p = p[p["eligible"] & p[E.TARGET].notna()]
    fc = pd.DataFrame({"CERT": p["CERT"].to_numpy(), "REPDTE": p["REPDTE"].to_numpy(), "model": "x",
                       "forecast": 0.0, "realized": p[E.TARGET].to_numpy()})
    return E.dollar_series(fc)[["group", "REPDTE", "realized"]]


def panel_rates() -> pd.DataFrame:
    """Taux de pertes trimestriel agrege du panel par groupe (perimetre 3f : somme des pertes x 4 /
    somme des encours, P.commercial_rates), index = trimestre. Le taux de t ne depend que du call
    report de t. Serie BRUTE (non desaisonnalisee : le T4 est toujours plus haut)."""
    return P.commercial_rates().rename(columns={"rest": "hors_top100", "all": "toutes"})


def seasonal_factors(r: pd.Series) -> pd.Series:
    """Facteurs saisonniers multiplicatifs (un par trimestre de l'annee, moyenne 1), methode du
    rapport a la moyenne mobile : taux / moyenne mobile centree sur un an, moyenne par trimestre.
    `r` ne doit contenir que des taux DEJA CONNUS (index = trimestres)."""
    cma = (0.5 * r.shift(2) + r.shift(1) + r + r.shift(-1) + 0.5 * r.shift(-2)) / 4
    ratio = (r / cma).dropna()
    s = ratio.groupby(ratio.index.quarter).mean()
    return s / s.mean()


def lag_table(r: pd.Series, target: pd.Series, info_lag: int) -> pd.DataFrame:
    """Une ligne par trimestre t : rate_lag0..3 = taux des trimestres t - info_lag, ..., t - info_lag
    - 3 ; target = realise agrege du panel pour t (pertes t+1..t+4 ; index = date de fin de t)."""
    idx = pd.period_range(r.index.min(), r.index.max(), freq="Q")
    df = pd.DataFrame({"REPDTE": idx.end_time.normalize()})
    for k, col in enumerate(RATE_LAGS):
        df[col] = r.reindex(idx - (info_lag + k)).to_numpy()
    df["target"] = target.reindex(df["REPDTE"]).to_numpy()
    return df


def ar_panel_forecasts(rates: pd.DataFrame, realized: pd.DataFrame, name: str = "ar_panel",
                       info_lag: int = 0, seasonal: bool = True,
                       years=range(E.FIRST_YEAR, E.LAST_YEAR + 1)) -> pd.DataFrame:
    """AR de la brique 4 (regression lineaire de la cible sur 1, 2 ou 4 taux passes ; nombre de
    retards choisi par AGG.tune : validation chronologique interne, 6 blocs de 4 trimestres, trou de
    4) sur le taux agrege du PANEL, dans le PROTOCOLE de la brique 5 : un modele par annee de test Y,
    entraine sur les trimestres dont la cible etait publiee a la date de decision du pli
    (E.published_by : dernier = 31 mars Y-1).

    info_lag = 0 : le taux de t est connu a la date de decision de t (call report de t, comme pour les
    modeles par banque) ; info_lag = 1 : taux de t-1 seulement (comme les series Fed de la brique 4).
    seasonal = True : taux desaisonnalises EN TEMPS REEL (la brique 4 utilisait les series
    desaisonnalisees par la Fed) : facteurs estimes, pour chaque pli, sur les seuls taux connus a sa
    date de decision (trimestres <= T1 de Y - info_lag), puis figes pour l'annee.
    Cible et realise = realise agrege du panel (celui qui sert a juger tous les modeles)."""
    out = []
    for g in E.GROUPS:
        r = rates[g].dropna()
        target = realized[realized["group"] == g].set_index("REPDTE")["realized"]
        for y in years:
            factors = pd.Series(1.0, index=[1, 2, 3, 4])
            if seasonal:
                factors = seasonal_factors(r[r.index <= pd.Period(f"{y}Q1", "Q") - info_lag])
            d = lag_table(r / r.index.quarter.map(factors).to_numpy(), target, info_lag)
            ok = E.published_by(d["REPDTE"], E.fold_decision_date(y))
            train = d[ok].dropna(subset=["target", *RATE_LAGS])
            as_b4 = train.rename(columns=dict(zip(RATE_LAGS, AGG.AR_LAGS)))    # noms attendus par AGG.tune
            k = int(AGG.tune("ar", as_b4))
            est = LinearRegression().fit(train[RATE_LAGS[:k]].to_numpy(), train["target"].to_numpy())
            test = d[d["REPDTE"].dt.year == y].dropna(subset=RATE_LAGS)
            out.append(pd.DataFrame({
                "model": name, "group": g, "REPDTE": test["REPDTE"].to_numpy(), "test_year": y,
                "forecast": est.predict(test[RATE_LAGS[:k]].to_numpy()),
                "realized": test["target"].to_numpy(), "n_lags": k,
                "train_limit": train["REPDTE"].max(), "n_train": len(train),
                "factor_q4": float(factors[4])}))
    return pd.concat(out, ignore_index=True)


def run_ar_panel(verbose: bool = True) -> pd.DataFrame:
    rates, real = panel_rates(), panel_realized()
    out = pd.concat([ar_panel_forecasts(rates, real, name, lag, seasonal)
                     for name, (lag, seasonal) in AR_MODELS.items()], ignore_index=True)
    _write(out, AR_PANEL_FILE)
    if verbose:
        print(f"AR panel : {len(out)} previsions ({len(AR_MODELS)} variantes x 3 groupes) -> {AR_PANEL_FILE}")
    return out


def dollar_all(fc: pd.DataFrame) -> pd.DataFrame:
    """Series en dollars de tous les modeles sur les MEMES trimestres : modeles par banque, AR de la
    brique 4 (b4_ar) et AR panel ; prevision agregee planchee a 0 pour tous."""
    raw, _ = E.dollar_comparison(fc)
    ar = pd.read_parquet(AR_PANEL_FILE)
    ar = ar[ar["REPDTE"].isin(raw["REPDTE"].unique())][["model", "group", "REPDTE", "forecast", "realized"]]
    return E.floor_aggregate(pd.concat([raw, ar], ignore_index=True))


# ---------------------------------------------------------------------------
# 2. Moyenne lgbm + rf
# ---------------------------------------------------------------------------
ENS_NAME, ENS_MEMBERS = "ens", ("lgbm", "rf")


def make_ensemble(fc: pd.DataFrame, members=ENS_MEMBERS) -> pd.DataFrame:
    """Moyenne simple des previsions par banque des modeles `members` (memes lignes exigees).
    Aucun reentrainement : part des previsions hors echantillon deja calculees."""
    parts = [fc[fc["model"] == m].set_index(KEYS).sort_index() for m in members]
    if any(len(p) == 0 for p in parts) or any(not p.index.equals(parts[0].index) for p in parts[1:]):
        raise ValueError(f"Les modeles {members} n'ont pas les memes lignes")
    out = parts[0][["test_year", "realized"]].copy()
    out["forecast"] = np.mean([p["forecast"].to_numpy() for p in parts], axis=0)
    return out.reset_index()


def run_ensemble(verbose: bool = True) -> pd.DataFrame:
    ens = make_ensemble(E.load_forecasts(list(ENS_MEMBERS)))
    E.save_forecasts(ens, ENS_NAME)
    if verbose:
        print(f"{ENS_NAME} = moyenne de {' et '.join(ENS_MEMBERS)} : {len(ens):,} previsions -> {E.FORECAST_FILE}")
        print("\n".join(E.summary_lines(ENS_NAME)))
    return ens


# ---------------------------------------------------------------------------
# 3. Alerte precoce par banque (evaluation seulement)
# ---------------------------------------------------------------------------
ALERT_YEARS = (2007, 2008, 2009, 2010, 2011)
ALERT_MODELS = ("lgbm", "naive")
TOP_SHARE = 0.10                       # « decile le plus risque »


def alert_frame(fc: pd.DataFrame, years=ALERT_YEARS, models=ALERT_MODELS,
                flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lignes de test des plis `years` avec, par modele et par trimestre : rank_pct = rang (0 a 1) de
    la prevision parmi les banques du meme trimestre ; top_loss = la banque est dans le decile de
    pertes REALISEES le plus eleve du trimestre ; failure = eval_failure_within_4q (lu dans le panel,
    pour l'evaluation uniquement)."""
    if flags is None:
        flags = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, "eval_failure_within_4q"])
    d = fc[fc["model"].isin(models) & fc["test_year"].isin(years)].merge(
        flags, on=KEYS, how="left", validate="many_to_one")
    by = [d["model"], d["REPDTE"]]
    d["rank_pct"] = d.groupby(by)["forecast"].rank(pct=True)
    d["top_loss"] = d.groupby(by)["realized"].rank(pct=True, method="first") > 1 - TOP_SHARE
    return d.rename(columns={"eval_failure_within_4q": "failure"})


def alert_stats(d: pd.DataFrame) -> dict:
    """Par modele : AUC du rang de la prevision pour reperer (a) les futures faillites, (b) le decile
    de pertes realisees le plus eleve ; courbes ROC ; rang des futures faillites ; part des futures
    faillites par decile de prevision."""
    from sklearn.metrics import roc_auc_score, roc_curve
    out = {}
    for m, x in d.groupby("model"):
        fail = x["failure"].to_numpy(dtype=bool)
        decile = np.minimum((x["rank_pct"].to_numpy() * 10 - 1e-9).astype(int), 9)       # 0 = moins risque
        res = {"n": len(x), "n_fail": int(fail.sum()),
               "auc_fail": float(roc_auc_score(fail, x["rank_pct"])),
               "auc_fail_raw": float(roc_auc_score(fail, x["forecast"])),
               "auc_top": float(roc_auc_score(x["top_loss"], x["rank_pct"])),
               "rank_fail_median": float(x.loc[fail, "rank_pct"].median()),
               "rank_other_median": float(x.loc[~fail, "rank_pct"].median()),
               "fail_top_decile": float((x.loc[fail, "rank_pct"] > 1 - TOP_SHARE).mean()),
               "fail_top_quintile": float((x.loc[fail, "rank_pct"] > 0.8).mean()),
               "top_loss_top_decile": float((x.loc[x["top_loss"], "rank_pct"] > 1 - TOP_SHARE).mean()),
               "fail_by_decile": np.bincount(decile[fail], minlength=10) / fail.sum(),
               "roc_fail": roc_curve(fail, x["rank_pct"])[:2],
               "roc_top": roc_curve(x["top_loss"], x["rank_pct"])[:2]}
        out[m] = res
    return out


# ---------------------------------------------------------------------------
# 4. Importance des variables : valeurs SHAP natives de LightGBM
# ---------------------------------------------------------------------------
SHAP_YEARS = (2008, 2015, 2025)
FAMILIES = {"macro_etat": "macro de l'Etat", "macro_nationale": "macro nationale", "calendrier": "calendrier"}
FAMILY_ORDER = ["banque", "macro de l'Etat", "macro nationale", "calendrier"]


def feature_family() -> dict[str, str]:
    """Variable -> famille (banque, macro de l'Etat, macro nationale, calendrier), d'apres le champ
    group de config/features.yaml. Tout ce qui decrit la banque (taille, composition, capital,
    qualite, pertes passees, region du siege...) est « banque »."""
    return {v: FAMILIES.get(spec["group"], "banque") for v, spec in F.catalogue().items()}


def contributions(model: M.LgbmModel, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Valeurs SHAP (TreeSHAP exact, calcul natif LightGBM : predict(pred_contrib=True)) : une colonne
    par variable, en points de taux de pertes ; pour chaque ligne, somme des contributions + valeur
    de base = prevision. Renvoie (contributions, valeur de base)."""
    A, names, _ = model._matrix(X, model.use_stalp)
    c = model.booster_.predict(A, pred_contrib=True)
    return pd.DataFrame(c[:, :-1], columns=names, index=X.index), c[:, -1]


def run_shap(years=SHAP_YEARS, max_rows: int | None = None, verbose: bool = True) -> pd.DataFrame:
    """Reentraine lgbm sur chaque pli (meme code, calcul deterministe : memes previsions que
    bank_forecasts.parquet, verifie) et calcule les valeurs SHAP des lignes de test. max_rows :
    sous-echantillon de lignes de test par pli (None = toutes)."""
    panel = P.load(eligible_only=True)
    feats = P.feature_columns()
    stored = E.load_forecasts(["lgbm"]).set_index(KEYS)["forecast"]
    frames = []
    for y in years:
        t0 = time.time()
        model, _ = E.fit_fold(panel, M.LgbmModel(), y)
        test = E.test_rows(panel, y)
        if max_rows is not None and len(test) > max_rows:
            test = test.sample(max_rows, random_state=0).sort_values(["REPDTE", "CERT"])
        c, base = contributions(model, test[feats])
        pred = model.predict(test[feats])
        if np.abs(c.sum(axis=1).to_numpy() + base - pred).max() > 1e-6:
            raise ValueError("SHAP : somme des contributions differente de la prevision")
        gap = float(np.abs(pred - stored.reindex(pd.MultiIndex.from_frame(test[KEYS])).to_numpy()).max())
        c = c.reindex(columns=feats, fill_value=0.0).astype("float32").add_prefix("shap_")   # STALP non garde : 0
        c.insert(0, "base", base)
        c.insert(0, "forecast", pred)
        c.insert(0, "test_year", y)
        frames.append(pd.concat([test[KEYS], c], axis=1))
        if verbose:
            print(f"  SHAP pli {y} : {len(test):,} lignes, ecart max avec les previsions enregistrees "
                  f"{gap:.1e}, {time.time() - t0:.0f} s", flush=True)
    out = pd.concat(frames, ignore_index=True)
    _write(out, SHAP_FILE)
    return out


def shap_joined() -> pd.DataFrame:
    """Valeurs SHAP + variables, poids et top100 des memes lignes."""
    sv = pd.read_parquet(SHAP_FILE)
    cols = [*KEYS, *P.feature_columns(), E.WEIGHT]
    return sv.merge(pd.read_parquet(P.OUT_FILE, columns=cols), on=KEYS, how="left", validate="one_to_one")


def shap_importance(sj: pd.DataFrame) -> pd.DataFrame:
    """Moyenne ponderee (weight_quarter) de |SHAP| par variable. Colonnes : un pli par colonne
    ("2008"...), "moyenne" (moyenne des plis), "hors_top100" et "top100" (plis reunis), "family"."""
    feats = P.feature_columns()
    S = sj[[f"shap_{v}" for v in feats]].abs().to_numpy()
    w = sj[E.WEIGHT].to_numpy()

    def wmean(mask):
        return (S[mask] * w[mask, None]).sum(axis=0) / w[mask].sum()

    out = pd.DataFrame(index=feats)
    years = sorted(sj["test_year"].unique())
    for y in years:
        out[str(y)] = wmean((sj["test_year"] == y).to_numpy())
    out["moyenne"] = out[[str(y) for y in years]].mean(axis=1)
    top = sj["top100"].to_numpy(dtype=bool)
    out["hors_top100"], out["top100"] = wmean(~top), wmean(top)
    out["family"] = pd.Series(feature_family())
    return out.sort_values("moyenne", ascending=False)


def decile_profile(x: pd.Series, y: pd.Series) -> dict:
    """Moyenne de y par decile de x (methode de 3e : deciles par rang) : D1, D5, D10 et correlation
    de Spearman entre le numero du decile et la moyenne."""
    ok = x.notna() & y.notna()
    x, y = x[ok].astype(float), y[ok]
    dec = pd.qcut(x.rank(method="first"), 10, labels=False)
    mean = y.groupby(dec).mean()
    rho = pd.Series(range(10)).corr(pd.Series(mean.to_numpy()), method="spearman")
    return {"d1": float(mean.iloc[0]), "d5": float(mean.iloc[4]), "d10": float(mean.iloc[9]), "rho": float(rho)}


def shap_effects(sj: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Sens des effets : pour chaque variable, contribution SHAP moyenne par decile de la variable
    (lignes de test des plis SHAP) et, pour comparer, relation brute de 3e : cible moyenne par decile
    de la variable sur toutes les lignes eligibles (toutes periodes melangees)."""
    raw = pd.read_parquet(P.OUT_FILE, columns=[*variables, "eligible", E.TARGET])
    raw = raw[raw["eligible"]]
    rows = []
    for v in variables:
        s = decile_profile(sj[v], sj[f"shap_{v}"])
        r = decile_profile(raw[v], raw[E.TARGET])
        rows.append({"variable": v, **{f"shap_{k}": val for k, val in s.items()},
                     **{f"raw_{k}": val for k, val in r.items()}})
    return pd.DataFrame(rows).set_index("variable")


# ---------------------------------------------------------------------------
# 5. Periode d'entrainement
# ---------------------------------------------------------------------------
PERIOD_YEARS = range(2010, 2026)
AGE_HALF_LIFE = 10.0                   # annees
PERIOD_VARIANTS = {"lgbm_2000": {"train_start": "2000-01-01"}, "lgbm_age": {"age_half_life": AGE_HALF_LIFE}}
PERIOD_LABELS = {"lgbm": "(a) depuis 1985, trimestres egalises", "lgbm_2000": "(b) depuis 2000",
                 "lgbm_age": "(c) depuis 1985, demi-vie 10 ans"}
PERIODS_5 = {"2010-2025": (2010, 2025), "2010": (2010, 2010), "2011-19": (2011, 2019),
             "Covid 2020-21": (2020, 2021), "2022-25": (2022, 2025)}


def run_periods() -> None:
    """Variantes (b) et (c) de lgbm sur les annees de test 2010-2025 ; (a) = lgbm deja calcule."""
    panel = P.load(eligible_only=True)
    for name, kw in PERIOD_VARIANTS.items():
        E.run(M.LgbmModel, name, years=PERIOD_YEARS, panel=panel, forecast_file=FC_5C_FILE,
              folds_file=FOLDS_5C_FILE, **kw)


def period_forecasts() -> pd.DataFrame:
    """Previsions des trois variantes et du naif sur les memes lignes (annees de test 2010-2025)."""
    base = E.load_forecasts(["naive", "lgbm"])
    base = base[base["test_year"].isin(PERIOD_YEARS)]
    return pd.concat([base, E.load_forecasts(list(PERIOD_VARIANTS), FC_5C_FILE)], ignore_index=True)


def period_metrics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(erreurs par banque, erreurs en dollars, series en dollars) par periode de PERIODS_5."""
    fc = period_forecasts()
    bank = E.bank_metrics(fc, periods=PERIODS_5)
    raw, _ = E.dollar_comparison(fc)
    series = E.floor_aggregate(raw)
    return bank, E.series_metrics(series, periods=PERIODS_5), series


# ---------------------------------------------------------------------------
# 6. Biais du survivant : cible avec au moins 1 trimestre de futur (toutes les banques)
# ---------------------------------------------------------------------------
MIN1_NAME = "lgbm_min1"
REPLACED = ["eligible", "exclusion_reason", "weight_quarter", *T.TARGET_COLUMNS, *T.EVAL_COLUMNS]


def min_future_targets(rebuild: bool = False) -> pd.DataFrame:
    """Table des cibles calculee avec min_future = 1 (meme code que 3d, T.compute), ecrite dans un
    fichier SEPARE (targets_min1.parquet). targets.parquet n'est pas touche."""
    if rebuild or not TARGETS_MIN1_FILE.exists():
        out, _ = T.compute(T.load_inputs(), min_future=1)
        _write(out, TARGETS_MIN1_FILE)
    return pd.read_parquet(TARGETS_MIN1_FILE)


def variant_panel() -> pd.DataFrame:
    """Lignes eligibles du panel de la variante : memes variables que panel.parquet, colonnes de
    cible et de selection remplacees par celles de targets_min1.parquet (en memoire)."""
    full = P.load(eligible_only=False)
    v = min_future_targets()[[*KEYS, *REPLACED]]
    out = full.drop(columns=REPLACED).merge(v, on=KEYS, how="left", validate="one_to_one")
    return out[out["eligible"]].reset_index(drop=True)


def run_survivor() -> None:
    min_future_targets(rebuild=True)
    E.run(M.LgbmModel, MIN1_NAME, panel=variant_panel(), forecast_file=FC_5C_FILE, folds_file=FOLDS_5C_FILE)


def survivor_stats() -> dict:
    """Compare lgbm (cible min 2) et lgbm_min1 (cible min 1) : sur les lignes communes (meme cible),
    sur les lignes pre-faillite, et sur les lignes ajoutees par la variante (1 seul trimestre de futur)."""
    base = E.load_forecasts(["lgbm"]).set_index(KEYS)
    var = E.load_forecasts([MIN1_NAME], FC_5C_FILE).set_index(KEYS)
    flags = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, E.WEIGHT, "eval_failure_within_4q", "eval_n_future"]
                            ).set_index(KEYS)
    j = base[["forecast", "realized", "test_year"]].join(var["forecast"].rename("forecast_min1"), how="inner")
    j = j.join(flags)
    fail = j["eval_failure_within_4q"].to_numpy(dtype=bool)

    def rmse(col, mask, weighted=True):
        w = j.loc[mask, E.WEIGHT] if weighted else pd.Series(1.0, index=j.index[mask])
        return float(np.sqrt((w * (j.loc[mask, col] - j.loc[mask, "realized"]) ** 2).sum() / w.sum()))

    allrows = np.ones(len(j), bool)
    new = var[~var.index.isin(base.index)].join(flags)
    new_fail = new["eval_failure_within_4q"].to_numpy(dtype=bool)
    tv = min_future_targets()
    t0 = pd.read_parquet(T.OUT_FILE, columns=["eligible", "eval_failure_within_4q"])
    return {
        "n_eligible_base": int(t0["eligible"].sum()), "n_eligible_min1": int(tv["eligible"].sum()),
        "n_fail_base": int((t0["eligible"] & t0["eval_failure_within_4q"]).sum()),
        "n_fail_min1": int((tv["eligible"] & tv["eval_failure_within_4q"]).sum()),
        "n_common": len(j), "corr": float(j["forecast"].corr(j["forecast_min1"])),
        "mean_abs_diff": float((j["forecast"] - j["forecast_min1"]).abs().mean()),
        "rmse_base": rmse("forecast", allrows), "rmse_min1": rmse("forecast_min1", allrows),
        "n_fail_common": int(fail.sum()),
        "fail_forecast_base": float(j.loc[fail, "forecast"].mean()),
        "fail_forecast_min1": float(j.loc[fail, "forecast_min1"].mean()),
        "fail_realized": float(j.loc[fail, "realized"].mean()),
        "fail_rmse_base": rmse("forecast", fail, weighted=False),
        "fail_rmse_min1": rmse("forecast_min1", fail, weighted=False),
        "n_new": len(new), "n_new_fail": int(new_fail.sum()),
        "new_fail_forecast": float(new.loc[new_fail, "forecast"].mean()),
        "new_fail_realized": float(new.loc[new_fail, "realized"].mean()),
        "new_other_forecast": float(new.loc[~new_fail, "forecast"].mean()),
        "new_other_realized": float(new.loc[~new_fail, "realized"].mean()),
    }


def failure_cost_table(model: str = "lgbm") -> pd.DataFrame:
    """Faillites a cout FDIC connu (bank_exits.failure_cost, milliers de $) ayant une prevision
    hors echantillon : pour chaque banque, la ligne de test la plus ancienne dans les 4 trimestres
    avant la faillite (environ un an avant). cost_pct = cout FDIC / encours de prets de cette ligne
    x 100 ; forecast et realized = taux de pertes annualise prevu et declare (%)."""
    ex = pd.read_parquet(T.EXITS_FILE, columns=["CERT", "status", "failure_cost"])
    ex = ex[(ex["status"].astype(str) == "failure") & ex["failure_cost"].notna()]
    fc = E.load_forecasts([model])
    flags = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, "eval_failure_within_4q"])
    fc = fc.merge(flags, on=KEYS, validate="one_to_one")
    fc = fc[fc["eval_failure_within_4q"]].sort_values("REPDTE").groupby("CERT", as_index=False).first()
    loans = pd.read_parquet(P.NCO_FILE, columns=[*KEYS, "loans_total"])
    d = fc.merge(ex.astype({"CERT": "int64"}), on="CERT").merge(loans, on=KEYS, validate="one_to_one")
    d["cost_pct"] = d["failure_cost"] / d["loans_total"] * 100
    return d[["CERT", "REPDTE", "forecast", "realized", "failure_cost", "loans_total", "cost_pct"]]


# ---------------------------------------------------------------------------
def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    steps = {"ar": run_ar_panel, "ens": run_ensemble, "shap": run_shap, "periods": run_periods,
             "survivor": run_survivor}
    if cmd in steps:
        steps[cmd]()
    elif cmd == "report":
        from srt_ml import report_5c
        report_5c.write_report()
    elif cmd == "all":
        for step in steps.values():
            step()
        from srt_ml import report_5c
        report_5c.write_report()
    else:
        raise SystemExit(f"Commandes : {' | '.join(steps)} | report | all")


if __name__ == "__main__":
    main(sys.argv)
