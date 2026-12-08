"""Brique 5d : MODELES PAR FAMILLE DE PRETS et MODELE HYBRIDE (dans le protocole de docs/protocol_5.md).

Commandes (dans l'ordre ; `all` les enchaine, ~35 min) :
    uv run python -m srt_ml.families run --family re    # naif + lgbm de la famille, 26 plis (aussi ci, con, other)
    uv run python -m srt_ml.families ar                 # AR panel par famille (quelques secondes)
    uv run python -m srt_ml.families hybrid             # hybrides (total et familles), sans reentrainement
    uv run python -m srt_ml.families report             # docs/model_5d.md + figures/5d_familles.png

1. HYBRIDE « niveau descendant, dispersion montante » : prevision de la banque = niveau prevu par
   l'AR panel pour son groupe (top 100 ou hors top 100) x risque relatif de la banque (sa prevision
   lgbm / moyenne ponderee par les encours des previsions lgbm de son groupe au meme trimestre).
   Autrement dit : on multiplie toutes les previsions lgbm d'un groupe par un meme facteur pour que
   leur agregat en dollars retombe sur le niveau de l'AR panel. Le classement des banques d'un
   groupe ne change pas ; seul le niveau change.
2. FAMILLES : le meme LightGBM, entraine sur target_re, target_ci, target_con, target_other (lignes
   ou la cible de la famille existe), poids = 1 / nombre de ces lignes dans le trimestre (chaque
   trimestre pese 1, comme weight_quarter pour la cible totale).
3. COHERENCE : somme des previsions par famille ponderees par les parts du portefeuille, comparee
   a la prevision totale.

Ce module ne modifie ni panel.parquet ni bank_forecasts.parquet : tout va dans des fichiers 5d.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import robustness as R
from srt_ml import target as T
from srt_ml.config import DATA_PROCESSED

KEYS = ["CERT", "REPDTE"]
AR_5D_FILE = DATA_PROCESSED / "ar_panel_forecasts_5d.parquet"       # AR panel par famille
FAMILIES = list(T.FAMILIES)                                   # re, ci, con, other
FAMILY_LABELS = {"re": "immobilier", "ci": "entreprises (C&I)", "con": "consommation", "other": "autres"}
# naif de la famille : pertes passees de la famille (4 trimestres) ; « autres » n'a pas de variable
# propre, on prend les pertes passees totales de la banque (puis le dernier trimestre)
NAIVE_COLUMNS = {"re": ("nco_re_rate_4q",), "ci": ("nco_ci_rate_4q",), "con": ("nco_con_rate_4q",),
                 "other": ("nco_rate_4q", "nco_rate_q")}


def target_column(family: str) -> str:
    return f"target_{family}"


def fc_file(family: str):
    """Previsions hors echantillon d'une famille (modeles « naive », « lgbm », puis hybrides)."""
    return DATA_PROCESSED / f"bank_forecasts_5d_{family}.parquet"


def folds_file(family: str):
    return DATA_PROCESSED / f"bank_folds_5d_{family}.parquet"


# ---------------------------------------------------------------------------
# 2. Modeles par famille
# ---------------------------------------------------------------------------
class FamilyNaiveModel:
    """Naif d'une famille : premiere colonne renseignee parmi `columns` (pertes passees de la
    famille) ; si tout manque, mediane de la cible d'entrainement."""

    def __init__(self, columns):
        self.columns = tuple(columns)

    def fit(self, X: pd.DataFrame, y, w=None) -> FamilyNaiveModel:
        self.median_ = float(np.median(np.asarray(y, dtype=float)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.full(len(X), np.nan)
        for c in self.columns:
            out = np.where(np.isnan(out), X[c].to_numpy(dtype=float, na_value=np.nan), out)
        self.n_median_ = int(np.isnan(out).sum())
        return np.where(np.isnan(out), self.median_, out)

    def info(self) -> dict:
        return {"median": self.median_, "n_mediane": self.n_median_, "columns": list(self.columns)}


def family_panel(family: str, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lignes eligibles ou la cible de la famille existe, avec weight_quarter RECALCULE pour la
    famille : 1 / nombre de ces lignes dans le trimestre (chaque trimestre pese 1 au total, meme
    principe que la cible totale ; sinon les trimestres recents, ou moins de banques ont la famille,
    peseraient moins). Colonnes : cles, variables, eligible, cible de la famille, poids."""
    tcol = target_column(family)
    if panel is None:
        panel = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, *P.feature_columns(), "eligible", tcol])
    out = panel[panel["eligible"] & panel[tcol].notna()].reset_index(drop=True)
    out[E.WEIGHT] = 1.0 / out.groupby("REPDTE")[tcol].transform("size")
    return out


def run_family(family: str, years=range(E.FIRST_YEAR, E.LAST_YEAR + 1), verbose: bool = True) -> None:
    """Naif et lgbm d'une famille, memes plis, memes reglages que la cible totale."""
    pan = family_panel(family)
    for name, model in (("naive", FamilyNaiveModel(NAIVE_COLUMNS[family])), ("lgbm", M.LgbmModel)):
        E.run(model, name, years=years, target=target_column(family), panel=pan, verbose=verbose,
              forecast_file=fc_file(family), folds_file=folds_file(family))


# ---------------------------------------------------------------------------
# Groupes de taille et encours (perimetre des agregats en dollars)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def bank_groups() -> pd.DataFrame:
    """Groupe de taille de CHAQUE ligne du panel (CERT, REPDTE, group, commercial).
    Banques commerciales : groupe du controle 3f (top 100 par actif parmi elles, E.commercial_groups).
    Autres banques (caisses d'epargne) : « top100 » si leur actif atteint celui de la 100e banque
    commerciale du trimestre, sinon « hors_top100 ». Ne depend que des donnees du trimestre t."""
    f = P.commercial_frame()[[*KEYS, "ASSET", "group"]]
    f = f.assign(group=f["group"].map({"top100": "top100", "rest": "hors_top100"}))
    threshold = f[f["group"] == "top100"].groupby("REPDTE")["ASSET"].min().rename("threshold")
    b = pd.read_parquet(P.TARGETS_FILE, columns=[*KEYS, "ASSET"])
    b = b.merge(f[[*KEYS, "group"]], on=KEYS, how="left", validate="one_to_one").join(threshold, on="REPDTE")
    b["commercial"] = b["group"].notna()
    by_size = pd.Series(np.where(b["ASSET"] >= b["threshold"], "top100", "hors_top100"), index=b.index)
    b["group"] = b["group"].fillna(by_size)
    return b[[*KEYS, "group", "commercial"]]


@lru_cache(maxsize=1)
def _family_loans() -> pd.DataFrame:
    """Par ligne et par famille : encours en t (loans_<f>, « autres » plancher a 0) et encours moyen
    de la fenetre de cible (avg_<f>), recalcules avec les fonctions de 3d (T.window_ratio)."""
    cols = [*KEYS, "loans_total", *(f"nco_{f}" for f in FAMILIES), *(f"loans_{f}" for f in FAMILIES)]
    df = pd.read_parquet(P.NCO_FILE, columns=cols).sort_values(KEYS).reset_index(drop=True)
    n, valid = T.future_quarters(df)
    out = df[[*KEYS, "loans_total"]].copy()
    for f in FAMILIES:
        loans = df[f"loans_{f}"].clip(lower=0) if f == "other" else df[f"loans_{f}"]
        out[f"nco_{f}"] = df[f"nco_{f}"]
        out[f"loans_{f}"] = loans
        out[f"avg_{f}"] = T.window_ratio(df[f"nco_{f}"], loans, n, valid)[1]
    return out


def training_domain(quarter) -> pd.DataFrame:
    """Pour les banques d'un trimestre : la ligne est-elle dans le DOMAINE D'ENTRAINEMENT des modeles ?
    Memes seuils que la cible (3d), evalues avec les seules donnees du trimestre : in_total = encours
    de prets >= 10 M$ de 2026 ; in_<famille> = encours de la famille >= 1 M$ de 2026 ET >= 2 % de la
    somme des familles. Sert de garde-fou (pricer, dashboard) et aux agregats de production."""
    fl = _family_loans()
    fl = fl[fl["REPDTE"] == pd.Timestamp(quarter)]
    factor, _ = T.cpi_factor(fl["REPDTE"])
    fam_sum = sum(fl[f"loans_{f}"] for f in FAMILIES)
    out = fl[KEYS].assign(in_total=(fl["loans_total"] * factor >= T.MICRO_BANK_MIN_LOANS_2026))
    for f in FAMILIES:
        out[f"in_{f}"] = ((fl[f"loans_{f}"] * factor >= T.FAMILY_MIN_LOANS_2026)
                          & (fl[f"loans_{f}"] >= T.FAMILY_MIN_SHARE * fam_sum))
    return out.reset_index(drop=True)


def family_frame(family: str) -> pd.DataFrame:
    """Equivalent de E.commercial_groups() pour une famille : banques commerciales, groupe 3f,
    loans_total = encours DE LA FAMILLE en t (poids de la prevision agregee), target_avg_loans =
    encours moyen de la famille sur la fenetre de cible (poids du realise agrege). Memes noms de
    colonnes que pour la cible totale, pour reutiliser E.dollar_series tel quel."""
    fl = _family_loans()[[*KEYS, f"loans_{family}", f"avg_{family}"]]
    fl = fl.rename(columns={f"loans_{family}": "loans_total", f"avg_{family}": "target_avg_loans"})
    g = bank_groups()
    return g.loc[g["commercial"], [*KEYS, "group"]].merge(fl, on=KEYS, how="left", validate="one_to_one")


def frame_for(target: str) -> pd.DataFrame:
    """Encours et groupes pour agreger en dollars : cible totale ou famille."""
    return E.commercial_groups() if target == "total" else family_frame(target)


# ---------------------------------------------------------------------------
# AR panel : niveau du groupe (cible totale : fichier de 5c ; familles : calcule ici)
# ---------------------------------------------------------------------------
def family_rates(family: str) -> pd.DataFrame:
    """Taux de pertes trimestriel agrege de la famille par groupe (somme des pertes x 4 / somme des
    encours de la famille, banques commerciales, serie brute) ; index = trimestre. Meme definition
    que R.panel_rates pour le total : le taux de t ne depend que du call report de t."""
    fl = _family_loans()[[*KEYS, f"nco_{family}", f"loans_{family}"]]
    g = bank_groups()
    d = g.loc[g["commercial"], [*KEYS, "group"]].merge(fl, on=KEYS, how="left", validate="one_to_one")
    d = d[d[f"nco_{family}"].notna() & d[f"loans_{family}"].notna()]
    d = d.assign(quarter=d["REPDTE"].dt.to_period("Q"), num=d[f"nco_{family}"] * 4, den=d[f"loans_{family}"])
    out = {}
    for name, sub in (("top100", d[d["group"] == "top100"]), ("hors_top100", d[d["group"] == "hors_top100"]),
                      ("toutes", d)):
        s = sub.groupby("quarter")[["num", "den"]].sum()
        out[name] = s["num"] / s["den"] * 100
    return pd.DataFrame(out)


def family_realized(family: str) -> pd.DataFrame:
    """Realise agrege de la famille par groupe et trimestre t, sur toute la periode (meme
    definition que le realise des metriques en dollars de la famille)."""
    tcol = target_column(family)
    p = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, "eligible", tcol])
    p = p[p["eligible"] & p[tcol].notna()]
    fc = pd.DataFrame({"CERT": p["CERT"].to_numpy(), "REPDTE": p["REPDTE"].to_numpy(), "model": "x",
                       "forecast": 0.0, "realized": p[tcol].to_numpy()})
    return E.dollar_series(fc, family_frame(family))[["group", "REPDTE", "realized"]]


MIN_SEASONAL_FACTOR = 0.2      # en dessous, les facteurs saisonniers n'ont pas de sens : serie laissee brute


def usable_factors(known: pd.Series) -> pd.Series:
    """Facteurs saisonniers de R.seasonal_factors, ou 1 partout s'ils sont inutilisables (un facteur
    < MIN_SEASONAL_FACTOR : cas des « autres » prets du top 100, dont le taux passe par zero)."""
    factors = R.seasonal_factors(known)
    return factors if factors.min() >= MIN_SEASONAL_FACTOR else pd.Series(1.0, index=[1, 2, 3, 4])


def family_ar_forecasts(rates: pd.DataFrame, realized: pd.DataFrame) -> pd.DataFrame:
    """AR panel de 5c (R.ar_panel_forecasts : memes plis, meme regle de publication, taux de t connu,
    desaisonnalisation en temps reel) sur le taux agrege d'une famille. Seule difference : pour un
    groupe et un pli ou les facteurs saisonniers sont inutilisables (usable_factors), on prend l'AR
    sur la serie brute de ce pli."""
    sa = R.ar_panel_forecasts(rates, realized, "ar_panel", 0, True).assign(seasonal=True)
    nsa = R.ar_panel_forecasts(rates, realized, "ar_panel", 0, False).assign(seasonal=False)
    bad = {(g, y) for g in E.GROUPS for y in sa["test_year"].unique()
           if R.seasonal_factors(rates[g].dropna()[lambda r: r.index <= pd.Period(f"{y}Q1", "Q")]).min()
           < MIN_SEASONAL_FACTOR}
    is_bad = pd.Series([k in bad for k in zip(sa["group"], sa["test_year"])], index=sa.index)
    return pd.concat([sa[~is_bad], nsa[is_bad.to_numpy()]], ignore_index=True).sort_values(
        ["group", "REPDTE"], ignore_index=True)


def run_ar(verbose: bool = True) -> pd.DataFrame:
    """AR panel par famille (benchmark en dollars et niveau de l'hybride par famille)."""
    out = pd.concat([family_ar_forecasts(family_rates(f), family_realized(f)).assign(family=f)
                     for f in FAMILIES], ignore_index=True)
    R._write(out, AR_5D_FILE)
    if verbose:
        n_raw = out[~out["seasonal"]].groupby(["family", "group"])["test_year"].nunique()
        print(f"AR panel par famille : {len(out)} previsions -> {AR_5D_FILE}" + "".join(
            f"\n  serie brute (facteurs saisonniers inutilisables) : {f} / {g}, {n} plis" for (f, g), n in n_raw.items()))
    return out


def ar_levels(target: str) -> pd.DataFrame:
    """Niveau prevu par l'AR panel (information de t) : group, REPDTE, test_year, forecast, realized."""
    if target == "total":
        a = pd.read_parquet(R.AR_PANEL_FILE)
    else:
        a = pd.read_parquet(AR_5D_FILE)
        a = a[a["family"] == target]
    return a.loc[a["model"] == "ar_panel", ["group", "REPDTE", "test_year", "forecast", "realized"]]


def ar_fit(r: pd.Series, target: pd.Series, date: pd.Timestamp) -> dict:
    """UN ajustement de l'AR panel pour une decision prise a `date` (la meme operation qu'un pli de
    R.ar_panel_forecasts, pour une date quelconque : sert au modele de production). r = taux
    trimestriel agrege (index = trimestre), target = realise agrege (index = fin de trimestre).
    Taux connus = trimestres dont le call report est publie a `date` ; lignes d'entrainement =
    cibles entierement publiees a `date`."""
    from sklearn.linear_model import LinearRegression
    from srt_ml import agg_model as AGG
    date = pd.Timestamp(date)
    r = r.dropna()
    known = r[r.index.end_time.normalize() + E.decision_lag() <= date]
    factors = usable_factors(known)
    d = R.lag_table(r / r.index.quarter.map(factors).to_numpy(), target, 0)
    train = d[E.published_by(d["REPDTE"], date)].dropna(subset=["target", *R.RATE_LAGS])
    k = int(AGG.tune("ar", train.rename(columns=dict(zip(R.RATE_LAGS, AGG.AR_LAGS)))))
    est = LinearRegression().fit(train[R.RATE_LAGS[:k]].to_numpy(), train["target"].to_numpy())
    return {"n_lags": k, "intercept": float(est.intercept_), "coef": [float(c) for c in est.coef_],
            "seasonal_factors": {int(q): float(v) for q, v in factors.items()},
            "train_limit": str(train["REPDTE"].max().date()), "n_train": len(train),
            "last_known_quarter": str(known.index.max())}


def ar_predict(fit: dict, r: pd.Series, quarter) -> float:
    """Niveau prevu pour le trimestre `quarter` (pertes de t+1..t+4) avec un ajustement ar_fit."""
    q = pd.Period(quarter, "Q")
    lags = [r.get(q - k, np.nan) / fit["seasonal_factors"][(q - k).quarter] for k in range(fit["n_lags"])]
    return float(fit["intercept"] + np.dot(fit["coef"], lags))


# ---------------------------------------------------------------------------
# 1. Hybride « niveau descendant, dispersion montante »
# ---------------------------------------------------------------------------
GROUP_KEYS = ("top100", "hors_top100")
# nom du modele -> groupes ou le niveau est recale sur l'AR panel (ailleurs : lgbm inchange)
HYBRIDS = {"hybrid": GROUP_KEYS, "hybrid_small": ("hors_top100",)}
# REGLE FIXE DE 5d (docs/model_5d.md), modele « retained » des fichiers de previsions. REMPLACEE en 5e
# (docs/model_5e.md, src/srt_ml/selection.py) par un choix fait dans chaque pli sur la validation
# interne (modele « selected ») ; la production lit son choix dans models/hybrid.json. Gardee pour
# comparaison (elle avait ete choisie en regardant les annees de test). Cible absente = lgbm brut.
# Regle fixee par Sam le 14/11/2026 (revision du soir), deux cas seulement, sans choix cible par cible :
# - les 4 FAMILLES : hybride dans LES DEUX groupes (top 100 et hors top 100), car l'AR panel de la
#   famille donne un meilleur niveau en dollars que lgbm agrege dans les 8 cas sur 8 (docs/model_5d.md) ;
# - la perte TOTALE : hybride hors top 100, lgbm brut pour le top 100 (resultat de 5c, confirme en 5d).
RETAINED: dict[str, tuple] = {"total": ("hors_top100",), **{f: GROUP_KEYS for f in FAMILIES}}
RETAINED_NAME = "retained"


def group_factors(fc: pd.DataFrame, level: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Par groupe et trimestre : agregat en dollars des previsions par banque (somme(prevision x
    encours en t) / somme(encours en t), banques de `frame`), niveau de l'AR panel du MEME PLI
    (jointure sur test_year : jamais un niveau d'un autre pli), et facteur = niveau / agregat.
    Niveau plancher a 0 (comme tous les agregats). Si l'agregat est <= 0 ou si le niveau manque, le
    facteur vaut 1 (pas de recalage) et `defined` est faux."""
    d = fc.merge(frame[[*KEYS, "group", "loans_total"]], on=KEYS, how="inner", validate="many_to_one")
    d = d[d["loans_total"].notna()]
    d = d.assign(num=d["forecast"] * d["loans_total"])
    a = d.groupby(["group", "REPDTE", "test_year"], as_index=False)[["num", "loans_total"]].sum()
    a["aggregate"] = a["num"] / a["loans_total"]
    a = a.merge(level.rename(columns={"forecast": "level"})[["group", "REPDTE", "test_year", "level"]],
                on=["group", "REPDTE", "test_year"], how="left", validate="one_to_one")
    a["level"] = a["level"].clip(lower=E.AGG_FLOOR)
    a["defined"] = a["level"].notna() & (a["aggregate"] > 0)
    a["factor"] = np.where(a["defined"], a["level"] / a["aggregate"].where(a["aggregate"] > 0), 1.0)
    return a[["group", "REPDTE", "test_year", "aggregate", "level", "factor", "defined"]]


def make_hybrid(fc: pd.DataFrame, level: pd.DataFrame, frame: pd.DataFrame, groups: pd.DataFrame,
                apply_to=GROUP_KEYS) -> pd.DataFrame:
    """Previsions hybrides : prevision par banque x facteur de son groupe (group_factors), pour les
    groupes de `apply_to` ; les autres groupes gardent la prevision d'origine.
    fc = previsions hors echantillon d'UN modele par banque ; level = niveaux de l'AR panel ;
    frame = encours des banques commerciales (poids de l'agregat) ; groups = groupe de chaque banque
    (caisses d'epargne comprises : elles recoivent le facteur de leur groupe de taille)."""
    fac = group_factors(fc, level, frame)
    d = fc.merge(groups[[*KEYS, "group"]], on=KEYS, how="left", validate="many_to_one")
    d = d.merge(fac[["group", "REPDTE", "test_year", "factor"]], on=["group", "REPDTE", "test_year"], how="left")
    factor = np.where(d["group"].isin(list(apply_to)), d["factor"].fillna(1.0), 1.0)
    return d.assign(base=d["forecast"], factor=factor, forecast=d["forecast"] * factor)[
        [*KEYS, "test_year", "forecast", "realized", "group", "factor", "base"]]


def run_hybrid(verbose: bool = True) -> None:
    """Hybrides de la cible totale (dans bank_forecasts_5d_total.parquet, avec naive et lgbm recopies
    pour comparer) et de chaque famille (ajoutes au fichier de la famille). Aucun reentrainement."""
    groups = bank_groups()
    for target in ["total", *FAMILIES]:
        path = fc_file(target)
        if target == "total":
            base = E.load_forecasts(["naive", "lgbm"])
            for m in ("naive", "lgbm"):
                E.save_forecasts(base[base["model"] == m], m, path)
        lgbm = E.load_forecasts(["lgbm"], path)
        level, frame = ar_levels(target), frame_for(target)
        for name, apply_to in {**HYBRIDS, RETAINED_NAME: RETAINED.get(target, ())}.items():
            E.save_forecasts(make_hybrid(lgbm, level, frame, groups, apply_to), name, path)
        if verbose:
            fac = group_factors(lgbm, level, frame)
            print(f"hybrides {target} : facteur median " + ", ".join(
                f"{g} {fac.loc[fac['group'] == g, 'factor'].median():.2f} (de "
                f"{fac.loc[fac['group'] == g, 'factor'].min():.2f} a {fac.loc[fac['group'] == g, 'factor'].max():.2f})"
                for g in GROUP_KEYS) + f" -> {path.name}")


# ---------------------------------------------------------------------------
# Evaluation : par banque (par groupe), en dollars, alerte precoce
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def last_full_quarter() -> pd.Timestamp:
    """Dernier trimestre t dont la fenetre de cible t+1..t+4 est entiere dans le panel (2025T2 avec
    des donnees jusqu'a 2026T2). Les agregats en dollars s'arretent la, comme en 5b et 5c (les
    cibles partielles de 2025T3-T4 ne comptent que par banque)."""
    last = pd.read_parquet(P.OUT_FILE, columns=["REPDTE"])["REPDTE"].max()
    return (last.to_period("Q") - E.HORIZON).end_time.normalize()


def family_weights(family: str) -> pd.DataFrame:
    """Poids par banque d'une famille (CERT, REPDTE, weight_quarter), comme family_panel."""
    tcol = target_column(family)
    p = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, "eligible", tcol])
    p = p[p["eligible"] & p[tcol].notna()]
    return p[KEYS].assign(**{E.WEIGHT: 1.0 / p.groupby("REPDTE")[tcol].transform("size")})


def evaluate(target: str, models: list[str] | None = None) -> dict:
    """Metriques hors echantillon d'une cible (« total » ou une famille) :
    bank = par banque, toutes les banques ; bank_group = par banque, par groupe de taille ;
    dol = en dollars (prevision agregee planchee a 0, avec l'AR panel de la cible sous le nom
    « ar_panel », sur les trimestres ou le realise existe) ; series = les series en dollars."""
    fc = E.load_forecasts(models, fc_file(target))
    weights = None if target == "total" else family_weights(target)
    bank = E.bank_metrics(fc, weights)
    g = fc.merge(bank_groups()[[*KEYS, "group"]], on=KEYS, how="left", validate="many_to_one")
    by_group = pd.concat([E.bank_metrics(g[g["group"] == k][E.FORECAST_COLUMNS], weights).assign(group=k)
                          for k in GROUP_KEYS], ignore_index=True)
    raw = E.dollar_series(fc, frame_for(target)).dropna(subset=["realized"])
    raw = raw[raw["REPDTE"] <= last_full_quarter()]     # memes 102 trimestres que les rapports 5b / 5c
    ar = ar_levels(target).assign(model="ar_panel")[["model", "group", "REPDTE", "forecast", "realized"]]
    ar = ar[ar["REPDTE"].isin(raw["REPDTE"].unique())]
    series = E.floor_aggregate(pd.concat([raw, ar], ignore_index=True))
    # indicatif (comme en 5a / 5b) : cible ET previsions ramenees au plafond du pli
    folds = E.load_folds() if target == "total" else pd.read_parquet(folds_file(target))
    capped = fc.merge(folds.loc[folds["model"] == "naive", ["test_year", "cap_low", "cap_high"]], on="test_year")
    for c in ("realized", "forecast"):
        capped[c] = capped[c].clip(capped["cap_low"], capped["cap_high"])
    return {"bank": bank.set_index(["period", "model"]),
            "bank_group": by_group.set_index(["period", "group", "model"]),
            "bank_capped": E.bank_metrics(capped[E.FORECAST_COLUMNS], weights).set_index(["period", "model"]),
            "dol": E.series_metrics(series).set_index(["period", "group", "model"]), "series": series}


def retention_table(evals: dict) -> pd.DataFrame:
    """Effet de l'hybride par cible et par groupe (evals = {cible: evaluate(cible)}), pour juger la
    regle RETAINED : gain = baisse relative de la RMSE en dollars 2000-2025 quand le niveau du groupe
    est recale sur l'AR panel ; periods = nombre de sous-periodes (sur 5) ou l'hybride fait au moins
    aussi bien ; r2_change = variation du R2 par banque du groupe ; retained = hybride applique ou non."""
    sub = [p for p in E.PERIODS if p != "2000-2025"]
    rows = []
    for target, e in evals.items():
        dol, bg = e["dol"]["rmse"], e["bank_group"]["r2_vs_naive"]
        for g in GROUP_KEYS:
            gain = 1 - dol[("2000-2025", g, "hybrid")] / dol[("2000-2025", g, "lgbm")]
            periods = sum(dol[(p, g, "hybrid")] <= dol[(p, g, "lgbm")] + 1e-9 for p in sub)
            r2 = bg[("2000-2025", g, "hybrid")] - bg[("2000-2025", g, "lgbm")]
            rows.append({"target": target, "group": g, "gain": float(gain), "periods": int(periods),
                         "r2_change": float(r2), "retained": g in RETAINED.get(target, ())})
    return pd.DataFrame(rows)


def alert(models=("lgbm", "hybrid", "hybrid_small", "retained", "naive")) -> dict:
    """Alerte precoce de 5c (plis 2007-2011, R.alert_stats) pour la cible totale."""
    fc = E.load_forecasts(list(models), fc_file("total"))
    return R.alert_stats(R.alert_frame(fc, models=models))


# ---------------------------------------------------------------------------
# 3. Coherence : somme des familles contre total
# ---------------------------------------------------------------------------
SHARE_COLUMNS = {f: f"share_{f}" for f in FAMILIES}


def implied_total(values: pd.DataFrame, shares: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Taux total reconstitue a partir des taux par famille : somme(part x taux) / somme(parts), sur
    les seules familles ou le taux existe. values et shares : une colonne par famille, memes lignes
    (parts en % du portefeuille). Renvoie (taux reconstitue, part du portefeuille couverte en %)."""
    v = values[FAMILIES].to_numpy(dtype=float)
    s = np.where(np.isnan(v), 0.0, shares[FAMILIES].to_numpy(dtype=float, na_value=0.0))
    covered = s.sum(axis=1)
    num = (np.where(np.isnan(v), 0.0, v) * s).sum(axis=1)
    return (pd.Series(np.where(covered > 0, num / np.where(covered > 0, covered, 1.0), np.nan), index=values.index),
            pd.Series(covered, index=values.index))


def coherence_table(model: str = "lgbm", total_model: str = "lgbm") -> pd.DataFrame:
    """Une ligne par banque-trimestre de test : prevision totale, prevision reconstituee depuis les
    familles (parts du portefeuille en t), part couverte, et les memes grandeurs pour le REALISE
    (cible totale contre cibles par famille) : l'ecart sur le realise mesure ce qui vient des
    definitions, le reste vient des modeles."""
    tot = E.load_forecasts([total_model], fc_file("total")).set_index(KEYS)[["test_year", "forecast", "realized"]]
    fam_fc, fam_re = {}, {}
    for f in FAMILIES:
        x = E.load_forecasts([model], fc_file(f)).set_index(KEYS)
        fam_fc[f], fam_re[f] = x["forecast"], x["realized"]
    d = tot.join(pd.DataFrame(fam_fc).add_prefix("fc_")).join(pd.DataFrame(fam_re).add_prefix("re_"))
    meta = pd.read_parquet(P.OUT_FILE, columns=[*KEYS, E.WEIGHT, *SHARE_COLUMNS.values()]).set_index(KEYS)
    d = d.join(meta)
    shares = d[list(SHARE_COLUMNS.values())].rename(columns={v: k for k, v in SHARE_COLUMNS.items()})
    d["implied"], d["covered"] = implied_total(d[[f"fc_{f}" for f in FAMILIES]].rename(columns=lambda c: c[3:]), shares)
    d["implied_realized"], _ = implied_total(d[[f"re_{f}" for f in FAMILIES]].rename(columns=lambda c: c[3:]), shares)
    return d.reset_index()


def coherence_stats(d: pd.DataFrame) -> dict:
    """Ecarts (points de %) entre total et reconstitue, par banque (ponderes par weight_quarter) et
    en dollars ; et qualite du reconstitue comme prevision du total."""
    ok = d["implied"].notna()
    x = d[ok]
    w = x[E.WEIGHT]

    def wmean(v):
        return float((w * v).sum() / w.sum())

    gap, gap_r = x["implied"] - x["forecast"], x["implied_realized"] - x["realized"]
    out = {"n": int(len(d)), "n_implied": int(ok.sum()), "covered_mean": wmean(x["covered"]),
           "full_cover": float((x["covered"] > 99.0).mean()),
           "gap_mean": wmean(gap), "gap_abs": wmean(gap.abs()), "gap_median_abs": float(gap.abs().median()),
           "gap_p90_abs": float(gap.abs().quantile(0.9)), "corr": float(x["implied"].corr(x["forecast"])),
           "gap_real_mean": wmean(gap_r), "gap_real_abs": wmean(gap_r.abs()),
           "corr_real": float(x["implied_realized"].corr(x["realized"])),
           "rmse_total": float(np.sqrt(wmean((x["forecast"] - x["realized"]) ** 2))),
           "rmse_implied": float(np.sqrt(wmean((x["implied"] - x["realized"]) ** 2)))}
    imp = x.assign(model="implied", forecast=x["implied"])[E.FORECAST_COLUMNS]
    tot = x.assign(model="total")[E.FORECAST_COLUMNS]
    s = E.dollar_series(pd.concat([imp, tot], ignore_index=True)).dropna(subset=["realized"])
    s = E.floor_aggregate(s[s["REPDTE"] <= last_full_quarter()])
    m = E.series_metrics(s, naive="total").set_index(["period", "group", "model"])["rmse"]
    w_ = s.pivot(index=["group", "REPDTE"], columns="model", values="forecast")
    for g in E.GROUPS:
        out[f"dol_rmse_total_{g}"] = float(m[("2000-2025", g, "total")])
        out[f"dol_rmse_implied_{g}"] = float(m[("2000-2025", g, "implied")])
        out[f"dol_gap_{g}"] = float((w_.loc[g, "implied"] - w_.loc[g, "total"]).mean())
        out[f"dol_gap_abs_{g}"] = float((w_.loc[g, "implied"] - w_.loc[g, "total"]).abs().mean())
    return out


# ---------------------------------------------------------------------------
# Series Fed par type de pret (hors top 100 seulement)
# ---------------------------------------------------------------------------
FRED_BY_FAMILY = {"re": "CORSREOBS", "ci": "CORBLOBS", "con": "CORCOBS"}      # desaisonnalisees ; rien pour « autres »


def fred_comparison(family: str, series: pd.DataFrame) -> dict:
    """Hors top 100 : (1) taux trimestriel de la famille dans le panel contre la serie Fed du meme
    type de pret (1985 ->) ; (2) realise de la famille (t+1..t+4) contre la moyenne des 4 taux Fed
    suivants ; (3) erreur de la prevision agregee jugee contre ce realise Fed.
    series = series en dollars de la famille (evaluate(...)["series"])."""
    from srt_ml import data_fred
    sid = FRED_BY_FAMILY[family]
    fed = data_fred.load([sid], wide=True)[sid].dropna()
    fed.index = pd.DatetimeIndex(fed.index).to_period("Q")
    out = {"series": sid, **{f"rate_{k}": v for k, v in P.compare_stats(family_rates(family)["hors_top100"], fed).items()}}
    fwd = sum(fed.shift(-k) for k in range(1, 5)) / 4                       # moyenne des taux t+1..t+4
    s = series[series["group"] == "hors_top100"].copy()
    s["fed"] = fwd.reindex(s["REPDTE"].dt.to_period("Q")).to_numpy()
    s = s.dropna(subset=["fed"])
    one = s[s["model"] == "lgbm"]
    out |= {"target_corr": float(one["realized"].corr(one["fed"])),
            "target_mae": float((one["realized"] - one["fed"]).abs().mean()), "n_quarters": len(one)}
    for m, x in s.groupby("model"):
        out[f"rmse_vs_fed_{m}"] = float(np.sqrt(((x["forecast"] - x["fed"]) ** 2).mean()))
        out[f"rmse_vs_panel_{m}"] = float(np.sqrt(((x["forecast"] - x["realized"]) ** 2).mean()))
    return out


# ---------------------------------------------------------------------------
def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "run":
        fams = [argv[argv.index("--family") + 1]] if "--family" in argv else FAMILIES
        if any(f not in FAMILIES for f in fams):
            raise SystemExit(f"Utiliser : run --family {{{', '.join(FAMILIES)}}}")
        for f in fams:
            run_family(f)
    elif cmd == "ar":
        run_ar()
    elif cmd == "hybrid":
        run_hybrid()
    elif cmd == "report":
        from srt_ml import report_5d
        report_5d.write_report()
    elif cmd == "all":
        for f in FAMILIES:
            run_family(f)
        run_ar()
        run_hybrid()
        from srt_ml import report_5d
        report_5d.write_report()
    else:
        raise SystemExit("Commandes : run [--family <nom>] | ar | hybrid | report | all")


if __name__ == "__main__":
    main(sys.argv)
