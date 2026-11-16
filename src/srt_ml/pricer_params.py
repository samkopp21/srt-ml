"""Brique 6a : PARAMETRES DU PRICER tires des donnees : pertes de long terme et correlation rho.

Commandes :
    uv run python -m srt_ml.pricer_params build     # tout recalculer (~15 s) et ecrire les fichiers
    uv run python -m srt_ml.pricer_params summary   # quelques lignes de resume
    uv run python -m srt_ml.pricer_params report    # docs/pricer_6a.md + 2 figures (report_6a.py)

Reglages : config/pricer.yaml (LGD, periode, plancher, bootstrap, bornes). Rien n'est code en dur.

CE QUE FAIT LE MODULE
---------------------
1. TAUX DE PERTES ANNUELS (annual_rates -> data/processed/pricer_annual_rates.parquet)
   Pour chaque annee 1985-2025, chaque famille de prets (total, re, ci, con, other, et quelques
   sous-types depuis 1992), chaque groupe de taille (toutes, top100, hors_top100) et chaque region
   (national + 9 divisions du recensement, Etat du siege) : pertes de l'annee / encours moyen, en %.
   Calcul EN DOLLARS (somme des pertes / somme des encours, pas moyenne des taux des banques),
   sur les banques commerciales, avec les groupes du controle 3f : le meme perimetre que l'AR panel
   qui donne le niveau des previsions (5d). Colonne dr = taux de defaut implicite = pertes / LGD.
2. PERTES DE LONG TERME (longrun -> pricer_longrun.parquet)
   Moyenne des taux annuels 1985-2025 de chaque segment (chaque annee pese pareil), avec mediane,
   ecart type, pire annee, moyenne depuis 2000 et taux « pooled » (somme des pertes de 41 ans /
   somme des encours, domine par les annees recentes). Cibles du retour a la moyenne de 6b.
3. CORRELATION RHO (estimate_all -> pricer_rho.parquet ; retained -> pricer_rho_retained.parquet)
   Sur chaque serie annuelle de taux de defaut implicites :
   - rho_probit : methode des moments de Vasicek. Dans le modele, y = Phi^-1(taux de defaut) suit
     une loi normale de variance v = rho / (1 - rho), donc rho = v / (1 + v) ;
   - rho_mle : maximum de vraisemblance de la loi de Vasicek, par optimisation numerique. En
     theorie c'est le MEME estimateur (seule difference : variance divisee par n au lieu de n - 1) ;
     le calcul numerique sert de verification ;
   - rho_direct : methode des moments « directe » (moyenne et variance des taux de defaut eux-memes,
     sans Phi^-1) : la vraie comparaison, moins sensible aux annees presque sans perte ;
   - rho_ar1 : rho « conditionnel a un an » (variance de ce que l'annee precedente n'explique pas),
     pour information : les pertes sont tres persistantes ;
   - erreur type par bootstrap par blocs de 5 ans (les annees ne sont pas independantes).
   RETRECISSEMENT (shrinkage) de chaque rho regional vers une cible (fonction shrink) :
       rho_retreci = cible + w x (rho_region - cible),   w = tau2 / (tau2 + se^2)
   se = erreur type bootstrap de la region ; tau2 = dispersion VRAIE entre regions = dispersion des
   rho_region autour de la cible moins moyenne des se^2 (plancher 0). Une region mal estimee
   (se grand) est ramenee a la cible ; une region bien estimee garde sa valeur.
   CIBLE (decision Sam, 15/11) = MOYENNE DES 9 REGIONS, et non plus le rho national : le national
   est abaisse par la diversification entre regions, alors qu'un pool SRT est concentre. Les deux
   versions sont calculees et gardees (colonnes ..._national et ..._regional_mean).
   RHO(region, famille) RETENU (retained) : rho national de la famille x rapport de la region, le
   rapport etant la moyenne sur les 4 familles (ponderee par les encours) de rho retreci de la
   famille dans la region / rho national de la famille, banques hors top 100. 4 + 9 parametres au
   lieu de 36 estimes separement sur 41 points chacun. Borne a [rho_min, rho_max]. Voir retained()
   pour la raison de ne pas mesurer le rapport sur les pertes totales (effet de composition).
4. PERSISTANCE DU FACTEUR (factor_params -> pricer_factor.json) : phi = autocorrelation a un an de
   Phi^-1(taux de defaut), moyenne des 4 familles ponderee par les encours. Lu par le pricer (6b).

LIMITES (a dire au prof) : 41 points annuels ; region = Etat du siege de la banque ; pertes
autocorrelees ; LGD supposee constante (toute la variation des pertes est attribuee aux defauts) ;
plancher sur les annees a pertes nulles ou negatives.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml
from scipy import optimize
from scipy.stats import norm

from srt_ml import vasicek as V
from srt_ml.config import DATA_PROCESSED, ROOT

CONFIG_FILE = ROOT / "config" / "pricer.yaml"
ANNUAL_FILE = DATA_PROCESSED / "pricer_annual_rates.parquet"
LONGRUN_FILE = DATA_PROCESSED / "pricer_longrun.parquet"
RHO_FILE = DATA_PROCESSED / "pricer_rho.parquet"
RETAINED_FILE = DATA_PROCESSED / "pricer_rho_retained.parquet"
FACTOR_FILE = DATA_PROCESSED / "pricer_factor.json"
SHRINK_TARGETS = ("national", "regional_mean")      # cibles possibles du retrecissement (les deux sont calculees)

KEYS = ["CERT", "REPDTE"]
FAMILIES = ["re", "ci", "con", "other"]
TOTAL = "total"
SERIES = [TOTAL, *FAMILIES]
SCOPES = ["toutes", "top100", "hors_top100"]
NATIONAL = "national"
# sous-type -> (colonne de pertes de nco_quarterly, champ d'encours FDIC, famille parente)
SUBTYPES = {
    "re_res": ("nco_re_res", "LNRERES", "re"), "re_cre": ("nco_re_cre", "LNRENRES", "re"),
    "re_cons": ("nco_re_cons", "LNRECONS", "re"), "re_multi": ("nco_re_multi", "LNREMULT", "re"),
    "cards": ("nco_cards", "LNCRCD", "con"),
}
FAMILY_LABELS = {"total": "total", "re": "immobilier", "ci": "entreprises (C&I)", "con": "consommation",
                 "other": "autres", "re_res": "immobilier residentiel", "re_cre": "immobilier commercial",
                 "re_cons": "construction", "re_multi": "multifamilial", "cards": "cartes de credit"}
REGION_LABELS = {"national": "National", "new_england": "Nouvelle-Angleterre", "middle_atlantic": "Atlantique centre",
                 "east_north_central": "Centre nord-est", "west_north_central": "Centre nord-ouest",
                 "south_atlantic": "Atlantique sud", "east_south_central": "Centre sud-est",
                 "west_south_central": "Centre sud-ouest", "mountain": "Montagnes", "pacific": "Pacifique"}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def lgd_for(family: str) -> float:
    """LGD de reference d'une famille ou d'un sous-type (config/pricer.yaml)."""
    cfg = load_config()
    if family in cfg["lgd"]:
        return float(cfg["lgd"][family])
    return float(cfg["lgd_subtypes"][family])


def regions() -> list[str]:
    from srt_ml import features
    return list(features.load_config()["regions"])


# ---------------------------------------------------------------------------
# 1. Taux de pertes annuels par segment
# ---------------------------------------------------------------------------
def bank_rows() -> pd.DataFrame:
    """Une ligne par banque commerciale et trimestre : pertes et encours par famille et sous-type,
    groupe de taille (3f), region (Etat du siege), annee. Lecture seule des fichiers des briques 2-5."""
    from srt_ml import data_fdic, features
    from srt_ml import families as FA
    from srt_ml import panel as P

    cfg = load_config()["longrun"]
    cols = [*KEYS, "nco_total", "loans_total", *(f"nco_{f}" for f in FAMILIES), *(f"loans_{f}" for f in FAMILIES),
            *(v[0] for v in SUBTYPES.values())]
    d = pd.read_parquet(P.NCO_FILE, columns=cols)
    d = d.merge(FA.bank_groups(), on=KEYS, how="left", validate="one_to_one")
    d = d.merge(pd.read_parquet(P.TARGETS_FILE, columns=[*KEYS, "STALP"]), on=KEYS, how="left", validate="one_to_one")
    if cfg["perimeter"] == "commercial":
        d = d[d["commercial"]]
    d = d.assign(year=d["REPDTE"].dt.year)
    d = d[(d["year"] >= cfg["first_year"]) & (d["year"] <= cfg["last_year"])].copy()
    to_region = {s: r for r, lst in features.load_config()["regions"].items() for s in lst}
    d["region"] = d["STALP"].map(to_region).fillna("other")
    d["loans_other"] = d["loans_other"].clip(lower=0)            # decision 3c : encours « autres » negatifs -> 0
    raw = data_fdic.load(columns=[*KEYS, *(v[1] for v in SUBTYPES.values())], start=f"{cfg['first_year']}-01-01")
    raw["CERT"] = raw["CERT"].astype(d["CERT"].dtype)
    raw["REPDTE"] = pd.to_datetime(raw["REPDTE"]).astype(d["REPDTE"].dtype)
    raw = raw.rename(columns={v[1]: f"loans_{k}" for k, v in SUBTYPES.items()})
    d = d.merge(raw, on=KEYS, how="left", validate="one_to_one")
    d = d.rename(columns={v[0]: f"nco_{k}" for k, v in SUBTYPES.items()})
    return d.reset_index(drop=True)


def _cells(d: pd.DataFrame, family: str) -> pd.DataFrame:
    """Sommes par (annee, groupe, region) pour une famille : pertes, encours cumules sur les
    trimestres, nombre de lignes. Seules les lignes ou pertes ET encours sont renseignes comptent."""
    nco, loans = f"nco_{family}", f"loans_{family}"
    ok = d[nco].notna() & d[loans].notna()
    s = d.loc[ok].groupby(["year", "group", "region"], as_index=False).agg(
        nco=(nco, "sum"), loans_q=(loans, "sum"), n_rows=(nco, "size"))
    q = d.loc[ok].groupby("year")["REPDTE"].nunique().rename("n_quarters")
    return s.join(q, on="year").assign(family=family)


def annual_rates(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table longue : year, scope (toutes / top100 / hors_top100), region (national + 9), family,
    nco (pertes de l'annee, milliers de $), loans (encours moyen de l'annee), rate (% par an),
    dr (taux de defaut implicite = pertes / LGD, en fraction ; pour « total » : somme des defauts
    implicites des 4 familles / somme de leurs encours), n_rows.
    Sous-types : national seulement, depuis longrun.subtype_first_year. Annees incompletes exclues."""
    cfg = load_config()["longrun"]
    d = bank_rows() if d is None else d
    cells = pd.concat([_cells(d, f) for f in [TOTAL, *FAMILIES, *SUBTYPES]], ignore_index=True)
    cells = cells[cells["n_quarters"] == 4]
    sub = cells["family"].isin(list(SUBTYPES))
    cells = cells[~sub | (cells["year"] >= cfg["subtype_first_year"])]
    val = ["nco", "loans_q", "n_rows"]
    parts = []
    for scope in SCOPES:
        c = cells if scope == "toutes" else cells[cells["group"] == scope]
        nat = c.groupby(["year", "family"], as_index=False)[val].sum().assign(region=NATIONAL)
        parts.append(nat.assign(scope=scope))
        if scope != "top100":          # siege d'une banque nationale : ne dit rien de la geographie des prets
            reg = c[(c["region"] != "other") & ~c["family"].isin(list(SUBTYPES))]
            parts.append(reg.groupby(["year", "family", "region"], as_index=False)[val].sum().assign(scope=scope))
    a = pd.concat(parts, ignore_index=True)
    a["loans"] = a["loans_q"] / 4.0
    a["rate"] = 100.0 * a["nco"] / a["loans"]
    lgd = a["family"].map(lambda f: lgd_for(f) if f != TOTAL else np.nan)
    a["dr"] = a["rate"] / 100.0 / lgd
    # total : somme des defauts implicites des familles / somme des encours des familles
    fam = a[a["family"].isin(FAMILIES)].assign(defaults=lambda x: x["nco"] / x["family"].map(lgd_for))
    tot = fam.groupby(["year", "scope", "region"])[["defaults", "loans"]].sum()
    dr_total = (tot["defaults"] / tot["loans"]).rename("dr_total")
    a = a.join(dr_total, on=["year", "scope", "region"])
    a["dr"] = np.where(a["family"] == TOTAL, a["dr_total"], a["dr"])
    cols = ["year", "scope", "region", "family", "nco", "loans", "rate", "dr", "n_rows"]
    return a[cols].sort_values(["scope", "region", "family", "year"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Pertes de long terme
# ---------------------------------------------------------------------------
def longrun(a: pd.DataFrame) -> pd.DataFrame:
    """Par segment (scope, region, family) : moyenne des taux annuels (mean, LA cible du retour a la
    moyenne), mediane, ecart type, min, max et son annee, moyenne recente (mean_recent), taux
    « pooled » (somme des pertes / somme des encours), nombre d'annees, encours de la derniere annee."""
    cfg = load_config()["longrun"]
    rows = []
    for (scope, region, family), g in a.groupby(["scope", "region", "family"], sort=False):
        g = g.sort_values("year")
        recent = g[g["year"] >= cfg["recent_first_year"]]
        rows.append({
            "scope": scope, "region": region, "family": family,
            "mean": g["rate"].mean(), "median": g["rate"].median(), "std": g["rate"].std(ddof=1),
            "min": g["rate"].min(), "max": g["rate"].max(), "year_max": int(g.loc[g["rate"].idxmax(), "year"]),
            "mean_recent": recent["rate"].mean(), "pooled": 100.0 * g["nco"].sum() / g["loans"].sum(),
            "n_years": len(g), "first_year": int(g["year"].min()), "last_year": int(g["year"].max()),
            "loans_last": float(g["loans"].iloc[-1]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Estimateurs de rho sur une serie de taux de defaut
# ---------------------------------------------------------------------------
def probit(dr, floor: float) -> np.ndarray:
    """y = Phi^-1(taux de defaut), apres plancher (un taux nul ou negatif n'a pas d'image)."""
    return norm.ppf(np.clip(np.asarray(dr, dtype=float), floor, 1.0 - 1e-9))


def rho_probit(dr, floor: float = 1e-6, ddof: int = 1) -> tuple[float, float]:
    """Methode des moments de Vasicek : v = variance de Phi^-1(DR) ; rho = v / (1 + v) ;
    PD = Phi(moyenne / racine(1 + v)). Renvoie (rho, PD)."""
    y = probit(dr, floor)
    v = float(np.var(y, ddof=ddof))
    return v / (1.0 + v), float(norm.cdf(y.mean() / np.sqrt(1.0 + v)))


def vasicek_loglik(dr, pd_: float, rho: float, floor: float = 1e-6) -> float:
    """Log-vraisemblance d'un echantillon de taux de defaut sous la loi de Vasicek(PD, rho)."""
    y = probit(dr, floor)
    c = norm.ppf(pd_)
    return float(np.sum(0.5 * np.log((1.0 - rho) / rho) - (np.sqrt(1.0 - rho) * y - c) ** 2 / (2.0 * rho)
                        + 0.5 * y ** 2))


def rho_mle(dr, floor: float = 1e-6) -> tuple[float, float]:
    """Maximum de vraisemblance de la loi de Vasicek, par optimisation numerique (depart neutre :
    PD = moyenne des taux, rho = 0,10). Renvoie (rho, PD)."""
    x = np.clip(np.asarray(dr, dtype=float), floor, 1.0 - 1e-9)

    def neg(theta: np.ndarray) -> float:
        rho = 1.0 / (1.0 + np.exp(-theta[1]))
        rho = min(max(rho, 1e-10), 1.0 - 1e-10)
        return -vasicek_loglik(x, float(norm.cdf(theta[0])), rho, floor)

    start = np.array([norm.ppf(float(x.mean())), np.log(0.10 / 0.90)])
    res = optimize.minimize(neg, start, method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 20000})
    return float(1.0 / (1.0 + np.exp(-res.x[1]))), float(norm.cdf(res.x[0]))


def rho_direct(dr) -> tuple[float, float]:
    """Methode des moments directe : PD = moyenne des taux de defaut ; rho tel que la variance
    theorique Phi2(c, c ; rho) - PD^2 egale la variance observee. Renvoie (rho, PD)."""
    x = np.asarray(dr, dtype=float)
    p, s2 = float(x.mean()), float(np.var(x, ddof=1))
    if not (0.0 < p < 1.0) or s2 <= 0.0:
        return 0.0, max(p, 0.0)
    c = float(norm.ppf(p))

    def gap(rho: float) -> float:
        return V.bvn_cdf(c, c, rho) - p * p - s2

    if gap(1e-8) >= 0.0:
        return 0.0, p
    if gap(V.RHO_MAX) <= 0.0:
        return V.RHO_MAX, p
    return float(optimize.brentq(gap, 1e-8, V.RHO_MAX, xtol=1e-12)), p


def rho_ar1(dr, floor: float = 1e-6) -> tuple[float, float]:
    """rho « conditionnel a un an » : on retire de y = Phi^-1(DR) ce que l'annee precedente explique
    (regression de y sur y de l'annee d'avant) et on applique v / (1 + v) a la variance du reste.
    Renvoie (rho, coefficient d'autocorrelation)."""
    y = probit(dr, floor)
    if len(y) < 5:
        return np.nan, np.nan
    slope, intercept = np.polyfit(y[:-1], y[1:], 1)
    resid = y[1:] - (intercept + slope * y[:-1])
    v = float(np.sum(resid ** 2) / (len(resid) - 2))
    return v / (1.0 + v), float(slope)


def bootstrap_rho(dr, floor: float, n_boot: int, block: int, seed: int) -> np.ndarray:
    """Bootstrap par blocs circulaires : on retire des blocs de `block` annees consecutives (pour
    garder la persistance des pertes) et on recalcule rho_probit. Renvoie les n_boot valeurs."""
    y = probit(dr, floor)
    n = len(y)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    sample = y[idx.reshape(n_boot, -1)[:, :n]]
    v = sample.var(axis=1, ddof=1)
    return v / (1.0 + v)


def autocorr_variance_factor(phi: float, n: int) -> float:
    """Biais de la variance empirique quand les annees se ressemblent : esperance de la variance
    calculee sur n annees / vraie variance, pour une serie AR(1) d'autocorrelation phi. Vaut 1 si
    phi = 0 ; environ 0,76 pour phi = 0,85 et n = 41 (la variance est sous-estimee d'un quart :
    41 annees tres persistantes ne contiennent que quelques cycles independants)."""
    phi = float(np.clip(phi, 0.0, 0.95))
    var_mean = ((1.0 + phi) / (1.0 - phi) - 2.0 * phi * (1.0 - phi ** n) / (n * (1.0 - phi) ** 2)) / n
    return n / (n - 1.0) * (1.0 - var_mean)


def estimate_series(dr, floor: float, n_boot: int, block: int, seed: int) -> dict:
    """Tous les estimateurs sur une serie annuelle de taux de defaut implicites.
    rho_adj = rho_probit corrige du biais d'autocorrelation (autocorr_variance_factor), pour
    information : ce n'est pas la valeur retenue."""
    x = np.asarray(dr, dtype=float)
    rp, pd_p = rho_probit(x, floor)
    rm, pd_m = rho_mle(x, floor)
    rd, pd_d = rho_direct(np.clip(x, 0.0, None))
    ra, phi = rho_ar1(x, floor)
    boot = bootstrap_rho(x, floor, n_boot, block, seed)
    n = len(x)
    v_adj = rp / (1.0 - rp) / autocorr_variance_factor(phi, n)
    return {
        "n_years": n, "n_floored": int((x < floor).sum()), "dr_mean": float(x.mean()),
        "rho_probit": rp, "pd_probit": pd_p, "rho_mle": rm, "pd_mle": pd_m, "rho_direct": rd, "pd_direct": pd_d,
        "rho_ar1": ra, "autocorr": phi, "rho_adj": v_adj / (1.0 + v_adj),
        "se_boot": float(boot.std(ddof=1)), "boot_mean": float(boot.mean()),
        "se_iid": float(np.sqrt(2.0 / (n - 1)) * rp * (1.0 - rp)),   # si les annees etaient independantes
    }


def shrink(raw, se, target: float, ddof: int = 0) -> dict:
    """Retrecissement vers `target` avec un poids qui depend de la precision.
    w = tau2 / (tau2 + se^2) ; tau2 = max(0, somme((raw - target)^2) / (k - ddof) - moyenne(se^2)).
    ddof = 1 quand la cible est la moyenne des valeurs elles-memes (sinon la dispersion autour de
    leur propre moyenne est sous-estimee), 0 quand la cible vient d'ailleurs (le national)."""
    raw, se = np.asarray(raw, dtype=float), np.asarray(se, dtype=float)
    tau2 = max(0.0, float(np.sum((raw - target) ** 2) / (len(raw) - ddof) - np.mean(se ** 2)))
    w = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(raw)
    return {"shrunk": target + w * (raw - target), "weight": w, "tau2": tau2}


def estimate_all(a: pd.DataFrame, lgd_scale: float = 1.0) -> pd.DataFrame:
    """Une ligne par serie (scope, region, family) d'au moins rho.min_years annees : estimateurs,
    erreurs types et, pour les regions, rho retreci (meme scope, meme famille) vers DEUX cibles :
    - regional_mean : la moyenne des 9 regions (RETENUE, decision du 15/11 : un pool SRT est
      concentre dans une region, alors que le rho national est abaisse par la diversification) ;
    - national : le rho de l'agregat national (ancienne version, gardee pour comparer).
    Colonnes target_<cible>, weight_<cible>, rho_shrunk_<cible>, tau2_<cible> ; les colonnes sans
    suffixe (target, weight, rho_shrunk, tau2) sont celles de la cible choisie dans
    config/pricer.yaml (rho.shrink_target). lgd_scale : multiplie toutes les LGD (test de
    sensibilite : dr est divise d'autant)."""
    cfg = load_config()["rho"]
    b = cfg["bootstrap"]
    a = a[a["family"].isin(SERIES)]
    rows = []
    for i, ((scope, region, family), g) in enumerate(a.groupby(["scope", "region", "family"], sort=True)):
        if len(g) < cfg["min_years"]:
            continue
        dr = g.sort_values("year")["dr"].to_numpy() / lgd_scale
        rows.append({"scope": scope, "region": region, "family": family,
                     **estimate_series(dr, cfg["dr_floor"], b["n"], b["block_years"], b["seed"] + i)})
    out = pd.DataFrame(rows)
    if cfg["shrink_target"] not in SHRINK_TARGETS:
        raise ValueError(f"rho.shrink_target inconnu : {cfg['shrink_target']} (choix : {SHRINK_TARGETS})")
    stats = ["target", "weight", "rho_shrunk", "tau2"]
    out[[*stats, *(f"{c}_{t}" for t in SHRINK_TARGETS for c in stats)]] = np.nan
    for (scope, family), g in out[out["region"] != NATIONAL].groupby(["scope", "family"]):
        nat = out[(out["scope"] == scope) & (out["family"] == family) & (out["region"] == NATIONAL)]
        if nat.empty:
            continue
        targets = {"national": float(nat["rho_probit"].iloc[0]), "regional_mean": float(g["rho_probit"].mean())}
        for name, target in targets.items():
            s = shrink(g["rho_probit"], g["se_boot"], target, ddof=1 if name == "regional_mean" else 0)
            values = {"target": target, "weight": s["weight"], "rho_shrunk": s["shrunk"], "tau2": s["tau2"]}
            for c, v in values.items():
                out.loc[g.index, f"{c}_{name}"] = v
                if name == cfg["shrink_target"]:
                    out.loc[g.index, c] = v
    return out


def family_weights(a: pd.DataFrame, scope: str) -> pd.Series:
    """Part de chaque famille dans les encours (national, toute la periode) : poids du rapport regional."""
    x = a[(a["scope"] == scope) & (a["region"] == NATIONAL) & a["family"].isin(FAMILIES)]
    s = x.groupby("family")["loans"].sum()
    return (s / s.sum()).reindex(FAMILIES)


def retained(rho: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """rho(region, famille) RETENU pour le pricer = rho national de la famille x rapport de la region.

    - rho national de la famille : toutes les banques commerciales (rho.family_scope) ;
    - rapport de la region (ratio) : moyenne, sur les 4 familles, de
      (rho de la famille dans la region, RETRECI vers le national) / (rho national de la famille),
      ponderee par la part de chaque famille dans les encours ; banques hors top 100
      (rho.region_scope). Un seul nombre par region : 4 + 9 parametres au lieu de 36.
    - POURQUOI PAS le rapport mesure sur les pertes TOTALES de la region (colonne ratio_total,
      gardee pour comparer) : il melange le cycle de la region et la composition de ses portefeuilles.
      Exemple : Montagnes, rho immobilier le plus eleve des 9 regions, mais rho des pertes totales
      le plus bas, parce que les banques de cartes de credit de l'Utah y ont des pertes fortes et
      regulieres qui lissent le total.
    - CIBLE DU RETRECISSEMENT (rho.shrink_target) : depuis le 15/11, la moyenne des 9 regions. Le
      rapport moyen des regions depasse alors 1 : un pool concentre dans une region est plus
      correle que l'agregat national, qui melange des regions dont les crises ne tombent pas en meme
      temps. La region « national » (rapport 1) reste le bon choix pour un pool reparti sur tout le
      pays. L'ancienne version (cible = national) est gardee : ratio_national, rho_national.
    Colonnes : region, family, rho_family, ratio, ratio_total, rho (retenu, borne a [rho_min,
    rho_max]), rho_direct_shrunk (la famille estimee dans la region puis retrecie : alternative a
    36 parametres, pour comparer), et ratio_<cible>, rho_<cible> pour les deux cibles."""
    cfg = load_config()["rho"]
    r = rho.set_index(["scope", "region", "family"])
    scope = cfg["region_scope"]
    w = family_weights(a, scope)
    nat_total = float(r.loc[(scope, NATIONAL, TOTAL), "rho_probit"])
    rows = []
    for region in [NATIONAL, *regions()]:
        ratios = {t: 1.0 for t in SHRINK_TARGETS}
        ratio_total = 1.0
        if region != NATIONAL:
            for t in SHRINK_TARGETS:
                ratios[t] = float(sum(w[f] * r.loc[(scope, region, f), f"rho_shrunk_{t}"]
                                      / r.loc[(scope, NATIONAL, f), "rho_probit"] for f in FAMILIES))
            ratio_total = float(r.loc[(scope, region, TOTAL), "rho_shrunk"]) / nat_total
        ratio = ratios[cfg["shrink_target"]]
        for family in SERIES:
            base = float(r.loc[(cfg["family_scope"], NATIONAL, family), "rho_probit"])
            key = (scope, region, family)
            direct = float(r.loc[key, "rho_shrunk"]) if region != NATIONAL and key in r.index else np.nan
            row = {"region": region, "family": family, "rho_family": base, "ratio": ratio,
                   "ratio_total": ratio_total,
                   "rho": float(np.clip(base * ratio, cfg["rho_min"], cfg["rho_max"])),
                   "rho_direct_shrunk": direct}
            for t in SHRINK_TARGETS:
                row[f"ratio_{t}"] = ratios[t]
                row[f"rho_{t}"] = float(np.clip(base * ratios[t], cfg["rho_min"], cfg["rho_max"]))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Persistance du facteur economique (phi), pour le Monte Carlo de 6b
# ---------------------------------------------------------------------------
def factor_params(rho: pd.DataFrame, a: pd.DataFrame) -> dict:
    """phi du facteur persistant Z_t = phi Z_{t-1} + racine(1 - phi^2) eta_t (decision du 15/11).

    Dans le modele de Vasicek, y_t = Phi^-1(taux de defaut de l'annee t) est une fonction lineaire
    de Z_t : l'autocorrelation a un an de y EST donc phi. Elle est deja estimee pour chaque serie
    (colonne autocorr de pricer_rho : pente de la regression de y_t sur y_{t-1}). Le pricer n'a
    qu'UN facteur pour toutes les familles, donc un seul phi : la moyenne des 4 familles ponderee
    par les encours (national, rho.family_scope), bornee a [factor.phi_min, factor.phi_max].
    Pour information : phi de chaque famille, phi de la serie des pertes totales, et phi corrige
    du biais de petit echantillon (Kendall : l'autocorrelation estimee sur n annees est trop basse
    d'environ (1 + 3 phi) / n)."""
    cfg = load_config()
    scope = cfg["rho"]["family_scope"]
    nat = rho[(rho["scope"] == scope) & (rho["region"] == NATIONAL)].set_index("family")
    w = family_weights(a, scope)
    by_family = {f: float(nat.loc[f, "autocorr"]) for f in FAMILIES}
    raw = float(sum(w[f] * by_family[f] for f in FAMILIES))
    n = int(nat["n_years"].iloc[0])
    lo, hi = cfg["factor"]["phi_min"], cfg["factor"]["phi_max"]
    return {"phi": float(np.clip(raw, lo, hi)), "phi_by_family": by_family,
            "phi_total_series": float(nat.loc[TOTAL, "autocorr"]),
            "phi_kendall": float(np.clip(raw + (1.0 + 3.0 * raw) / n, lo, hi)),
            "weights": {f: float(w[f]) for f in FAMILIES}, "scope": scope, "n_years": n,
            "method": "moyenne ponderee par les encours de l'autocorrelation a un an de Phi^-1(taux de defaut)"}


# ---------------------------------------------------------------------------
# Construction, lecture, acces pour le pricer (6b) et le dashboard
# ---------------------------------------------------------------------------
def _write(df: pd.DataFrame, path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def build(verbose: bool = True) -> dict:
    a = annual_rates()
    lr = longrun(a)
    rho = estimate_all(a)
    ret = retained(rho, a)
    fac = factor_params(rho, a)
    for df, path in ((a, ANNUAL_FILE), (lr, LONGRUN_FILE), (rho, RHO_FILE), (ret, RETAINED_FILE)):
        _write(df, path)
    tmp = FACTOR_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(fac, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(FACTOR_FILE)
    clear_cache()
    if verbose:
        print(f"Ecrit : {ANNUAL_FILE.name} ({len(a)} lignes), {LONGRUN_FILE.name} ({len(lr)}), "
              f"{RHO_FILE.name} ({len(rho)}), {RETAINED_FILE.name} ({len(ret)}), {FACTOR_FILE.name}")
        summary()
    return {"annual": a, "longrun": lr, "rho": rho, "retained": ret, "factor": fac}


@lru_cache(maxsize=4)
def load(name: str) -> pd.DataFrame:
    """name : annual, longrun, rho ou retained."""
    path = {"annual": ANNUAL_FILE, "longrun": LONGRUN_FILE, "rho": RHO_FILE, "retained": RETAINED_FILE}[name]
    if not path.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.pricer_params build`")
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def factor() -> dict:
    """Parametres du facteur persistant (pricer_factor.json) : phi retenu, phi par famille, etc."""
    if not FACTOR_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.pricer_params build`")
    return json.loads(FACTOR_FILE.read_text(encoding="utf-8"))


def phi() -> float:
    """phi retenu : autocorrelation a un an du facteur economique (0 = annees independantes)."""
    return float(factor()["phi"])


def clear_cache() -> None:
    load.cache_clear()
    factor.cache_clear()


def longrun_for(family: str, group: str = "toutes", region: str = NATIONAL, column: str = "mean") -> float:
    """Perte de long terme (% par an) d'un segment. group : toutes, top100, hors_top100."""
    lr = load("longrun")
    row = lr[(lr["scope"] == group) & (lr["region"] == region) & (lr["family"] == family)]
    if row.empty:
        raise KeyError(f"segment absent : {family}, {group}, {region}")
    return float(row[column].iloc[0])


def rho_for(family: str, region: str = NATIONAL) -> float:
    """rho retenu pour une famille (total, re, ci, con, other) et une region (national ou division)."""
    ret = load("retained")
    row = ret[(ret["region"] == region) & (ret["family"] == family)]
    if row.empty:
        raise KeyError(f"rho absent : {family}, {region}")
    return float(row["rho"].iloc[0])


def summary() -> None:
    lr, ret = load("longrun"), load("retained")
    nat = lr[lr["region"] == NATIONAL].set_index(["scope", "family"])["mean"]
    print("Pertes de long terme (% par an, moyenne des annees), top 100 / hors top 100 : "
          + " ; ".join(f"{f} {nat[('top100', f)]:.2f} / {nat[('hors_top100', f)]:.2f}" for f in SERIES))
    r = ret[ret["region"] == NATIONAL].set_index("family")["rho"]
    print("rho national par famille : " + " ; ".join(f"{f} {r[f]:.3f}" for f in SERIES))
    reg = ret[(ret["family"] == TOTAL) & (ret["region"] != NATIONAL)].set_index("region")
    target = load_config()["rho"]["shrink_target"]
    for name in dict.fromkeys([target, *SHRINK_TARGETS]):
        x = reg[f"ratio_{name}"]
        print(f"rapport regional, retrecissement vers {name}{' (RETENU)' if name == target else ''} : de {x.min():.2f} "
              f"({x.idxmin()}) a {x.max():.2f} ({x.idxmax()}), moyenne {x.mean():.2f}")
    fac = factor()
    print(f"phi du facteur persistant : {fac['phi']:.3f} (par famille : "
          + " ; ".join(f"{f} {v:.2f}" for f, v in fac["phi_by_family"].items())
          + f" ; serie des pertes totales {fac['phi_total_series']:.2f} ; corrige de Kendall {fac['phi_kendall']:.2f})")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "summary":
        summary()
    elif cmd == "report":
        from srt_ml import report_6a
        report_6a.write_report()
    else:
        raise SystemExit("Commandes : build | summary | report")


if __name__ == "__main__":
    main(sys.argv)
