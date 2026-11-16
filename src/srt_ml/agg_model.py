"""Brique 4 : modele AGREGE par taille de banque, sur les series FRED.

Commande :
    uv run python -m srt_ml.agg_model run

Une ligne par trimestre t et par groupe :
- top100      : taux de pertes des 100 plus grandes banques (CORALT100S), retards DRALT100S ;
- hors_top100 : banques hors top 100 (CORALOBS), retards DRALOBS ;
- toutes      : toutes les banques commerciales (CORALACBS), retards DRALACBS.

CIBLE : moyenne du taux de pertes du groupe sur t+1..t+4 (meme horizon que la cible par banque).

DATE DE DECISION = fin du trimestre t + 60 jours (config/features.yaml). Les decalages sont LUS
dans config/features.yaml et calcules avec les fonctions de features.py (non modifie) :
- taux de pertes et retards du groupe : decalage 1 (comme nat_nco_* et nat_delinq) ;
- chomage national, fed funds, pente des taux, spread Baa, taux hypothecaire, petrole, indicateur
  de Sahm : decalage 0 (donnees du trimestre t) ; USREC retire le 14/11 (dates NBER apres coup) ;
- prix immobiliers nationaux (USSTHPI) et PIB : decalage 1.

Modeles par groupe : naif (moyenne des 4 derniers taux connus), AR (taux futur sur ses valeurs
passees), ridge, LASSO (variables standardisees sur la fenetre d'entrainement seulement), petite
random forest.

Validation STRICTEMENT chronologique : fenetre d'entrainement croissante, premiere prevision en
2000T1, reestimation chaque trimestre, hyperparametres re-choisis chaque annee (au T1) par
validation chronologique interne sur la seule fenetre d'entrainement. TROU de GAP = 4 trimestres :
pour une prevision en t, la derniere ligne d'entrainement est t-5, dont la cible (taux t-4..t-1)
est entierement publiee a la date de decision de t (le taux de t-1 est connu, decalage 1).

Sorties : data/processed/agg_forecasts.parquet, docs/figures/4_prevision_vs_realise.png,
docs/figures/4_coefficients.png, docs/model_4.md.
"""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from srt_ml import features as F
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres
# ---------------------------------------------------------------------------
OUT_FILE = DATA_PROCESSED / "agg_forecasts.parquet"
REPORT_FILE = ROOT / "docs" / "model_4.md"
FIG_FORECAST = ROOT / "docs" / "figures" / "4_prevision_vs_realise.png"
FIG_COEF = ROOT / "docs" / "figures" / "4_coefficients.png"

# groupe -> (serie de pertes, serie de retards de paiement)
GROUPS = {
    "top100": ("CORALT100S", "DRALT100S"),
    "hors_top100": ("CORALOBS", "DRALOBS"),
    "toutes": ("CORALACBS", "DRALACBS"),
}
GROUP_LABELS = {"top100": "100 plus grandes banques", "hors_top100": "Hors top 100",
                "toutes": "Toutes les banques commerciales"}

HORIZON = 4          # cible = moyenne des taux t+1..t+4
GAP = 4              # trimestres sautes entre la derniere ligne d'entrainement et la prevision
FIRST_TEST = pd.Period("2000Q1", "Q")
START = pd.Period("1985Q1", "Q")

GROUP_FEATURES = ["nco_lag1", "nco_change_yoy", "delinq_lag1"]
MACRO_FROM_FEATURES = ["unrate_nat", "fedfunds", "term_spread", "baa_spread", "mortgage30",
                       "hpi_growth_yoy", "gdp_growth_yoy", "oil_growth_yoy", "sahm", "sahm_flag"]
# USREC (recession NBER) retire le 14/11 : dates annoncees apres coup, fuite. Remplace par Sahm.
BASELINE_FILE = DATA_PROCESSED / "agg_forecasts_avec_usrec.parquet"  # ancienne version, pour comparer
FIG_LASSO_FREQ = ROOT / "docs" / "figures" / "4_lasso_frequence.png"
FEATURES = GROUP_FEATURES + ["unrate_nat", "unrate_change_yoy"] + MACRO_FROM_FEATURES[1:]
AR_LAGS = [f"nco_lag{k}" for k in range(1, 5)]

MODELS = ["naif", "ar", "ridge", "lasso", "rf"]
GRIDS = {
    "ar": [1, 2, 4],                              # nombre de retards
    "ridge": list(np.logspace(-2, 3, 11)),        # alpha
    "lasso": list(np.logspace(-3, 0, 10)),        # alpha
    "rf": [2, 3, 4],                              # profondeur maximale
}
CV_SPLITS = 6        # validation interne : 6 blocs de 4 trimestres a la fin de la fenetre
CV_BLOCK = 4
RF_TREES = 200

PERIODS = {
    "2000-2025": (2000, 2025),
    "2000-06": (2000, 2006),
    "crise 2007-10": (2007, 2010),
    "2011-19": (2011, 2019),
    "Covid 2020-21": (2020, 2021),
    "2022-25": (2022, 2025),
}


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------
def fred_ids() -> list[str]:
    ids = set(F.NATIONAL_SERIES) | {"USSTHPI"}
    for nco, dq in GROUPS.values():
        ids |= {nco, dq}
    return sorted(ids)


def macro_quarterly(fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Variables macro nationales par trimestre t, APRES decalage (lus dans features.yaml)."""
    nat = F.national_quarterly(fred)
    nat["hpi_growth_yoy"] = F.yoy(F.q_series(fred["USSTHPI"]))  # meme calcul que l'Etat en 3e
    macro = F.apply_macro_lags(nat, MACRO_FROM_FEATURES)
    ur = macro["unrate_nat"].dropna()
    macro["unrate_change_yoy"] = ur - F.shift_q(ur, 4).reindex(ur.index)
    return macro


def group_lags() -> tuple[int, int]:
    """Decalages des pertes et retards du groupe : ceux des series nationales Fed de features.yaml."""
    cat = F.catalogue()
    lag_nco = int(cat["nat_nco_small"]["lag"])
    if int(cat["nat_nco_top100"]["lag"]) != lag_nco:
        raise ValueError("Decalages differents pour nat_nco_small et nat_nco_top100")
    return lag_nco, int(cat["nat_delinq"]["lag"])


def target_mean(rate: pd.Series, horizon: int = HORIZON) -> pd.Series:
    """Cible(t) = moyenne de rate(t+1..t+horizon) ; NaN s'il manque un trimestre."""
    fut = pd.concat([F.shift_q(rate, -h) for h in range(1, horizon + 1)], axis=1)
    return fut.reindex(rate.index).mean(axis=1, skipna=False)


def naive_forecast(known: pd.DataFrame) -> pd.Series:
    """Prevision naive = moyenne des 4 derniers taux connus (nco_lag1..nco_lag4)."""
    return known[AR_LAGS].mean(axis=1, skipna=False)


def build_dataset(asof: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Table (quarter, group) : variables decalees, colonnes AR, cible.

    asof : fait comme si les donnees FRED s'arretaient a cette date (test de troncature). Les
    lignes dont la date de decision est <= asof doivent avoir les memes variables qu'en version
    complete (la cible, elle, regarde le futur par construction)."""
    asof = None if asof is None else pd.Timestamp(asof)
    fred = F.load_fred(fred_ids(), asof)
    macro = macro_quarterly(fred)
    lag_nco, lag_dq = group_lags()
    frames = []
    for g, (nco_id, dq_id) in GROUPS.items():
        rate = F.q_series(fred[nco_id])
        dq = F.q_series(fred[dq_id])
        last = rate.index.max() + lag_nco               # dernier t ou nco_lag1 est connu
        idx = pd.period_range(START, last, freq="Q")
        df = pd.DataFrame(index=idx)
        for k in range(1, 5):                           # taux connus t-1, t-2, t-3, t-4
            df[f"nco_lag{k}"] = F.shift_q(rate, lag_nco + k - 1).reindex(idx)
        df["nco_change_yoy"] = df["nco_lag1"] - F.shift_q(rate, lag_nco + 4).reindex(idx)
        df["delinq_lag1"] = F.shift_q(dq, lag_dq).reindex(idx)
        df = df.join(macro.reindex(idx))
        df["naive"] = naive_forecast(df)
        df["target"] = target_mean(rate).reindex(idx)
        df["group"] = g
        frames.append(df)
    out = pd.concat(frames)
    out.index.name = "quarter"
    out = out.reset_index()
    out["decision_date"] = out["quarter"].dt.end_time.dt.normalize() + pd.Timedelta(
        days=int(F.load_config()["decision_lag_days"]))
    cols = ["quarter", "group", "decision_date", *FEATURES, *AR_LAGS[1:], "naive", "target"]
    out = out[cols]
    if np.isinf(out.select_dtypes("number").to_numpy(float)).any():
        raise ValueError("Valeur infinie dans la table agregee")
    return out


# ---------------------------------------------------------------------------
# Modeles
# ---------------------------------------------------------------------------
def model_columns(name: str, param) -> list[str]:
    if name == "ar":
        return AR_LAGS[: int(param)]
    return FEATURES


def make_estimator(name: str, param):
    if name == "ar":
        return LinearRegression()
    if name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("m", Ridge(alpha=float(param)))])
    if name == "lasso":
        return Pipeline([("scale", StandardScaler()),
                         ("m", Lasso(alpha=float(param), max_iter=100_000))])
    if name == "rf":
        return RandomForestRegressor(n_estimators=RF_TREES, max_depth=int(param), min_samples_leaf=5,
                                     max_features=0.5, random_state=0, n_jobs=-1)
    raise ValueError(name)


def train_rows(data: pd.DataFrame, origin: pd.Period) -> pd.DataFrame:
    """Lignes d'entrainement pour une prevision en `origin` : trimestres <= origin - GAP - 1,
    cible et variables connues (fenetre croissante depuis le debut)."""
    last = origin - GAP - 1
    tr = data[data["quarter"] <= last]
    return tr.dropna(subset=["target", *FEATURES, *AR_LAGS])


def tune(name: str, train: pd.DataFrame):
    """Hyperparametre choisi par validation chronologique interne a la fenetre d'entrainement :
    blocs de 4 trimestres a la fin, meme trou de GAP trimestres que la vraie prevision."""
    cv = TimeSeriesSplit(n_splits=CV_SPLITS, test_size=CV_BLOCK, gap=GAP)
    y = train["target"].to_numpy()
    best, best_err = None, np.inf
    for p in GRIDS[name]:
        X = train[model_columns(name, p)].to_numpy()
        errs = []
        for tr_i, va_i in cv.split(X):
            m = make_estimator(name, p).fit(X[tr_i], y[tr_i])
            errs.append(np.mean((m.predict(X[va_i]) - y[va_i]) ** 2))
        err = float(np.mean(errs))
        if err < best_err:
            best, best_err = p, err
    return best


def backtest(data: pd.DataFrame, groups: list[str] | None = None, models: list[str] | None = None,
             first: pd.Period = FIRST_TEST, last: pd.Period | None = None,
             verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """Previsions hors echantillon, origine par origine. Renvoie (previsions, derniers modeles)."""
    groups = groups or list(GROUPS)
    models = models or MODELS
    rows, last_fit = [], {}
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    # avertissement interne sklearn / joblib sans effet sur les resultats (inondait le terminal)
    warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
    for g in groups:
        d = data[data["group"] == g].sort_values("quarter").reset_index(drop=True)
        test = d[(d["quarter"] >= first) & d[FEATURES + AR_LAGS].notna().all(axis=1)]
        if last is not None:
            test = test[test["quarter"] <= last]
        params: dict = {}
        t0 = time.time()
        for _, row in test.iterrows():
            origin = row["quarter"]
            train = train_rows(d, origin)
            base = {"quarter": origin, "group": g, "realized": row["target"],
                    "train_end": train["quarter"].max(), "n_train": len(train)}
            for name in models:
                if name == "naif":
                    rows.append({**base, "model": name, "forecast": row["naive"], "param": np.nan})
                    continue
                if origin.quarter == 1 or name not in params:
                    params[name] = tune(name, train)
                cols = model_columns(name, params[name])
                est = make_estimator(name, params[name]).fit(train[cols].to_numpy(),
                                                             train["target"].to_numpy())
                pred = float(est.predict(row[cols].to_numpy(float).reshape(1, -1))[0])
                rows.append({**base, "model": name, "forecast": pred, "param": float(params[name])})
                last_fit[(g, name)] = (est, cols, origin)
                if name == "lasso":   # variables gardees a chaque reestimation
                    kept = pd.Series(np.abs(est.named_steps["m"].coef_) > 1e-9, index=cols)
                    last_fit.setdefault(("lasso_kept", g), []).append(kept)
        if verbose:
            print(f"  {g:12s} {len(test)} previsions ({test['quarter'].min()} -> "
                  f"{test['quarter'].max()}) en {time.time() - t0:.0f} s")
    fc = floor_forecasts(pd.DataFrame(rows))
    fc = fc[["quarter", "group", "model", "forecast", "realized", "train_end", "n_train", "param",
             "forecast_raw", "floored"]]
    return fc, last_fit


def floor_forecasts(fc: pd.DataFrame) -> pd.DataFrame:
    """Plancher a 0 : un taux de pertes AGREGE ne peut pas etre negatif. Garde la valeur brute
    (forecast_raw) et un indicateur (floored)."""
    fc = fc.copy()
    fc["forecast_raw"] = fc["forecast"]
    fc["floored"] = fc["forecast"] < 0
    fc["forecast"] = fc["forecast"].clip(lower=0)
    return fc


# ---------------------------------------------------------------------------
# Resultats
# ---------------------------------------------------------------------------
def metrics(fc: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE et R2 hors echantillon vs naif (1 - SSE modele / SSE naif), par groupe, modele,
    periode (selon l'annee de la date de prevision), sur les lignes ou le realise est connu."""
    fc = fc.dropna(subset=["realized"]).copy()
    fc["year"] = fc["quarter"].dt.year
    fc["se"] = (fc["forecast"] - fc["realized"]) ** 2
    fc["ae"] = (fc["forecast"] - fc["realized"]).abs()
    out = []
    for pname, (y0, y1) in PERIODS.items():
        sub = fc[(fc["year"] >= y0) & (fc["year"] <= y1)]
        sse_naive = sub[sub["model"] == "naif"].groupby("group")["se"].sum()
        for (g, m), s in sub.groupby(["group", "model"]):
            out.append({"period": pname, "group": g, "model": m, "n": len(s),
                        "rmse": np.sqrt(s["se"].mean()), "mae": s["ae"].mean(),
                        "r2_vs_naif": 1 - s["se"].sum() / sse_naive[g]})
    return pd.DataFrame(out)


def best_models(met: pd.DataFrame) -> dict[str, str]:
    """Meilleur modele (hors naif) par groupe : RMSE la plus basse sur 2000-2025."""
    m = met[(met["period"] == "2000-2025") & (met["model"] != "naif")]
    return {g: s.sort_values("rmse")["model"].iloc[0] for g, s in m.groupby("group")}


def lasso_coefficients(last_fit: dict) -> pd.DataFrame:
    """Coefficients standardises du LASSO de la derniere estimation, par groupe."""
    data = {}
    for g in GROUPS:
        est, cols, origin = last_fit[(g, "lasso")]
        data[g] = pd.Series(est.named_steps["m"].coef_, index=cols)
    return pd.DataFrame(data)


INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d4"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MODEL_LABELS = {"naif": "naif", "ar": "AR", "ridge": "ridge", "lasso": "LASSO", "rf": "random forest"}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)
    ax.set_axisbelow(True)


def plot_forecasts(fc: pd.DataFrame, best: dict[str, str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), facecolor=SURFACE, sharex=True)
    for ax, g in zip(axes, GROUPS):
        _style(ax)
        sub = fc[fc["group"] == g]
        real = sub[sub["model"] == "naif"].set_index("quarter")["realized"]
        x = lambda s: s.index.to_timestamp(how="end")  # noqa: E731
        ax.plot(x(real), real.to_numpy(), color=INK, lw=2, label="realise (moyenne t+1..t+4)")
        nav = sub[sub["model"] == "naif"].set_index("quarter")["forecast"]
        ax.plot(x(nav), nav.to_numpy(), color=MUTED, lw=1.6, ls=(0, (4, 3)), label="naif")
        b = sub[sub["model"] == best[g]].set_index("quarter")["forecast"]
        ax.plot(x(b), b.to_numpy(), color=BLUE, lw=2, label=f"meilleur : {MODEL_LABELS[best[g]]}")
        ax.set_title(GROUP_LABELS[g], loc="left", color=INK, fontsize=11)
        ax.set_ylabel("taux de pertes (% annualise)", color=MUTED, fontsize=9)
        ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK)
    axes[-1].set_xlabel("date de prevision t (la cible porte sur t+1..t+4)", color=MUTED, fontsize=9)
    fig.suptitle("Brique 4 : prevision hors echantillon du taux de pertes moyen des 4 trimestres "
                 "suivants (FRED, desaisonnalise)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    FIG_FORECAST.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_FORECAST, dpi=130)
    plt.close(fig)


def plot_coefficients(coef: pd.DataFrame, origin: pd.Period) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, alpha=0.6, lw=0.6)
    ax.grid(axis="y", visible=False)
    n = len(coef)
    y = np.arange(n)[::-1]
    h = 0.26
    for i, (g, color) in enumerate(zip(GROUPS, (BLUE, ORANGE, AQUA))):
        ax.barh(y + (1 - i) * h, coef[g].to_numpy(), height=h - 0.03, color=color,
                label=GROUP_LABELS[g], edgecolor=SURFACE, linewidth=0.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(coef.index, color=INK, fontsize=9)
    ax.set_xlabel("coefficient standardise (points de taux de pertes pour +1 ecart-type)",
                  color=MUTED, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title(f"LASSO, derniere estimation (prevision {origin}) : coefficient 0 = variable ecartee",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_COEF, dpi=130)
    plt.close(fig)


def lasso_frequency(last_fit: dict) -> pd.DataFrame:
    """Part des reestimations (une par trimestre de prevision) ou le LASSO garde chaque variable."""
    return pd.DataFrame({g: pd.concat(last_fit[("lasso_kept", g)], axis=1).mean(axis=1) * 100
                         for g in GROUPS})


def plot_lasso_frequency(freq: pd.DataFrame, n_fits: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, alpha=0.6, lw=0.6)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(freq))[::-1]
    h = 0.26
    for i, (g, color) in enumerate(zip(GROUPS, (BLUE, ORANGE, AQUA))):
        ax.barh(y + (1 - i) * h, freq[g].to_numpy(), height=h - 0.03, color=color,
                label=GROUP_LABELS[g], edgecolor=SURFACE, linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(freq.index, color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% des reestimations ou la variable est gardee (coefficient non nul)",
                  color=MUTED, fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title(f"LASSO : frequence de selection des variables sur {n_fits} reestimations "
                 "(2000T1-2026T3)", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_LASSO_FREQ, dpi=130)
    plt.close(fig)


# Commentaire redige le 14/11/2026 apres lecture des resultats (FRED jusqu'au 2026T2)
COMMENTARY: list[str] = [
    "## Lecture (14/11/2026)",
    "- **Qui bat le naif** : l'AR, partout (R2 +0,36 top 100, +0,51 hors top 100, +0,54 toutes), sans "
    "macro donc sans effet du retrait de USREC. Ridge proche sur les petites banques (+0,49) ; LASSO "
    "faible ; random forest jamais (un arbre ne prevoit pas au-dessus du maximum vu a l'entrainement). "
    "Gains surtout en sortie de crise (2011-19) ; AUCUN modele n'anticipe la hausse de 2007-08 (retard "
    "d'environ 4 trimestres, figure).",
    "- **Effet de la fuite USREC** : sans elle, le R2 2000-2025 de ridge / LASSO baisse (toutes : +0,36 -> "
    "+0,22 et +0,30 -> +0,11) : la fuite flattait ces modeles. La crise 2007-10 bouge peu ; la baisse "
    "vient surtout du Covid, ou Sahm monte a 9,4 points (jamais vu a l'entrainement) et pousse les "
    "regressions encore plus haut.",
    "- **Covid 2020-21 : la macro seule se trompe quand l'Etat intervient.** Chomage de 3,5 a pres de 15 % (avril 2020), "
    "mais pertes en BAISSE (aides aux menages, PPP, moratoires) ; les modeles macro prevoient une "
    "vague de pertes jamais venue, puis, quand le chomage rechute, des pertes negatives (plancher a 0 : "
    "26 previsions ridge / LASSO). R2 tres negatifs aussi parce que le naif y est tres bon (RMSE 0,08-0,22).",
    "- **Petites vs grandes banques** (figure de frequence, plus fiable que la derniere estimation) : "
    "retards de paiement, tendance des pertes et fed funds gardes dans 100 % des reestimations pour les "
    "petites banques, plus le taux hypothecaire (82 %, contre 11 % pour le top 100) : sensibilite "
    "immobiliere des petites banques. Top 100 : surtout la perte passee (92 %) et les retards (82 %).",
    "- **Limite du LASSO top 100** : R2 negatif (-0,06) ; a la derniere estimation il ne garde que la "
    "perte passee (et rien du tout pour « toutes ») : la penalite est choisie sur les 6 dernieres "
    "annees, calmes, de la fenetre, d'ou une prevision presque constante. Ne pas surinterpreter.",
    "- **Reference pour la brique 5** : l'AR (et le naif).",
    "",
    "## Limites",
    "- Peu d'observations (51 trimestres d'entrainement en 2000), peu de crises (1990-91, 2008-10 ; Covid "
    "atypique). FRED : valeurs revisees et desaisonnalisees d'aujourd'hui (leger avantage d'information). "
    "USREC retire (dates NBER annoncees apres coup), remplace par Sahm calcule en temps reel sur le "
    "chomage revise. Top 100 Fed defini par holding, composition changeante.",
]


def baseline_metrics() -> pd.DataFrame | None:
    """Erreurs de l'ancienne version (avec USREC), plancher a 0 applique aussi pour comparer a
    regles egales : seule difference = recession NBER remplacee par l'indicateur de Sahm."""
    if not BASELINE_FILE.exists():
        return None
    old = pd.read_parquet(BASELINE_FILE)
    old["quarter"] = old["quarter"].dt.to_period("Q")
    return metrics(floor_forecasts(old))


def before_after_lines(met: pd.DataFrame, before: pd.DataFrame | None) -> list[str]:
    if before is None:
        return []
    keys = ["period", "group", "model"]
    a = met.set_index(keys)["r2_vs_naif"]
    b = before.set_index(keys)["r2_vs_naif"]
    cols = ["2000-2025", "crise 2007-10", "Covid 2020-21"]
    lines = ["## Effet du retrait de USREC (R2 vs naif : avant -> apres ; avant = avec la recession "
             "NBER datee apres coup)",
             "| groupe | modele | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for g in GROUPS:
        for m in MODELS[1:]:
            lines.append(f"| {g} | {MODEL_LABELS[m]} | " + " | ".join(
                f"{b[(p, g, m)]:+.2f} -> {a[(p, g, m)]:+.2f}" for p in cols) + " |")
    return lines


def write_report(met: pd.DataFrame, best: dict, coef: pd.DataFrame, fc: pd.DataFrame,
                 data: pd.DataFrame, freq: pd.DataFrame, before: pd.DataFrame | None) -> None:
    pcols = [p for p in PERIODS if p != "2000-2025"]
    lines = [
        "# Brique 4 : modele agrege par taille (FRED)",
        "Genere par `uv run python -m srt_ml.agg_model run` (src/srt_ml/agg_model.py). Cible : taux de "
        "pertes moyen du groupe sur t+1..t+4 (%, series Fed desaisonnalisees). Date de decision = fin "
        "de t + 60 j ; decalages de config/features.yaml (pertes, retards, HPI, PIB : t-1 ; reste : t). "
        f"Previsions {fc['quarter'].min()} -> {fc['quarter'].max()}, fenetre croissante depuis "
        f"{data.dropna(subset=FEATURES)['quarter'].min()}, trou de {GAP} trimestres, hyperparametres "
        "rechoisis chaque T1 par validation chronologique interne. Prevision = data/processed/agg_forecasts.parquet.",
        "",
        "## Erreurs hors echantillon (realise connu : previsions 2000T1-"
        f"{fc.dropna(subset=['realized'])['quarter'].max()})",
        "RMSE, MAE en points de %. R2 = 1 - SSE modele / SSE naif (> 0 : bat le naif). Periodes selon "
        "la date de prevision.",
        "| groupe | modele | RMSE | MAE | R2 | " + " | ".join(f"R2 {p}" for p in pcols) + " |",
        "|---|---|---|---|---|" + "---|" * len(pcols),
    ]
    piv = met.set_index(["period", "group", "model"])
    for g in GROUPS:
        for m in MODELS:
            a = piv.loc[("2000-2025", g, m)]
            r2s = []
            for p in pcols:
                v = piv.loc[(p, g, m), "r2_vs_naif"]
                r2s.append("-" if m == "naif" else f"{v:+.2f}")
            mark = "**" if m == best[g] else ""
            r2 = "-" if m == "naif" else f"{mark}{a['r2_vs_naif']:+.2f}{mark}"
            lines.append(f"| {g} | {MODEL_LABELS[m]} | {a['rmse']:.3f} | {a['mae']:.3f} | {r2} | "
                         + " | ".join(r2s) + " |")
    n_floor = fc[fc["model"] != "naif"].groupby("model")["floored"].sum()
    lines += ["", "RMSE du naif par periode : " + " ; ".join(
        f"{g} " + ", ".join(f"{p} {piv.loc[(p, g, 'naif'), 'rmse']:.2f}" for p in pcols) for g in GROUPS),
        f"Plancher a 0 (taux agrege jamais negatif) : {int(fc['floored'].sum())} previsions sur "
        f"{len(fc)} concernees (" + ", ".join(f"{MODEL_LABELS[m]} {int(n)}" for m, n in n_floor.items()) + ").",
        "", *before_after_lines(met, before),
        "", "Figures : figures/4_prevision_vs_realise.png, figures/4_coefficients.png (derniere "
        "estimation), figures/4_lasso_frequence.png (part des reestimations ou le LASSO garde la variable).",
        "LASSO, % des reestimations ou la variable est gardee : " + " ; ".join(
            f"{g} : " + ", ".join(f"{v} {p:.0f}" for v, p in freq[g].sort_values(ascending=False).items()
                                  if p >= 50) for g in GROUPS) + " (variables >= 50 %).",
        "", *COMMENTARY]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(verbose: bool = True) -> pd.DataFrame:
    t0 = time.time()
    data = build_dataset()
    fc, last_fit = backtest(data, verbose=verbose)
    out = fc.copy()
    out["quarter"] = out["quarter"].dt.end_time.dt.normalize()
    out["train_end"] = out["train_end"].dt.end_time.dt.normalize()
    if np.isinf(out[["forecast", "realized"]].to_numpy(float)).any():
        raise ValueError("Prevision infinie")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    met = metrics(fc)
    best = best_models(met)
    coef = lasso_coefficients(last_fit)
    origin = last_fit[("toutes", "lasso")][2]
    plot_forecasts(fc, best)
    plot_coefficients(coef, origin)
    freq = lasso_frequency(last_fit)
    plot_lasso_frequency(freq, len(last_fit[("lasso_kept", "toutes")]))
    write_report(met, best, coef, fc, data, freq, baseline_metrics())
    if verbose:
        allp = met[met["period"] == "2000-2025"].set_index(["group", "model"])
        print(f"{len(out):,} previsions -> {OUT_FILE} ({time.time() - t0:.0f} s) ; "
              f"plancher a 0 : {int(out['floored'].sum())} previsions")
        for g in GROUPS:
            r2 = ", ".join(f"{MODEL_LABELS[m]} {allp.loc[(g, m), 'r2_vs_naif']:+.2f}"
                           for m in MODELS if m != "naif")
            print(f"  {g:12s} R2 vs naif 2000-2025 : {r2} ; meilleur : {MODEL_LABELS[best[g]]}")
        print(f"Rapport : {REPORT_FILE}")
    return out


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.agg_model run`")
    return pd.read_parquet(OUT_FILE)


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "run"
    if cmd == "run":
        run()
    else:
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser run)")


if __name__ == "__main__":
    main(sys.argv)
