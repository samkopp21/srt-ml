"""Brique 5 : PROTOCOLE D'EVALUATION des modeles par banque (description : docs/protocol_5.md).

Commandes :
    uv run python -m srt_ml.evaluation folds                 # dates de decision et dates limites
    uv run python -m srt_ml.evaluation run --model naive     # 26 plis, ecrit bank_forecasts.parquet
    uv run python -m srt_ml.evaluation run --model lasso     # ou rf, lgbm, lgbm_huber, lgbm_resid (5b)
    uv run python -m srt_ml.evaluation report                # docs/model_5b.md + figure (tous les modeles)
    uv run python -m srt_ml.evaluation report --5a           # docs/model_5a.md + figure (naif et LASSO)

Principe : une annee de test Y (2000 a 2025), un modele entraine une fois par an sur les lignes
eligibles dont TOUTE la fenetre de cible (t+1..t+4) etait publiee (fin de trimestre + 60 jours) a la
date de decision du premier trimestre de Y. Cible d'entrainement plafonnee (centiles de
l'entrainement du pli), erreurs mesurees sur la cible non plafonnee, par banque (poids
weight_quarter) et en dollars (agregats ponderes par les encours, par groupe de taille).

Un modele = une classe avec fit(X, y, w) et predict(X) (voir src/srt_ml/models.py) ;
run(model, nom) fait tout le reste. Les modules des briques 2 a 4 sont lus, jamais modifies.
"""

from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import pandas as pd

from srt_ml import features as F
from srt_ml import panel as P
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres
# ---------------------------------------------------------------------------
FIRST_YEAR, LAST_YEAR = 2000, 2025
HORIZON = 4                    # la cible porte sur t+1..t+4
CAP_PCT = (0.1, 99.9)          # plafond de la cible d'entrainement (centiles de l'entrainement du pli)
INNER_VAL_QUARTERS = 12        # validation interne : 12 derniers trimestres de la fenetre
STRICT_BEFORE = False          # False : cible publiee AU PLUS TARD a la date de decision (voir protocole)
TARGET = "target_total"
WEIGHT = "weight_quarter"

FORECAST_FILE = DATA_PROCESSED / "bank_forecasts.parquet"
FOLDS_FILE = DATA_PROCESSED / "bank_folds.parquet"
AR_FILE = DATA_PROCESSED / "agg_forecasts.parquet"
FORECAST_COLUMNS = ["CERT", "REPDTE", "model", "test_year", "forecast", "realized"]

PERIODS = {
    "2000-2025": (2000, 2025),
    "2000-06": (2000, 2006),
    "crise 2007-10": (2007, 2010),
    "2011-19": (2011, 2019),
    "Covid 2020-21": (2020, 2021),
    "2022-25": (2022, 2025),
}
GROUPS = {"top100": "100 plus grandes banques", "hors_top100": "Hors top 100",
          "toutes": "Toutes les banques commerciales"}
NAIVE = "naive"
AGG_FLOOR = 0.0                # plancher de la prevision AGREGEE en dollars (pas des previsions par banque)
# hyperparametres affiches a chaque pli par `run` (s'ils existent dans model.info())
VERBOSE_KEYS = ("alpha", "n_nonzero", "num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction",
                "n_trees", "use_stalp", "min_samples_leaf", "val_rmse")


# ---------------------------------------------------------------------------
# Dates : qui a le droit d'entrer dans l'entrainement
# ---------------------------------------------------------------------------
def decision_lag() -> pd.Timedelta:
    """Delai de publication (60 jours), lu dans config/features.yaml comme aux briques 3 et 4."""
    return pd.Timedelta(days=int(F.load_config()["decision_lag_days"]))


def quarter_end(year: int, quarter: int) -> pd.Timestamp:
    return pd.Period(year=year, quarter=quarter, freq="Q").end_time.normalize()


def fold_decision_date(year: int) -> pd.Timestamp:
    """Date de decision du pli = celle du premier trimestre teste (31 mars Y + 60 jours)."""
    return quarter_end(year, 1) + decision_lag()


def target_publication_date(repdte: pd.Series) -> pd.Series:
    """Date ou la fenetre de cible d'une ligne t est entierement publiee : fin de t+4 + 60 jours."""
    u = pd.Series(pd.to_datetime(pd.unique(repdte)))
    pub = (u.dt.to_period("Q") + HORIZON).dt.end_time.dt.normalize() + decision_lag()
    return repdte.map(dict(zip(u, pub)))


def published_by(repdte: pd.Series, date: pd.Timestamp) -> pd.Series:
    """Vrai si la fenetre de cible de la ligne etait publiee a `date`."""
    pub = target_publication_date(repdte)
    return pub < date if STRICT_BEFORE else pub <= date


def train_mask(panel: pd.DataFrame, date: pd.Timestamp, target: str = TARGET,
               train_start=None) -> pd.Series:
    """Lignes autorisees a l'entrainement pour une decision prise a `date`."""
    m = panel["eligible"] & panel[target].notna() & published_by(panel["REPDTE"], date)
    if train_start is not None:
        m &= panel["REPDTE"] >= pd.Timestamp(train_start)
    return m


def fold_table(years=range(FIRST_YEAR, LAST_YEAR + 1)) -> pd.DataFrame:
    """Par pli : date de decision et date limite (dernier trimestre autorise a l'entrainement)."""
    q = pd.Series(pd.period_range("1985Q1", f"{max(years)}Q4", freq="Q").end_time.normalize())
    rows = []
    for y in years:
        d = fold_decision_date(y)
        rows.append({"test_year": y, "decision_date": d, "train_limit": q[published_by(q, d)].max()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Un pli
# ---------------------------------------------------------------------------
def _xyw(rows: pd.DataFrame, target: str):
    return (rows[P.feature_columns()], rows[target].to_numpy(dtype=float),
            rows[WEIGHT].to_numpy(dtype=float))


def cap_bounds(y: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(y, CAP_PCT)
    return float(lo), float(hi)


def age_weights(repdte: pd.Series, date: pd.Timestamp, half_life_years: float) -> np.ndarray:
    """Poids par l'AGE de l'observation (5c) : 0,5 ^ (age / demi-vie), age = annees entre la fin du
    trimestre de la ligne et la date de decision. Une ligne vieille d'une demi-vie pese moitie moins
    qu'une ligne d'aujourd'hui ; ce facteur MULTIPLIE weight_quarter."""
    age = (pd.Timestamp(date) - repdte).dt.days.to_numpy(dtype=float) / 365.25
    return 0.5 ** (age / float(half_life_years))


def inner_split(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.Timestamp]:
    """Decoupage INTERNE d'une fenetre d'entrainement (choix des hyperparametres ; 5e : choix hybride /
    lgbm brut) : validation = les INNER_VAL_QUARTERS derniers trimestres de la fenetre ; entrainement
    interne = lignes dont la cible etait publiee a la date de decision du premier trimestre de
    validation (meme regle, meme trou). Renvoie (masque entrainement interne, masque validation,
    premier trimestre de validation)."""
    quarters = np.sort(train["REPDTE"].unique())
    first_val = pd.Timestamp(quarters[-INNER_VAL_QUARTERS])
    is_val = (train["REPDTE"] >= first_val).to_numpy()
    is_tr = published_by(train["REPDTE"], first_val + decision_lag()).to_numpy()
    return is_tr, is_val, first_val


def fit_at(panel: pd.DataFrame, model, date: pd.Timestamp, target: str = TARGET, train_start=None,
           age_half_life: float | None = None):
    """Entraine `model` pour une decision prise a `date` en n'utilisant QUE les lignes autorisees
    (cible entierement publiee a `date`). Sert aux plis (fit_fold) et au modele de production.
    age_half_life (annees) : poids d'entrainement = weight_quarter x age_weights ; la validation
    interne reste ponderee par weight_quarter seul (meme critere que l'evaluation).
    Renvoie (modele entraine, informations)."""
    date = pd.Timestamp(date)
    train = panel[train_mask(panel, date, target, train_start)].sort_values(["REPDTE", "CERT"])
    X, y, w = _xyw(train, target)
    w_val = w
    if age_half_life is not None:
        w = w * age_weights(train["REPDTE"], date, age_half_life)
    lo, hi = cap_bounds(y)
    if hasattr(model, "tune"):
        # validation interne : les INNER_VAL_QUARTERS derniers trimestres de la fenetre ;
        # entrainement interne : meme regle de publication, vue de leur premier trimestre
        is_tr, is_val, _ = inner_split(train)
        ilo, ihi = cap_bounds(y[is_tr])
        model.tune(X[is_tr], np.clip(y[is_tr], ilo, ihi), w[is_tr], X[is_val], y[is_val], w_val[is_val])
    model.fit(X, np.clip(y, lo, hi), w)
    info = {"decision_date": date, "train_limit": train["REPDTE"].max(),
            "n_train": len(train), "cap_low": lo, "cap_high": hi}
    return model, info


def fit_fold(panel: pd.DataFrame, model, year: int, target: str = TARGET, train_start=None,
             age_half_life: float | None = None):
    """Entraine `model` pour l'annee de test `year` en n'utilisant QUE les lignes autorisees.
    Renvoie (modele entraine, informations du pli)."""
    model, info = fit_at(panel, model, fold_decision_date(year), target, train_start, age_half_life)
    return model, {"test_year": year, **info}


def test_rows(panel: pd.DataFrame, year: int, target: str = TARGET) -> pd.DataFrame:
    m = panel["eligible"] & panel[target].notna() & (panel["REPDTE"].dt.year == year)
    return panel[m].sort_values(["REPDTE", "CERT"])


def run_fold(panel: pd.DataFrame, model, year: int, target: str = TARGET, train_start=None,
             age_half_life: float | None = None):
    """Un pli complet : entrainement, puis prevision des lignes eligibles des 4 trimestres de `year`.
    Renvoie (previsions, informations du pli)."""
    t0 = time.time()
    model, info = fit_fold(panel, model, year, target, train_start, age_half_life)
    test = test_rows(panel, year, target)
    pred = pd.DataFrame({"CERT": test["CERT"].to_numpy(), "REPDTE": test["REPDTE"].to_numpy(),
                         "test_year": year,
                         "forecast": np.asarray(model.predict(test[P.feature_columns()]), dtype=float),
                         "realized": test[target].to_numpy(dtype=float)})
    if not np.isfinite(pred["forecast"]).all():
        raise ValueError(f"Prevision manquante ou infinie (pli {year})")
    info |= {"n_test": len(test), "seconds": time.time() - t0,
             "model_info": model.info() if hasattr(model, "info") else {}}
    return pred, info


# ---------------------------------------------------------------------------
# Tous les plis
# ---------------------------------------------------------------------------
def _replace_model(path, new: pd.DataFrame, name: str) -> pd.DataFrame:
    """Ecrit `new` (lignes du modele `name`) dans `path` SANS toucher aux autres modeles."""
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[old["model"] != name], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    new.to_parquet(tmp, index=False)
    tmp.replace(path)
    return new


def save_forecasts(pred: pd.DataFrame, name: str, path=FORECAST_FILE) -> pd.DataFrame:
    pred = pred.assign(model=name)[FORECAST_COLUMNS]
    if pred.duplicated(["CERT", "REPDTE"]).any():
        raise ValueError("Doublons CERT x REPDTE dans les previsions")
    return _replace_model(path, pred, name)


def run(model, name: str, years=range(FIRST_YEAR, LAST_YEAR + 1), target: str = TARGET,
        train_start=None, save: bool = True, verbose: bool = True, panel: pd.DataFrame | None = None,
        age_half_life: float | None = None, forecast_file=None, folds_file=None):
    """Fait tourner tous les plis pour `model` (une classe, ou un objet copie a chaque pli) et
    enregistre les previsions sous le nom `name`. Renvoie (previsions, journal des plis).
    5c : age_half_life (poids par l'age), forecast_file / folds_file (fichiers de sortie des
    variantes, pour ne pas melanger des plis partiels avec les modeles complets)."""
    t0 = time.time()
    forecast_file = FORECAST_FILE if forecast_file is None else forecast_file
    folds_file = FOLDS_FILE if folds_file is None else folds_file
    panel = P.load(eligible_only=True) if panel is None else panel
    make = model if isinstance(model, type) else (lambda: copy.deepcopy(model))
    preds, infos = [], []
    for y in years:
        pred, info = run_fold(panel, make(), y, target, train_start, age_half_life)
        preds.append(pred)
        infos.append(info)
        if verbose:
            extra = "".join(f" | {k} {info['model_info'][k]:.3g}" for k in VERBOSE_KEYS
                            if k in info["model_info"])
            print(f"  {y} | decision {info['decision_date']:%Y-%m-%d} | entrainement <= "
                  f"{info['train_limit']:%Y-%m-%d} ({info['n_train']:,} lignes) | test {info['n_test']:,}"
                  f" | plafond [{info['cap_low']:.2f} ; {info['cap_high']:.2f}]{extra}"
                  f" | {info['seconds']:.0f} s", flush=True)
    pred = pd.concat(preds, ignore_index=True)
    folds = pd.DataFrame(infos).assign(model=name)
    folds["model_info"] = folds["model_info"].map(json.dumps)
    if save:
        save_forecasts(pred, name, forecast_file)
        _replace_model(folds_file, folds, name)
    if verbose:
        print(f"{name} : {len(pred):,} previsions, {len(folds)} plis, {time.time() - t0:.0f} s"
              + (f" -> {forecast_file}" if save else ""))
    return pred.assign(model=name)[FORECAST_COLUMNS], folds


def load_forecasts(models: list[str] | None = None, path=None) -> pd.DataFrame:
    path = FORECAST_FILE if path is None else path
    if not path.exists():
        raise FileNotFoundError(f"{path.name} absent : lancer d'abord la commande `run` correspondante")
    fc = pd.read_parquet(path)
    return fc if models is None else fc[fc["model"].isin(models)]


def load_folds(path=None) -> pd.DataFrame:
    return pd.read_parquet(FOLDS_FILE if path is None else path)


# ---------------------------------------------------------------------------
# Metriques par banque
# ---------------------------------------------------------------------------
def _period_slices(years: pd.Series, by: str, periods: dict | None = None):
    if by == "year":
        return [(str(y), years == y) for y in sorted(years.unique())]
    return [(name, (years >= a) & (years <= b)) for name, (a, b) in (periods or PERIODS).items()]


def bank_metrics(fc: pd.DataFrame, weights: pd.DataFrame | None = None, by: str = "period",
                 periods: dict | None = None) -> pd.DataFrame:
    """RMSE et MAE ponderes par weight_quarter, R2 vs naif (1 - SSE modele / SSE naif), par modele
    et par periode (by="period", decoupage PERIODS ou `periods`) ou annee de test (by="year").
    `weights` : CERT, REPDTE, weight_quarter (par defaut lu dans le panel)."""
    if weights is None:
        weights = pd.read_parquet(P.OUT_FILE, columns=["CERT", "REPDTE", WEIGHT])
    d = fc.merge(weights, on=["CERT", "REPDTE"], how="left", validate="many_to_one")
    err = d["forecast"] - d["realized"]
    d = d.assign(wse=d[WEIGHT] * err ** 2, wae=d[WEIGHT] * err.abs())
    out = []
    for pname, sel in _period_slices(d["test_year"], by, periods):
        g = d[sel].groupby("model")[["wse", "wae", WEIGHT]].sum()
        n = d[sel].groupby("model").size()
        for m, s in g.iterrows():
            r2 = 1 - s["wse"] / g.loc[NAIVE, "wse"] if NAIVE in g.index and n[m] == n[NAIVE] else np.nan
            out.append({"period": pname, "model": m, "n": int(n[m]), "rmse": np.sqrt(s["wse"] / s[WEIGHT]),
                        "mae": s["wae"] / s[WEIGHT], "r2_vs_naive": r2})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Metriques en dollars
# ---------------------------------------------------------------------------
def commercial_groups() -> pd.DataFrame:
    """Perimetre et groupes du controle 3f : banques commerciales, top 100 recalcule chaque
    trimestre parmi elles. Colonnes : CERT, REPDTE, group, loans_total (encours connu en t),
    target_avg_loans (encours moyen de la fenetre de cible)."""
    f = P.commercial_frame()[["CERT", "REPDTE", "group", "loans_total", "target_avg_loans"]]
    return f.assign(group=f["group"].map({"top100": "top100", "rest": "hors_top100"}))


def dollar_series(fc: pd.DataFrame, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Par modele, groupe et trimestre t : prevision agregee = somme(prevision x encours en t) /
    somme(encours en t) ; realise agrege = somme(realise x encours moyen de la fenetre) / somme
    (encours moyen). Les lignes absentes de `frame` (hors perimetre) sont ecartees."""
    frame = commercial_groups() if frame is None else frame
    d = fc.merge(frame, on=["CERT", "REPDTE"], how="inner", validate="many_to_one")
    d = d.assign(f_num=d["forecast"] * d["loans_total"], r_num=d["realized"] * d["target_avg_loans"])
    cols = ["f_num", "loans_total", "r_num", "target_avg_loans"]
    by_group = d.groupby(["model", "group", "REPDTE"])[cols].sum().reset_index()
    total = d.groupby(["model", "REPDTE"])[cols].sum().reset_index().assign(group="toutes")
    s = pd.concat([by_group, total], ignore_index=True)
    s["forecast"] = s["f_num"] / s["loans_total"]
    s["realized"] = s["r_num"] / s["target_avg_loans"]
    return s[["model", "group", "REPDTE", "forecast", "realized"]]


def ar_series(models=("ar", "naif")) -> pd.DataFrame:
    """Previsions agregees de la brique 4 (realise = moyenne des taux Fed t+1..t+4), meme format."""
    a = pd.read_parquet(AR_FILE)
    a = a[a["model"].isin(models)].rename(columns={"quarter": "REPDTE"})
    a["model"] = "b4_" + a["model"].astype(str)
    return a[["model", "group", "REPDTE", "forecast", "realized"]]


def series_metrics(s: pd.DataFrame, naive: str = NAIVE, by: str = "period",
                   periods: dict | None = None) -> pd.DataFrame:
    """RMSE, MAE (points de %) et R2 vs `naive` sur des series trimestrielles agregees."""
    s = s.dropna(subset=["forecast", "realized"])
    err = s["forecast"] - s["realized"]
    s = s.assign(se=err ** 2, ae=err.abs())
    out = []
    for pname, sel in _period_slices(s["REPDTE"].dt.year, by, periods):
        sub = s[sel]
        sse_naive = sub[sub["model"] == naive].groupby("group")["se"].sum()
        for (g, m), x in sub.groupby(["group", "model"]):
            out.append({"period": pname, "group": g, "model": m, "n": len(x),
                        "rmse": np.sqrt(x["se"].mean()), "mae": x["ae"].mean(),
                        "r2_vs_naive": 1 - x["se"].sum() / sse_naive[g] if g in sse_naive.index else np.nan})
    return pd.DataFrame(out)


def dollar_comparison(fc: pd.DataFrame, frame: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Series en dollars des modeles par banque + AR de la brique 4, restreintes aux MEMES
    trimestres (ceux ou le realise FRED de l'AR et le realise du panel existent). Ajoute
    « b4_ar_vs_panel » : la prevision de l'AR jugee contre le realise du panel (effet de l'ecart de
    definition). Renvoie (series, ecart entre les deux realises par groupe)."""
    bank = dollar_series(fc, frame)
    ar = ar_series().dropna(subset=["realized"])
    panel_real = bank[bank["model"] == bank["model"].iloc[0]].set_index(["group", "REPDTE"])["realized"]
    common = panel_real.index.intersection(ar[ar["model"] == "b4_ar"].set_index(["group", "REPDTE"]).index)
    bank = bank[bank.set_index(["group", "REPDTE"]).index.isin(common)]
    ar = ar[ar.set_index(["group", "REPDTE"]).index.isin(common)]
    ar_vs_panel = ar[ar["model"] == "b4_ar"].assign(model="b4_ar_vs_panel")
    ar_vs_panel["realized"] = panel_real.reindex(
        pd.MultiIndex.from_frame(ar_vs_panel[["group", "REPDTE"]])).to_numpy()
    fed_real = ar[ar["model"] == "b4_ar"].set_index(["group", "REPDTE"])["realized"]
    gap = pd.concat([panel_real.reindex(common).rename("panel"), fed_real.reindex(common).rename("fred")],
                    axis=1).reset_index()
    gap["diff"] = gap["panel"] - gap["fred"]
    gap_stats = gap.groupby("group").apply(
        lambda g: pd.Series({"n": len(g), "bias": g["diff"].mean(), "mae": g["diff"].abs().mean(),
                             "corr": g["panel"].corr(g["fred"])}), include_groups=False)
    return pd.concat([bank, ar, ar_vs_panel], ignore_index=True), gap_stats


def floor_aggregate(series: pd.DataFrame, floor: float = AGG_FLOOR) -> pd.DataFrame:
    """Plancher de la prevision AGREGEE (5b) : un taux de pertes agrege ne peut pas etre negatif,
    comme en brique 4. S'applique aux series en dollars (une ligne par modele, groupe, trimestre),
    JAMAIS aux previsions par banque (des recuperations nettes negatives existent).
    Renvoie les memes lignes avec forecast_raw (avant plancher), forecast (apres) et floored (vrai
    si le plancher a joue)."""
    out = series.copy()
    out["forecast_raw"] = out["forecast"]
    out["floored"] = out["forecast"] < floor
    out["forecast"] = out["forecast"].clip(lower=floor)
    return out


# ---------------------------------------------------------------------------
# Panel tronque (test : un pli refait comme si les donnees s'arretaient a sa date de decision)
# ---------------------------------------------------------------------------
def panel_asof(asof) -> pd.DataFrame:
    """Reconstruit le panel (cibles 3d + variables 3e) comme si les donnees FDIC et FRED s'arretaient
    a `asof` (fin de trimestre). Utilise les fonctions des briques 3 sans les modifier."""
    from srt_ml import target as T
    asof = pd.Timestamp(asof)
    raw = T.load_inputs()
    targets, _ = T.compute(raw[raw["REPDTE"] <= asof].reset_index(drop=True))
    feats = F.compute_features(asof=asof)
    dup = [c for c in targets.columns if c in feats.columns and c not in P.KEYS]
    return targets.drop(columns=dup).merge(feats, on=P.KEYS, how="left", validate="one_to_one")


# ---------------------------------------------------------------------------
# Rapport 5a
# ---------------------------------------------------------------------------
REPORT_FILE = ROOT / "docs" / "model_5a.md"
FIGURE_FILE = ROOT / "docs" / "figures" / "5a_dollars_vs_realise.png"
YEARLY_FILE = ROOT / "docs" / "tables" / "5a_metriques_par_annee.csv"
REPORT_MODELS = ["naive", "lasso"]
LABELS = {"naive": "naif par banque", "lasso": "LASSO par banque", "b4_ar": "AR brique 4 (vs realise FRED)",
          "b4_ar_vs_panel": "AR brique 4 (vs realise panel)", "b4_naif": "naif brique 4 (FRED)"}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d4"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# Commentaire redige le 14/11/2026 apres lecture des resultats (panel 1985T1-2026T2)
COMMENTARY: list[str] = [
    "## Lecture (14/11/2026)",
    "- **Par banque, le LASSO bat le naif de peu en RMSE (R2 +0,10) et perd en MAE.** La RMSE est dominee "
    "par une poignee de lignes : des preteurs specialises a pertes enormes et persistantes (ex. CERT 22653 : "
    "60 a 85 % de pertes par an en 2022-23). Le naif les suit (il recopie leurs pertes passees) ; le LASSO, "
    "lineaire sur variables plafonnees, ne depasse jamais 8 %. D'ou le R2 de -0,63 en 2022-25 (20 lignes = "
    "63 % de son erreur). Une fois cible et previsions plafonnees, le LASSO bat le naif (R2 +0,24). MAE : la moitie "
    "des banques ont des pertes quasi nulles, le naif prevoit zero, le LASSO une moyenne.",
    "- **En dollars, le LASSO par banque agrege ne bat PAS l'AR de la brique 4 dans l'ensemble.** Top 100 : "
    "il gagne sur 2000-2025 (0,41 contre 0,44), en crise 2007-10 (0,84 / 0,97) et en 2011-19 (0,13 / 0,29) ; "
    "il perd en 2000-06, Covid et 2022-25. Hors top 100 : il perd (0,28 / 0,21), ne gagne qu'en 2011-19, et "
    "fait meme moins bien que le naif par banque agrege (0,26). Toutes : il perd (0,38 / 0,34), ne gagne "
    "qu'en 2011-19 ; quasi-egalite en crise (0,77 / 0,74).",
    "- **Ou il se trompe** (figure) : 2000-06, biais de -0,25 point, avec une prevision agregee NEGATIVE "
    "hors top 100 de 2004T4 a 2005T4 (absurde : taux d'interet au plus bas, coefficients macro extrapoles, "
    "plis ou la penalite est presque nulle) ; 2007-09, meme retard que tous les modeles (biais -0,61) ; "
    "Covid, pic a 1,3-1,5 % en 2020 (chomage) alors que les pertes baissent, puis prevision negative fin 2021.",
    "- **Ecart de definition panel / FRED : negligeable** (0,02 point, correlation 0,999 ; l'AR a la meme "
    "erreur contre les deux realises). En revanche les modeles par banque voient le call report du "
    "trimestre t, l'AR seulement les series Fed de t-1 : le naif par banque agrege (0,41) bat deja le naif "
    "de la brique 4 (0,50).",
    "- **Variables** : provisions (trimestre et 4 trimestres), prets non performants, part d'immobilier "
    "(signe negatif) et de consommation gardees dans les 26 plis ; nco_rate_4q dans 62 % seulement "
    "(provisions et prets non performants portent la meme information, en avance) ; interaction chomage 69 %.",
    "",
    "## Points douteux",
    "- Penalite instable : 8 a 64 variables gardees selon le pli, au bord de la grille 5 fois (2004-06, "
    "2010-11). Les courbes de validation sont plates ; choisir sur une validation plafonnee donne le meme "
    "alpha dans 20 plis sur 26 (les valeurs extremes ne sont donc pas la cause).",
    "- Regle « publiee au plus tard a la date de decision » (<=) plutot que « strictement avant » : voir protocole.",
    "- 2025T3 et 2025T4 : cibles sur 3 et 2 trimestres seulement (annualisees), comptees par banque, pas en dollars.",
    "- Pistes 5b : arbres (non-linearites, pas d'extrapolation macro), modele sur l'ecart au naif, plancher a 0 "
    "de la prevision agregee comme en brique 4.",
]


SPEC_5A = [("naive", "naif par banque, agrege", MUTED, 1.5, (0, (4, 3))),
           ("b4_ar", "AR brique 4 (series Fed)", ORANGE, 1.8, "-"),
           ("lasso", "LASSO par banque, agrege", BLUE, 2.0, "-")]
TITLE_5A = ("Brique 5a : prevision agregee en dollars (ponderee par les encours) contre le realise "
            "du panel, hors echantillon")


def plot_dollars(series: pd.DataFrame, spec=SPEC_5A, title: str = TITLE_5A, path=None) -> None:
    """Realise du panel et previsions agregees, un graphique par groupe. spec = liste de (modele,
    libelle, couleur, epaisseur, style de trait)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = FIGURE_FILE if path is None else path
    fig, axes = plt.subplots(3, 1, figsize=(12, 10.5), facecolor=SURFACE, sharex=True)
    for ax, g in zip(axes, GROUPS):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)
        ax.set_axisbelow(True)
        sub = series[series["group"] == g]
        real = sub[sub["model"] == "naive"].set_index("REPDTE")["realized"].sort_index()
        ax.plot(real.index, real.to_numpy(), color=INK, lw=2.2, label="realise du panel (t+1..t+4)")
        for m, lab, color, lw, ls in spec:
            x = sub[sub["model"] == m].set_index("REPDTE")["forecast"].sort_index()
            ax.plot(x.index, x.to_numpy(), color=color, lw=lw, ls=ls, label=lab)
        ax.set_title(GROUPS[g], loc="left", color=INK, fontsize=11)
        ax.set_ylabel("taux de pertes (% annualise)", color=MUTED, fontsize=9)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK, ncol=2)
    axes[-1].set_xlabel("trimestre de prevision t (la cible porte sur t+1..t+4)", color=MUTED, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def yearly_table(fc: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    """Metriques par annee de test : par banque, et RMSE en dollars par groupe (4 trimestres)."""
    bank = bank_metrics(fc, by="year").rename(columns={"period": "test_year"})
    dol = series_metrics(series[series["model"].isin(fc["model"].unique())], by="year")
    dol = dol.pivot(index=["period", "model"], columns="group", values="rmse").add_prefix("rmse_dollars_")
    return bank.merge(dol.reset_index().rename(columns={"period": "test_year"}), on=["test_year", "model"],
                      how="left")


def write_report(models: list[str] = REPORT_MODELS) -> None:
    fc = load_forecasts(models)
    folds = load_folds()
    bank = bank_metrics(fc).set_index(["period", "model"])
    series, gap = dollar_comparison(fc)
    dol = series_metrics(series).set_index(["period", "group", "model"])
    plot_dollars(series)
    YEARLY_FILE.parent.mkdir(parents=True, exist_ok=True)
    yearly_table(fc, series).to_csv(YEARLY_FILE, index=False, float_format="%.4f")

    # indicatif : memes erreurs contre la cible plafonnee au plafond du pli, et poids des extremes
    caps = folds.loc[folds["model"] == NAIVE, ["test_year", "cap_low", "cap_high"]]
    fcc = fc.merge(caps, on="test_year")
    for c in ("realized", "forecast"):      # les deux, sinon le naif (previsions jusqu'a 196 %) est penalise
        fcc[c] = fcc[c].clip(fcc["cap_low"], fcc["cap_high"])
    capped = bank_metrics(fcc[FORECAST_COLUMNS]).set_index(["period", "model"]).loc["2000-2025"]
    wq = pd.read_parquet(P.OUT_FILE, columns=["CERT", "REPDTE", WEIGHT])
    d = fc.merge(wq, on=["CERT", "REPDTE"])
    d["wse"] = d[WEIGHT] * (d["forecast"] - d["realized"]) ** 2
    extreme = d.groupby("model")["wse"].apply(lambda s: s.nlargest(len(s) // 1000).sum() / s.sum())
    neg = series[(series["model"] == "lasso") & (series["forecast"] < 0)].groupby("group").size()
    li = folds[folds["model"] == "lasso"]["model_info"].map(json.loads)
    edge = [str(y) for y, i in zip(folds.loc[folds["model"] == "lasso", "test_year"], li) if i["alpha_at_edge"]]
    coef = pd.DataFrame([i["coef"] for i in li]).fillna(0.0)
    top = coef.mean().sort_values(key=abs, ascending=False).head(8)

    pcols = [p for p in PERIODS if p != "2000-2025"]
    nf = folds[folds["model"] == NAIVE]["model_info"].map(json.loads)
    n4, n1, nm = (sum(i[k] for i in nf) for k in ("n_nco_rate_4q", "n_nco_rate_q", "n_mediane"))
    secs = folds.groupby("model")["seconds"].sum()
    qmax = series.loc[series["model"] == NAIVE, "REPDTE"].max()
    lines = [
        "# Brique 5a : protocole, naif et LASSO par banque",
        "Genere par `uv run python -m srt_ml.evaluation report` apres `run --model naive` et `run --model "
        "lasso`. Protocole : docs/protocol_5.md. Previsions : data/processed/bank_forecasts.parquet "
        f"({len(fc[fc['model'] == NAIVE]):,} lignes par modele, annees de test {FIRST_YEAR}-{LAST_YEAR}). "
        "Temps de calcul : " + ", ".join(f"{m} {secs[m]:.0f} s" for m in models) + ".",
        "",
        "## Erreurs PAR BANQUE (ponderees par weight_quarter, cible non plafonnee, points de %)",
        "| modele | RMSE | MAE | R2 vs naif | " + " | ".join(f"R2 {p}" for p in pcols) + " |",
        "|---|---|---|---|" + "---|" * len(pcols),
    ]
    for m in models:
        a = bank.loc[("2000-2025", m)]
        r2s = ["-" if m == NAIVE else f"{bank.loc[(p, m), 'r2_vs_naive']:+.2f}" for p in PERIODS]
        lines.append(f"| {LABELS[m]} | {a['rmse']:.3f} | {a['mae']:.3f} | " + " | ".join(r2s) + " |")
    lines += [
        "RMSE par periode : " + " ; ".join(
            f"{LABELS[m]} " + ", ".join(f"{p} {bank.loc[(p, m), 'rmse']:.2f}" for p in pcols) for m in models)
        + ". MAE : " + " ; ".join(
            f"{LABELS[m]} " + ", ".join(f"{p} {bank.loc[(p, m), 'mae']:.2f}" for p in pcols) for m in models) + ".",
        f"Replis du naif (lignes de test) : nco_rate_4q {n4 / (n4 + n1 + nm):.1%}, nco_rate_q "
        f"{n1 / (n4 + n1 + nm):.2%}, mediane d'entrainement {nm / (n4 + n1 + nm):.3%} ({nm} lignes).",
        "Poids des valeurs extremes : les 0,1 % de lignes les plus mal prevues font "
        + " et ".join(f"{extreme[m]:.0%} de l'erreur carree du {LABELS[m].split()[0]}" for m in models)
        + ". Indicatif, cible ET previsions plafonnees au plafond du pli : RMSE "
        + ", ".join(f"{LABELS[m].split()[0]} {capped.loc[m, 'rmse']:.3f}" for m in models)
        + f" ; R2 du LASSO vs naif {capped.loc['lasso', 'r2_vs_naive']:+.2f}.",
        f"LASSO : {coef.shape[1]} variables gardees au moins une fois sur {li.iloc[0]['n_variables']}, de "
        f"{min(i['n_nonzero'] for i in li)} a {max(i['n_nonzero'] for i in li)} par pli ; penalite au bord de "
        f"la grille en {', '.join(edge)}. Coefficients standardises moyens (points de pertes pour +1 "
        "ecart-type) : " + ", ".join(f"{k} {v:+.2f}" for k, v in top.items()) + ".",
        "",
        f"## Erreurs EN DOLLARS (RMSE en points de %, memes trimestres pour tous : 2000T1-{qmax.year}T{qmax.quarter})",
        "Perimetre du controle 3f (banques commerciales, top 100 recalcule chaque trimestre).",
        "| groupe | modele | RMSE | MAE | " + " | ".join(f"RMSE {p}" for p in pcols) + " |",
        "|---|---|---|---|" + "---|" * len(pcols),
    ]
    for g in GROUPS:
        for m in [*models, "b4_ar", "b4_ar_vs_panel"]:
            a = dol.loc[("2000-2025", g, m)]
            lines.append(f"| {g} | {LABELS[m]} | {a['rmse']:.3f} | {a['mae']:.3f} | "
                         + " | ".join(f"{dol.loc[(p, g, m), 'rmse']:.2f}" for p in pcols) + " |")
    lines += [
        "Ecart de definition, realise panel moins realise FRED (points de %) : " + " ; ".join(
            f"{g} biais {gap.loc[g, 'bias']:+.3f}, ecart absolu moyen {gap.loc[g, 'mae']:.3f}, "
            f"correlation {gap.loc[g, 'corr']:.3f}" for g in GROUPS) + ".",
        "Prevision agregee du LASSO negative (trimestres) : "
        + ", ".join(f"{g} {int(neg.get(g, 0))}" for g in GROUPS) + f" sur {series['REPDTE'].nunique()}.",
        "",
        "Figure : figures/5a_dollars_vs_realise.png. Detail par annee de test : tables/5a_metriques_par_annee.csv.",
        "", *COMMENTARY]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rapport : {REPORT_FILE} ({len(lines)} lignes)\nFigure : {FIGURE_FILE}\nPar annee : {YEARLY_FILE}")


# ---------------------------------------------------------------------------
# Rapport 5b : tous les modeles, plancher a 0 de la prevision agregee
# ---------------------------------------------------------------------------
REPORT_5B_FILE = ROOT / "docs" / "model_5b.md"
FIGURE_5B_FILE = ROOT / "docs" / "figures" / "5b_dollars_vs_realise.png"
YEARLY_5B_FILE = ROOT / "docs" / "tables" / "5b_metriques_par_annee.csv"
MODELS_5B = ["naive", "lasso", "rf", "lgbm", "lgbm_huber", "lgbm_resid"]
LGBM_MODELS = ["lgbm", "lgbm_huber", "lgbm_resid"]
LABELS_5B = {"naive": "naif", "lasso": "LASSO", "rf": "random forest", "lgbm": "LightGBM",
             "lgbm_huber": "LightGBM Huber", "lgbm_resid": "LightGBM ecart au naif", "b4_ar": "AR brique 4"}

# Commentaire redige le 14/11/2026 apres lecture des resultats (panel 1985T1-2026T2)
COMMENTARY_5B: list[str] = [
    "## Lecture (14/11/2026)",
    "- **Par banque, les arbres battent nettement le naif et le LASSO.** Meilleur : LightGBM sur l'ecart au "
    "naif (RMSE 0,788, R2 +0,26 contre +0,10 pour le LASSO) ; LightGBM et Huber +0,24 ; random forest +0,20. "
    "L'ecart au naif est le seul a battre le naif en 2022-25 (+0,12 : il suit les preteurs specialises a "
    "pertes extremes, les autres restent sous 14 %), mais n'apporte rien pendant le Covid (0,00). Huber : "
    "meilleure MAE (0,252), meme RMSE que LightGBM.",
    "- **En dollars, les arbres battent l'AR sur 2000-2025 pour le top 100 et pour toutes les banques.** "
    "Toutes : random forest 0,274, LightGBM 0,286, AR 0,337 (R2 vs naif +0,56 / +0,52 / +0,34). Top 100 : "
    "0,295 / 0,313 contre 0,444. Hors top 100 : egalite (LightGBM 0,211, AR 0,212, random forest 0,217). "
    "Gains en 2000-06, crise 2007-10 et 2011-19 ; defaite pendant le Covid ; egalite en 2022-25.",
    "- **2007-08 : pas d'anticipation, seulement moins de retard.** Fin 2007, prevision toutes banques "
    "0,81-0,87 % pour un realise de 1,40 % ; biais 2007-08 de -0,61 point (AR -0,76, naif -0,84). La "
    "prevision ressemble le plus au realise d'il y a 2 trimestres (4 pour le naif) : la hausse est vue une "
    "fois dans les comptes des banques (prets non performants, provisions), pas avant.",
    "- **Covid : faux pic, plus petit que celui du LASSO.** 2020T2 : prevision 1,0-1,15 % (LASSO 1,32, AR "
    "0,67) pour un realise de 0,36 % ; biais 2020 de +0,47 a +0,57 point (AR +0,26, naif +0,16). D'ou la "
    "defaite contre l'AR (RMSE 0,36-0,43 contre 0,24). 2021 : retour correct (biais +0,02 a +0,06).",
    "- **Plancher agrege** : ne joue que pour le LASSO (2 trimestres pour le top 100 et toutes, 7 hors top "
    "100 ; RMSE hors top 100 0,279 -> 0,273). Aucune prevision agregee negative avec les arbres.",
    "- **STALP** n'ameliore la validation interne que dans 1 ou 2 plis sur 26 : la region suffit.",
    "",
    "## Points douteux",
    "- Random forest contre LightGBM en dollars (0,274 / 0,286) : ecart petit, joue sur une quinzaine de "
    "trimestres de crise et quelques tres grandes banques ; par banque LightGBM est devant. Ne pas conclure.",
    "- Avantage d'information (deja vu en 5a) : les modeles par banque lisent le call report de t, l'AR les "
    "series Fed de t-1. Une partie du gain en crise vient de ce trimestre d'avance, pas du modele.",
    "- Nombre d'arbres instable (LightGBM 19 a 373, Huber 46 a 725) : l'arret precoce se fait sur une "
    "validation interne dominee par quelques lignes extremes. Pour tenir le temps : hyperparametres "
    "cherches sur 25 % des lignes (tirage stratifie par trimestre) ; random forest = 150 arbres de 50 000 "
    "lignes chacun.",
    "- Ecart au naif : le naif est ramene aux bornes de la cible plafonnee pour l'entrainement (sinon le "
    "plafond cree de faux ecarts de -66 points) ; la variante sans ce bornage n'a pas ete testee. Huber : "
    "seuil fixe a 2 points, non optimise.",
    "- R2 par banque negatif en 2022-25 pour random forest, LightGBM et Huber (-0,24 a -0,41) : memes "
    "preteurs specialises qu'en 5a (ex. CERT 22653).",
]


def _mode(values) -> str:
    s = pd.Series(list(values))
    return f"{s.mode().iloc[0]:g}"


def write_report_5b(models: list[str] = MODELS_5B) -> None:
    fc = load_forecasts(models)
    missing = [m for m in models if m not in set(fc["model"])]
    if missing:
        raise SystemExit(f"Modeles absents de {FORECAST_FILE.name} : {missing} (lancer run --model <nom>)")
    folds = load_folds()
    bank = bank_metrics(fc).set_index(["period", "model"])
    raw, _ = dollar_comparison(fc)
    series = floor_aggregate(raw)                                   # plancher : AR deja >= 0 (brique 4)
    dol = series_metrics(series).set_index(["period", "group", "model"])
    dol_raw = series_metrics(raw).set_index(["period", "group", "model"])
    neg = series[series["floored"]].groupby(["model", "group"]).size()
    n_q = series["REPDTE"].nunique()
    best_lgbm = min(LGBM_MODELS, key=lambda m: dol.loc[("2000-2025", "toutes", m), "rmse"])
    spec = [("naive", "naif par banque, agrege", MUTED, 1.5, (0, (4, 3))),
            ("b4_ar", "AR brique 4 (series Fed)", ORANGE, 1.8, "-"),
            ("lasso", "LASSO par banque, agrege", BLUE, 1.8, "-"),
            (best_lgbm, f"{LABELS_5B[best_lgbm]} par banque, agrege", AQUA, 2.0, "-")]
    plot_dollars(series, spec, "Brique 5b : prevision agregee en dollars (ponderee par les encours, plancher "
                 "a 0) contre le realise du panel, hors echantillon", FIGURE_5B_FILE)
    YEARLY_5B_FILE.parent.mkdir(parents=True, exist_ok=True)
    yearly_table(fc, series).to_csv(YEARLY_5B_FILE, index=False, float_format="%.4f")

    # indicatif : cible ET previsions plafonnees au plafond du pli
    caps = folds.loc[folds["model"] == NAIVE, ["test_year", "cap_low", "cap_high"]]
    fcc = fc.merge(caps, on="test_year")
    for c in ("realized", "forecast"):
        fcc[c] = fcc[c].clip(fcc["cap_low"], fcc["cap_high"])
    capped = bank_metrics(fcc[FORECAST_COLUMNS]).set_index(["period", "model"]).loc["2000-2025"]

    secs = folds.groupby("model")["seconds"].sum()
    info = {m: folds.loc[folds["model"] == m, "model_info"].map(json.loads).tolist() for m in models}
    hyper = [f"{LABELS_5B[m]} : arbres {int(np.median([i['n_trees'] for i in info[m]]))} (de "
             f"{min(i['n_trees'] for i in info[m])} a {max(i['n_trees'] for i in info[m])}), feuilles "
             f"{_mode(i['num_leaves'] for i in info[m])}, STALP garde dans {sum(i['use_stalp'] for i in info[m])} pli(s)"
             for m in LGBM_MODELS if m in info]
    if "rf" in info:
        leaves = pd.Series([i["min_samples_leaf"] for i in info["rf"]]).value_counts().sort_index()
        hyper.append("random forest : " + ", ".join(f"feuille min {k} dans {v} pli(s)" for k, v in leaves.items())
                     + f", {info['rf'][0]['n_trees']} arbres de {info['rf'][0]['max_samples']:,} lignes")

    pcols = [p for p in PERIODS if p != "2000-2025"]
    qmax = series.loc[series["model"] == NAIVE, "REPDTE"].max()
    lines = [
        "# Brique 5b : random forest et LightGBM par banque",
        "Genere par `uv run python -m srt_ml.evaluation report` apres `run --model <nom>` pour chaque modele. "
        "Protocole : docs/protocol_5.md (inchange depuis 5a, plus le plancher agrege). Temps de calcul des 26 "
        "plis : " + ", ".join(f"{m} {secs[m] / 60:.1f} min" for m in models) + ".",
        "",
        "## Erreurs PAR BANQUE (ponderees par weight_quarter, cible non plafonnee, points de %)",
        "| modele | RMSE | MAE | R2 vs naif | " + " | ".join(f"R2 {p}" for p in pcols)
        + " | RMSE plaf. | R2 plaf. |",
        "|---|---|---|---|" + "---|" * (len(pcols) + 2),
    ]
    for m in models:
        a = bank.loc[("2000-2025", m)]
        r2s = ["-" if m == NAIVE else f"{bank.loc[(p, m), 'r2_vs_naive']:+.2f}" for p in PERIODS]
        r2c = "-" if m == NAIVE else f"{capped.loc[m, 'r2_vs_naive']:+.2f}"
        lines.append(f"| {LABELS_5B[m]} | {a['rmse']:.3f} | {a['mae']:.3f} | " + " | ".join(r2s)
                     + f" | {capped.loc[m, 'rmse']:.3f} | {r2c} |")
    lines += [
        "« plaf. » = indicatif, cible ET previsions ramenees au plafond du pli (retire l'effet des preteurs "
        "specialises a pertes extremes). Hyperparametres retenus : " + " ; ".join(hyper) + ".",
        "",
        f"## Erreurs EN DOLLARS (points de %, memes trimestres pour tous : 2000T1-{qmax.year}T{qmax.quarter}, "
        f"{n_q} trimestres)",
        "Perimetre du controle 3f. Prevision agregee PLANCHEE A 0 pour tous les modeles (pas les previsions par "
        "banque) ; « sans pl. » = RMSE sans plancher ; « < 0 » = trimestres ou le plancher a joue. AR juge "
        "contre le realise FRED (contre le realise du panel : meme erreur a 0,01 pres, voir 5a).",
        "| groupe | modele | RMSE | sans pl. | < 0 | MAE | " + " | ".join(f"RMSE {p}" for p in pcols) + " |",
        "|---|---|---|---|---|---|" + "---|" * len(pcols),
    ]
    for g in GROUPS:
        for m in [*models, "b4_ar"]:
            a = dol.loc[("2000-2025", g, m)]
            lines.append(f"| {g} | {LABELS_5B[m]} | {a['rmse']:.3f} | {dol_raw.loc[('2000-2025', g, m), 'rmse']:.3f} | "
                         f"{int(neg.get((m, g), 0))} | {a['mae']:.3f} | "
                         + " | ".join(f"{dol.loc[(p, g, m), 'rmse']:.2f}" for p in pcols) + " |")
    for g in GROUPS:
        wins = []
        for m in models:
            w = [p for p in PERIODS if dol.loc[(p, g, m), "rmse"] < dol.loc[(p, g, "b4_ar"), "rmse"]]
            if w:
                wins.append(f"{LABELS_5B[m]} ({', '.join(w)})")
        lines.append(f"Battent l'AR, {g} : " + (" ; ".join(wins) if wins else "aucun") + ".")
    lines += ["", f"Figure : figures/{FIGURE_5B_FILE.name} (meilleur LightGBM en dollars, toutes banques : "
              f"{LABELS_5B[best_lgbm]}). Detail par annee : tables/{YEARLY_5B_FILE.name}.", "", *COMMENTARY_5B]
    REPORT_5B_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rapport : {REPORT_5B_FILE} ({len(lines)} lignes)\nFigure : {FIGURE_5B_FILE}\nPar annee : {YEARLY_5B_FILE}")


# ---------------------------------------------------------------------------
def summary_lines(name: str) -> list[str]:
    """Resume court d'un modele (terminal) : erreur par banque sur 2000-2025."""
    fc = load_forecasts([NAIVE, name])
    m = bank_metrics(fc).set_index(["period", "model"]).loc[("2000-2025", name)]
    r2 = "" if name == NAIVE or np.isnan(m["r2_vs_naive"]) else f", R2 vs naif {m['r2_vs_naive']:+.3f}"
    return [f"{name} par banque 2000-2025 : RMSE {m['rmse']:.3f}, MAE {m['mae']:.3f}{r2}"]


def main(argv: list[str]) -> None:
    from srt_ml import models as M
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "folds":
        t = fold_table()
        print("annee de test | date de decision | date limite d'entrainement")
        for r in t.itertuples():
            print(f"  {r.test_year} | {r.decision_date:%Y-%m-%d} | {r.train_limit:%Y-%m-%d}")
    elif cmd == "run":
        if "--model" not in argv or argv[argv.index("--model") + 1] not in M.REGISTRY:
            raise SystemExit(f"Utiliser : run --model {{{', '.join(M.REGISTRY)}}}")
        name = argv[argv.index("--model") + 1]
        run(M.REGISTRY[name], name)
        print("\n".join(summary_lines(name)))
    elif cmd == "report":
        write_report() if "--5a" in argv[2:] else write_report_5b()
    else:
        raise SystemExit("Commandes : folds | run --model <nom> | report [--5a]")


if __name__ == "__main__":
    main(sys.argv)
