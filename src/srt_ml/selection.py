"""Brique 5e : le choix « hybride ou LightGBM brut » devient un HYPERPARAMETRE, choisi dans chaque pli.

Commandes (dans l'ordre ; `all` les enchaine) :
    uv run python -m srt_ml.selection run --target total   # validation interne des 26 plis (aussi re, ci, con, other)
    uv run python -m srt_ml.selection apply                # previsions « selected » (choix du pli applique a l'annee Y)
    uv run python -m srt_ml.selection report               # docs/model_5e.md

Pourquoi : en 5d, la regle (familles : hybride partout ; total : hybride hors top 100) a ete choisie en
regardant les annees de test 2000-2025 elles-memes : son gain mesure est un peu optimiste. Ici, pour
chaque pli Y, chaque cible (total, re, ci, con, other) et chaque groupe (top 100, hors top 100), le choix
est fait sur la VALIDATION INTERNE du pli, celle qui sert deja aux autres hyperparametres (12 derniers
trimestres de la fenetre d'entrainement ; entrainement interne = cibles publiees a la date de decision du
premier trimestre de validation, meme trou ; E.inner_split), puis applique a l'annee Y. Aucune donnee
de l'annee Y ni d'apres n'entre dans le choix (derniere cible utilisee : celle du 31 mars Y-1).

Sur la validation interne d'un pli :
- lgbm : un LightGBM avec les hyperparametres DU PLI (journal des plis de 5b / 5d : reglages et nombre
  d'arbres), entraine sur l'entrainement interne (cible plafonnee aux centiles de l'entrainement
  interne), applique aux 12 trimestres de validation ;
- hybride : ces previsions x (niveau de l'AR panel du groupe / agregat en dollars des previsions lgbm
  du groupe), exactement comme en 5d (FA.make_hybrid) ; AR panel ajuste a la date de decision du
  premier trimestre de validation (FA.ar_fit, meme regle de publication que lgbm) ;
- critere : RMSE de la prevision agregee EN DOLLARS (planchee a 0) contre le realise agrege, sur les 12
  trimestres, par groupe ; on garde le plus petit ; a egalite, lgbm brut (le plus simple).
Production (production.train_all) : meme calcul sur la validation interne la plus recente.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import robustness as R
from srt_ml.config import DATA_PROCESSED

KEYS = ["CERT", "REPDTE"]
TARGETS = ["total", *FA.FAMILIES]
SELECTED = "selected"                     # nom du modele « selection dans le pli » dans les fichiers de 5d
CHOICES = ("lgbm", "hybrid")
LGBM_PARAMS = ("num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction")


def choice_file(target: str):
    """Un choix par pli et par groupe (un fichier par cible : les 5 cibles tournent en parallele)."""
    return DATA_PROCESSED / f"selection_5e_{target}.parquet"


def series_file(target: str):
    """Series en dollars de la validation interne (lgbm, hybride, realise) par pli, groupe, trimestre."""
    return DATA_PROCESSED / f"selection_5e_series_{target}.parquet"


def target_column(target: str) -> str:
    return E.TARGET if target == "total" else FA.target_column(target)


def target_panel(target: str, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Lignes et poids du protocole pour la cible (total : panel eligible ; famille : FA.family_panel)."""
    if target == "total":
        return P.load(eligible_only=True) if panel is None else panel
    return FA.family_panel(target, panel)


def ar_inputs(target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Taux trimestriels agreges (entree de l'AR panel) et realise agrege (sa cible), par groupe."""
    if target == "total":
        return R.panel_rates(), R.panel_realized()
    return FA.family_rates(target), FA.family_realized(target)


# ---------------------------------------------------------------------------
# Validation interne d'un pli
# ---------------------------------------------------------------------------
def fold_hyperparameters(target: str) -> dict[int, dict]:
    """Hyperparametres de lgbm retenus dans chaque pli (journal des plis de 5b pour le total, de 5d
    pour une famille) : {annee de test: {params, n_trees, use_stalp}}."""
    path = E.FOLDS_FILE if target == "total" else FA.folds_file(target)
    f = pd.read_parquet(path)
    f = f[f["model"] == "lgbm"]
    out = {}
    for y, s in zip(f["test_year"], f["model_info"]):
        i = json.loads(s)
        out[int(y)] = {"params": {k: i[k] for k in LGBM_PARAMS}, "n_trees": int(i["n_trees"]),
                       "use_stalp": bool(i["use_stalp"])}
    return out


def model_hyperparameters(model: M.LgbmModel) -> dict:
    """Memes informations pour un modele deja entraine (modele de production)."""
    return {"params": dict(model.params), "n_trees": int(model.n_trees), "use_stalp": bool(model.use_stalp)}


def inner_forecasts(panel: pd.DataFrame, hyper: dict, date, target_col: str) -> tuple[pd.DataFrame, dict]:
    """Previsions lgbm de la VALIDATION INTERNE pour une decision prise a `date` : fenetre
    d'entrainement du protocole (E.train_mask), decoupage interne de E.inner_split, LightGBM avec les
    hyperparametres `hyper` entraine sur l'entrainement interne (cible plafonnee a ses centiles),
    applique aux lignes de validation. Renvoie (CERT, REPDTE, forecast, realized ; informations)."""
    date = pd.Timestamp(date)
    train = panel[E.train_mask(panel, date, target_col)].sort_values(["REPDTE", "CERT"])
    X, y, w = E._xyw(train, target_col)
    is_tr, is_val, first_val = E.inner_split(train)
    lo, hi = E.cap_bounds(y[is_tr])
    model = M.LgbmModel(params=dict(hyper["params"]), n_trees=int(hyper["n_trees"]), use_stalp=bool(hyper["use_stalp"]))
    model.fit(X[is_tr], np.clip(y[is_tr], lo, hi), w[is_tr])
    val = train[is_val]
    fc = pd.DataFrame({"CERT": val["CERT"].to_numpy(), "REPDTE": val["REPDTE"].to_numpy(),
                       "forecast": np.asarray(model.predict(X[is_val]), dtype=float), "realized": y[is_val]})
    info = {"decision_date": date, "train_limit": train["REPDTE"].max(), "first_val": first_val,
            "last_val": val["REPDTE"].max(), "inner_date": first_val + E.decision_lag(),
            "inner_train_limit": train.loc[is_tr, "REPDTE"].max(), "n_inner_train": int(is_tr.sum()),
            "n_val": int(is_val.sum()), "n_trees": int(hyper["n_trees"])}
    return fc, info


def inner_levels(rates: pd.DataFrame, realized: pd.DataFrame, date, quarters) -> pd.DataFrame:
    """Niveau prevu par l'AR panel, par groupe, pour les trimestres de validation : AR ajuste UNE fois
    a `date` (decision du premier trimestre de validation, FA.ar_fit : taux connus et cibles publiees
    a cette date), applique a chaque trimestre avec ses taux t..t-3 (connus a la date de decision du
    trimestre, comme les variables de lgbm)."""
    rows = []
    for g in FA.GROUP_KEYS:
        target = realized[realized["group"] == g].set_index("REPDTE")["realized"]
        fit = FA.ar_fit(rates[g], target, date)
        for q in quarters:
            rows.append({"group": g, "REPDTE": pd.Timestamp(q), "n_lags": fit["n_lags"],
                         "forecast": FA.ar_predict(fit, rates[g], pd.Timestamp(q).to_period("Q"))})
    return pd.DataFrame(rows)


def validation_series(fc: pd.DataFrame, levels: pd.DataFrame, frame: pd.DataFrame, groups: pd.DataFrame,
                      year: int) -> pd.DataFrame:
    """Series en dollars de la validation (par groupe et trimestre) : lgbm brut et hybride (FA.make_hybrid
    dans les deux groupes, comme en 5d), prevision agregee planchee a 0, realise agrege."""
    lg = fc.assign(model="lgbm", test_year=year)
    hy = FA.make_hybrid(lg, levels.assign(test_year=year), frame, groups, FA.GROUP_KEYS).assign(model="hybrid")
    s = E.dollar_series(pd.concat([lg[E.FORECAST_COLUMNS], hy[E.FORECAST_COLUMNS]], ignore_index=True), frame)
    s = E.floor_aggregate(s[s["group"].isin(FA.GROUP_KEYS)].dropna(subset=["realized"]))
    lev = levels.set_index(["group", "REPDTE"])["forecast"]
    s["ar_level"] = lev.reindex(pd.MultiIndex.from_frame(s[["group", "REPDTE"]])).to_numpy()
    return s.reset_index(drop=True)


TIE_TOL = 1e-9          # ecart relatif sous lequel les deux RMSE sont egales (arrondis) : lgbm brut


def choose(series: pd.DataFrame) -> pd.DataFrame:
    """Par groupe : RMSE en dollars de lgbm et de l'hybride sur la validation interne ; choix = hybride
    s'il est STRICTEMENT meilleur (au-dela des arrondis, TIE_TOL), sinon lgbm brut."""
    rows = []
    for g, x in series.groupby("group"):
        rmse = ((x["forecast"] - x["realized"]) ** 2).groupby(x["model"]).mean() ** 0.5
        rows.append({"group": g, "rmse_lgbm": float(rmse["lgbm"]), "rmse_hybrid": float(rmse["hybrid"]),
                     "n_quarters": int((x["model"] == "lgbm").sum()),
                     "choice": "hybrid" if rmse["hybrid"] < rmse["lgbm"] * (1 - TIE_TOL) else "lgbm"})
    return pd.DataFrame(rows)


def select_at(target: str, panel: pd.DataFrame, hyper: dict, date, year: int, inputs=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tout le choix pour UNE decision prise a `date` : (choix par groupe, series de validation, infos).
    panel = lignes de la cible (target_panel) ; inputs = (taux, realise, frame, groupes), relus si absent."""
    rates, realized, frame, groups = inputs if inputs is not None else (*ar_inputs(target), FA.frame_for(target),
                                                                       FA.bank_groups())
    fc, info = inner_forecasts(panel, hyper, date, target_column(target))
    levels = inner_levels(rates, realized, info["inner_date"], np.sort(fc["REPDTE"].unique()))
    s = validation_series(fc, levels, frame, groups, year)
    return choose(s), s, info


# ---------------------------------------------------------------------------
# Les 26 plis
# ---------------------------------------------------------------------------
def run_target(target: str, years=range(E.FIRST_YEAR, E.LAST_YEAR + 1), save: bool = True,
               verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choix hybride / lgbm brut de chaque pli pour une cible. Renvoie (choix, series de validation)."""
    t0 = time.time()
    panel = target_panel(target)
    hyper = fold_hyperparameters(target)
    inputs = (*ar_inputs(target), FA.frame_for(target), FA.bank_groups())
    choices, series = [], []
    for y in years:
        t1 = time.time()
        c, s, info = select_at(target, panel, hyper[y], E.fold_decision_date(y), y, inputs)
        c = c.assign(target=target, test_year=y, decision_date=info["decision_date"], train_limit=info["train_limit"],
                     first_val=info["first_val"], last_val=info["last_val"], inner_date=info["inner_date"],
                     inner_train_limit=info["inner_train_limit"], n_inner_train=info["n_inner_train"],
                     n_val=info["n_val"], n_trees=info["n_trees"], seconds=time.time() - t1)
        choices.append(c)
        series.append(s.assign(target=target, test_year=y))
        if verbose:
            print(f"  {target} {y} | validation {info['first_val']:%Y-%m-%d} -> {info['last_val']:%Y-%m-%d} | "
                  + " ; ".join(f"{r.group} lgbm {r.rmse_lgbm:.3f} / hybride {r.rmse_hybrid:.3f} -> {r.choice}"
                               for r in c.itertuples()) + f" | {time.time() - t1:.0f} s", flush=True)
    choices, series = pd.concat(choices, ignore_index=True), pd.concat(series, ignore_index=True)
    if save:
        R._write(choices, choice_file(target))
        R._write(series, series_file(target))
    if verbose:
        n = choices.groupby("group")["choice"].apply(lambda c: int((c == "hybrid").sum()))
        print(f"{target} : hybride choisi " + ", ".join(f"{g} {n[g]}/{len(years)}" for g in FA.GROUP_KEYS)
              + f" plis ({time.time() - t0:.0f} s) -> {choice_file(target).name}")
    return choices, series


def load_choices(targets=TARGETS) -> pd.DataFrame:
    missing = [t for t in targets if not choice_file(t).exists()]
    if missing:
        raise FileNotFoundError(f"Choix absents pour {missing} : lancer `srt_ml.selection run --target <cible>`")
    return pd.concat([pd.read_parquet(choice_file(t)) for t in targets], ignore_index=True)


def make_selected(fc: pd.DataFrame, choices: pd.DataFrame, level: pd.DataFrame, frame: pd.DataFrame,
                  groups: pd.DataFrame) -> pd.DataFrame:
    """Previsions « selection dans le pli » : pour chaque annee de test, lgbm brut, recale sur l'AR
    panel (FA.make_hybrid) dans les seuls groupes ou l'hybride a gagne la validation interne du pli.
    fc = previsions lgbm hors echantillon ; choices = choix d'UNE cible (test_year, group, choice)."""
    parts = []
    for y, sub in fc.groupby("test_year"):
        c = choices[choices["test_year"] == y]
        if len(c) != len(FA.GROUP_KEYS):
            raise ValueError(f"Choix manquant pour le pli {y}")
        apply_to = tuple(c.loc[c["choice"] == "hybrid", "group"])
        parts.append(FA.make_hybrid(sub, level, frame, groups, apply_to))
    return pd.concat(parts, ignore_index=True)


def run_apply(verbose: bool = True) -> None:
    """Ajoute le modele « selected » a bank_forecasts_5d_<cible>.parquet (sans toucher aux autres)."""
    groups = FA.bank_groups()
    for target in TARGETS:
        path = FA.fc_file(target)
        sel = make_selected(E.load_forecasts(["lgbm"], path), load_choices([target]), FA.ar_levels(target),
                            FA.frame_for(target), groups)
        E.save_forecasts(sel, SELECTED, path)
        if verbose:
            print(f"{target} : {len(sel):,} previsions « {SELECTED} » -> {path.name}")


# ---------------------------------------------------------------------------
# Production : le choix sur la validation interne la plus recente
# ---------------------------------------------------------------------------
def production_choice(target: str, model: M.LgbmModel, date, panel: pd.DataFrame) -> dict:
    """Choix pour le modele de production (decision prise a `date`, celle de production.train) :
    meme calcul que dans un pli, avec les hyperparametres du modele de production. Renvoie
    {groupe: {choice, rmse_lgbm, rmse_hybrid, n_quarters, first_val, last_val, inner_date}}."""
    c, _, info = select_at(target, target_panel(target, panel), model_hyperparameters(model), date,
                           pd.Timestamp(date).year)
    return {r.group: {"choice": r.choice, "val_rmse_lgbm": r.rmse_lgbm, "val_rmse_hybrid": r.rmse_hybrid,
                      "n_quarters": r.n_quarters, "first_val": str(info["first_val"].date()),
                      "last_val": str(info["last_val"].date()), "inner_date": str(info["inner_date"].date()),
                      "inner_train_limit": str(info["inner_train_limit"].date())} for r in c.itertuples()}


# ---------------------------------------------------------------------------
def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "run":
        targets = [argv[argv.index("--target") + 1]] if "--target" in argv else TARGETS
        if any(t not in TARGETS for t in targets):
            raise SystemExit(f"Utiliser : run --target {{{', '.join(TARGETS)}}}")
        for t in targets:
            run_target(t)
    elif cmd == "apply":
        run_apply()
    elif cmd == "report":
        from srt_ml import report_5e
        report_5e.write_report()
    elif cmd == "all":
        for t in TARGETS:
            run_target(t)
        run_apply()
        from srt_ml import report_5e
        report_5e.write_report()
    else:
        raise SystemExit("Commandes : run [--target <cible>] | apply | report | all")


if __name__ == "__main__":
    main(sys.argv)
