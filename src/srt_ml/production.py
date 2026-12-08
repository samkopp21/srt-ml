"""Briques 5c, 5d et 5e : MODELES DE PRODUCTION (ceux que le pricer et le dashboard utiliseront).

Commandes :
    uv run python -m srt_ml.production train               # entraine les 5 modeles (total + 4 familles de
                                                           # prets), choisit hybride / lgbm brut (5e) et
                                                           # calcule les facteurs de l'hybride -> models/
    uv run python -m srt_ml.production info                # resume des modeles sauvegardes
    uv run python -m srt_ml.production predict --cert 628  # previsions d'une banque (numero FDIC)

Interface pour la brique 6 (pricer) et la brique 8 (dashboard) : predict_bank(CERT) et bank_table()
(voir leurs descriptions plus bas ; decisions et resultats : docs/model_5d.md).

Le modele de production est le modele retenu en 5c (LightGBM, reglages PRODUCTION ci-dessous),
entraine avec EXACTEMENT le protocole des plis (evaluation.fit_at) : date de decision = celle du
dernier call report du panel (fin de trimestre + 60 jours) ; lignes d'entrainement = lignes eligibles
dont la fenetre de cible (t+1..t+4) est entierement publiee a cette date (« derniere cible connue ») ;
cible plafonnee aux centiles 0,1 / 99,9 de l'entrainement ; hyperparametres choisis sur les 12
derniers trimestres de la fenetre, puis reentrainement sur toute la fenetre.
Choix hybride / lgbm brut (5e, docs/model_5e.md) : comme dans chaque pli, sur cette meme validation
interne (la plus recente), par cible et par groupe, en erreur en dollars (selection.production_choice) ;
enregistre dans models/hybrid.json avec les facteurs de l'hybride.

Fichiers ecrits (petits, lisibles, versionnables : le dashboard n'a pas besoin des donnees brutes) :
    models/<nom>.txt   : les arbres, au format texte de LightGBM ;
    models/<nom>.json  : tout le reste (variables dans l'ordre, modalites de region, hyperparametres,
                         dates, nombre de lignes, plafond, versions).
Apres une mise a jour des donnees (`update` des briques 2, puis `panel build --all`), relancer `train`.
"""

from __future__ import annotations

import json
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import robustness as R
from srt_ml import selection as S
from srt_ml.config import ROOT

MODEL_DIR = ROOT / "models"
# Reglages retenus en 5c (docs/model_5c.md) : fenetre depuis 1985, poids weight_quarter seul.
PRODUCTION = {"name": "lgbm_total", "target": E.TARGET, "train_start": None, "age_half_life": None}
# 5d : un modele par cible (total + 4 familles de prets), memes reglages
MODEL_NAMES = {"total": PRODUCTION["name"], **{f: f"lgbm_{f}" for f in FA.FAMILIES}}
HYBRID_FILE = "hybrid.json"
# 5e (docs/model_5e.md) : par cible et par groupe, le NIVEAU des previsions lgbm est recale sur l'AR
# panel (hybride « niveau descendant, dispersion montante ») SEULEMENT si l'hybride a gagne la
# validation interne la plus recente. Le choix est enregistre dans hybrid.json (hybrid_apply()).
# Il remplace la regle fixe de 5d (families.RETAINED, gardee pour comparaison).
HYBRID_RULE = ("5e : hybride ou lgbm brut choisi par cible et par groupe sur la validation interne la plus "
               "recente (12 derniers trimestres de la fenetre, meme trou), erreur en dollars")


def latest_decision_date() -> tuple[pd.Timestamp, pd.Timestamp]:
    """(dernier trimestre du panel, sa date de decision = fin de trimestre + 60 jours)."""
    last = pd.read_parquet(P.OUT_FILE, columns=["REPDTE"])["REPDTE"].max()
    return last, last + E.decision_lag()


def train(name: str | None = None, target: str | None = None, train_start="default", age_half_life="default",
          save: bool = True, verbose: bool = True, panel: pd.DataFrame | None = None):
    """Entraine le modele de production et le sauvegarde. Renvoie (modele, metadonnees)."""
    import lightgbm
    t0 = time.time()
    name = PRODUCTION["name"] if name is None else name
    target = PRODUCTION["target"] if target is None else target
    train_start = PRODUCTION["train_start"] if train_start == "default" else train_start
    age_half_life = PRODUCTION["age_half_life"] if age_half_life == "default" else age_half_life
    panel = P.load(eligible_only=True) if panel is None else panel
    last, date = latest_decision_date()
    model, info = E.fit_at(panel, M.LgbmModel(), date, target, train_start, age_half_life)
    meta = {"name": name, "model": "LgbmModel", "target": target,
            "train_start": None if train_start is None else str(pd.Timestamp(train_start).date()),
            "age_half_life": age_half_life, "last_panel_quarter": str(last.date()),
            "decision_date": str(info["decision_date"].date()), "train_limit": str(info["train_limit"].date()),
            "n_train": int(info["n_train"]), "cap_low": info["cap_low"], "cap_high": info["cap_high"],
            "params": model.params, "n_trees": int(model.n_trees), "use_stalp": bool(model.use_stalp),
            "tuning": model.tuning_, "num_cols": model.num_cols_, "levels": model.levels_,
            "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "lightgbm": lightgbm.__version__, "seconds": round(time.time() - t0, 1)}
    if save:
        save_model(model, meta)
    if verbose:
        print(f"{name} : cible {target}, {meta['n_train']:,} lignes jusqu'au {meta['train_limit']} (decision "
              f"{meta['decision_date']}), {meta['n_trees']} arbres, {model.params}, {meta['seconds']:.0f} s"
              + (f" -> {MODEL_DIR / (name + '.txt')}" if save else ""))
    return model, meta


def save_model(model: M.LgbmModel, meta: dict, directory=None) -> None:
    directory = MODEL_DIR if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(directory / f"{meta['name']}.txt"))
    (directory / f"{meta['name']}.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")


def load(name: str | None = None, directory=None) -> tuple[M.LgbmModel, dict]:
    """Relit un modele sauvegarde : renvoie (modele pret pour predict(X), metadonnees).
    X = tableau des variables de panel.feature_columns(), comme a l'entrainement."""
    import lightgbm as lgb
    name = PRODUCTION["name"] if name is None else name
    directory = MODEL_DIR if directory is None else directory
    meta = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    model = M.LgbmModel(params=meta["params"], n_trees=meta["n_trees"], use_stalp=meta["use_stalp"])
    model.num_cols_, model.levels_ = meta["num_cols"], meta["levels"]
    model.booster_ = lgb.Booster(model_file=str(directory / f"{name}.txt"))
    return model, meta


def latest_forecast(model: M.LgbmModel | None = None) -> pd.DataFrame:
    """Previsions du modele pour le DERNIER trimestre du panel (pertes des 4 trimestres suivants,
    % annualise), toutes banques : CERT, REPDTE, forecast."""
    model = load()[0] if model is None else model
    last, _ = latest_decision_date()
    rows = pd.read_parquet(P.OUT_FILE, columns=["CERT", "REPDTE", *P.feature_columns()],
                           filters=[("REPDTE", "==", last)])
    return rows[["CERT", "REPDTE"]].assign(forecast=np.asarray(model.predict(rows[P.feature_columns()])))


def aggregate_latest(model: M.LgbmModel | None = None) -> pd.Series:
    """Prevision agregee en dollars (ponderee par les encours, perimetre 3f) pour le dernier trimestre."""
    f = latest_forecast(model).merge(E.commercial_groups(), on=["CERT", "REPDTE"], how="inner")
    f = f.assign(num=f["forecast"] * f["loans_total"])
    g = f.groupby("group")[["num", "loans_total"]].sum()
    g.loc["toutes"] = g.sum()
    return (g["num"] / g["loans_total"]).rename("forecast")


# ---------------------------------------------------------------------------
# 5d : modeles par famille, hybride, interface predict_bank
# ---------------------------------------------------------------------------
def train_all(save: bool = True, verbose: bool = True, directory=None) -> dict:
    """Entraine et sauvegarde le modele total et les 4 modeles par famille (memes reglages, meme
    protocole ; lignes ou la cible de la famille existe, poids recalcules par famille), choisit
    hybride / lgbm brut par cible et par groupe sur la validation interne la plus recente (5e), puis
    calcule les parametres de l'hybride (hybrid.json). Renvoie {cible: (modele, metadonnees)}."""
    panel = P.load(eligible_only=True)
    out = {"total": train(save=False, verbose=verbose, panel=panel)}
    for f in FA.FAMILIES:
        out[f] = train(name=MODEL_NAMES[f], target=FA.target_column(f), save=False, verbose=verbose,
                       panel=FA.family_panel(f, panel))
    _, date = latest_decision_date()
    selection = {k: S.production_choice(k, m, date, panel) for k, (m, _) in out.items()}
    del panel
    hyb = hybrid_params({k: m for k, (m, _) in out.items()}, selection)
    if save:
        directory = MODEL_DIR if directory is None else directory
        for model, meta in out.values():
            save_model(model, meta, directory)
        (directory / HYBRID_FILE).write_text(json.dumps(hyb, indent=1, default=float), encoding="utf-8")
        clear_cache()
    return out


def load_all(directory=None) -> dict:
    """{cible: modele} pour « total » et les 4 familles, relus depuis models/."""
    return {k: load(name, directory)[0] for k, name in MODEL_NAMES.items()}


def load_hybrid(directory=None) -> dict:
    directory = MODEL_DIR if directory is None else directory
    return json.loads((directory / HYBRID_FILE).read_text(encoding="utf-8"))


def hybrid_apply(hyb: dict | None = None) -> dict[str, tuple]:
    """Par cible, groupes ou l'hybride est applique en production (choix 5e lu dans hybrid.json)."""
    hyb = load_hybrid() if hyb is None else hyb
    return {k: tuple(v) for k, v in hyb["apply"].items()}


def quarter_rows(quarter) -> pd.DataFrame:
    """Toutes les lignes du panel d'un trimestre (cles + variables + parts du portefeuille)."""
    return pd.read_parquet(P.OUT_FILE, columns=[*FA.KEYS, *P.feature_columns()],
                           filters=[("REPDTE", "==", pd.Timestamp(quarter))]).reset_index(drop=True)


def raw_forecasts(models: dict, quarter) -> pd.DataFrame:
    """Previsions LightGBM brutes (sans hybride) de toutes les banques d'un trimestre : lgbm_total et
    lgbm_<famille>, plus le groupe de taille et les indicateurs de domaine d'entrainement."""
    rows = quarter_rows(quarter)
    out = rows[[*FA.KEYS, *FA.SHARE_COLUMNS.values()]].copy()
    for k, m in models.items():
        out[f"lgbm_{k}"] = np.asarray(m.predict(rows[P.feature_columns()]), dtype=float)
    g = FA.bank_groups()
    out = out.merge(g[g["REPDTE"] == pd.Timestamp(quarter)], on=FA.KEYS, how="left", validate="one_to_one")
    return out.merge(FA.training_domain(quarter), on=FA.KEYS, how="left", validate="one_to_one")


def hybrid_params(models: dict, selection: dict) -> dict:
    """Parametres de l'hybride pour le DERNIER trimestre du panel, par cible et par groupe : niveau
    prevu par l'AR panel (FA.ar_fit a la date de decision du modele de production, meme regle de
    publication), agregat en dollars des previsions lgbm du groupe (banques commerciales dans le
    domaine d'entrainement, ponderees par l'encours de la cible en t), facteur = niveau / agregat,
    « selection » = choix 5e sur la validation interne la plus recente (selection.production_choice :
    {cible: {groupe: {choice, val_rmse_lgbm, val_rmse_hybrid, ...}}}) et « applied » : le facteur
    est-il utilise (hybride choisi ET agregat lgbm > 0) ? « apply » resume les groupes appliques.
    (Le choix « hybride » exige deja une RMSE de validation plus basse, au-dela de selection.TIE_TOL.)"""
    last, date = latest_decision_date()
    fc = raw_forecasts(models, last)
    out = {"quarter": str(last.date()), "decision_date": str(date.date()), "rule": HYBRID_RULE,
           "apply": {}, "targets": {}}
    for k in models:
        frame = FA.frame_for(k)
        frame = frame[frame["REPDTE"] == last]
        d = fc[fc[f"in_{k}"].fillna(False)].merge(frame[[*FA.KEYS, "loans_total"]], on=FA.KEYS, how="inner")
        d = d[d["loans_total"].notna()]
        rates = R.panel_rates() if k == "total" else FA.family_rates(k)
        real = R.panel_realized() if k == "total" else FA.family_realized(k)
        out["targets"][k] = {}
        for g in FA.GROUP_KEYS:
            x = d[d["group"] == g]
            agg = float((x[f"lgbm_{k}"] * x["loans_total"]).sum() / x["loans_total"].sum())
            fit = FA.ar_fit(rates[g], real[real["group"] == g].set_index("REPDTE")["realized"], date)
            level = max(FA.ar_predict(fit, rates[g], last.to_period("Q")), E.AGG_FLOOR)
            applied = selection[k][g]["choice"] == "hybrid" and agg > 0
            out["targets"][k][g] = {"applied": bool(applied), "factor": level / agg if applied else 1.0,
                                    "ar_level": level, "lgbm_aggregate": agg, "n_banks": int(len(x)),
                                    "selection": selection[k][g], "ar": fit}
        out["apply"][k] = [g for g in FA.GROUP_KEYS if out["targets"][k][g]["applied"]]
    return out


def bank_table(quarter=None) -> pd.DataFrame:
    """Table de toutes les banques d'un trimestre (par defaut le dernier du panel), gardee en memoire
    apres le premier appel. Voir _bank_table pour les colonnes."""
    return _bank_table(latest_decision_date()[0] if quarter is None else pd.Timestamp(quarter))


@lru_cache(maxsize=8)
def _bank_table(quarter: pd.Timestamp) -> pd.DataFrame:
    """Table de toutes les banques d'un trimestre, une ligne par
    banque : c'est ce que lit predict_bank. Colonnes :
    - lgbm_total, lgbm_<famille> : previsions LightGBM brutes (pertes des 4 trimestres suivants, % annualise) ;
    - loss_total, loss_<famille> : previsions RETENUES = brutes x facteur de l'hybride quand il
      s'applique (dernier trimestre du panel seulement, cibles et groupes choisis en 5e : hybrid_apply()) ;
    - loss_total_from_families : somme des loss_<famille> ponderees par les parts du portefeuille ;
    - group, commercial, in_total, in_<famille> : groupe de taille et domaine d'entrainement ;
    - rank_group (1 = la plus risquee), n_group, pct_group, top_decile : rang de lgbm_total parmi les
      banques du MEME GROUPE dans le domaine d'entrainement ; pct_all, top_decile_all : meme chose
      parmi toutes les banques (la statistique validee en 5c : 84 % des futures faillites)."""
    last, _ = latest_decision_date()
    t = raw_forecasts(load_all(), quarter)
    hyb = load_hybrid() if quarter == last else None
    t["hybrid_applied"] = False
    for k in MODEL_NAMES:
        factor = pd.Series(1.0, index=t.index)
        if hyb is not None and pd.Timestamp(hyb["quarter"]) == quarter:
            for g, p in hyb["targets"][k].items():
                if p["applied"]:
                    factor[t["group"] == g] = p["factor"]
                    if k == "total":
                        t.loc[t["group"] == g, "hybrid_applied"] = True
        t[f"loss_{k}"] = t[f"lgbm_{k}"] * factor
    shares = t[list(FA.SHARE_COLUMNS.values())].rename(columns={v: k for k, v in FA.SHARE_COLUMNS.items()})
    t["loss_total_from_families"], _ = FA.implied_total(
        t[[f"loss_{f}" for f in FA.FAMILIES]].rename(columns=lambda c: c[5:]), shares)
    dom = t["in_total"].fillna(False).to_numpy()
    x = t["lgbm_total"].to_numpy()
    for col_rank, col_n, col_pct, masks in (
            ("rank_group", "n_group", "pct_group", [(t["group"] == g).to_numpy() for g in FA.GROUP_KEYS]),
            (None, None, "pct_all", [np.ones(len(t), bool)])):
        rank, n, pct = np.full(len(t), np.nan), np.full(len(t), np.nan), np.full(len(t), np.nan)
        for m in masks:
            ref = np.sort(x[m & dom])
            if len(ref):
                pct[m] = np.searchsorted(ref, x[m], side="right") / len(ref)       # part des banques <= elle
                rank[m] = np.maximum(len(ref) - np.searchsorted(ref, x[m], side="left"), 1)
                n[m] = len(ref)
        t[col_pct] = pct
        if col_rank:
            t[col_rank], t[col_n] = rank, n
    t["top_decile"] = t["pct_group"] > 1 - R.TOP_SHARE
    t["top_decile_all"] = t["pct_all"] > 1 - R.TOP_SHARE
    from srt_ml import data_fdic
    names = data_fdic.load(["NAME", "STALP"], start=str(quarter.date()), end=str(quarter.date()))
    return t.merge(names[["CERT", "NAME", "STALP"]].astype({"CERT": t["CERT"].dtype}), on="CERT", how="left")


@lru_cache(maxsize=1)
def last_quarter_by_bank() -> pd.Series:
    """Dernier trimestre connu de chaque banque (index = CERT)."""
    return pd.read_parquet(P.OUT_FILE, columns=FA.KEYS).groupby("CERT")["REPDTE"].max()


def clear_cache() -> None:
    """A appeler apres un reentrainement ou une mise a jour des donnees dans le meme processus."""
    _bank_table.cache_clear()
    last_quarter_by_bank.cache_clear()


def predict_bank(cert: int) -> dict:
    """INTERFACE du pricer (brique 6) et du dashboard (brique 8) : pour le dernier trimestre connu
    de la banque `cert` (numero FDIC), renvoie un dictionnaire :
    - cert, name, state, quarter (dernier call report de la banque), is_latest_quarter (faux pour une
      banque disparue : ses chiffres datent, et l'hybride ne s'applique pas) ;
    - group (« top100 » ou « hors_top100 »), commercial ;
    - loss_total : perte prevue sur les 4 trimestres suivants, en % annualise des encours (prevision
      retenue : LightGBM, recale sur le niveau de l'AR panel la ou l'hybride est retenu) ;
      loss_total_lgbm : LightGBM brut ; hybrid_applied ;
    - loss_by_family : perte prevue par famille de prets (re, ci, con, other), meme unite ;
      loss_by_family_lgbm : brut ; family_share : parts du portefeuille (%) ; family_in_domain : la
      famille pese-t-elle assez dans CETTE banque pour etre dans le domaine d'entrainement ?
      loss_total_from_families : total reconstitue depuis les familles (controle de coherence) ;
    - risk_rank (1 = la plus risquee) et n_group : rang parmi les banques de son groupe ;
      risk_percentile (1 = la plus risquee) ; top_decile : dans le decile le plus risque de son
      groupe ; risk_percentile_all et top_decile_all : meme chose parmi toutes les banques ;
    - in_domain : encours de prets >= 10 M$ de 2026 (sinon la banque est hors du domaine du modele).
    Les previsions par banque ne sont pas planchees : une valeur negative = recuperations nettes."""
    cert = int(cert)
    quarters = last_quarter_by_bank()
    if cert not in quarters.index:
        raise KeyError(f"CERT {cert} absent du panel")
    last, _ = latest_decision_date()
    q = quarters[cert]
    t = bank_table(q)
    r = t[t["CERT"] == cert].iloc[0]

    def num(v):
        return None if pd.isna(v) else float(v)

    return {
        "cert": cert, "name": None if pd.isna(r["NAME"]) else str(r["NAME"]),
        "state": None if pd.isna(r["STALP"]) else str(r["STALP"]),
        "quarter": str(q.date()), "is_latest_quarter": bool(q == last),
        "group": str(r["group"]), "commercial": bool(r["commercial"]),
        "loss_total": num(r["loss_total"]), "loss_total_lgbm": num(r["lgbm_total"]),
        "hybrid_applied": bool(r["hybrid_applied"]),
        "loss_by_family": {f: num(r[f"loss_{f}"]) for f in FA.FAMILIES},
        "loss_by_family_lgbm": {f: num(r[f"lgbm_{f}"]) for f in FA.FAMILIES},
        "family_share": {f: num(r[FA.SHARE_COLUMNS[f]]) for f in FA.FAMILIES},
        "family_in_domain": {f: bool(r[f"in_{f}"]) if pd.notna(r[f"in_{f}"]) else False for f in FA.FAMILIES},
        "loss_total_from_families": num(r["loss_total_from_families"]),
        "risk_rank": None if pd.isna(r["rank_group"]) else int(r["rank_group"]),
        "n_group": None if pd.isna(r["n_group"]) else int(r["n_group"]),
        "risk_percentile": num(r["pct_group"]), "top_decile": bool(r["top_decile"]),
        "risk_percentile_all": num(r["pct_all"]), "top_decile_all": bool(r["top_decile_all"]),
        "in_domain": bool(r["in_total"]) if pd.notna(r["in_total"]) else False,
    }


def print_hybrid(hyb: dict) -> None:
    """Choix 5e et facteurs de l'hybride, par cible et par groupe (terminal)."""
    sel = next(iter(next(iter(hyb["targets"].values())).values()))["selection"]
    print(f"Hybride ou lgbm brut (5e) : choix sur la validation interne {sel['first_val']} -> {sel['last_val']} "
          "(RMSE en dollars de la validation entre parentheses)")
    for k, groups in hyb["targets"].items():
        print(f"  {k} : " + " ; ".join(
            f"{g} lgbm {p['lgbm_aggregate']:.2f}, AR panel {p['ar_level']:.2f}, facteur {p['factor']:.2f}"
            f" (validation lgbm {p['selection']['val_rmse_lgbm']:.3f} / hybride {p['selection']['val_rmse_hybrid']:.3f})"
            + (" -> hybride applique" if p["applied"] else " -> lgbm brut") for g, p in groups.items()))


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "train":
        out = train_all()
        meta = out["total"][1]
        agg = aggregate_latest(out["total"][0])
        print(f"Prevision agregee au {meta['last_panel_quarter']} (pertes des 4 trimestres suivants, % des "
              "encours, LightGBM brut) : " + ", ".join(f"{g} {agg[g]:.2f}" for g in E.GROUPS))
        print_hybrid(load_hybrid())
    elif cmd == "info":
        for name in MODEL_NAMES.values():
            _, meta = load(name)
            print(name + " : " + ", ".join(f"{k} {meta[k]}" for k in (
                "target", "decision_date", "train_limit", "n_train", "n_trees", "trained_at")))
        print_hybrid(load_hybrid())
    elif cmd == "predict":
        if "--cert" not in argv:
            raise SystemExit("Utiliser : predict --cert <numero FDIC>")
        print(json.dumps(predict_bank(int(argv[argv.index("--cert") + 1])), indent=1, ensure_ascii=False))
    else:
        raise SystemExit("Commandes : train | info | predict --cert <numero FDIC>")


if __name__ == "__main__":
    main(sys.argv)
