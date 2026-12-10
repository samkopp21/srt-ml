"""Brique 8a : precalcule les PETITS fichiers lus par le dashboard (data/dashboard/).

Usage :
    uv run python scripts/build_dashboard_data.py            # tout (~1 min)
    uv run python scripts/build_dashboard_data.py --out DOSSIER  # ecrit ailleurs (utilise par les tests)
Ensuite, pour la version en ligne : uv run python scripts/build_deploy.py (copie allegee dans deploy/).

Pourquoi : le panel fait 400 Mo et les previsions hors echantillon 90 Mo. Le dashboard ne doit lire
que des fichiers de quelques centaines de Ko pour que chaque page s'affiche en moins de 2 secondes
(et pour pouvoir le mettre en ligne avec des donnees allegees). A relancer apres chaque mise a jour
des donnees et chaque reentrainement (`production train`) ; le bouton « Update data » le fait.

Fichiers ecrits (tous en Parquet sauf meta.json et example_deal.json) :
    meta.json                  horodatages (FDIC, FRED, modele), date de construction, versions
    losses_history.parquet     taux de pertes Fed par taille 1985 -> (date, series, value), % annualise
    group_forecast.parquet     prevision a 1 an par groupe (ponderee par les encours) + realise recent
    banks_latest.parquet       une ligne par banque du dernier trimestre : predict_bank + chiffres FDIC
    bank_index.parquet         toutes les banques du panel (recherche par nom / CERT), dernier trimestre
    state_forecast.parquet     mediane + moyenne ponderee par les encours par Etat du siege (carte)
    macro.parquet              chomage, Fed funds, taux 2 et 10 ans, prix immobiliers (2000 ->)
    model_metrics.parquet      metriques par banque hors echantillon, par periode et par annee
    model_dollar_series.parquet  previsions agregees en dollars par modele, groupe, trimestre (+ AR panel)
    feature_catalog.parquet    les variables du modele (config/features.yaml)
    explorer_peers.parquet     pertes trimestrielles agregees par groupe de taille (Bank explorer)
    explorer_bank_history.parquet  pertes trimestrielles observees de chaque banque du dernier trimestre
                               depuis 1985 (CERT, REPDTE, bank_rate en % annualise ; 8d)
    explorer_features.parquet  les 52 variables du modele pour chaque banque du dernier trimestre
                               (explication SHAP locale sans le panel ; 8d)
    performance_*, feature_*, method_*  tableaux des onglets Model performance, Features, Data and method
(8d : le deal d'exemple de l'ancienne page Style preview n'est plus construit.)
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
OUT = ROOT / "data" / "dashboard"

FRED_SIZE = {"CORALT100S": "top100", "CORALOBS": "hors_top100", "CORALACBS": "toutes"}
MACRO = {"UNRATE": "Unemployment rate", "FEDFUNDS": "Fed funds rate", "GS2": "2-year Treasury",
         "GS10": "10-year Treasury", "USSTHPI": "House price index (FHFA)"}
FDIC_FIELDS = ["CERT", "ASSET", "LNLSGR", "DEP", "EQ", "NCLNLS", "NTLNLSQ", "NTLNLSQR", "RBC1AAJ", "RBCT1CER",
               "NETINCQ", "BKCLASS"]


def _write(df: pd.DataFrame, name: str) -> None:
    df.to_parquet(OUT / name, index=False)
    print(f"  {name:32s} {len(df):>7,} lignes  {(OUT / name).stat().st_size / 1024:>8.0f} Ko")


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def build_meta() -> dict:
    from srt_ml import production as PR
    fdic = _manifest(ROOT / "data" / "raw" / "fdic" / "manifest.json")
    fred = _manifest(ROOT / "data" / "raw" / "fred" / "manifest.json")
    market = _manifest(ROOT / "data" / "raw" / "market" / "manifest.json")
    model = json.loads((PR.MODEL_DIR / "lgbm_total.json").read_text(encoding="utf-8"))
    hyb = PR.load_hybrid()
    sel = hyb["targets"]["total"]["top100"].get("selection", {})       # 5e : choix hybride / lgbm brut
    last, decision = PR.latest_decision_date()
    import plotly
    import streamlit
    return {
        "built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "fdic": {"updated_at": fdic.get("updated_at"), "latest_quarter": fdic.get("latest_quarter")},
        "fred": {"updated_at": fred.get("updated_at"), "n_series": fred.get("n_series_ok")},
        "market": {"updated_at": market.get("updated_at")},
        "panel": {"last_quarter": str(last.date()), "decision_date": str(decision.date())},
        "model": {"name": model["name"], "family": "LightGBM", "trained_at": model["trained_at"],
                  "train_limit": model["train_limit"], "n_trees": model["n_trees"],
                  "n_train": model["n_train"], "lightgbm": model.get("lightgbm")},
        "hybrid": {"rule": hyb.get("rule"), "apply": hyb.get("apply"),
                   "validation": [sel.get("first_val"), sel.get("last_val")]},
        "versions": {"streamlit": streamlit.__version__, "plotly": plotly.__version__},
    }


def build_losses_history() -> pd.DataFrame:
    from srt_ml import data_fred
    d = data_fred.load(list(FRED_SIZE))
    d = d.assign(series=d["series_id"].map(FRED_SIZE), date=pd.to_datetime(d["date"]))
    return d[["date", "series", "series_id", "value"]].dropna().sort_values(["series", "date"])


def build_macro() -> pd.DataFrame:
    from srt_ml import data_fred
    d = data_fred.load(list(MACRO))
    d = d.assign(label=d["series_id"].map(MACRO), date=pd.to_datetime(d["date"]))
    return d[d["date"] >= "2000-01-01"][["date", "series_id", "label", "value"]].dropna()


def build_banks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(banks_latest, state_forecast, group_forecast)."""
    from srt_ml import data_fdic
    from srt_ml import pricer as PX
    from srt_ml import production as PR
    t = PR.bank_table().copy()
    q = t["REPDTE"].max()
    f = data_fdic.load(FDIC_FIELDS, start=str(q.date()), end=str(q.date())).drop(columns=["REPDTE"], errors="ignore")
    t = t.merge(f.astype({"CERT": t["CERT"].dtype}), on="CERT", how="left", validate="one_to_one")
    t["region"] = t["STALP"].map(PX._state_to_region())
    t["npl_ratio"] = 100 * t["NCLNLS"] / t["LNLSGR"].where(t["LNLSGR"] > 0)
    t["equity_ratio"] = 100 * t["EQ"] / t["ASSET"].where(t["ASSET"] > 0)
    banks = t

    dom = banks[banks["in_total"].fillna(False) & banks["LNLSGR"].gt(0) & banks["loss_total"].notna()]
    w = dom.assign(num=dom["loss_total"] * dom["LNLSGR"], rnum=dom["NTLNLSQR"] * dom["LNLSGR"])
    state = build_state_forecast(banks)

    rows = []
    for g, x in [("top100", w[w["group"] == "top100"]), ("hors_top100", w[w["group"] == "hors_top100"]), ("toutes", w)]:
        observed = x[x["NTLNLSQR"].notna()]
        rows.append({"group": g, "forecast": x["num"].sum() / x["LNLSGR"].sum(),
                     "realized_q": observed["rnum"].sum() / observed["LNLSGR"].sum(),
                     "n_observed": len(observed), "loans": x["LNLSGR"].sum(),
                     "n_banks": len(x), "quarter": q})
    return banks, state, pd.DataFrame(rows)


def build_state_forecast(banks: pd.DataFrame) -> pd.DataFrame:
    """Mediane par Etat du siege (defaut) et moyenne ponderee, meme domaine que les tuiles."""
    dom = banks[banks["in_total"].fillna(False) & banks["LNLSGR"].gt(0) & banks["loss_total"].notna()]
    w = dom.assign(num=dom["loss_total"] * dom["LNLSGR"], rnum=dom["NTLNLSQR"] * dom["LNLSGR"])
    parts = []
    for scope, x in (("toutes", w), ("hors_top100", w[w["group"] == "hors_top100"]),
                     ("top100", w[w["group"] == "top100"])):
        state = x.groupby("STALP").agg(
            num=("num", "sum"), rnum=("rnum", "sum"), loans=("LNLSGR", "sum"),
            n_banks=("CERT", "size"), n_top_decile=("top_decile_all", "sum"),
            forecast_median=("loss_total", "median"),
        ).reset_index()
        state["forecast_weighted"] = state["num"] / state["loans"]
        state["forecast"] = state["forecast_median"]
        state["realized_q"] = state["rnum"] / state["loans"]
        parts.append(state.drop(columns=["num", "rnum"]).assign(scope=scope))
    return pd.concat(parts, ignore_index=True)


def build_bank_index(banks: pd.DataFrame) -> pd.DataFrame:
    from srt_ml import production as PR
    last = PR.last_quarter_by_bank().rename("last_quarter").reset_index()
    inst = pd.read_parquet(ROOT / "data" / "raw" / "fdic" / "institutions.parquet",
                           columns=["CERT", "NAME", "STALP", "CITY", "ACTIVE", "ASSET"])
    inst = inst.astype({"CERT": "int64"}).drop_duplicates("CERT")
    idx = last.astype({"CERT": "int64"}).merge(inst, on="CERT", how="left")
    idx["in_latest"] = idx["CERT"].isin(banks["CERT"].astype("int64"))
    idx["label"] = idx["NAME"].fillna("?") + " (" + idx["STALP"].fillna("?") + ") - CERT " + idx["CERT"].astype(str)
    return idx.sort_values(["in_latest", "ASSET"], ascending=[False, False])


def build_model_metrics() -> tuple[pd.DataFrame, pd.DataFrame]:
    from srt_ml import evaluation as E
    fc = E.load_forecasts()
    weights = pd.read_parquet(E.P.OUT_FILE, columns=["CERT", "REPDTE", E.WEIGHT])
    m = pd.concat([E.bank_metrics(fc, weights, by="period").assign(by="period"),
                   E.bank_metrics(fc, weights, by="year").assign(by="year")], ignore_index=True)
    s = E.dollar_series(fc)
    ar = pd.read_parquet(E.DATA_PROCESSED / "ar_panel_forecasts.parquet")
    ar = ar[ar["model"] == "ar_panel"][["model", "group", "REPDTE", "forecast", "realized"]]
    s = E.floor_aggregate(pd.concat([s, ar], ignore_index=True))
    return m, s


def build_feature_catalog() -> pd.DataFrame:
    from srt_ml import panel as P
    cfg = yaml.safe_load((ROOT / "config" / "features.yaml").read_text(encoding="utf-8"))["features"]
    used = set(P.feature_columns())
    rows = [{"feature": k, "group": v.get("group"), "definition_fr": v.get("definition"),
             "source": v.get("source"), "lag_quarters": v.get("lag"), "first_year": v.get("first_year"),
             "in_model": k in used} for k, v in cfg.items()]
    return pd.DataFrame(rows)


def _backtest(build, names) -> None:
    """Fichiers tires des back-tests de la brique 5 (bank_forecasts*, ar_panel_forecasts, shap_values_5c).
    Le bouton Update ne relance pas ces back-tests (plusieurs heures). Dans une copie vierge du depot
    (sans data/processed), ils n'existent pas : on reprend alors les memes fichiers dans deploy/ (copie
    versionnee, resultats figes identiques), au lieu d'echouer."""
    try:
        frames = build()
    except FileNotFoundError as exc:
        src = ROOT / "deploy" / "data" / "dashboard"
        missing = [n for n in names if not (src / n).exists()]
        if missing:
            raise FileNotFoundError(f"{exc} ; et pas de copie dans deploy/ pour {missing}") from exc
        for n in names:
            shutil.copy2(src / n, OUT / n)
        print(f"  back-tests absents ({exc.__class__.__name__}) : {len(names)} fichiers repris de deploy/")
        return
    for name, frame in frames.items():
        _write(frame, name)


def main(argv: list[str]) -> None:
    global OUT
    if "--out" in argv:                      # dossier de sortie (tests : dossier temporaire)
        OUT = Path(argv[argv.index("--out") + 1])
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Construction des fichiers du dashboard -> {OUT}")
    meta = build_meta()
    _write(build_losses_history(), "losses_history.parquet")
    _write(build_macro(), "macro.parquet")
    banks, state, group = build_banks()
    _write(banks, "banks_latest.parquet")
    _write(state, "state_forecast.parquet")
    _write(group, "group_forecast.parquet")
    _write(build_bank_index(banks), "bank_index.parquet")
    _backtest(lambda: dict(zip(("model_metrics.parquet", "model_dollar_series.parquet"), build_model_metrics())),
              ("model_metrics.parquet", "model_dollar_series.parquet"))
    _write(build_feature_catalog(), "feature_catalog.parquet")
    from lib import data, explorer, feature_views, method, performance
    _write(explorer.build_peer_history(), "explorer_peers.parquet")
    latest = banks["REPDTE"].max()
    _write(explorer.build_bank_history(banks["CERT"]), "explorer_bank_history.parquet")
    _write(explorer.build_latest_features(latest), "explorer_features.parquet")
    _backtest(performance.build_snapshots, performance.SNAPSHOTS)
    _backtest(feature_views.build_snapshots, feature_views.FILES)
    for name, frame in method.build_snapshots().items():
        _write(frame, name)
    for old in ("example_deal.json", "example_deal_paths.parquet"):     # page Style preview retiree en 8d
        (OUT / old).unlink(missing_ok=True)
    meta["build_seconds"] = round(time.time() - t0, 1)
    meta["source_fingerprint"] = data.source_fingerprint()
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(f"Termine en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv)
