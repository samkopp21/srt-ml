"""Brique 3, sous-etape 3f : ASSEMBLAGE de la table finale (une ligne par CERT x REPDTE).

Commandes :
    uv run python -m srt_ml.panel build         # joint targets.parquet et features.parquet
    uv run python -m srt_ml.panel build --all   # relance exits, nco, target, features puis panel

Ecrit data/processed/panel.parquet : cles (CERT, REPDTE, decision_date), toutes les variables du
catalogue config/features.yaml, les cibles (target_*), les metadonnees de selection (eligible,
exclusion_reason, weight_quarter), les colonnes d'evaluation (eval_*) et quelques identifiants
(BKCLASS, ASSET, loans_other_neg).

RAPPEL : seules les colonnes de feature_columns() sont des variables d'entree. target_*, eval_*,
eligible, exclusion_reason, weight_quarter regardent le futur ou servent a la selection.

commercial_rates() : taux de pertes agrege du panel sur le perimetre de la Fed (banques
commerciales), utilise par scripts/control_3f.py et tests/test_panel.py.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml

from srt_ml.config import DATA_PROCESSED, ROOT

TARGETS_FILE = DATA_PROCESSED / "targets.parquet"
FEATURES_FILE = DATA_PROCESSED / "features.parquet"
NCO_FILE = DATA_PROCESSED / "nco_quarterly.parquet"
OUT_FILE = DATA_PROCESSED / "panel.parquet"
CONFIG_FILE = ROOT / "config" / "features.yaml"

KEYS = ["CERT", "REPDTE"]
NOT_FEATURES_PREFIXES = ("eval_", "target_")
NOT_FEATURES = {"eligible", "exclusion_reason", "weight_quarter"}

# Perimetre des series Fed CORALT100N / CORALOBN / CORALACBN : banques commerciales
COMMERCIAL_CLASSES = ("N", "NM", "SM")
TOP_N = 100
FED_SERIES = {"top100": "CORALT100N", "rest": "CORALOBN", "all": "CORALACBN"}


@lru_cache(maxsize=1)
def feature_columns() -> list[str]:
    """Liste des variables d'entree, dans l'ordre de config/features.yaml."""
    with open(CONFIG_FILE, encoding="utf-8") as f:
        cols = list(yaml.safe_load(f)["features"])
    bad = [c for c in cols if c.startswith(NOT_FEATURES_PREFIXES) or c in NOT_FEATURES]
    if bad:
        raise ValueError(f"Colonnes interdites dans le catalogue des variables : {bad}")
    return cols


def assemble() -> pd.DataFrame:
    """Jointure targets x features sur (CERT, REPDTE), une ligne par cle, memes lignes que targets."""
    t = pd.read_parquet(TARGETS_FILE)
    f = pd.read_parquet(FEATURES_FILE)
    common = [c for c in t.columns if c in f.columns and c not in KEYS]
    m = t.merge(f, on=KEYS, how="left", validate="one_to_one", suffixes=("", "__f"), indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"{(m['_merge'] != 'both').sum()} lignes de targets sans variables")
    # Colonnes presentes des deux cotes (STALP, size_rank, top100, thrift) : doivent etre identiques ;
    # on garde la version de features (c'est la variable d'entree).
    for c in common:
        a = m[c].astype(object).where(m[c].notna(), None)
        b = m[f"{c}__f"].astype(object).where(m[f"{c}__f"].notna(), None)
        if not (a == b).all():
            raise ValueError(f"Colonne {c} differente entre targets et features")
        m[c] = m.pop(f"{c}__f")
    m = m.drop(columns="_merge")
    feats = feature_columns()
    meta = ["BKCLASS", "ASSET", "loans_other_neg"]
    sel = ["eligible", "exclusion_reason", "weight_quarter"]
    rest = [c for c in m.columns if c not in KEYS + ["decision_date"] + feats + meta + sel]
    return m[KEYS + ["decision_date"] + feats + meta + sel + rest]


def build(verbose: bool = True) -> pd.DataFrame:
    out = assemble()
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    if verbose:
        print(f"{len(out):,} lignes x {len(out.columns)} colonnes ({len(feature_columns())} variables, "
              f"{int(out['eligible'].sum()):,} lignes eligibles) -> {OUT_FILE}")
    return out


def build_all() -> pd.DataFrame:
    """La brique 3 entiere, dans l'ordre des dependances."""
    from srt_ml import exits, features, nco, target
    for name, mod in (("exits", exits), ("nco", nco), ("target", target), ("features", features)):
        print(f"\n=== {name} ===")
        mod.build()
    print("\n=== panel ===")
    return build()


def load(eligible_only: bool = True) -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.panel build`")
    df = pd.read_parquet(OUT_FILE)
    if eligible_only:
        df = df[df["eligible"]].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Controle : taux de pertes agrege sur le perimetre de la Fed
# ---------------------------------------------------------------------------
def commercial_frame(classes=COMMERCIAL_CLASSES) -> pd.DataFrame:
    """Lignes du perimetre (BKCLASS dans classes) avec nco_total, loans_total, encours t-1, groupe
    top100 RECALCULE parmi ces seules banques (rang par ASSET a chaque trimestre)."""
    t = pd.read_parquet(TARGETS_FILE, columns=["CERT", "REPDTE", "BKCLASS", "ASSET", "eligible",
                                               "target_total", "target_avg_loans"])
    n = pd.read_parquet(NCO_FILE, columns=["CERT", "REPDTE", "nco_total", "loans_total"])
    df = t.merge(n, on=KEYS, how="left", validate="one_to_one")
    df["quarter"] = df["REPDTE"].dt.to_period("Q")
    # encours du trimestre precedent, meme banque (cherche dans tout le panel)
    prev = df[["CERT", "quarter", "loans_total"]].copy()
    prev["quarter"] = prev["quarter"] + 1
    df = df.merge(prev.rename(columns={"loans_total": "loans_prev"}), on=["CERT", "quarter"],
                  how="left", validate="one_to_one")
    df = df[df["BKCLASS"].isin(list(classes))].copy()
    rank = df.groupby("REPDTE")["ASSET"].rank(ascending=False, method="first")
    df["group"] = np.where(rank <= TOP_N, "top100", "rest")
    return df


def commercial_rates(denominator: str = "t", classes=COMMERCIAL_CLASSES) -> pd.DataFrame:
    """Taux de pertes agrege (% annualise) par trimestre : somme nco_total x 4 / somme encours x 100,
    sur TOUTES les lignes du perimetre ayant une perte renseignee.
    denominator = "t" : encours du trimestre ; "avg" : moyenne des encours t-1 et t (t seul si t-1
    absent). Colonnes : top100, rest, all ; index : trimestre (Period)."""
    df = commercial_frame(classes)
    df = df[df["nco_total"].notna()]
    if denominator == "t":
        den = df["loans_total"]
    elif denominator == "avg":
        den = df[["loans_total", "loans_prev"]].mean(axis=1)  # ignore t-1 manquant
    else:
        raise ValueError(denominator)
    df = df.assign(num=df["nco_total"] * 4, den=den)
    out = {}
    for g in ("top100", "rest"):
        s = df[df["group"] == g].groupby("quarter")[["num", "den"]].sum()
        out[g] = s["num"] / s["den"] * 100
    s = df.groupby("quarter")[["num", "den"]].sum()
    out["all"] = s["num"] / s["den"] * 100
    return pd.DataFrame(out)


def fed_rates() -> pd.DataFrame:
    """Series Fed NSA (top100, rest, all), index = trimestre (FRED date le trimestre a son 1er jour)."""
    from srt_ml import data_fred
    w = data_fred.load(list(FED_SERIES.values()), wide=True)
    w.index = pd.DatetimeIndex(w.index).to_period("Q")
    return w.rename(columns={v: k for k, v in FED_SERIES.items()})[list(FED_SERIES)]


def compare_stats(panel: pd.Series, fed: pd.Series) -> dict:
    """Correlation, ecart moyen absolu et signe (panel - Fed), en points de %."""
    j = pd.concat([panel.rename("p"), fed.rename("f")], axis=1).dropna()
    d = j["p"] - j["f"]
    return {"n": len(j), "corr": float(j["p"].corr(j["f"])), "mae": float(d.abs().mean()),
            "bias": float(d.mean())}


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "build"
    if cmd != "build":
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser build ou build --all)")
    build_all() if "--all" in argv[2:] else build()


if __name__ == "__main__":
    main(sys.argv)
