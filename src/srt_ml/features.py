"""Brique 3, sous-etape 3e : les VARIABLES d'entree (une ligne par CERT x REPDTE).

Commande :
    uv run python -m srt_ml.features build

Lit (sans les modifier) data/processed/targets.parquet (SEULEMENT les cles CERT, REPDTE, pour avoir
exactement les memes lignes), data/processed/nco_quarterly.parquet (3c), le panel FDIC
(data_fdic.load) et FRED (data_fred.load). Le catalogue des variables (definition, source, decalage,
premiere annee) est dans config/features.yaml. Ecrit :
- data/processed/features.parquet : CERT, REPDTE, decision_date + une colonne par variable ;
- docs/features_3e.md (rapport court) et docs/figures/3e_relations.png.

PRINCIPE : date de decision d'une ligne t = fin du trimestre t + 60 jours. Une variable n'utilise que
des informations publiees au plus tard a cette date :
- variables de la banque : call report du trimestre t (publie 30 a 45 jours apres) et trimestres
  passes de la meme banque ;
- macro : moyennes ou dernier mois du trimestre t (decalage 0) ou trimestre t-1 (decalage 1),
  decalages LUS dans config/features.yaml.
Aucune colonne eval_*, target_*, eligible, exclusion_reason, weight_quarter n'est lue, ni le statut
de sortie de bank_exits (seul merger_quarter de nco_quarterly, connu au trimestre t, est utilise).

Parametre asof (date) : fait comme si les donnees s'arretaient a cette date (observations FDIC,
nco et FRED dont la periode se termine apres asof retirees). Sert au test de troncature : les
lignes REPDTE <= asof doivent etre identiques a la version complete. Seule exception assumee :
le deflateur des dollars de 2026 (meme fonction que 3d) prend le CPI du trimestre t (connu) et une
constante de reference (CPI du 2026T3) qui ne fait que fixer l'unite monetaire, identique pour
toutes les lignes.

Valeurs brutes : aucun plafonnement (fait a la brique 5 sur la periode d'entrainement). Toute
division par un denominateur nul ou negatif donne NaN, jamais l'infini.
"""

from __future__ import annotations

import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml

from srt_ml import data_fdic, data_fred, target
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres
# ---------------------------------------------------------------------------
CONFIG_FILE = ROOT / "config" / "features.yaml"
NCO_FILE = DATA_PROCESSED / "nco_quarterly.parquet"
TARGETS_FILE = DATA_PROCESSED / "targets.parquet"
OUT_FILE = DATA_PROCESSED / "features.parquet"
REPORT_FILE = ROOT / "docs" / "features_3e.md"
FIGURE_FILE = ROOT / "docs" / "figures" / "3e_relations.png"

KEY_COLUMNS = ["CERT", "REPDTE", "decision_date"]
FORBIDDEN_PREFIXES = ("eval_", "target_")
TOP_N = 100
THRIFT_CLASSES = ["SB", "SI", "SL"]
MIN_GROUP_SIZE = 30  # regle « tout un BKCLASS a 0 sur un trimestre = non declare » (comme 3c)

# Champs FDIC lus (en plus de CERT, REPDTE)
FDIC_FIELDS = ["STALP", "BKCLASS", "ASSET", "DEP", "EQV", "NETINCQ", "ELNATQ", "NCLNLS", "NALNLS",
               "P9LNLS", "LNATRES", "RBC1AAJ", "RBC1RWAJ", "RBCRWAJ", "LNRERES", "LNRENRES",
               "LNRECONS"]
ZERO_RULE_FIELDS = [f for f in FDIC_FIELDS if f not in ("STALP", "BKCLASS", "ASSET")]
NCO_COLUMNS = ["CERT", "REPDTE", "nco_total", "nco_re", "nco_ci", "nco_con", "loans_total",
               "loans_re", "loans_ci", "loans_con", "loans_other", "merger_quarter"]
FAMILIES = ["re", "ci", "con", "other"]
CAPITAL = {"lev_ratio": "RBC1AAJ", "eq_assets": "EQV", "tier1_rwa": "RBC1RWAJ", "total_rwa": "RBCRWAJ"}
SUBTYPES = {"share_re_res": "LNRERES", "share_re_cre": "LNRENRES", "share_re_cons": "LNRECONS"}

# USREC retire le 14/11 (dates NBER annoncees apres coup) : remplace par l'indicateur de Sahm.
NATIONAL_SERIES = ["FEDFUNDS", "GS10", "GS2", "BAA10Y", "MORTGAGE30US", "WTISPLC", "UNRATE",
                   "GDPC1", "CORALOBS", "CORALT100S", "DRALACBS"]
SAHM_THRESHOLD = 0.5


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def catalogue() -> dict:
    return load_config()["features"]


def states() -> list[str]:
    return sorted(s for lst in load_config()["regions"].values() for s in lst)


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def safe_div(num, den) -> np.ndarray:
    """num / den, NaN si den <= 0 ou manquant (jamais l'infini)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, np.nan)
    ok = np.isfinite(den) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def quarter_number(dates: pd.Series) -> np.ndarray:
    return (dates.dt.year * 4 + dates.dt.quarter).to_numpy(dtype=np.int64)


class BankLags:
    """Retrouve, pour chaque ligne (banque, t), la ligne de la MEME banque au trimestre t-k
    (par la cle banque x trimestre, pas par position : un trou dans la serie donne NaN)."""

    def __init__(self, df: pd.DataFrame):
        self.key = df["CERT"].to_numpy(dtype=np.int64) * 100_000 + quarter_number(df["REPDTE"])
        self.index = pd.Index(self.key)
        assert self.index.is_unique
        self._pos: dict[int, np.ndarray] = {}

    def pos(self, k: int) -> np.ndarray:
        if k not in self._pos:
            self._pos[k] = self.index.get_indexer(self.key - k)
        return self._pos[k]

    def take(self, values, k: int) -> np.ndarray:
        """Valeur au trimestre t-k (NaN si la banque n'a pas de ligne en t-k)."""
        v = np.asarray(values, dtype=float)
        p = self.pos(k)
        out = np.full(len(v), np.nan)
        out[p >= 0] = v[p[p >= 0]]
        return out


def period_end(dates: pd.Series) -> pd.Series:
    """Fin de la periode d'une observation FRED (date FRED = debut de periode), frequence deduite
    de l'ecart median entre deux dates : trimestriel, mensuel, sinon quotidien / hebdomadaire."""
    step = dates.sort_values().diff().dt.days.median()
    if step >= 80:
        return dates + pd.offsets.QuarterEnd(0)
    if step >= 28:
        return dates + pd.offsets.MonthEnd(0)
    return dates


def load_fred(ids: list[str], asof: pd.Timestamp | None) -> dict[str, pd.Series]:
    """Series FRED (index = date de debut de periode), tronquees a asof si demande."""
    long = data_fred.load(ids).dropna(subset=["value"])
    out = {}
    for sid, g in long.groupby("series_id"):
        g = g.sort_values("date")
        if asof is not None:
            g = g[period_end(g["date"]) <= asof]
        out[sid] = pd.Series(g["value"].to_numpy(float), index=pd.DatetimeIndex(g["date"]))
    missing = set(ids) - set(out)
    if missing:
        raise KeyError(f"Series FRED absentes du cache : {sorted(missing)}")
    return out


def q_mean(s: pd.Series, min_obs: int = 1) -> pd.Series:
    """Moyenne par trimestre ; min_obs = 3 pour une serie mensuelle (trimestre complet)."""
    g = s.groupby(s.index.to_period("Q"))
    return g.mean()[g.count() >= min_obs]


def q_max(s: pd.Series, min_obs: int = 3) -> pd.Series:
    g = s.groupby(s.index.to_period("Q"))
    return g.max()[g.count() >= min_obs]


def q_last_month(s: pd.Series) -> pd.Series:
    """Valeur du dernier mois du trimestre (mars, juin, septembre, decembre)."""
    s = s[s.index.month % 3 == 0]
    return pd.Series(s.to_numpy(), index=s.index.to_period("Q"))


def q_series(s: pd.Series) -> pd.Series:
    """Serie trimestrielle FRED -> index Period."""
    return pd.Series(s.to_numpy(), index=s.index.to_period("Q"))


def shift_q(s: pd.Series, k: int) -> pd.Series:
    """Decale de k trimestres : valeur(t) = s(t - k)."""
    out = s.copy()
    out.index = out.index + k
    return out


def yoy(s: pd.Series) -> pd.Series:
    """Variation sur un an (%) d'une serie trimestrielle a index Period."""
    prev = shift_q(s, 4).reindex(s.index)
    return pd.Series(safe_div(s.to_numpy() - prev.to_numpy(), prev.to_numpy()) * 100, index=s.index)


# ---------------------------------------------------------------------------
# Donnees
# ---------------------------------------------------------------------------
def load_inputs(asof: pd.Timestamp | None) -> tuple[pd.DataFrame, int]:
    """Lignes de targets.parquet (cles seulement) + nco_quarterly + champs FDIC, triees par CERT, REPDTE.
    Renvoie aussi le nombre de cellules FDIC mises a NaN par la regle « tout un BKCLASS a 0 »."""
    keys = pd.read_parquet(TARGETS_FILE, columns=["CERT", "REPDTE"])
    nco = pd.read_parquet(NCO_FILE, columns=NCO_COLUMNS)
    end = None if asof is None else str(asof.date())
    panel = data_fdic.load(FDIC_FIELDS, end=end)
    if asof is not None:
        keys = keys[keys["REPDTE"] <= asof]
        nco = nco[nco["REPDTE"] <= asof]
        panel = panel[panel["REPDTE"] <= asof]
    panel, n_zero = zero_group_rule(panel)
    df = (keys.merge(nco, on=["CERT", "REPDTE"], how="left", validate="one_to_one")
              .merge(panel, on=["CERT", "REPDTE"], how="left", validate="one_to_one"))
    return df.sort_values(["CERT", "REPDTE"]).reset_index(drop=True), n_zero


def zero_group_rule(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Decision 3a : un champ a 0 pour toutes les banques d'un BKCLASS sur un trimestre = non declare,
    si le groupe compte au moins MIN_GROUP_SIZE banques. Coupe transversale du trimestre t : aucune
    information future."""
    panel = panel.copy()
    g = panel.groupby(["REPDTE", "BKCLASS"])
    size = g["CERT"].transform("size")
    n = 0
    for f in ZERO_RULE_FIELDS:
        n_obs = g[f].transform("count")
        max_abs = panel[f].abs().groupby([panel["REPDTE"], panel["BKCLASS"]]).transform("max")
        mask = (size >= MIN_GROUP_SIZE) & (n_obs > 0) & (max_abs == 0)
        n += int(panel[f].notna()[mask].sum())
        panel.loc[mask, f] = np.nan
    return panel, n


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
def bank_features(df: pd.DataFrame, lags: BankLags) -> dict[str, object]:
    """Variables de la banque calculees au trimestre t (avant application du decalage du yaml)."""
    f: dict[str, object] = {}
    loans = df["loans_total"].to_numpy(float)
    asset = df["ASSET"].to_numpy(float)

    # Taille
    factor, _ = target.cpi_factor(df["REPDTE"])
    real_assets = asset * 1000 * factor.to_numpy(float)
    f["log_assets_2026"] = np.log(np.where(real_assets > 0, real_assets, np.nan))
    rank = df.groupby("REPDTE")["ASSET"].rank(ascending=False, method="min")
    f["size_rank"] = rank.to_numpy(float)
    f["top100"] = (rank <= TOP_N).to_numpy()

    # Composition (somme des 4 familles, « autres » plancher a 0)
    fam = {k: df[f"loans_{k}"].to_numpy(float) for k in FAMILIES}
    fam["other"] = np.where(np.isnan(fam["other"]), np.nan, np.maximum(fam["other"], 0))
    fam_sum = fam["re"] + fam["ci"] + fam["con"] + fam["other"]
    for k in FAMILIES:
        f[f"share_{k}"] = safe_div(fam[k], fam_sum) * 100
    for name, field in SUBTYPES.items():
        f[name] = safe_div(df[field], fam_sum) * 100

    # Croissance sur un an, neutralisee si fusion entre t-3 et t
    merger = df["merger_quarter"].fillna(False).to_numpy(dtype=float)
    def merger_within(n_back: int) -> np.ndarray:
        """True si merger_quarter a l'un des trimestres t-n_back..t."""
        m = merger.astype(bool)
        for k in range(1, n_back + 1):
            m |= lags.take(merger, k) == 1
        return m

    for name, v, back, span in (("loan_growth_yoy", loans, 3, 4), ("asset_growth_yoy", asset, 3, 4),
                                ("loan_growth_3y", loans, 11, 12)):
        g = (safe_div(v, lags.take(v, span)) - 1) * 100
        g[merger_within(back)] = np.nan
        f[name] = g

    # Capital (0 = manquant)
    for name, field in CAPITAL.items():
        s = df[field].to_numpy(float)
        f[name] = np.where(s == 0, np.nan, s)
    cblr_year = catalogue()["cblr_flag"]["first_year"]
    f["cblr_flag"] = ((df["REPDTE"].dt.year >= cblr_year).to_numpy()
                      & ~np.isnan(f["lev_ratio"]) & np.isnan(f["tier1_rwa"]))

    # Qualite des prets
    f["npl_ratio"] = safe_div(df["NCLNLS"], loans) * 100
    f["nonaccrual_ratio"] = safe_div(df["NALNLS"], loans) * 100
    f["pd90_ratio"] = safe_div(df["P9LNLS"], loans) * 100
    f["allowance_ratio"] = safe_div(df["LNATRES"], loans) * 100
    f["provision_rate"] = safe_div(df["ELNATQ"].to_numpy(float) * 4, loans) * 100
    f["npl_change_yoy"] = f["npl_ratio"] - lags.take(f["npl_ratio"], 4)

    def rate_4q(num_s, den_s) -> np.ndarray:
        """Somme de num sur t-3..t / moyenne de den sur t-4..t x 100 ; NaN s'il manque un trimestre."""
        n = np.asarray(num_s, dtype=float)
        d = np.asarray(den_s, dtype=float)
        num = n + lags.take(n, 1) + lags.take(n, 2) + lags.take(n, 3)
        den = (d + sum(lags.take(d, k) for k in range(1, 5))) / 5
        return safe_div(num, den) * 100

    f["provision_rate_4q"] = rate_4q(df["ELNATQ"], loans)

    # Rentabilite et financement
    f["roa"] = safe_div(df["NETINCQ"].to_numpy(float) * 4, asset) * 100
    f["roa_4q"] = rate_4q(df["NETINCQ"], asset)
    f["quarter"] = df["REPDTE"].dt.quarter.to_numpy(dtype="int64")
    f["dep_assets"] = safe_div(df["DEP"], asset) * 100

    # Pertes passees
    f["nco_rate_q"] = safe_div(df["nco_total"].to_numpy(float) * 4, loans) * 100
    for name, nco_col, loan_col in (("nco_rate_4q", "nco_total", "loans_total"),
                                    ("nco_re_rate_4q", "nco_re", "loans_re"),
                                    ("nco_ci_rate_4q", "nco_ci", "loans_ci"),
                                    ("nco_con_rate_4q", "nco_con", "loans_con")):
        n = df[nco_col].to_numpy(float)
        l = df[loan_col].to_numpy(float)
        num = n + lags.take(n, 1) + lags.take(n, 2) + lags.take(n, 3)           # pertes t-3..t
        den = (l + sum(lags.take(l, k) for k in range(1, 5))) / 5                # encours t-4..t
        f[name] = safe_div(num, den) * 100                                       # NaN si un trou

    # Indicateurs
    f["thrift"] = df["BKCLASS"].isin(THRIFT_CLASSES).fillna(False).to_numpy(dtype=bool)
    to_region = {s: r for r, lst in load_config()["regions"].items() for s in lst}
    stalp = df["STALP"].astype("string")
    f["region"] = stalp.map(to_region).fillna("other").astype("string")
    f["STALP"] = stalp
    return f


def sahm_monthly(unrate: pd.Series) -> pd.Series:
    """Indicateur de Sahm mensuel (points) : moyenne mobile 3 mois du chomage moins le minimum de
    cette moyenne sur les 12 mois PRECEDENTS. N'utilise que des mois passes ou courants. Les mois non
    publies (ex. octobre 2025, shutdown) restent manquants : moyenne sur 2 mois sur 3 acceptee,
    minimum sur au moins 10 mois sur 12."""
    m = unrate.resample("MS").mean()                      # grille mensuelle complete, trous = NaN
    ma3 = m.rolling(3, min_periods=2).mean()
    low = ma3.shift(1).rolling(12, min_periods=10).min()
    return (ma3 - low)[m.notna()]


def national_quarterly(fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Variables macro nationales par trimestre q (avant decalage)."""
    oil = q_mean(fred["WTISPLC"], 3)
    sahm = q_last_month(sahm_monthly(fred["UNRATE"]))
    return pd.DataFrame({
        "fedfunds": q_mean(fred["FEDFUNDS"], 3),
        "term_spread": q_mean(fred["GS10"], 3) - q_mean(fred["GS2"], 3),
        "baa_spread": q_mean(fred["BAA10Y"]),
        "mortgage30": q_mean(fred["MORTGAGE30US"]),
        "oil_growth_yoy": yoy(oil),
        "unrate_nat": q_last_month(fred["UNRATE"]),
        "sahm": sahm,
        "sahm_flag": (sahm >= SAHM_THRESHOLD).astype(float).where(sahm.notna()),
        "gdp_growth_yoy": yoy(q_series(fred["GDPC1"])),
        "nat_nco_small": q_series(fred["CORALOBS"]),
        "nat_nco_top100": q_series(fred["CORALT100S"]),
        "nat_delinq": q_series(fred["DRALACBS"]),
    })


def state_quarterly(fred: dict[str, pd.Series]) -> pd.DataFrame:
    """Variables macro de l'Etat par (STALP, trimestre q), avant decalage."""
    frames = []
    for st in states():
        ur = q_last_month(fred[f"{st}UR"])
        frames.append(pd.DataFrame({
            "ur_level": ur,
            "ur_change_yoy": ur - shift_q(ur, 4).reindex(ur.index),
            "hpi_growth_yoy": yoy(q_series(fred[f"{st}STHPI"])),
        }).assign(STALP=st))
    return pd.concat(frames)


def apply_macro_lags(table: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """valeur(t) = table(t - lag), lag lu dans config/features.yaml, colonne par colonne."""
    cat = catalogue()
    return pd.concat({c: shift_q(table[c].dropna(), int(cat[c]["lag"])) for c in cols}, axis=1)


def compute_features(asof: str | pd.Timestamp | None = None, return_info: bool = False):
    """Table des variables (sans l'ecrire). asof : fait comme si les donnees s'arretaient a cette date."""
    asof = None if asof is None else pd.Timestamp(asof)
    cat = catalogue()
    df, n_zero = load_inputs(asof)
    lags = BankLags(df)
    out = df[["CERT", "REPDTE"]].copy()
    out["decision_date"] = df["REPDTE"] + pd.Timedelta(days=int(load_config()["decision_lag_days"]))

    # Variables de la banque, puis decalage du yaml (0 pour toutes aujourd'hui)
    bank = bank_features(df, lags)
    year = df["REPDTE"].dt.year.to_numpy()
    for name, v in bank.items():
        lag = int(cat[name]["lag"])
        if lag:
            if not np.issubdtype(np.asarray(v).dtype, np.floating):
                raise NotImplementedError(f"decalage > 0 non prevu pour la variable non numerique {name}")
            v = lags.take(v, lag)
        if cat[name].get("mask_before_first_year"):
            v = np.where(year < int(cat[name]["first_year"]), np.nan, v)
        out[name] = v

    # Macro
    fred_ids = NATIONAL_SERIES + [f"{s}UR" for s in states()] + [f"{s}STHPI" for s in states()]
    fred = load_fred(fred_ids, asof)
    q = df["REPDTE"].dt.to_period("Q")
    nat = national_quarterly(fred)
    nat = apply_macro_lags(nat, list(nat.columns))
    for c in nat.columns:
        out[c] = q.map(nat[c]).astype(float).to_numpy()
    st = state_quarterly(fred)
    st_cols = [c for c in st.columns if c != "STALP"]
    st_lagged = pd.concat([apply_macro_lags(g, st_cols).assign(STALP=s)
                           for s, g in st.groupby("STALP")])
    st_lagged.index.name = "quarter"
    st_lagged = st_lagged.reset_index()
    st_lagged["STALP"] = st_lagged["STALP"].astype("string")
    left = pd.DataFrame({"STALP": df["STALP"].astype("string").reset_index(drop=True),
                         "quarter": q.reset_index(drop=True)})
    joined = left.merge(st_lagged, on=["STALP", "quarter"], how="left", validate="many_to_one")
    for c in st_cols:
        out[c] = joined[c].to_numpy(float)

    # Ordre du catalogue, controles
    names = list(cat)
    missing = set(names) - set(out.columns)
    extra = set(out.columns) - set(names) - set(KEY_COLUMNS)
    if missing or extra:
        raise ValueError(f"Catalogue et code divergent : manquantes {missing}, en trop {extra}")
    out = out[KEY_COLUMNS + names]
    out["size_rank"] = out["size_rank"].astype("int64")
    num = out.select_dtypes("number")
    if np.isinf(num.to_numpy(float)).any():
        raise ValueError("Valeur infinie dans les variables")
    if return_info:
        return out, {"zero_rule_cells": n_zero}
    return out


def build(verbose: bool = True) -> pd.DataFrame:
    out, info = compute_features(return_info=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    rel = relations(out)
    plot_relations(rel)
    mismatches = write_report(out, rel, info)
    if verbose:
        print(f"{len(out):,} lignes x {len(out.columns) - len(KEY_COLUMNS)} variables -> {OUT_FILE}")
        print(f"Regle « tout un BKCLASS a 0 » : {info['zero_rule_cells']:,} cellules FDIC mises a NaN")
        for v, r in rel.items():
            print(f"  {v:16s} sens attendu : {'oui' if r['as_expected'] else 'NON'}")
        if mismatches:
            print("1re annee du yaml differente des donnees : " + ", ".join(mismatches))
        print(f"Rapport : {REPORT_FILE}\nGraphique : {FIGURE_FILE}")
    return out


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.features build`")
    return pd.read_parquet(OUT_FILE)


# ---------------------------------------------------------------------------
# Rapport et graphique (lisent target_total et eligible UNIQUEMENT pour l'analyse)
# ---------------------------------------------------------------------------
# variable -> (sens attendu, libelle). +1 : plus la variable est haute, plus de pertes ; -1 : l'inverse ;
# "top" : seul le decile le plus haut doit depasser le milieu (croissance du credit tres forte).
RELATIONS = {
    "npl_ratio": (+1, "prets non performants (% des prets)"),
    "provision_rate": (+1, "dotations aux provisions (% annualise)"),
    "nco_rate_4q": (+1, "pertes des 4 derniers trimestres (%)"),
    "loan_growth_yoy": ("top", "croissance du credit sur un an (%)"),
    "lev_ratio": (-1, "ratio de levier Tier 1 (%)"),
    "ur_change_yoy": (+1, "variation du chomage de l'Etat sur un an (points)"),
}
EXPECTED_LABEL = {+1: "attendu : croissant", -1: "attendu : decroissant",
                  "top": "attendu : hausse au decile le plus haut"}

# Commentaire redige le 13/11/2026 apres lecture de la figure (donnees FDIC jusqu'au 2026T2).
INTERPRETATION: list[str] = [
    "## Relations dans un sens inattendu, et explication (commentaire redige le 13/11/2026)",
    "- **ur_change_yoy en U** : le decile « forte baisse du chomage » (mediane -1,3 point) a des pertes "
    "au-dessus de la moyenne. 41 % de ses lignes datent de 1985-89 (Etats petroliers : chomage qui "
    "redescend d'un niveau tres eleve, pertes encore hautes) et 2008-13. Les pertes sont EN RETARD sur "
    "le chomage : apres le pic, le chomage baisse mais les prets deja fragilises continuent d'etre passes "
    "en perte. A niveau de chomage comparable (terciles de ur_level), une hausse donne bien plus de "
    "pertes qu'une baisse (tercile haut : 1,03 % contre 0,78 %). Le modele doit donc combiner ur_level "
    "et ur_change_yoy (ce que font les arbres) ; une variable seule, lue toutes periodes melangees, trompe.",
    "- **loan_growth_yoy** : conforme a la regle (le decile le plus haut remonte), mais l'effet dominant "
    "est a GAUCHE : les banques qui retrecissent (< -10 % sur un an, 7 % des lignes) ont 1,34 % de pertes "
    "contre 0,52 % pour une croissance > 40 %. Causalite inverse probable : une banque en difficulte "
    "reduit son bilan. L'effet « croissance excessive = pertes futures » joue plutot a 2-3 ans.",
    "- **lev_ratio** et **provision_rate** : petites remontees aux extremes (capital tres eleve = banques "
    "nouvelles ou recapitalisees ; provisions nulles = petites banques qui ne provisionnent qu'en fin "
    "d'annee). Saisonnalite a noter : provisions et resultat du T4 nettement differents des autres "
    "trimestres (mediane provision_rate 1985 : 0,38-0,50 % en T1-T3, 1,12 % en T4).",
    "- Limite generale : les series FRED sont les valeurs REVISEES d'aujourd'hui, pas celles publiees a "
    "l'epoque (PIB, chomage, taux de pertes Fed) ; leger avantage d'information a mentionner au prof.",
]


def eligible_frame(out: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_parquet(TARGETS_FILE, columns=["CERT", "REPDTE", "eligible", "target_total"])
    m = out.merge(t, on=["CERT", "REPDTE"], how="inner", validate="one_to_one")
    return m[m["eligible"]]


def relations(out: pd.DataFrame) -> dict:
    el = eligible_frame(out)
    res = {}
    for v, (sense, label) in RELATIONS.items():
        sub = el[[v, "target_total"]].dropna()
        dec = pd.qcut(sub[v].rank(method="first"), 10, labels=range(1, 11))
        g = sub.groupby(dec, observed=True)
        mean_t = g["target_total"].mean()
        med_v = g[v].median()
        rho = pd.Series(range(1, 11)).corr(pd.Series(mean_t.to_numpy()), method="spearman")
        if sense == "top":
            ok = mean_t.iloc[9] > mean_t.iloc[4:6].mean()
        else:
            ok = rho * sense > 0.5
        res[v] = {"mean_target": mean_t, "median_var": med_v, "rho": float(rho), "sense": sense,
                  "label": label, "as_expected": bool(ok), "n": len(sub),
                  "overall": float(sub["target_total"].mean())}
    return res


def decade(d: pd.Series) -> pd.Series:
    return ((d.dt.year // 10) * 10).astype(str) + "s"


def missing_table(out: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Tableau compact : variables au profil identique regroupees sur une ligne."""
    el = eligible_frame(out)
    cat = catalogue()
    dec = decade(el["REPDTE"])
    decs = sorted(dec.unique())
    rows: dict[tuple, list[str]] = {}
    mismatches = []
    year = el["REPDTE"].dt.year
    for v in cat:
        miss = el[v].isna().groupby(dec).mean().reindex(decs)
        prof = tuple(f"{m:.0%}" for m in miss)
        sig = (cat[v]["group"], int(cat[v]["lag"]), int(cat[v]["first_year"])) + prof
        rows.setdefault(sig, []).append(v)
        filled = el[v].notna().groupby(year).mean()
        fy = filled[filled > 0.5].index.min()
        if v != "cblr_flag" and (pd.isna(fy) or int(fy) != int(cat[v]["first_year"])):
            mismatches.append(f"{v} (yaml {cat[v]['first_year']}, donnees {fy})")
    lines = ["| variable(s) | groupe | decal. | 1re annee | " + " | ".join(decs) + " |",
             "|---|---|---|---|" + "---|" * len(decs)]
    for sig, vs in rows.items():
        lines.append(f"| {', '.join(vs)} | {sig[0]} | {sig[1]} | {sig[2]} | " + " | ".join(sig[3:]) + " |")
    return lines, mismatches


def growth_3y_sentence(out: pd.DataFrame) -> str:
    """Part de manquants de loan_growth_3y et cible moyenne aux deciles D1, D5, D10 (lignes eligibles)."""
    el = eligible_frame(out)
    miss = el["loan_growth_3y"].isna().mean()
    sub = el[["loan_growth_3y", "target_total"]].dropna()
    dec = pd.qcut(sub["loan_growth_3y"].rank(method="first"), 10, labels=range(1, 11))
    m = sub.groupby(dec, observed=True)["target_total"].mean()
    return (f"loan_growth_3y : {miss:.1%} de valeurs manquantes sur les lignes eligibles ; cible moyenne "
            f"par decile : D1 {m.iloc[0]:.2f} %, D5 {m.iloc[4]:.2f} %, D10 {m.iloc[9]:.2f} %.")


def write_report(out: pd.DataFrame, rel: dict, info: dict) -> list[str]:
    table, mismatches = missing_table(out)
    last = pd.Period(out["REPDTE"].max(), "Q")
    rel_lines = []
    for v, r in rel.items():
        m = r["mean_target"]
        rel_lines.append(f"| {v} | {EXPECTED_LABEL[r['sense']]} | {m.iloc[0]:.2f} | {m.iloc[4]:.2f} | "
                         f"{m.iloc[9]:.2f} | {r['rho']:+.2f} | {'oui' if r['as_expected'] else '**NON**'} |")
    lines = [
        f"# 3e : variables d'entree (panel 1985Q1-{last})",
        "Genere par `uv run python -m srt_ml.features build` (src/srt_ml/features.py). Catalogue complet "
        "(definitions, sources) : config/features.yaml. Table : data/processed/features.parquet, "
        f"{len(out):,} lignes (memes lignes que targets.parquet), {len(out.columns) - 3} variables.",
        "Date de decision = fin du trimestre + 60 jours ; decalage 0 = information du trimestre t "
        "(call report publie a 30-45 j, chomage a 3 semaines) ; decalage 1 = trimestre t-1. Valeurs "
        f"brutes, non plafonnees. Regle « tout un BKCLASS a 0 = non declare » : {info['zero_rule_cells']:,} "
        "cellules FDIC mises a NaN. Test de troncature (asof 1995 et 2010) dans tests/test_features.py.",
        "",
        "## Catalogue resume et part de valeurs manquantes par decennie (lignes eligibles)",
        *table,
        "Lecture : 1re annee = premiere annee ou la variable est renseignee pour la majorite des lignes.",
        "",
        "## Relation avec la cible (figure figures/3e_relations.png)",
        "Moyenne de target_total (%) par decile de la variable, lignes eligibles, toutes periodes melangees.",
        "| variable | sens attendu | D1 | D5 | D10 | rho de Spearman (deciles) | conforme |",
        "|---|---|---|---|---|---|---|",
        *rel_lines,
        "",
        growth_3y_sentence(out),
        "",
        *INTERPRETATION,
    ]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return mismatches


def plot_relations(rel: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface, blue, grid = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#d9d8d4"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), facecolor=surface)
    for ax, (v, r) in zip(axes.ravel(), rel.items()):
        ax.set_facecolor(surface)
        m = r["mean_target"]
        x = np.arange(1, 11)
        ax.axhline(r["overall"], color=muted, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.plot(x, m.to_numpy(), color=blue, lw=2, marker="o", ms=6, zorder=3,
                markeredgecolor=surface, markeredgewidth=1.5)
        ax.set_title(f"{v}\n{r['label']}", loc="left", color=ink, fontsize=10)
        verdict = "conforme" if r["as_expected"] else "NON conforme"
        ax.text(0.02, 0.96, f"{EXPECTED_LABEL[r['sense']]} ({verdict})", transform=ax.transAxes,
                va="top", fontsize=8.5, color=muted)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{val:.3g}" for val in r["median_var"].to_numpy()], fontsize=7.5,
                           rotation=45, color=muted)
        ax.tick_params(axis="y", colors=muted, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.grid(axis="y", color=grid, alpha=0.6, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("cible moyenne (% annualise)", color=muted, fontsize=9)
    for ax in axes[1, :]:
        ax.set_xlabel("decile de la variable (etiquette = mediane du decile)", color=muted, fontsize=8.5)
    fig.suptitle("Pertes des 4 trimestres suivants (moyenne de target_total) par decile de la variable ; "
                 "lignes eligibles 1985-2026 ; pointilles = moyenne generale",
                 x=0.01, ha="left", color=ink, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=130)
    plt.close(fig)


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "build"
    if cmd == "build":
        build()
    else:
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser build)")


if __name__ == "__main__":
    main(sys.argv)
