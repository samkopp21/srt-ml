"""Brique 3, sous-etape 3c : pertes nettes trimestrielles par type de pret (une ligne par CERT x REPDTE).

Commande :
    uv run python -m srt_ml.nco build

Lit (sans les modifier) le panel FDIC data/raw/fdic/financials/*.parquet et
data/processed/bank_exits.parquet (3b). Ecrit :
- data/processed/nco_quarterly.parquet (la table) ;
- docs/nco_3c.md (rapport court) et docs/figures/3c_pertes_par_famille.png.

Colonnes (montants en milliers de $) :
- pertes nettes du trimestre : nco_total, nco_re, nco_ci, nco_con, nco_other (= total - les trois) ;
- sous-types (toujours calcules par difference de cumuls) : nco_re_res, nco_re_cre, nco_re_cons,
  nco_re_multi, nco_re_farm, nco_cards, nco_auto ;
- encours de fin de trimestre : loans_total, loans_re, loans_ci, loans_con, loans_other ;
- indicateurs : derived (au moins une des 4 pertes principales calculee par difference de cumuls
  faute de version trimestrielle FDIC), prev_missing (T2-T4 dont le trimestre precedent manque
  pour la banque), merger_quarter (la banque a repris une autre banque ce trimestre).

Regles :
1. Champ en cumul annuel (YTD) : T1 = cumul du T1 ; T2-T4 = cumul(t) - cumul(t-1) de la meme annee ;
   trimestre precedent absent -> valeur manquante (prev_missing = True).
2. Version trimestrielle FDIC (NTLNLSQ, NTREQ, NTCIQ, NTCONQ) utilisee quand elle existe ; sinon la
   version calculee. Taux d'accord des deux (ecart <= 1 millier de $) donne par agreement().
3. Valeurs negatives (recuperations) conservees.
4. Decisions 3a : pertes manquantes pour BKCLASS SB et SL avant 1990 ; un champ de pertes egal a 0
   pour toutes les banques d'un BKCLASS sur un trimestre = non declare (manquant), si le groupe
   compte au moins MIN_GROUP_SIZE banques (en dessous, des zeros partout peuvent etre reels).
5. Trimestres de fusion : seulement signales (merger_quarter), valeurs non modifiees.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from srt_ml import data_fdic
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres (a modifier ici seulement)
# ---------------------------------------------------------------------------
# Pertes principales : colonne de sortie -> (champ cumul annuel, champ trimestriel FDIC)
NCO_MAIN = {
    "nco_total": ("NTLNLS", "NTLNLSQ"),
    "nco_re": ("NTRE", "NTREQ"),
    "nco_ci": ("NTCI", "NTCIQ"),
    "nco_con": ("NTCON", "NTCONQ"),
}
# Sous-types : colonne de sortie -> champ cumul annuel (pas de version trimestrielle FDIC)
NCO_SUB = {
    "nco_re_res": "NTRERES",     # immobilier residentiel (1-4 logements)
    "nco_re_cre": "NTRENRES",    # immobilier commercial non residentiel
    "nco_re_cons": "NTRECONS",   # construction et terrains
    "nco_re_multi": "NTREMULT",  # multifamilial
    "nco_re_farm": "NTREAG",     # terres agricoles
    "nco_cards": "NTCRCD",       # cartes de credit (incluses dans nco_con)
    "nco_auto": "NTAUTO",        # credit auto (inclus dans nco_con)
}
# Premiere annee ou le champ existe dans les call reports (constate en 3a / 3c) ; avant : manquant.
# Sous-types immobiliers : 1990 pour ~17 % des banques (caisses d'epargne), 1991 pour toutes.
FIELD_FIRST_YEAR = {
    "NTRERES": 1990, "NTRENRES": 1990, "NTRECONS": 1990, "NTREMULT": 1990,
    "NTREAG": 1991, "NTCRCD": 1985, "NTAUTO": 2011,
}
# Encours : colonne de sortie -> champ (stocks de fin de trimestre)
LOANS = {"loans_total": "LNLSGR", "loans_re": "LNRE", "loans_ci": "LNCI", "loans_con": "LNCON"}

# Trimestres ou la difference des cumuls est fausse : en 1985 T2, la FDIC a recopie le cumul du T3
# dans celui du T2 pour ~65 % des banques (ex. CERT 8 : NTLNLS = 513 en T2 et en T3, alors que
# NTLNLSQ = 68 + 65 + 380 = 513). Les champs trimestriels FDIC sont justes ; les valeurs calculees
# par difference du T2 et du T3 1985 sont mises en manquant (le T4 1985 reste juste).
YTD_UNRELIABLE_QUARTERS = ["1985-06-30", "1985-09-30"]

THRIFT_NO_LOSSES_CLASSES = ["SB", "SL"]  # pertes non declarees avant THRIFT_FIRST_YEAR
THRIFT_FIRST_YEAR = 1990
MIN_GROUP_SIZE = 30   # taille minimale d'un BKCLASS x trimestre pour la regle "tout a 0 = non declare"
AGREE_TOL = 1.0       # ecart tolere (milliers de $) entre version FDIC et version calculee

OUT_FILE = DATA_PROCESSED / "nco_quarterly.parquet"
EXITS_FILE = DATA_PROCESSED / "bank_exits.parquet"
REPORT_FILE = ROOT / "docs" / "nco_3c.md"
FIGURE_FILE = ROOT / "docs" / "figures" / "3c_pertes_par_famille.png"

LOSS_FIELDS = [f for pair in NCO_MAIN.values() for f in pair] + list(NCO_SUB.values())
COLUMNS = (["CERT", "REPDTE"] + list(NCO_MAIN) + ["nco_other"] + list(NCO_SUB)
           + list(LOANS) + ["loans_other", "derived", "prev_missing", "merger_quarter"])


# ---------------------------------------------------------------------------
# Etapes
# ---------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    cols = ["BKCLASS"] + LOSS_FIELDS + list(LOANS.values())
    df = data_fdic.load(cols)
    return df.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)


def clean_loss_fields(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Applique les decisions de 3a aux champs de pertes bruts. Renvoie (df, nb de cellules mises a NaN)."""
    df = df.copy()
    counts: dict[str, int] = {}
    # a. caisses d'epargne SB / SL avant 1990
    thrift = df["BKCLASS"].isin(THRIFT_NO_LOSSES_CLASSES) & (df["REPDTE"].dt.year < THRIFT_FIRST_YEAR)
    counts["thrift_rows"] = int(thrift.sum())
    df.loc[thrift, LOSS_FIELDS] = np.nan
    # b. champ inexistant avant sa premiere annee
    for f, y in FIELD_FIRST_YEAR.items():
        df.loc[df["REPDTE"].dt.year < y, f] = np.nan
    # c. tout a 0 dans un BKCLASS x trimestre = non declare
    g = df.groupby(["REPDTE", "BKCLASS"])
    size = g["CERT"].transform("size")
    zero_cells = 0
    for f in LOSS_FIELDS:
        n_obs = g[f].transform("count")
        max_abs = df[f].abs().groupby([df["REPDTE"], df["BKCLASS"]]).transform("max")
        mask = (size >= MIN_GROUP_SIZE) & (n_obs > 0) & (max_abs == 0)
        zero_cells += int(df[f].notna()[mask].sum())
        df.loc[mask, f] = np.nan
    counts["zero_group_cells"] = zero_cells
    return df, counts


def previous_quarter_info(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(is_q1, has_prev) : T1 ? la ligne precedente de la banque est-elle le trimestre juste avant ?
    df doit etre trie par CERT, REPDTE."""
    q = df["REPDTE"].dt.to_period("Q")
    prev_q = q.shift(1)
    same_bank = df["CERT"].eq(df["CERT"].shift(1)).fillna(False).astype(bool)
    has_prev = same_bank & (prev_q == (q - 1)).fillna(False).astype(bool)
    is_q1 = df["REPDTE"].dt.month == 3
    return is_q1, has_prev


def quarter_from_ytd(df: pd.DataFrame, ytd: str, is_q1: pd.Series, has_prev: pd.Series,
                     mask_unreliable: bool = True) -> pd.Series:
    """Perte du trimestre a partir d'un cumul annuel (df trie par CERT, REPDTE)."""
    diff = df[ytd] - df[ytd].shift(1)
    s = pd.Series(np.where(is_q1, df[ytd], np.where(has_prev, diff, np.nan)), index=df.index)
    if mask_unreliable:
        s[df["REPDTE"].isin(pd.to_datetime(YTD_UNRELIABLE_QUARTERS))] = np.nan
    return s


def merger_flags(df: pd.DataFrame) -> pd.Series:
    """True si la banque a repris une autre banque (fusion ou reprise de banque en faillite) ce trimestre."""
    ex = pd.read_parquet(EXITS_FILE, columns=["acq_cert", "exit_date"]).dropna()
    ex = pd.DataFrame({"CERT": ex["acq_cert"].astype("Int64"),
                       "REPDTE": ex["exit_date"].dt.to_period("Q").dt.end_time.dt.normalize()})
    keys = pd.MultiIndex.from_frame(ex.drop_duplicates())
    idx = pd.MultiIndex.from_arrays([df["CERT"], df["REPDTE"].astype("datetime64[ns]")])
    keys = pd.MultiIndex.from_arrays([keys.get_level_values(0),
                                      keys.get_level_values(1).astype("datetime64[ns]")])
    return pd.Series(idx.isin(keys), index=df.index)


def compute(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """df = panel nettoye trie. Renvoie (table de sortie, taux d'accord FDIC vs calcule par famille)."""
    is_q1, has_prev = previous_quarter_info(df)
    merger = merger_flags(df)
    out = df[["CERT", "REPDTE"]].copy()
    agree: dict[str, dict] = {}
    used_derived = pd.Series(False, index=df.index)
    for col, (ytd, qf) in NCO_MAIN.items():
        calc = quarter_from_ytd(df, ytd, is_q1, has_prev)
        both = df[qf].notna() & calc.notna()
        ok = ((df[qf] - calc).abs() <= AGREE_TOL) & both
        calc_all = quarter_from_ytd(df, ytd, is_q1, has_prev, mask_unreliable=False)
        both_all = df[qf].notna() & calc_all.notna()
        ok_all = ((df[qf] - calc_all).abs() <= AGREE_TOL) & both_all
        agree[col] = {"fdic_field": qf, "n_compared": int(both.sum()),
                      "agreement": float(ok.sum() / both.sum()) if both.any() else float("nan"),
                      "agreement_incl_1985": float(ok_all.sum() / both_all.sum()),
                      "disagree_merger_share": float(merger[both & ~ok].mean()),
                      "n_filled_from_ytd": int((df[qf].isna() & calc.notna()).sum())}
        fill = df[qf].isna() & calc.notna()
        used_derived |= fill
        out[col] = df[qf].where(df[qf].notna(), calc)
    out["nco_other"] = out["nco_total"] - (out["nco_re"] + out["nco_ci"] + out["nco_con"])
    for col, ytd in NCO_SUB.items():
        out[col] = quarter_from_ytd(df, ytd, is_q1, has_prev)
    for col, f in LOANS.items():
        out[col] = df[f]
    out["loans_other"] = out["loans_total"] - (out["loans_re"] + out["loans_ci"] + out["loans_con"])
    out["derived"] = used_derived.to_numpy()
    out["prev_missing"] = (~is_q1 & ~has_prev).to_numpy()
    out["merger_quarter"] = merger.to_numpy()
    return out[COLUMNS], agree


def agreement() -> dict:
    """Recalcule le taux d'accord version trimestrielle FDIC vs version calculee (utilise par les tests)."""
    df, _ = clean_loss_fields(load_panel())
    return compute(df)[1]


def build(verbose: bool = True) -> pd.DataFrame:
    raw = load_panel()
    df, clean_counts = clean_loss_fields(raw)
    out, agree = compute(df)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    plot_losses_by_family(out)
    write_report(out, agree, clean_counts)
    if verbose:
        print(f"{len(out):,} lignes -> {OUT_FILE}")
        print("Accord FDIC vs calcule : " + ", ".join(
            f"{v['fdic_field']} {v['agreement']:.2%}" for v in agree.values()))
        print(f"Rapport : {REPORT_FILE}\nGraphique : {FIGURE_FILE}")
    return out


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.nco build`")
    return pd.read_parquet(OUT_FILE)


# ---------------------------------------------------------------------------
# Rapport et graphique
# ---------------------------------------------------------------------------
FAMILIES = ["nco_re", "nco_ci", "nco_con", "nco_other"]
FAMILY_LABELS = {"nco_re": "Immobilier", "nco_ci": "Entreprises (C&I)",
                 "nco_con": "Consommation", "nco_other": "Autres"}
FAMILY_COLORS = {"nco_re": "#2a78d6", "nco_ci": "#eb6834", "nco_con": "#1baf7a", "nco_other": "#eda100"}


def yearly_by_family(out: pd.DataFrame) -> pd.DataFrame:
    """Somme nationale par annee (lignes ou les 4 familles sont renseignees), en milliers de $."""
    full = out.dropna(subset=["nco_total"] + FAMILIES)
    return full.groupby(full["REPDTE"].dt.year)[["nco_total"] + FAMILIES].sum()


def first_year_over_half(out: pd.DataFrame) -> pd.DataFrame:
    year = out["REPDTE"].dt.year
    rows = []
    for col, field in NCO_SUB.items():
        filled = out[col].notna().groupby(year).mean()
        nonzero = (out[col].fillna(0) != 0).groupby(year).mean()
        fy = filled[filled > 0.5].index.min()
        fz = nonzero[nonzero > 0.5].index.min()
        rows.append({"col": col, "field": field,
                     "first_filled": "jamais" if pd.isna(fy) else int(fy),
                     "first_nonzero": "jamais" if pd.isna(fz) else int(fz),
                     "filled_last": filled.iloc[-1], "nonzero_last": nonzero.iloc[-1]})
    return pd.DataFrame(rows)


def write_report(out: pd.DataFrame, agree: dict, clean_counts: dict) -> None:
    n = len(out)
    yr = yearly_by_family(out)
    other_share = yr["nco_other"] / yr["nco_total"]
    big = other_share[other_share.abs() > 0.05]
    fy = first_year_over_half(out)
    last_q = out["REPDTE"].max().date()
    lines = [
        f"# 3c : pertes trimestrielles par type de pret (panel 1985Q1-{pd.Period(last_q, 'Q')})",
        "Genere par `uv run python -m srt_ml.nco build` (src/srt_ml/nco.py). Table : "
        "data/processed/nco_quarterly.parquet. Montants en milliers de $.",
        "",
        "## Volume et nettoyage",
        f"- {n:,} lignes (CERT x REPDTE, sans doublon), {out['CERT'].nunique():,} banques.",
        f"- Caisses d'epargne SB/SL avant 1990 : {clean_counts['thrift_rows']:,} lignes, pertes mises en manquant.",
        f"- Regle « 0 pour tout un BKCLASS sur un trimestre » (groupes >= {MIN_GROUP_SIZE} banques) : "
        f"{clean_counts['zero_group_cells']:,} cellules brutes mises en manquant (tous champs de pertes).",
        f"- nco_total renseigne : {out['nco_total'].notna().mean():.1%} des lignes ; "
        f"4 familles toutes renseignees : {out[FAMILIES].notna().all(axis=1).mean():.1%}.",
        f"- prev_missing : {out['prev_missing'].mean():.2%} des lignes ; merger_quarter : "
        f"{out['merger_quarter'].mean():.2%} ({int(out['merger_quarter'].sum()):,} lignes) ; "
        f"derived : {out['derived'].mean():.2%}.",
        f"- loans_other < 0 : {(out['loans_other'] < 0).mean():.1%} des lignes (< -1 % de loans_total : "
        f"{(out['loans_other'] < -0.01 * out['loans_total']).mean():.1%}), surtout avant 1997 : "
        "LNLSGR est net des produits non encaisses, pas les sous-totaux. Laisse tel quel.",
        "",
        "## Accord version trimestrielle FDIC vs difference des cumuls (ecart <= 1 millier de $)",
        "Hors 1985 T2-T3 : la FDIC a recopie le cumul du T3 1985 dans celui du T2 pour ~65 % des banques "
        "(differences fausses, mises en manquant ; champs trimestriels FDIC justes et utilises).",
        "| famille | champ FDIC | lignes comparees | accord | accord avec 1985 T2-T3 | "
        "desaccords en trimestre de fusion | lignes completees par les cumuls |",
        "|---|---|---|---|---|---|---|",
    ]
    for col, v in agree.items():
        lines.append(f"| {col} | {v['fdic_field']} | {v['n_compared']:,} | {v['agreement']:.2%} | "
                     f"{v['agreement_incl_1985']:.2%} | {v['disagree_merger_share']:.0%} | "
                     f"{v['n_filled_from_ytd']:,} |")
    lines += [
        "",
        "## Part des « autres » dans les pertes nationales (somme autres / somme total)",
        f"Mediane sur 1985-{yr.index.max()} : {other_share.median():.1%}. Annees au-dela de 5 % en valeur "
        "absolue : " + ", ".join(f"{y} ({s:.1%})" for y, s in big.items()) + ".",
        "Comparaison 3a (cumuls T4, banques non filtrees) : environ 5 %, jusqu'a 28 % en 1987-91.",
        "",
        "## Sous-types : premiere annee renseignee pour plus de 50 % des lignes",
        f"« renseigne » = valeur non manquante ; « non nul » = valeur differente de 0. Derniere colonne : {last_q.year}.",
        "| colonne | champ | 1re annee renseigne > 50 % | 1re annee non nul > 50 % | renseigne / non nul (dernier) |",
        "|---|---|---|---|---|",
    ]
    for _, r in fy.iterrows():
        lines.append(f"| {r['col']} | {r['field']} | {r['first_filled']} | {r['first_nonzero']} | "
                     f"{r['filled_last']:.0%} / {r['nonzero_last']:.0%} |")
    lines += ["NTCRCD existe des 1985, mais 1985 T2-T3 sont mis en manquant (cumuls faux), d'ou 1986.",
              "", "Figure : figures/3c_pertes_par_famille.png (pertes nationales par famille, Md$, empilees)."]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_losses_by_family(out: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yr = yearly_by_family(out)[FAMILIES] / 1e6  # milliers de $ -> milliards de $
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    pos = np.zeros(len(yr))
    neg = np.zeros(len(yr))
    for c in FAMILIES:
        v = yr[c].to_numpy()
        base = np.where(v >= 0, pos, neg)
        ax.bar(yr.index, v, bottom=base, color=FAMILY_COLORS[c], label=FAMILY_LABELS[c],
               width=0.8, edgecolor="#fcfcfb", linewidth=1)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    ax.axhline(0, color="#52514e", linewidth=0.8)
    last = out["REPDTE"].max()
    ax.set_title("Pertes nettes sur prets des banques americaines par famille (Md$, "
                 f"somme des trimestres ; {last.year} partiel)", loc="left", color="#0b0b0b")
    ax.set_ylabel("milliards de $", color="#52514e")
    ax.tick_params(colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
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
