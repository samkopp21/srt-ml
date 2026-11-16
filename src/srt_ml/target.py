"""Brique 3, sous-etape 3d : la CIBLE (une ligne par CERT x REPDTE).

Commande :
    uv run python -m srt_ml.target build

Lit (sans les modifier) data/processed/nco_quarterly.parquet (3c), data/processed/bank_exits.parquet
(3b), le panel FDIC (BKCLASS, STALP, ASSET) et CPIAUCSL / USREC (FRED). Ecrit :
- data/processed/targets.parquet ;
- docs/target_3d.md (rapport court) et docs/figures/3d_cible_agregee.png.

Cible d'une ligne t (banque b, trimestre t) :
- trimestres futurs = t+1 a t+4, CONSECUTIFS dans la serie de la banque (arret au premier trou) ;
  eval_n_future = nombre de trimestres futurs disponibles (0 a 4) ;
- target_total = somme des nco_total(t+1..t+n) / moyenne des loans_total(t..t+n) x 4/n x 100
  (en %, annualise) ; NaN si n < MIN_FUTURE_QUARTERS ou si une perte manque dans la fenetre ;
  target_avg_loans = le denominateur (milliers de $) ;
- target_re / ci / con / other : meme calcul avec les pertes et encours de la famille (loans_other
  plancher a 0), seulement si, AU TRIMESTRE t, l'encours de la famille >= FAMILY_MIN_LOANS_2026
  (dollars de 2026) ET >= FAMILY_MIN_SHARE de la somme des encours des familles.

Exclusion thrift_pre1990 : BKCLASS SB / SL et au moins un trimestre de PERTES (t+1..t+n) avant 1990T1
(le trimestre t lui-meme ne compte pas).

Colonnes eval_* : regardent le FUTUR. Analyse et evaluation UNIQUEMENT, JAMAIS variables d'entree.
eligible, exclusion_reason, weight_quarter : metadonnees de selection, JAMAIS variables d'entree.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from srt_ml import data_fdic, data_fred
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres (a modifier ici seulement). Montants FDIC en milliers de $ : 10 M$ = 10 000.
# ---------------------------------------------------------------------------
HORIZON = 4                       # trimestres futurs regardes (t+1 a t+4)
MIN_FUTURE_QUARTERS = 2           # minimum de trimestres futurs pour calculer une cible
MICRO_BANK_MIN_LOANS_2026 = 10_000  # 10 M$ de 2026 : en dessous, ligne exclue (micro_bank)
FAMILY_MIN_LOANS_2026 = 1_000       # 1 M$ de 2026 : encours minimum d'une famille au trimestre t
FAMILY_MIN_SHARE = 0.02             # 2 % de la somme des encours des familles au trimestre t
CAP_LOW_PCT, CAP_HIGH_PCT = 0.1, 99.9  # plafonnement INDICATIF (centiles des lignes eligibles)
TOP_N = 100                         # top100 = size_rank <= TOP_N
CPI_MIN_MONTHS = 2                  # mois de CPI publies minimum pour deflater un trimestre (3f)
THRIFT_CLASSES = ["SB", "SI", "SL"]       # caisses d'epargne (indicateur thrift)
THRIFT_NO_LOSS_CLASSES = ["SB", "SL"]     # pertes non declarees avant THRIFT_FIRST_DATE (3a)
THRIFT_FIRST_DATE = pd.Timestamp("1990-01-01")

FAMILIES = ["re", "ci", "con", "other"]
EXCLUSION_ORDER = ["no_future", "thrift_pre1990", "missing_nco", "micro_bank"]

NCO_FILE = DATA_PROCESSED / "nco_quarterly.parquet"
EXITS_FILE = DATA_PROCESSED / "bank_exits.parquet"
OUT_FILE = DATA_PROCESSED / "targets.parquet"
REPORT_FILE = ROOT / "docs" / "target_3d.md"
FIGURE_FILE = ROOT / "docs" / "figures" / "3d_cible_agregee.png"

ID_COLUMNS = ["CERT", "REPDTE", "STALP", "BKCLASS", "ASSET", "size_rank", "top100", "thrift",
              "loans_other_neg", "eligible", "exclusion_reason", "weight_quarter"]
TARGET_COLUMNS = (["target_total"] + [f"target_{f}" for f in FAMILIES]
                  + ["target_avg_loans", "target_total_capped_indicative"])
EVAL_COLUMNS = ["eval_n_future", "eval_failure_within_4q", "eval_exit_within_4q",
                "eval_merger_in_window"]
COLUMNS = ID_COLUMNS + TARGET_COLUMNS + EVAL_COLUMNS


# ---------------------------------------------------------------------------
# Etapes
# ---------------------------------------------------------------------------
def load_inputs() -> pd.DataFrame:
    """nco_quarterly + BKCLASS, STALP, ASSET du panel FDIC, trie par CERT, REPDTE."""
    nco = pd.read_parquet(NCO_FILE)
    panel = data_fdic.load(["BKCLASS", "STALP", "ASSET"])
    df = nco.merge(panel, on=["CERT", "REPDTE"], how="left", validate="one_to_one")
    return df.sort_values(["CERT", "REPDTE"]).reset_index(drop=True)


def cpi_factor(dates: pd.Series) -> tuple[pd.Series, pd.Period]:
    """Facteur dollars courants -> dollars du trimestre de reference (dernier trimestre CPI complet,
    3 mois publies). CPI d'un trimestre = moyenne des mois publies, accepte des CPI_MIN_MONTHS mois
    sur 3 (decision 3f : octobre 2025 jamais publie, shutdown americain). Utilise aussi par features.py."""
    cpi = data_fred.load(["CPIAUCSL"], wide=True)["CPIAUCSL"].dropna()
    q = cpi.index.to_period("Q")
    g = cpi.groupby(q)
    n_months = g.count()
    cpi_q = g.mean()[n_months >= CPI_MIN_MONTHS]
    ref_q = n_months[n_months == 3].index.max()  # reference : toujours un trimestre complet
    factor = cpi_q.loc[ref_q] / cpi_q
    return dates.dt.to_period("Q").map(factor).astype(float), ref_q


def quarter_number(s: pd.Series) -> np.ndarray:
    """Numero de trimestre continu (annee x 4 + trimestre) : t+1 = numero + 1. Accepte dates ou Periods."""
    return (s.dt.year * 4 + s.dt.quarter).to_numpy(dtype=float)


def future_quarters(df: pd.DataFrame) -> tuple[pd.Series, dict[int, pd.Series]]:
    """eval_n_future et, pour k = 1..HORIZON, masque « la ligne k plus bas est le trimestre t+k de la
    meme banque ». Lignes triees et uniques : si la ligne k plus bas est t+k, les intermediaires
    existent tous (trimestres consecutifs). valid[k] implique valid[k-1], donc n = somme des valid."""
    qn = quarter_number(df["REPDTE"])
    cert = df["CERT"].to_numpy()
    valid = {}
    for k in range(1, HORIZON + 1):
        same = np.zeros(len(df), bool)
        same[:-k] = (cert[k:] == cert[:-k]) & (qn[k:] - qn[:-k] == k)
        valid[k] = pd.Series(same, index=df.index)
    for k in range(2, HORIZON + 1):  # securite : arret au premier trou
        valid[k] &= valid[k - 1]
    n = sum(v.astype(int) for v in valid.values())
    return n, valid


def window_ratio(nco: pd.Series, loans: pd.Series, n: pd.Series, valid: dict,
                 min_future: int = MIN_FUTURE_QUARTERS) -> tuple[pd.Series, pd.Series, pd.Series]:
    """(cible en % annualisee, denominateur, perte manquante dans la fenetre) pour une famille.
    min_future : minimum de trimestres futurs (defaut MIN_FUTURE_QUARTERS ; 1 = variante 5c)."""
    num = pd.Series(0.0, index=nco.index)
    loan_sum = loans.copy()
    nco_missing = pd.Series(False, index=nco.index)
    loans_missing = loans.isna()
    for k in range(1, HORIZON + 1):
        v = valid[k]
        nk, lk = nco.shift(-k), loans.shift(-k)
        num += np.where(v, nk.fillna(0.0), 0.0)
        loan_sum += np.where(v, lk.fillna(0.0), 0.0)
        nco_missing |= v & nk.isna()
        loans_missing |= v & lk.isna()
    nf = n.astype(float)
    avg = (loan_sum / (nf + 1)).where((n >= min_future) & ~loans_missing)
    ok = (n >= min_future) & ~nco_missing & (avg > 0)
    target = (num / avg * HORIZON / nf.where(nf > 0) * 100).where(ok)
    return target, avg, nco_missing


def exit_columns(df: pd.DataFrame, n: pd.Series, valid: dict) -> pd.DataFrame:
    """Colonnes eval_* de sortie et de fusion (regardent le futur)."""
    ex = pd.read_parquet(EXITS_FILE, columns=["CERT", "status", "exit_date", "last_q"])
    ex = ex[ex["status"].astype(str) != "active"].copy()
    # Trimestre de sortie effectif : celui de exit_date, mais jamais avant last_q + 1 (la banque
    # publie encore un rapport en last_q) ; sortie « other » sans date : last_q + 1.
    last_next = ex["last_q"].dt.to_period("Q") + 1
    exit_q = ex["exit_date"].dt.to_period("Q")
    eff = exit_q.where(exit_q.notna() & (exit_q > last_next), last_next)
    ex["exit_ord"] = quarter_number(eff)
    m = df[["CERT"]].merge(ex[["CERT", "status", "exit_ord"]], on="CERT", how="left")
    d = m["exit_ord"].to_numpy(dtype=float) - quarter_number(df["REPDTE"])
    within = (d >= 1) & (d <= HORIZON)
    status = m["status"].astype(object).to_numpy()
    out = pd.DataFrame(index=df.index)
    out["eval_failure_within_4q"] = within & (status == "failure")
    out["eval_exit_within_4q"] = pd.Series(np.where(within, status, None), index=df.index,
                                           dtype="string")
    merger = df["merger_quarter"].astype(bool)
    mw = pd.Series(False, index=df.index)
    for k in range(1, HORIZON + 1):
        mw |= valid[k] & merger.shift(-k, fill_value=False).astype(bool)
    out["eval_merger_in_window"] = mw
    return out


def compute(df: pd.DataFrame, min_future: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Table des cibles. min_future : minimum de trimestres futurs pour calculer une cible, applique a
    TOUTES les banques ; par defaut (None) MIN_FUTURE_QUARTERS = 2, c'est-a-dire targets.parquet.
    min_future=1 est la variante de robustesse « biais du survivant » de la brique 5c (fichier
    separe, ecrit par srt_ml.robustness ; `build` et targets.parquet ne changent pas)."""
    min_future = MIN_FUTURE_QUARTERS if min_future is None else int(min_future)
    factor, ref_q = cpi_factor(df["REPDTE"])
    n, valid = future_quarters(df)
    out = df[["CERT", "REPDTE", "STALP", "BKCLASS", "ASSET"]].copy()

    # Informations connues au trimestre t
    out["size_rank"] = df.groupby("REPDTE")["ASSET"].rank(ascending=False, method="min").astype(int)
    out["top100"] = out["size_rank"] <= TOP_N
    out["thrift"] = df["BKCLASS"].isin(THRIFT_CLASSES).fillna(False).astype(bool)
    out["loans_other_neg"] = (df["loans_other"] < 0).fillna(False).astype(bool)

    # Cible totale
    target_total, avg, nco_missing = window_ratio(df["nco_total"], df["loans_total"], n, valid, min_future)

    # Cibles par famille (loans_other plancher a 0)
    fam_loans = {f: df[f"loans_{f}"] for f in FAMILIES}
    fam_loans["other"] = fam_loans["other"].clip(lower=0)
    fam_sum = sum(fam_loans.values())
    fam_targets = {}
    for f in FAMILIES:
        big_enough = ((fam_loans[f] * factor >= FAMILY_MIN_LOANS_2026)
                      & (fam_loans[f] >= FAMILY_MIN_SHARE * fam_sum))
        tf, _, _ = window_ratio(df[f"nco_{f}"], fam_loans[f], n, valid, min_future)
        fam_targets[f] = tf.where(big_enough)

    # Eligibilite : premier motif rencontre
    loans_2026 = df["loans_total"] * factor
    micro = ~(loans_2026 >= MICRO_BANK_MIN_LOANS_2026)  # encours NaN compte comme micro
    # Cas residuel : pertes completes, banque assez grande en t, mais denominateur incalculable
    # (encours futur manquant) -> compte dans missing_nco pour que tout eligible ait une cible.
    residual = (n >= min_future) & ~nco_missing & ~micro & target_total.isna()
    reasons = {
        "no_future": n < min_future,
        # seuls comptent les trimestres de PERTES (t+1..t+n) : le premier, t+1, doit etre >= 1990T1
        "thrift_pre1990": (df["BKCLASS"].isin(THRIFT_NO_LOSS_CLASSES).fillna(False)
                           & (quarter_number(df["REPDTE"]) + 1
                              < THRIFT_FIRST_DATE.year * 4 + THRIFT_FIRST_DATE.quarter)),
        "missing_nco": nco_missing | residual,
        "micro_bank": micro,
    }
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for name in reversed(EXCLUSION_ORDER):  # le premier motif de la liste l'emporte
        reason = reason.mask(reasons[name], name)
    out["eligible"] = reason.isna()
    out["exclusion_reason"] = reason
    n_elig = out.groupby("REPDTE")["eligible"].transform("sum")
    out["weight_quarter"] = (1.0 / n_elig).where(out["eligible"])

    out["target_total"] = target_total
    for f in FAMILIES:
        out[f"target_{f}"] = fam_targets[f]
    out["target_avg_loans"] = avg
    lo, hi = np.percentile(target_total[out["eligible"]], [CAP_LOW_PCT, CAP_HIGH_PCT])
    out["target_total_capped_indicative"] = target_total.clip(lo, hi)

    out["eval_n_future"] = n.astype(int)
    out = pd.concat([out, exit_columns(df, n, valid)], axis=1)
    info = {"cpi_ref_quarter": str(ref_q), "cap_low": float(lo), "cap_high": float(hi),
            "marginal_missing_loans": int((residual & ~reasons["no_future"]
                                           & ~reasons["thrift_pre1990"]).sum())}
    return out[COLUMNS], info


def build(verbose: bool = True) -> pd.DataFrame:
    df = load_inputs()
    out, info = compute(df)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    plot_aggregate(out)
    write_report(out, info)
    if verbose:
        e = out["eligible"]
        print(f"{len(out):,} lignes -> {OUT_FILE}")
        print(f"Eligibles : {e.sum():,} lignes ({e.mean():.1%}), {out.loc[e, 'CERT'].nunique():,} banques")
        print(f"Dollars de {info['cpi_ref_quarter']} ; plafond indicatif "
              f"[{info['cap_low']:.2f} % ; {info['cap_high']:.2f} %]")
        print(f"Rapport : {REPORT_FILE}\nGraphique : {FIGURE_FILE}")
    return out


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.target build`")
    return pd.read_parquet(OUT_FILE)


# ---------------------------------------------------------------------------
# Rapport et graphique
# ---------------------------------------------------------------------------
def decade(d: pd.Series) -> pd.Series:
    y = d.dt.year
    return ((y // 10) * 10).astype(str) + "s"


PERIODS = [("1985-1992", 1985, 1992), ("1993-2007", 1993, 2007),
           ("2008-2012", 2008, 2012), ("2013-2026", 2013, 2026)]


def funnel(out: pd.DataFrame) -> list[str]:
    rows = [f"| depart | | {len(out):,} | {out['CERT'].nunique():,} |"]
    keep = pd.Series(True, index=out.index)
    for r in EXCLUSION_ORDER:
        hit = out["exclusion_reason"] == r
        keep &= ~hit.fillna(False)
        rows.append(f"| - {r} | {int(hit.sum()):,} | {int(keep.sum()):,} | "
                    f"{out.loc[keep, 'CERT'].nunique():,} |")
    return ["| etape | lignes retirees | lignes restantes | banques restantes |",
            "|---|---|---|---|"] + rows


def write_report(out: pd.DataFrame, info: dict) -> None:
    el = out[out["eligible"]]
    dec_all = decade(out["REPDTE"])
    dec_el = decade(el["REPDTE"])
    share_dec = out["eligible"].groupby(dec_all).mean()
    t = el["target_total"]
    pct = [1, 5, 25, 50, 75, 95, 99, 99.9]
    qs = np.percentile(t, pct)
    fam = pd.DataFrame({f: el[f"target_{f}"].notna().groupby(dec_el).mean() for f in FAMILIES})
    fail = [(lab, int(el.loc[el["REPDTE"].dt.year.between(a, b), "eval_failure_within_4q"].sum()))
            for lab, a, b in PERIODS]
    last = out["REPDTE"].max()
    lines = [
        f"# 3d : la cible (pertes nettes des 4 trimestres suivants, panel 1985Q1-{pd.Period(last, 'Q')})",
        "Genere par `uv run python -m srt_ml.target build` (src/srt_ml/target.py). Table : "
        "data/processed/targets.parquet, une ligne par CERT x REPDTE.",
        f"Cible = pertes t+1..t+n / encours moyen t..t+n x 4/n x 100, n >= {MIN_FUTURE_QUARTERS} trimestres "
        f"consecutifs. Dollars de {info['cpi_ref_quarter']} (dernier trimestre CPI complet).",
        "",
        "## Entonnoir (premier motif rencontre ; aucune ligne supprimee de la table)",
        *funnel(out),
        f"Eligibles : {len(el):,} lignes ({len(el) / len(out):.1%}). « missing_nco » inclut "
        f"{info['marginal_missing_loans']} lignes ou c'est un encours futur (et non une perte) qui manque. "
        "Les banques sans prets (encours 0) a pertes completes sont comptees en micro_bank.",
        "",
        "## Part de lignes eligibles par decennie",
        "| " + " | ".join(share_dec.index) + " |",
        "|" + "---|" * len(share_dec),
        "| " + " | ".join(f"{v:.1%}" for v in share_dec) + " |",
        "",
        "## Distribution de target_total sur les eligibles (% annualise)",
        "| " + " | ".join(f"p{p:g}" for p in pct) + " | % < 0 | % = 0 |",
        "|" + "---|" * (len(pct) + 2),
        "| " + " | ".join(f"{q:.2f}" for q in qs) + f" | {(t < 0).mean():.1%} | {(t == 0).mean():.1%} |",
        f"Plafond indicatif (p{CAP_LOW_PCT:g} / p{CAP_HIGH_PCT:g}, global) : [{info['cap_low']:.2f} ; "
        f"{info['cap_high']:.2f}]. A recalculer a la brique 5 sur la seule periode d'entrainement.",
        "",
        "## Part des lignes eligibles avec une cible par famille",
        f"Famille retenue si encours au trimestre t >= {FAMILY_MIN_LOANS_2026 / 1000:g} M$ de 2026 et "
        f">= {FAMILY_MIN_SHARE:.0%} des encours des familles.",
        "| decennie | " + " | ".join(FAMILIES) + " |",
        "|---|" + "---|" * len(FAMILIES),
        *[f"| {d} | " + " | ".join(f"{fam.loc[d, f]:.1%}" for f in FAMILIES) + " |" for d in fam.index],
        "",
        "## Lignes eligibles avec faillite dans les 4 trimestres (eval_failure_within_4q)",
        "| " + " | ".join(lab for lab, _ in fail) + " |",
        "|" + "---|" * len(fail),
        "| " + " | ".join(f"{v:,}" for _, v in fail) + " |",
        "Pour ces banques la cible est un MINIMUM : les pertes absorbees par la FDIC apres la saisie "
        "ne sont pas declarees. Beaucoup de lignes pre-faillite sont exclues (no_future : moins de 2 "
        "trimestres de futur) : la variante « minimum 1 trimestre pour toutes les banques » et le test "
        "avec le cout des faillites seront faits en robustesse a la brique 5.",
        "",
        "Figure : figures/3d_cible_agregee.png (cible agregee en dollars vs moyenne simple, par trimestre t).",
    ]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_aggregate(out: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    el = out[out["eligible"]].copy()
    el["w_loss"] = el["target_total"] * el["target_avg_loans"]
    g = el.groupby("REPDTE")
    dollar = g["w_loss"].sum() / g["target_avg_loans"].sum()
    simple = g["target_total"].mean()
    rec = data_fred.load(["USREC"], wide=True)["USREC"].dropna()
    rec = rec[rec.index >= dollar.index.min() - pd.Timedelta(days=92)]

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=surface)
    ax.set_facecolor(surface)
    on = rec > 0
    starts = rec.index[on & ~on.shift(1, fill_value=False)]
    ends = rec.index[on & ~on.shift(-1, fill_value=False)]
    for s, e in zip(starts, ends):
        ax.axvspan(s, e + pd.offsets.MonthEnd(1), color="#d9d8d4", alpha=0.6, lw=0, zorder=0)
    ax.plot(dollar.index, dollar.values, color="#2a78d6", lw=2, label="Agregee en dollars (pertes / encours)")
    ax.plot(simple.index, simple.values, color="#eb6834", lw=2, ls="--",
            label="Moyenne simple des banques eligibles")
    ax.text(dollar.index[-1], dollar.iloc[-1], "  dollars", color=muted, va="center", fontsize=9)
    ax.text(simple.index[-1], simple.iloc[-1], "  moyenne simple", color=muted, va="center", fontsize=9)
    ax.set_title("Cible : pertes nettes des 4 trimestres suivants (% annualise), par trimestre t "
                 "de decision ; recessions NBER en gris", loc="left", color=ink, fontsize=10.5)
    ax.set_ylabel("% des encours, annualise", color=muted)
    ax.tick_params(colors=muted)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlim(dollar.index.min(), dollar.index.max() + pd.Timedelta(days=900))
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
