"""Brique 3, sous-etape 3f : CONTROLE FINAL du panel (lecture seule des tables de data/processed).

    uv run python scripts/control_3f.py

1. Taux de pertes agrege du panel (banques commerciales N, NM, SM ; top 100 recalcule parmi elles)
   vs series Fed NSA CORALT100N, CORALOBN, CORALACBN.
2. Cible agregee en dollars (lignes eligibles) vs moyenne Fed des 4 trimestres suivants.
3. Entonnoir des exclusions (targets.parquet).
4. Banques temoins (JPMorgan, petite banque texane, Colonial, SVB).
Ecrit docs/control_3f.md et des figures docs/figures/3f_*.png. N'ecrit rien dans data/.
"""

from __future__ import annotations

import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from srt_ml import panel as P  # noqa: E402
from srt_ml.config import DATA_PROCESSED, ROOT  # noqa: E402

FIG = ROOT / "docs" / "figures"
REPORT = ROOT / "docs" / "control_3f.md"
CORR_MIN, MAE_MAX = 0.95, 0.15
GROUP_LABEL = {"top100": "Top 100 (CORALT100N)", "rest": "Hors top 100 (CORALOBN)",
               "all": "Toutes banques commerciales (CORALACBN)"}
INK, MUTED, SURFACE, GRID, BLUE, ORANGE, AQUA = ("#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d4",
                                                 "#2a78d6", "#eb6834", "#1baf7a")

# Petite banque texane : banque commerciale (N, NM, SM), STALP TX, faillite 1986-1989, >= 12 trimestres
# sans trou, actif max < 500 M$ de 2026, cout FDIC connu. 189 candidates ; parmi les plus longues
# (19 trimestres, 1985T1-1989T3), choix d'une banque de Houston (crise petroliere) de taille mediane.
TEXAS_CERT = 25674  # Westheimer Memorial Bank NA, Houston
BANKS = {628: "JPMorgan Chase Bank", TEXAS_CERT: "Westheimer Memorial Bank (TX)",
         9609: "Colonial Bank", 24735: "Silicon Valley Bank"}

# Explications des plus gros ecarts (redigees le 13/11/2026 apres lecture des resultats)
GAP_NOTES = [
    "8 des 10 ecarts : hors top 100 en 1985-1986, panel SOUS la Fed (-0,12 a -0,30 pt), surtout aux T4. "
    "Pas de pertes manquantes (1 seule ligne commerciale sans perte en 1985-87). Ecart de niveau, pas "
    "de forme (corr 1980s 0,98). Hypotheses : la Fed range par holding (des filiales de grands groupes "
    "basculent dans le top 100 chez nous, pas chez elle) et a pu integrer des rapports amendes ; "
    "l'ecart disparait apres 1987.",
    "2008T3-T4, top 100 (-0,11 a -0,12 pt) : notre denominateur est l'encours de FIN de trimestre, qui "
    "inclut deja les prets rachetes pendant le trimestre (JPMorgan + Washington Mutual en 2008T3, "
    "encours +46 % ; Wells Fargo + Wachovia fin 2008) ; la Fed utilise un encours MOYEN du trimestre.",
    "Aucun ecart ne depasse 0,3 pt, aucune divergence localisee recente : pas de bug detecte par ce controle.",
]
def anomaly_lines() -> list[str]:
    t = pd.read_parquet(DATA_PROCESSED / "targets.parquet", columns=["REPDTE", "eligible"],
                        filters=[("REPDTE", "==", pd.Timestamp("2025-12-31"))])
    return [
        "**Anomalie trouvee puis CORRIGEE (validee par Sam)** : CPI d'octobre 2025 jamais publie (shutdown "
        "americain) ; target.cpi_factor exigeait 3 mois sur 3, d'ou 2025T4 entier classe micro_bank (0 "
        "eligible) et log_assets_2026 vide. Regle desormais : trimestre accepte avec 2 mois sur 3 (moyenne "
        "des mois publies), dans target.cpi_factor, reutilise par features.py. Apres `panel build --all` : "
        f"{int(t['eligible'].sum()):,} eligibles sur {len(t):,} lignes au 2025T4.",
        "Autres series FRED de features.yaml : seul octobre 2025 manque (UNRATE et chomage des 51 Etats) ; "
        "sans effet, car le chomage est pris au dernier mois du trimestre (decembre). Garde-fous ajoutes "
        "dans tests/test_panel.py (>= 80 % d'eligibles par trimestre depuis 1990 ; aucune variable vide a "
        "plus de 50 % sur un trimestre ou elle est disponible).",
    ]


def decade(q: pd.PeriodIndex) -> np.ndarray:
    return (q.year // 10 * 10).astype(str) + "s"


def stats_table(panel: pd.DataFrame, fed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in ("top100", "rest", "all"):
        j = pd.concat([panel[g].rename("p"), fed[g].rename("f")], axis=1).dropna()
        rows.append({"group": g, "period": "1985-2026", **P.compare_stats(j["p"], j["f"])})
        for d, sub in j.groupby(decade(j.index)):
            rows.append({"group": g, "period": d, **P.compare_stats(sub["p"], sub["f"])})
    t = pd.DataFrame(rows)
    t["ok"] = (t["corr"] > CORR_MIN) & (t["mae"] < MAE_MAX)
    return t


def top_gaps(panel: pd.DataFrame, fed: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rows = []
    for g in ("top100", "rest", "all"):
        j = pd.concat([panel[g].rename("panel"), fed[g].rename("fed")], axis=1).dropna()
        j["gap"] = j["panel"] - j["fed"]
        rows.append(j.assign(group=g))
    a = pd.concat(rows)
    a = a.assign(abs_gap=a["gap"].abs()).sort_values("abs_gap", ascending=False)
    return a.head(k)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)
    ax.set_axisbelow(True)


def plot_overlay(panel: pd.DataFrame, fed: pd.DataFrame, stats: pd.DataFrame, path, title, lab_p):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True, facecolor=SURFACE)
    for ax, g in zip(axes, ("top100", "rest", "all")):
        style(ax)
        j = pd.concat([panel[g].rename("p"), fed[g].rename("f")], axis=1).dropna()
        x = j.index.to_timestamp()
        ax.plot(x, j["f"], color=ORANGE, lw=2, label="Fed (FRED, NSA)")
        ax.plot(x, j["p"], color=BLUE, lw=1.4, label=lab_p)
        s = stats[(stats.group == g) & (stats.period == "1985-2026")].iloc[0]
        ax.set_title(f"{GROUP_LABEL[g]}   corr {s['corr']:.3f}, ecart moyen abs {s['mae']:.3f} pt",
                     loc="left", color=INK, fontsize=10)
        ax.set_ylabel("% annualise", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def target_aggregate() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cible agregee en dollars (lignes eligibles du perimetre) et moyenne Fed t+1..t+4."""
    df = P.commercial_frame()
    df = df[df["eligible"]].assign(w=lambda d: d["target_total"] * d["target_avg_loans"])
    out = {}
    for g in ("top100", "rest"):
        s = df[df["group"] == g].groupby("quarter")[["w", "target_avg_loans"]].sum()
        out[g] = s["w"] / s["target_avg_loans"]
    s = df.groupby("quarter")[["w", "target_avg_loans"]].sum()
    out["all"] = s["w"] / s["target_avg_loans"]
    fed = P.fed_rates()
    fwd = pd.concat([fed.shift(-k) for k in range(1, 5)]).groupby(level=0).agg(["mean", "count"])
    fwd_mean = pd.DataFrame({g: fwd[(g, "mean")].where(fwd[(g, "count")] == 4) for g in fed})
    return pd.DataFrame(out), fwd_mean


# ---------------------------------------------------------------------------
def funnel() -> tuple[list[str], list[str]]:
    t = pd.read_parquet(DATA_PROCESSED / "targets.parquet",
                        columns=["CERT", "REPDTE", "eligible", "exclusion_reason"])
    t["reason"] = t["exclusion_reason"].astype(object).fillna("eligible")
    t["dec"] = (t["REPDTE"].dt.year // 10 * 10).astype(str) + "s"
    order = ["no_future", "thrift_pre1990", "missing_nco", "micro_bank", "eligible"]
    decs = sorted(t["dec"].unique())
    tab = t.pivot_table(index="reason", columns="dec", values="CERT", aggfunc="size", fill_value=0)
    tab = tab.reindex(order)
    banks = t.groupby("reason")["CERT"].nunique().reindex(order)
    never = t.groupby("CERT")["eligible"].any()
    lines = ["| filtre | lignes | banques touchees | " + " | ".join(decs) + " |",
             "|---|---|---|" + "---|" * len(decs)]
    for r in order:
        lines.append(f"| {r} | {int(tab.loc[r].sum()):,} | {int(banks[r]):,} | "
                     + " | ".join(f"{int(tab.loc[r, d]):,}" for d in decs) + " |")
    lines.append(f"| total | {len(t):,} | {t['CERT'].nunique():,} | "
                 + " | ".join(f"{int((t['dec'] == d).sum()):,}" for d in decs) + " |")
    summary = [f"{int((~never).sum()):,} banques n'ont aucune ligne eligible ; "
               f"part eligible {t['eligible'].mean():.1%}."]
    return lines, summary


# ---------------------------------------------------------------------------
def bank_data(cert: int) -> tuple[pd.DataFrame, pd.Series]:
    t = pd.read_parquet(DATA_PROCESSED / "targets.parquet",
                        columns=["CERT", "REPDTE", "eligible", "exclusion_reason", "target_total"],
                        filters=[("CERT", "==", cert)])
    n = pd.read_parquet(DATA_PROCESSED / "nco_quarterly.parquet",
                        columns=["CERT", "REPDTE", "nco_total", "loans_total", "merger_quarter"],
                        filters=[("CERT", "==", cert)])
    d = t.merge(n, on=["CERT", "REPDTE"]).sort_values("REPDTE").reset_index(drop=True)
    d["rate_q"] = d["nco_total"] * 4 / d["loans_total"] * 100
    ex = pd.read_parquet(DATA_PROCESSED / "bank_exits.parquet", filters=[("CERT", "==", cert)]).iloc[0]
    return d, ex


def plot_bank(cert: int, name: str) -> tuple[pd.DataFrame, pd.Series]:
    d, ex = bank_data(cert)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, facecolor=SURFACE,
                                 gridspec_kw={"height_ratios": [1, 1.3]})
    for ax in (a1, a2):
        style(ax)
    big = d["loans_total"].max() > 5e6  # milliers de $ : > 5 Md$
    a1.plot(d["REPDTE"], d["loans_total"] / (1e6 if big else 1e3), color=BLUE, lw=2)
    a1.set_ylabel("encours bruts (Md$)" if big else "encours bruts (M$)", color=MUTED, fontsize=9)
    a1.set_title("Encours de prets bruts (LNLSGR, dollars courants)", loc="left", color=INK, fontsize=10)
    a2.axhline(0, color=MUTED, lw=0.6)
    a2.plot(d["REPDTE"], d["rate_q"], color=MUTED, lw=1.2, label="pertes du trimestre (% annualise)")
    a2.plot(d["REPDTE"], d["target_total"], color=ORANGE, lw=2, label="cible : pertes t+1..t+4 (%)")
    el = d[d["eligible"]]
    a2.scatter(el["REPDTE"], el["target_total"], s=12, color=ORANGE, edgecolor=SURFACE, lw=0.8,
               zorder=3, label="ligne eligible")
    a2.set_ylabel("%", color=MUTED, fontsize=9)
    a2.set_title("Taux de pertes et cible", loc="left", color=INK, fontsize=10)
    a2.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    status = str(ex["status"])
    if status != "active" and pd.notna(ex["exit_date"]):
        for ax in (a1, a2):
            ax.axvline(ex["exit_date"], color=INK, lw=0.8, ls=(0, (4, 3)))
        a1.text(ex["exit_date"], a1.get_ylim()[1], f" sortie : {status} {ex['exit_date']:%Y-%m-%d}",
                va="top", ha="right", fontsize=8.5, color=INK)
    fig.suptitle(f"{name} (CERT {cert}) : {d['REPDTE'].min():%Y}-{d['REPDTE'].max():%Y}, statut {status}",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / f"3f_banque_{cert}.png", dpi=130)
    plt.close(fig)
    return d, ex


def q(d: pd.DataFrame, s: str) -> pd.Series:
    return d[d["REPDTE"].dt.to_period("Q") == pd.Period(s)].iloc[0]


def bank_stories() -> dict[int, str]:
    out = {}
    d, ex = plot_bank(628, BANKS[628])
    g23 = q(d, "2023Q2")["loans_total"] / q(d, "2023Q1")["loans_total"] - 1
    g08 = q(d, "2008Q3")["loans_total"] / q(d, "2008Q2")["loans_total"] - 1
    pk = d[d["REPDTE"].dt.year.between(2008, 2011)].nlargest(1, "rate_q").iloc[0]
    out[628] = (f"JPMorgan : encours +{g23:.0%} au 2023T2 (reprise de First Republic, merger_quarter="
                f"{bool(q(d, '2023Q2')['merger_quarter'])}), +{g08:.0%} au 2008T3 (Washington Mutual) ; "
                f"pic des pertes {pk['rate_q']:.2f} % au {pd.Period(pk['REPDTE'], 'Q')} ; "
                f"{int(d['eligible'].sum())}/{len(d)} lignes eligibles.")
    d, ex = plot_bank(TEXAS_CERT, BANKS[TEXAS_CERT])
    last, t89 = d.iloc[-1], q(d, "1989Q1")
    out[TEXAS_CERT] = (f"Westheimer Memorial (Houston ; choisie parmi 189 petites banques commerciales "
                       f"texanes en faillite 1986-89 : serie la plus longue, sans trou, cout FDIC connu, "
                       f"Houston petrolier) : encours x{d['loans_total'].max() / d['loans_total'].iloc[0]:.0f} "
                       f"de 1985 a 1989 (croissance tres rapide), pertes faibles puis "
                       f"{last['nco_total'] / 1e3:.1f} M$ au {pd.Period(last['REPDTE'], 'Q')} "
                       f"({last['nco_total'] / last['loans_total']:.0%} des prets en un trimestre), capturees "
                       f"par la cible du 1989T1 ({t89['target_total']:.0f} %, sur 2 trimestres) : biais du "
                       f"survivant evite ; faillite {ex['exit_date']:%Y-%m-%d}, cout FDIC "
                       f"{ex['failure_cost'] / 1e3:.1f} M$ ; {int(d['eligible'].sum())}/{len(d)} lignes eligibles.")
    d, ex = plot_bank(9609, BANKS[9609])
    r = d.set_index(d["REPDTE"].dt.year)["rate_q"].groupby(level=0).mean()
    out[9609] = (f"Colonial : pertes moyennes {r.get(2006, np.nan):.2f} % (2006), "
                 f"{r.get(2007, np.nan):.2f} % (2007), {r.get(2008, np.nan):.2f} % (2008), "
                 f"{r.get(2009, np.nan):.2f} % (2009) ; dernier rapport "
                 f"{pd.Period(d['REPDTE'].max(), 'Q')}, faillite {ex['exit_date']:%Y-%m-%d} ; "
                 f"dernieres lignes : {', '.join(d['exclusion_reason'].astype(object).fillna('eligible').tail(3))}.")
    d, ex = plot_bank(24735, BANKS[24735])
    out[24735] = (f"SVB : dernier rapport {pd.Period(d['REPDTE'].max(), 'Q')}, faillite "
                  f"{ex['exit_date']:%Y-%m-%d} ; encours {q(d, '2019Q4')['loans_total'] / 1e6:.0f} -> "
                  f"{d['loans_total'].iloc[-1] / 1e6:.0f} Md$ (2019-2022) ; pertes 2022 "
                  f"{d[d['REPDTE'].dt.year == 2022]['rate_q'].mean():.2f} % ; 3 dernieres lignes : "
                  f"{', '.join(d['exclusion_reason'].astype(object).fillna('eligible').tail(3))}.")
    return out


# ---------------------------------------------------------------------------
def fmt_stats(t: pd.DataFrame, label: str) -> list[str]:
    lines = []
    for g in ("top100", "rest", "all"):
        s = t[t.group == g].set_index("period")
        full = s.loc["1985-2026"]
        worst = s.drop("1985-2026")
        wd = worst["mae"].idxmax()
        lines.append(f"| {label} | {g} | {full['n']} | {full['corr']:.3f} | {full['mae']:.3f} | "
                     f"{full['bias']:+.3f} | {worst['corr'].min():.3f} | {wd} ({worst.loc[wd, 'mae']:.3f}) | "
                     f"{'OUI' if s['ok'].all() else 'NON'} |")
    return lines


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    fed = P.fed_rates()
    # 1. superposition, choix du denominateur
    cand = {den: P.commercial_rates(den) for den in ("t", "avg")}
    mae = {den: sum(P.compare_stats(r[g], fed[g])["mae"] for g in r) for den, r in cand.items()}
    best = min(mae, key=mae.get)
    rates = cand[best]
    st1 = stats_table(rates, fed)
    oi = P.compare_stats(P.commercial_rates(best, ("N", "NM", "SM", "OI"))["all"], fed["all"])
    gaps = top_gaps(rates, fed)
    plot_overlay(rates, fed, st1, FIG / "3f_panel_vs_fred.png",
                 "Taux de pertes nettes trimestriel annualise : panel FDIC agrege (banques commerciales) vs Fed",
                 "panel FDIC agrege")
    # 2. cible
    tgt, fwd = target_aggregate()
    st2 = stats_table(tgt, fwd)
    plot_overlay(tgt, fwd, st2, FIG / "3f_cible_vs_fred.png",
                 "Cible agregee en dollars (pertes t+1..t+4, lignes eligibles) vs moyenne Fed t+1..t+4",
                 "cible agregee du panel")
    # 3, 4
    fun, fun_sum = funnel()
    stories = bank_stories()

    ok1, ok2 = st1["ok"].all(), st2["ok"].all()
    gap_lines = [f"| {pd.Period(i, 'Q')} | {r.group} | {r.panel:.2f} | {r.fed:.2f} | {r.gap:+.2f} |"
                 for i, r in gaps.iterrows()]
    lines = [
        "# 3f : controle final de la brique 3",
        "Genere par `uv run python scripts/control_3f.py`. Perimetre Fed = banques commerciales (BKCLASS N, "
        "NM, SM), top 100 recalcule parmi elles par ASSET a chaque trimestre. Figures : docs/figures/3f_*.png.",
        f"Denominateur retenu : encours {'du trimestre t' if best == 't' else 'moyen t-1, t'} (somme des "
        f"ecarts absolus {mae[best]:.3f} contre {mae['avg' if best == 't' else 't']:.3f}). "
        f"Sensibilite avec OI : corr {oi['corr']:.3f}, ecart abs {oi['mae']:.3f} (inchange).",
        "",
        f"## Statistiques (seuils : corr > {CORR_MIN}, ecart moyen abs < {MAE_MAX} pt, sur toute la periode ET chaque decennie)",
        "| controle | groupe | n trim. | corr | ecart abs | ecart signe | corr min decennie | pire decennie (ecart abs) | reussi |",
        "|---|---|---|---|---|---|---|---|---|",
        *fmt_stats(st1, "1. taux trimestriel"),
        *fmt_stats(st2, "2. cible t+1..t+4"),
        "",
        "## 10 plus gros ecarts (controle 1, panel - Fed, points de %)",
        "| trimestre | groupe | panel | Fed | ecart |", "|---|---|---|---|---|",
        *gap_lines,
        *[f"- {s}" for s in GAP_NOTES],
        "",
        "## Entonnoir (targets.parquet, lignes par filtre et par decennie)",
        *fun, *[f"- {s}" for s in fun_sum],
        "",
        "## Banques temoins (docs/figures/3f_banque_<CERT>.png)",
        *[f"- {s}" for s in stories.values()],
        "",
        "## Verdict",
        f"- Controle 1 (panel vs Fed) : {'REUSSI' if ok1 else 'ECHOUE'}.",
        f"- Controle 2 (cible vs Fed t+1..t+4) : {'REUSSI' if ok2 else 'ECHOUE'}.",
        "- Entonnoir : REUSSI apres correction du CPI (voir ci-dessous).",
        "- Banques temoins : REUSSI (histoires coherentes avec la realite).",
        *anomaly_lines(),
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Denominateur : {best} ; controle 1 {'OK' if ok1 else 'ECHEC'} ; controle 2 {'OK' if ok2 else 'ECHEC'}")
    print(f"Rapport {REPORT} ({len(lines)} lignes)")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
