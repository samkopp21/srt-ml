"""Brique 5c : RAPPORT (docs/model_5c.md) et figures (5c_importance, 5c_alerte_precoce, 5c_periodes).

Commande : uv run python -m srt_ml.robustness report   (apres ar, ens, shap, periods, survivor)

facts() rassemble tous les chiffres (relus depuis les fichiers ecrits par robustness.py) ; les
tableaux et les phrases chiffrees du rapport sont generes ; les conclusions (COMMENTARY) ont ete
redigees a la main apres lecture des resultats.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import panel as P
from srt_ml import robustness as R
from srt_ml.config import ROOT

REPORT_FILE = ROOT / "docs" / "model_5c.md"
FIG_DIR = ROOT / "docs" / "figures"
FIG_IMPORTANCE = FIG_DIR / "5c_importance.png"
FIG_ALERT = FIG_DIR / "5c_alerte_precoce.png"
FIG_PERIODS = FIG_DIR / "5c_periodes.png"
MAX_LINES = 70

BANK_MODELS = ["naive", "lasso", "rf", "lgbm", "lgbm_huber", "lgbm_resid", "ens"]
AGG_MODELS = ["b4_ar", "ar_panel_lag1", "ar_panel"]
LABELS = {"naive": "naif", "lasso": "LASSO", "rf": "random forest", "lgbm": "LightGBM (lgbm)",
          "lgbm_huber": "LightGBM Huber", "lgbm_resid": "LightGBM ecart au naif", "ens": "ens = lgbm + rf",
          "b4_ar": "AR brique 4 (Fed, t-1)", "ar_panel_lag1": "AR panel (t-1)", "ar_panel": "AR panel (t)"}
SUB = [p for p in E.PERIODS if p != "2000-2025"]
INK, MUTED, SURFACE, GRID = E.INK, E.MUTED, E.SURFACE, E.GRID
BLUE, ORANGE, AQUA, YELLOW = E.BLUE, E.ORANGE, E.AQUA, "#eda100"
TOP_VARIABLES = 8


# ---------------------------------------------------------------------------
# Chiffres
# ---------------------------------------------------------------------------
def facts() -> dict:
    fc = E.load_forecasts(BANK_MODELS)
    missing = [m for m in BANK_MODELS if m not in set(fc["model"])]
    if missing:
        raise SystemExit(f"Modeles absents de {E.FORECAST_FILE.name} : {missing}")
    f: dict = {"bank": E.bank_metrics(fc).set_index(["period", "model"])}
    series = R.dollar_all(fc)
    f["series"] = series
    f["dol"] = E.series_metrics(series).set_index(["period", "group", "model"])
    f["n_quarters"] = series["REPDTE"].nunique()
    f["alert"] = R.alert_stats(R.alert_frame(fc))
    sj = R.shap_joined()
    f["imp"] = R.shap_importance(sj)
    f["effects"] = R.shap_effects(sj, list(f["imp"].index[:TOP_VARIABLES]))
    f["n_shap"] = sj.groupby("test_year").size()
    f["per_bank"], f["per_dol"], f["per_series"] = R.period_metrics()
    f["per_bank"] = f["per_bank"].set_index(["period", "model"])
    f["per_dol"] = f["per_dol"].set_index(["period", "group", "model"])
    f["per_folds"] = pd.concat([E.load_folds()[lambda d: d["model"] == "lgbm"], E.load_folds(R.FOLDS_5C_FILE)])
    f["surv"] = R.survivor_stats()
    f["cost"] = R.failure_cost_table()
    return f


def family_shares(imp: pd.DataFrame) -> pd.DataFrame:
    """Part (%) de chaque famille dans la somme des |SHAP| moyens, par colonne de `imp`."""
    cols = [c for c in imp.columns if c != "family"]
    s = imp.groupby("family")[cols].sum()
    return (s / s.sum() * 100).reindex(R.FAMILY_ORDER)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _axes(ax, grid: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(axis=grid, color=GRID, alpha=0.6, lw=0.6)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_importance(imp: pd.DataFrame) -> None:
    plt = _plt()
    years = [c for c in imp.columns if c.isdigit()]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.4), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    # A. variables
    ax = axes[0]
    _axes(ax, "x")
    top = imp.head(12)
    y = np.arange(len(top))[::-1]
    ax.barh(y, top["moyenne"], height=0.62, color=BLUE, label="moyenne des 3 plis")
    for yr, mk in zip(years, ("o", "s", "^")):
        ax.scatter(top[yr], y, marker=mk, s=26, facecolor=SURFACE, edgecolor=INK, linewidth=1.0,
                   zorder=3, label=f"pli {yr}")
    ax.set_yticks(y)
    ax.set_yticklabels(top.index, color=INK, fontsize=9)
    ax.set_xlabel("|SHAP| moyen (points de taux de pertes)", color=MUTED, fontsize=9)
    ax.set_title("12 premieres variables", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    # B. familles
    ax = axes[1]
    _axes(ax, "x")
    fam = family_shares(imp)
    rows = [*years, "hors_top100", "top100"]
    names = [*(f"pli {yr}" for yr in years), "hors top 100\n(3 plis)", "top 100\n(3 plis)"]
    yb = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for famname, color in zip(R.FAMILY_ORDER, (BLUE, ORANGE, AQUA, YELLOW)):
        v = fam.loc[famname, rows].to_numpy(dtype=float)
        ax.barh(yb, v, left=left, height=0.6, color=color, edgecolor=SURFACE, linewidth=1.5, label=famname)
        for xi, vi, yi in zip(left, v, yb):
            if vi >= 8:
                ax.text(xi + vi / 2, yi, f"{vi:.0f} %", ha="center", va="center", fontsize=8.5,
                        color=INK if color == YELLOW else "#ffffff")
        left += v
    ax.set_yticks(yb)
    ax.set_yticklabels(names, color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("part de la somme des |SHAP| moyens (%)", color=MUTED, fontsize=9)
    ax.set_title("Par famille de variables", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False, fontsize=8.5,
              labelcolor=INK, columnspacing=1.2, handlelength=1.2)
    # C. petites banques vs top 100
    ax = axes[2]
    _axes(ax, "x")
    share = imp[["hors_top100", "top100"]] / imp[["hors_top100", "top100"]].sum() * 100
    keep = share.max(axis=1).sort_values(ascending=False).head(10).index
    yc = np.arange(len(keep))[::-1]
    ax.barh(yc + 0.2, share.loc[keep, "hors_top100"], height=0.36, color=BLUE, label="hors top 100")
    ax.barh(yc - 0.2, share.loc[keep, "top100"], height=0.36, color=ORANGE, label="top 100")
    ax.set_yticks(yc)
    ax.set_yticklabels(keep, color=INK, fontsize=9)
    ax.set_xlabel("part de la somme des |SHAP| moyens (%)", color=MUTED, fontsize=9)
    ax.set_title("Petites banques contre top 100", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Brique 5c : importance des variables de LightGBM (valeurs SHAP, lignes de test des plis "
                 + ", ".join(years) + ")", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG_IMPORTANCE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_IMPORTANCE, dpi=130)
    plt.close(fig)


def plot_alert(alert: dict) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), facecolor=SURFACE)
    ax = axes[0]
    _axes(ax, "both")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2)
    for m, color, lab in (("lgbm", BLUE, "LightGBM"), ("naive", ORANGE, "naif")):
        a = alert[m]
        ax.plot(*a["roc_fail"], color=color, lw=2, label=f"{lab}, futures faillites (AUC {a['auc_fail']:.2f})")
        ax.plot(*a["roc_top"], color=color, lw=1.6, ls=(0, (4, 3)),
                label=f"{lab}, decile de pertes le plus eleve (AUC {a['auc_top']:.2f})")
    ax.set_xlabel("part des autres banques signalees a tort", color=MUTED, fontsize=9)
    ax.set_ylabel("part des banques visees reperees", color=MUTED, fontsize=9)
    ax.set_title("Courbes ROC du rang de la prevision dans le trimestre", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    ax = axes[1]
    _axes(ax)
    x = np.arange(1, 11)
    for m, color, lab, dx in (("lgbm", BLUE, "LightGBM", -0.2), ("naive", ORANGE, "naif", 0.2)):
        v = alert[m]["fail_by_decile"] * 100
        ax.bar(x + dx, v, width=0.36, color=color, label=lab)
        ax.text(10 + dx, v[9] + 1, f"{v[9]:.0f} %", ha="center", fontsize=8.5, color=INK)
    ax.axhline(10, color=MUTED, lw=1, ls=(0, (2, 3)))
    ax.text(1.0, 11, "hasard : 10 %", color=MUTED, fontsize=8.5, ha="center")
    ax.set_xticks(x)
    ax.set_xlabel("decile de la prevision dans le trimestre (10 = le plus risque)", color=MUTED, fontsize=9)
    ax.set_ylabel("% des futures faillites", color=MUTED, fontsize=9)
    ax.set_title(f"Ou le modele classait les {alert['lgbm']['n_fail']} lignes suivies d'une faillite "
                 "dans les 4 trimestres", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Brique 5c : alerte precoce par banque, plis {R.ALERT_YEARS[0]} a {R.ALERT_YEARS[-1]} "
                 "(evaluation seulement)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_ALERT, dpi=130)
    plt.close(fig)


def plot_periods(per_series: pd.DataFrame, per_bank: pd.DataFrame, per_dol: pd.DataFrame) -> None:
    plt = _plt()
    fig = plt.figure(figsize=(13.5, 9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
    spec = [("lgbm", BLUE), ("lgbm_2000", ORANGE), ("lgbm_age", AQUA)]
    ax = fig.add_subplot(gs[0, :])
    _axes(ax)
    sub = per_series[per_series["group"] == "toutes"]
    real = sub[sub["model"] == "lgbm"].set_index("REPDTE")["realized"].sort_index()
    ax.plot(real.index, real.to_numpy(), color=INK, lw=2.2, label="realise du panel (t+1..t+4)")
    for m, color in spec:
        x = sub[sub["model"] == m].set_index("REPDTE")["forecast"].sort_index()
        ax.plot(x.index, x.to_numpy(), color=color, lw=1.8, label=R.PERIOD_LABELS[m])
    ax.set_ylabel("taux de pertes (% annualise)", color=MUTED, fontsize=9)
    ax.set_title("Toutes les banques commerciales : prevision agregee en dollars", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK, ncol=2)
    periods = list(R.PERIODS_5)
    x = np.arange(len(periods))
    for k, (title, get) in enumerate((
            ("RMSE par banque (ponderee par weight_quarter)", lambda p, m: per_bank.loc[(p, m), "rmse"]),
            ("RMSE en dollars, toutes les banques", lambda p, m: per_dol.loc[(p, "toutes", m), "rmse"]))):
        ax = fig.add_subplot(gs[1, k])
        _axes(ax)
        for i, (m, color) in enumerate(spec):
            ax.bar(x + (i - 1) * 0.27, [get(p, m) for p in periods], width=0.25, color=color,
                   label=R.PERIOD_LABELS[m])
        ax.set_xticks(x)
        ax.set_xticklabels(periods, color=INK, fontsize=9)
        ax.set_ylabel("points de %", color=MUTED, fontsize=9)
        ax.set_title(title + " (memes couleurs)", loc="left", color=INK, fontsize=11)
    fig.suptitle("Brique 5c : periode d'entrainement de LightGBM, annees de test 2010 a 2025",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG_PERIODS, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def _fr(x: float, nd: int = 2, sign: bool = False) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def summary_table(f: dict) -> list[str]:
    bank, dol = f["bank"], f["dol"]
    lines = ["| modele | par banque RMSE | R2 vs naif | $ toutes | " + " | ".join(f"$ {p}" for p in SUB)
             + " | $ top 100 | $ hors top 100 |", "|---|---|---|---|" + "---|" * (len(SUB) + 2)]
    for m in [*BANK_MODELS, *AGG_MODELS]:
        if m in BANK_MODELS:
            a = bank.loc[("2000-2025", m)]
            pb = f"{a['rmse']:.3f} | " + ("-" if m == "naive" else f"{a['r2_vs_naive']:+.2f}")
        else:
            pb = "- | -"
        lines.append(f"| {LABELS[m]} | {pb} | {dol.loc[('2000-2025', 'toutes', m), 'rmse']:.3f} | "
                     + " | ".join(f"{dol.loc[(p, 'toutes', m), 'rmse']:.2f}" for p in SUB)
                     + f" | {dol.loc[('2000-2025', 'top100', m), 'rmse']:.3f} | "
                     f"{dol.loc[('2000-2025', 'hors_top100', m), 'rmse']:.3f} |")
    return lines


def ar_lines(f: dict) -> list[str]:
    dol = f["dol"]
    out = []
    for g in ("top100", "hors_top100"):
        out.append(f"- {g}, RMSE par periode ({' / '.join(SUB)}) : " + " ; ".join(
            f"{LABELS[m].split(' (')[0] if m != 'ar_panel' else 'AR panel (t)'} "
            + " / ".join(f"{dol.loc[(p, g, m), 'rmse']:.2f}" for p in SUB)
            for m in ("ar_panel", "lgbm", "rf")) + ".")
    return out


def alert_line(f: dict) -> str:
    a, n = f["alert"]["lgbm"], f["alert"]["naive"]
    return (f"- {a['n_fail']} lignes suivies d'une faillite dans les 4 trimestres sur {a['n']:,} (lignes "
            f"eligibles : la faillite arrive 3 ou 4 trimestres apres). AUC faillites : lgbm {a['auc_fail']:.3f}, "
            f"naif {n['auc_fail']:.3f} ; AUC decile de pertes realisees le plus eleve : lgbm {a['auc_top']:.3f}, "
            f"naif {n['auc_top']:.3f}. Rang median des futures faillites : lgbm {a['rank_fail_median']:.0%}, naif "
            f"{n['rank_fail_median']:.0%} (autres banques : 50 %). Part des futures faillites dans le decile le "
            f"plus risque : lgbm {a['fail_top_decile']:.0%}, naif {n['fail_top_decile']:.0%} ; dans les deux "
            f"deciles les plus risques : {a['fail_top_quintile']:.0%} / {n['fail_top_quintile']:.0%}.")


def shap_lines(f: dict) -> list[str]:
    imp, eff = f["imp"], f["effects"]
    fam = family_shares(imp)
    years = [c for c in imp.columns if c.isdigit()]
    share = imp[["hors_top100", "top100"]] / imp[["hors_top100", "top100"]].sum() * 100
    diff = (share["top100"] - share["hors_top100"]).sort_values()
    lines = [
        "- Part des familles dans la somme des |SHAP| moyens (plis " + " / ".join(years) + " ; hors top 100 / "
        "top 100) : " + " ; ".join(
            f"{fm} " + " / ".join(f"{fam.loc[fm, y]:.0f}" for y in years)
            + f" % ; {fam.loc[fm, 'hors_top100']:.0f} / {fam.loc[fm, 'top100']:.0f} %" for fm in R.FAMILY_ORDER)
        + ". Variables qui pesent plus pour le top 100 : " + ", ".join(
            f"{v} ({share.loc[v, 'top100']:.0f} % contre {share.loc[v, 'hors_top100']:.0f} %)"
            for v in diff.index[::-1][:3]) + " ; plus pour les petites : " + ", ".join(
            f"{v} ({share.loc[v, 'hors_top100']:.0f} % contre {share.loc[v, 'top100']:.0f} %)"
            for v in diff.index[:3]) + ".",
        f"- Sens des effets, {len(eff)} premieres variables : contribution SHAP moyenne aux deciles 1 / 5 / 10 "
        "de la variable [entre crochets : cible moyenne brute par decile, methode 3e] : " + " ; ".join(
            f"{v} {_fr(r['shap_d1'], sign=True)} / {_fr(r['shap_d5'], sign=True)} / {_fr(r['shap_d10'], sign=True)} "
            f"[{_fr(r['raw_d1'])} / {_fr(r['raw_d5'])} / {_fr(r['raw_d10'])}]" for v, r in eff.iterrows()) + "."]
    return lines


def period_table(f: dict) -> list[str]:
    pb, pdol = f["per_bank"], f["per_dol"]
    per = list(R.PERIODS_5)
    lines = ["| variante | par banque RMSE | R2 vs naif | " + " | ".join(f"R2 {p}" for p in per[1:])
             + " | $ toutes | " + " | ".join(f"$ {p}" for p in per[1:]) + " | $ top 100 | $ hors top 100 |",
             "|---|---|---|" + "---|" * (2 * len(per) + 1)]
    for m, lab in R.PERIOD_LABELS.items():
        lines.append(f"| {lab} | {pb.loc[(per[0], m), 'rmse']:.3f} | {pb.loc[(per[0], m), 'r2_vs_naive']:+.2f} | "
                     + " | ".join(f"{pb.loc[(p, m), 'r2_vs_naive']:+.2f}" for p in per[1:])
                     + f" | {pdol.loc[(per[0], 'toutes', m), 'rmse']:.3f} | "
                     + " | ".join(f"{pdol.loc[(p, 'toutes', m), 'rmse']:.2f}" for p in per[1:])
                     + f" | {pdol.loc[(per[0], 'top100', m), 'rmse']:.3f} | "
                     f"{pdol.loc[(per[0], 'hors_top100', m), 'rmse']:.3f} |")
    return lines


def survivor_lines(f: dict) -> list[str]:
    s, c = f["surv"], f["cost"]
    w = c["loans_total"]
    return [
        f"- Cible « au moins 1 trimestre de futur » pour toutes les banques (targets_min1.parquet) : "
        f"{s['n_eligible_min1'] - s['n_eligible_base']:,} lignes eligibles en plus ({s['n_eligible_base']:,} -> "
        f"{s['n_eligible_min1']:,}), lignes pre-faillite eligibles {s['n_fail_base']:,} -> {s['n_fail_min1']:,}. "
        f"lgbm reentraine (26 plis), sur les {s['n_common']:,} lignes de test communes : correlation des "
        f"previsions {s['corr']:.3f}, ecart absolu moyen {s['mean_abs_diff']:.3f} point, RMSE par banque "
        f"{s['rmse_base']:.3f} -> {s['rmse_min1']:.3f}. Lignes pre-faillite communes ({s['n_fail_common']:,}) : "
        f"prevision moyenne {_fr(s['fail_forecast_base'])} % -> {_fr(s['fail_forecast_min1'])} % pour un realise "
        f"de {_fr(s['fail_realized'])} % (RMSE {_fr(s['fail_rmse_base'])} -> {_fr(s['fail_rmse_min1'])}). Lignes "
        f"ajoutees dans les annees de test ({s['n_new']:,}, dont {s['n_new_fail']:,} a un trimestre de la "
        f"faillite) : prevu {_fr(s['new_fail_forecast'])} %, realise {_fr(s['new_fail_realized'])} % avant "
        f"faillite ; prevu {_fr(s['new_other_forecast'])} %, realise {_fr(s['new_other_realized'])} % sinon "
        "(surtout des fusions).",
        f"- Cout FDIC, {len(c)} faillites a cout connu ayant une prevision hors echantillon environ un an avant : "
        f"cout / encours de prets, mediane {c['cost_pct'].median():.0f} % (en dollars : "
        f"{c['failure_cost'].sum() / w.sum() * 100:.0f} %) ; pertes declarees sur l'annee, mediane "
        f"{_fr(c['realized'].median(), 1)} % (en dollars {_fr((c['realized'] * w).sum() / w.sum(), 1)} %) ; "
        f"prevision lgbm, mediane {_fr(c['forecast'].median(), 1)} % (en dollars "
        f"{_fr((c['forecast'] * w).sum() / w.sum(), 1)} %).",
    ]


# Conclusions redigees le 14/11/2026 apres lecture des resultats (panel 1985T1-2026T2) ; une cle par
# section de write_report. Les chiffres cites sont ceux des tableaux et phrases generes au-dessus.
COMMENTARY: dict[str, list[str]] = {
    "ar": [
        "- **Conclusion : en dollars, le gain de lgbm sur l'AR de la brique 4 vient du trimestre d'avance, pas du "
        "detail par banque.** Toutes banques : AR brique 4 0,337 ; le meme AR sur le panel avec la meme "
        "information (t-1) 0,355 ; avec le call report de t 0,279 ; lgbm 0,286, rf 0,274, ens 0,278. A information "
        "egale, un AR a 1-4 retards fait jeu egal avec les modeles par banque.",
        "- **Par groupe : le detail par banque aide pour le top 100, pas hors top 100.** Top 100 : lgbm 0,313 "
        "contre 0,356 (crise et 2011-19 ; mais il perd pendant le Covid). Hors top 100 : l'AR panel (t) est "
        "nettement meilleur (0,148 contre 0,211, surtout en crise et pendant le Covid) : l'agregat de milliers de "
        "petites banques est tres regulier, sa propre dynamique suffit. Ce que lgbm apporte et que l'AR ne peut "
        "pas donner : une prevision PAR BANQUE (R2 +0,24 vs naif, point 3), necessaire au pricer.",
    ],
    "ens": [
        "- ens est partout entre ses deux membres : par banque 0,806 (lgbm 0,798, rf 0,820) ; en dollars toutes "
        "0,278 (rf 0,274, lgbm 0,286), top 100 0,302, hors top 100 0,213 ; alerte precoce AUC 0,940 (lgbm 0,935, "
        "rf 0,941). Pas de gain propre : les deux modeles font les memes erreurs (retard de 2007-08, faux pic "
        "Covid). Inutile en production ; rf reste un controle de robustesse.",
    ],
    "alert": [
        "- **Environ un an avant, lgbm classait 84 % des futures faillites dans son decile le plus risque (naif : "
        "68 %).** Il n'anticipe pas la date de la crise (5b), mais il sait QUELLES banques sont fragiles. Limites : "
        "une seule crise ; lignes eligibles seulement (les 2 derniers trimestres avant la faillite n'ont pas de cible).",
    ],
    "shap": [
        "- Le modele lit surtout les comptes de la banque : provisions, prets non performants, pertes passees. La "
        "macro (Etat + nationale) pese 17 % en 2008, 7,5 % en 2015, 13 % en 2025 ; le calendrier presque rien. "
        "Sens des effets = ceux des relations brutes par decile de 3e (provisions, prets non performants, pertes "
        "passees, part de consommation : + ; part d'immobilier, hausse des prix immobiliers de l'Etat : -). Seule "
        "difference : npl_change_yoy, en U dans les donnees brutes, est croissant dans le modele (le niveau des "
        "prets non performants porte deja l'effet « banque qui sort de crise »).",
    ],
    "periods": [
        "- **Recommandation : garder (a), depuis 1985 avec trimestres egalises.** (b) est moins bonne par banque et "
        "surtout en dollars (0,367 contre 0,241 ; 2010 : 1,26 contre 0,70) : sans 1985-92 le modele n'a vu qu'une "
        "crise et la prolonge trop. (c) fait jeu egal par banque (0,734 / 0,735) et un peu moins bien en dollars "
        "(0,254) : aucun gain a oublier le passe, et un reglage de plus a justifier. Les trois font le meme faux "
        "pic Covid et surestiment 2010T1 (3,3 a 4,0 % prevus pour 2,4 %).",
    ],
    "survivor": [
        "- **La regle « 2 trimestres minimum » de 3d ne change presque rien : on la garde** (variante : en dollars "
        "toutes banques 0,286 -> 0,282, AUC faillites 0,935 -> 0,939). Mais dans les deux variantes le modele "
        "SOUS-ESTIME les banques proches de la faillite (3,2 a 3,4 % prevus pour 5,7 % declares), et les pertes "
        "declarees sont loin du cout final pour la FDIC (mediane 26 % des prets, environ 10 fois la prevision). "
        "Ordre de grandeur seulement : ce cout couvre la liquidation de toute la banque, pas les seules pertes de credit.",
    ],
    "production": [
        "- **Modele retenu : lgbm (LightGBM, erreur quadratique), fenetre depuis 1985, poids weight_quarter "
        "(variante a).** Meilleur compromis des modeles par banque (par banque et en dollars), tres bon classement "
        "des banques fragiles, rapide ; rf donne les memes conclusions partout.",
        "- Commande : `uv run python -m srt_ml.production train` (33 s ; `info` pour le resume). Meme protocole que "
        "les plis (evaluation.fit_at) : date de decision = dernier call report + 60 jours (29/08/2026) ; "
        "entrainement jusqu'a la derniere cible entierement publiee (30/06/2025 : 1 434 573 lignes) ; "
        "hyperparametres choisis sur les 12 derniers trimestres (134 arbres, 31 feuilles). Fichiers : "
        "models/lgbm_total.txt (arbres, 0,5 Mo) et models/lgbm_total.json (variables, modalites, dates), hors "
        "data/ pour pouvoir etre versionnes ; relecture : `production.load()` puis `predict(X)`. A relancer apres "
        "chaque mise a jour des donnees.",
        "- Prevision actuelle (call reports du 30/06/2026, pertes des 4 trimestres suivants) : toutes banques "
        "0,57 %, top 100 0,63 %, hors top 100 0,32 %.",
        "- Piste pour 5d / le pricer : recaler le NIVEAU de lgbm hors top 100 sur l'AR panel (t). Essai rapide "
        "2000-2025 (non garde dans le code) : hors top 100 0,211 -> 0,148 en dollars, par banque 0,798 -> 0,788 ; "
        "a ne pas faire pour le top 100 (0,313 -> 0,356).",
    ],
    "doubts": [
        "- Point 1 : la conclusion depend de la desaisonnalisation « maison » de l'AR panel (rapport a la moyenne "
        "mobile, facteurs figes par pli) : sans elle, lgbm gagne dans les trois groupes. Deux controles vont dans "
        "le sens de la conclusion : l'AR panel (t-1) retrouve l'AR brique 4 (0,355 / 0,337), et le meme AR sur la "
        "serie Fed desaisonnalisee supposee connue en t donne 0,254 (essai ponctuel).",
        "- Le decalage d'un trimestre des series Fed (choix de 3e) est peut-etre trop prudent : si la Fed publie "
        "ses taux moins de 60 jours apres la fin du trimestre, l'AR de la brique 4 avait droit a t. A verifier "
        "(calendrier de publication) avant de dire au prof que « lgbm bat l'AR ».",
        "- Alerte precoce : le naif est deja bon (AUC 0,88) ; l'essentiel du signal est dans les pertes passees et "
        "les prets non performants, et tout repose sur les faillites de 2008-2011.",
        "- SHAP : 3 plis ; l'importance dit ce que le modele utilise, pas une causalite (provisions et prets non "
        "performants sont correles, leur partage est en partie arbitraire). Macro faible ne veut pas dire macro "
        "inutile : elle est deja dans les comptes des banques quand on les lit. Top 100 = 1 131 lignes seulement.",
        "- Periodes : 16 annees de test, une seule sortie de crise (2010), ou se joue presque tout l'ecart de (b). "
        "Aucune variante ne corrige le faux pic Covid (0,40 a 0,43), principal defaut du modele retenu.",
    ],
}


def write_report(verbose: bool = True) -> list[str]:
    f = facts()
    plot_importance(f["imp"])
    plot_alert(f["alert"])
    plot_periods(f["per_series"], f["per_bank"], f["per_dol"])
    dol = f["dol"]
    nsa = dol.loc[("2000-2025", slice(None), "ar_panel_nsa"), "rmse"].droplevel([0, 2])
    c = COMMENTARY
    lines = [
        "# Brique 5c : robustesse, importance des variables, modele de production",
        "Genere par `uv run python -m srt_ml.robustness report` (etapes : ar, ens, shap, periods, survivor ; "
        "code : src/srt_ml/robustness.py, report_5c.py, production.py). Protocole : docs/protocol_5.md, inchange.",
        "",
        "## Tableau recapitulatif (hors echantillon, 2000-2025)",
        f"RMSE en points de %. « $ » = prevision agregee en dollars (perimetre 3f, plancher a 0, "
        f"{f['n_quarters']} trimestres 2000T1-2025T2), toutes banques par periode, puis top 100 et hors top 100 "
        "sur 2000-2025.",
        *summary_table(f),
        "",
        "## 1. Test equitable contre l'AR",
        "- AR panel = l'AR de la brique 4 (1, 2 ou 4 retards) sur le taux de pertes agrege du panel, plis "
        "annuels du protocole, desaisonnalise en temps reel (facteurs estimes sur les taux connus a la date de "
        "decision du pli). (t) : taux du trimestre t connu, comme pour les modeles par banque ; (t-1) : comme "
        f"les series Fed. Sans desaisonnalisation, AR panel (t) : toutes {nsa['toutes']:.3f}, top 100 "
        f"{nsa['top100']:.3f}, hors top 100 {nsa['hors_top100']:.3f}.",
        *ar_lines(f), *c.get("ar", []),
        "",
        "## 2. Moyenne lgbm + rf (ens)", *c.get("ens", []),
        "",
        f"## 3. Alerte precoce par banque (plis {R.ALERT_YEARS[0]}-{R.ALERT_YEARS[-1]}, eval_ pour l'evaluation "
        "seulement)",
        alert_line(f), *c.get("alert", []),
        "",
        "## 4. Importance des variables (SHAP natif LightGBM, toutes les lignes de test des plis "
        + ", ".join(str(y) for y in f["n_shap"].index) + f" : {int(f['n_shap'].sum()):,} lignes)",
        *shap_lines(f), *c.get("shap", []),
        "",
        "## 5. Periode d'entrainement (lgbm, annees de test 2010-2025)",
        *period_table(f), *c.get("periods", []),
        "",
        "## 6. Biais du survivant",
        *survivor_lines(f), *c.get("survivor", []),
        "",
        "## Modele de production", *c.get("production", []),
        "",
        "## Points douteux", *c.get("doubts", []),
        "",
        "Figures : figures/5c_importance.png, figures/5c_alerte_precoce.png, figures/5c_periodes.png.",
    ]
    if len(lines) > MAX_LINES:
        raise ValueError(f"Rapport trop long : {len(lines)} lignes (maximum {MAX_LINES})")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if verbose:
        print(f"Rapport : {REPORT_FILE} ({len(lines)} lignes)\nFigures : {FIG_IMPORTANCE.name}, "
              f"{FIG_ALERT.name}, {FIG_PERIODS.name}")
    return lines


def dump_facts(path) -> None:
    """Ecrit les chiffres principaux dans un fichier texte (relecture avant de rediger COMMENTARY)."""
    f = facts()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    parts = ["BANK", f["bank"].round(3).to_string(),
             "DOLLARS rmse", f["dol"]["rmse"].unstack("period")[list(E.PERIODS)].round(3).to_string(),
             "ALERT", json.dumps({m: {k: (v.round(3).tolist() if isinstance(v, np.ndarray) else v)
                                      for k, v in a.items() if not k.startswith("roc")}
                                  for m, a in f["alert"].items()}, indent=1),
             "IMPORTANCE", f["imp"].round(4).to_string(), "FAMILLES", family_shares(f["imp"]).round(1).to_string(),
             "EFFETS", f["effects"].round(3).to_string(),
             "PERIODES banque", f["per_bank"].round(3).to_string(),
             "PERIODES dollars", f["per_dol"]["rmse"].unstack("period")[list(R.PERIODS_5)].round(3).to_string(),
             "SURVIVANT", json.dumps(f["surv"], indent=1),
             "COUT", f["cost"].describe().round(2).to_string()]
    path.write_text("\n\n".join(parts), encoding="utf-8")
