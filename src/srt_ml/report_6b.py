"""Brique 6b : RAPPORT (docs/pricer_6b.md) et figures (docs/figures/6b_deal_exemple.png,
6b_sensibilites.png).

Commande : uv run python -m srt_ml.pricer report   (~1 min, surtout le tableau de convergence)

facts() rassemble les chiffres (3 deals d'exemple de config/pricer.yaml, options, convergence,
temps) ; tableaux et phrases chiffrees sont generes ; les conclusions (texte en gras, points douteux)
ont ete redigees a la main apres lecture des resultats.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import pricer as PX
from srt_ml import pricer_params as PP
from srt_ml.config import ROOT

REPORT_FILE = ROOT / "docs" / "pricer_6b.md"
FIG_DEAL = ROOT / "docs" / "figures" / "6b_deal_exemple.png"
FIG_SENS = ROOT / "docs" / "figures" / "6b_sensibilites.png"
MAX_LINES = 70
INK, MUTED, SURFACE, GRID, BLUE, ORANGE, AQUA = E.INK, E.MUTED, E.SURFACE, E.GRID, E.BLUE, E.ORANGE, E.AQUA
DEAL_COLORS = (BLUE, ORANGE, AQUA)          # un deal = une couleur, dans cet ordre, sur toutes les figures
FIGURE_DEAL = "texas_small"                 # deal de la figure 6b_deal_exemple et du tableau de convergence
OPTIONS = {                                 # options comparees au reglage par defaut (section 4)
    "rho de Bale (comparaison)": {"rho_mode": "basel"},
    "copule de Student, nu = 5": {"copula": "student", "student_df": 5},
    "phi = 0 (annees independantes)": {"phi": 0.0},
    "demi-vie 1 an": {"half_life": 1.0},
    "demi-vie 4 ans": {"half_life": 4.0},
}
SIZES = (10_000, 50_000, 200_000, 500_000)
N_SEEDS = 20


def _fr(x: float, nd: int = 2, sign: bool = False) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def _pct(x: float, nd: int = 1) -> str:
    return _fr(100.0 * x, nd) + " %"


def _musd(x: float, nd: int = 1) -> str:
    return _fr(x / 1e6, nd) + " M$"


def _int(n: float) -> str:
    return f"{int(n):,}".replace(",", " ")


# ---------------------------------------------------------------------------
# Chiffres
# ---------------------------------------------------------------------------
def _old_rho(res: PX.PricingResult) -> dict:
    """rho de chaque famille du deal avec l'ANCIENNE cible du retrecissement (national)."""
    ret = PP.load("retained").set_index(["region", "family"])["rho_national"]
    return {f: float(sum(w * ret[(r, f)] for r, w in res.params["regions"].items())) for f in res.families["family"]}


def persistence_check() -> dict:
    """Ecart type de la somme de 5 annees du facteur : AR(1) de parametre phi contre les
    autocorrelations observees (retards 1 a 4) de Phi^-1(taux de defaut), par famille."""
    a = PP.load("annual")
    cfg = PP.load_config()
    phi, out = PP.phi(), {}
    for fam in PP.FAMILIES:
        x = a[(a["scope"] == cfg["rho"]["family_scope"]) & (a["region"] == PP.NATIONAL) & (a["family"] == fam)]
        y = PP.probit(x.sort_values("year")["dr"].to_numpy(), cfg["rho"]["dr_floor"])
        acf = [float(np.corrcoef(y[:-k], y[k:])[0, 1]) for k in range(1, 5)]
        emp = 5 + 2 * sum((5 - k) * acf[k - 1] for k in range(1, 5))
        ar1 = 5 + 2 * sum((5 - k) * phi ** k for k in range(1, 5))
        out[fam] = {"acf": acf, "ratio": float(np.sqrt(ar1 / max(emp, 1e-9)))}
    return out


def facts() -> dict:
    f: dict = {"cfg": PP.load_config(), "factor": PP.factor(), "ret": PP.load("retained")}
    deals = PX.example_deals()
    t0 = time.perf_counter()
    PX.resolve(next(iter(deals.values())))                       # premier appel : charge les modeles de la brique 5
    f["t_first"] = time.perf_counter() - t0
    f["deals"] = deals
    f["res"] = {k: PX.price(d) for k, d in deals.items()}
    f["t_50k"] = float(np.mean([PX.price(d).seconds for d in deals.values()]))
    f["old_rho"] = {k: PX.price(d.replace(rho_override=_old_rho(f["res"][k])), light=True) for k, d in deals.items()}
    f["options"] = {name: {k: PX.price(d.replace(**ch), light=True) for k, d in deals.items()} for name, ch in OPTIONS.items()}
    f["path"] = {k: PX.price(d.replace(copula="student", student_df=5, student_mixing="path"), light=True)
                 for k, d in deals.items()}
    t0 = time.perf_counter()
    f["sens"] = {k: {"attach": PX.sensitivity(d, "attach", [0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08]),
                     "rho_multiplier": PX.sensitivity(d, "rho_multiplier", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]),
                     "el_multiplier": PX.sensitivity(d, "el_multiplier", [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]),
                     "student_df": PX.sensitivity(d.replace(copula="student"), "student_df", [3, 4, 5, 7, 10, 20, 50])}
                 for k, d in deals.items()}
    f["t_sens"] = (time.perf_counter() - t0) / len(deals)
    f["selected"] = PX.price(deals["jpm_ci"].replace(el_multiplier=1.0 / 3.0, coupon=None), light=True)
    f["mezz"] = PX.sensitivity(deals["jpm_ci"].replace(attach=0.06, detach=0.12, coupon=None), "rho_multiplier", [0.5, 1.0, 2.0])
    big = deals[FIGURE_DEAL].replace(n_sims=500_000)
    f["t_500k"] = PX.price(big).seconds
    f["t_500k_student"] = PX.price(big.replace(copula="student")).seconds
    f["conv"] = PX.convergence(deals[FIGURE_DEAL], SIZES, N_SEEDS)
    f["persist"] = persistence_check()
    return f


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)


def _marks(ax, items: list, top: float, side: str = "left") -> None:
    """Reperes verticaux etiquetes. Les etiquettes sont etagees et posees sur un fond de la couleur
    de la figure, pour rester lisibles quand un autre repere passe derriere. side = cote du repere
    ou commence l'etiquette (left : a droite du trait ; right : a gauche du trait)."""
    box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}
    for i, (x, label, style) in enumerate(sorted(items, key=lambda it: it[0], reverse=side == "right")):
        ax.axvline(x, color=INK, lw=1.2, ls=style)
        ax.text(x, top * (0.985 - 0.085 * i), f"  {label}" if side == "left" else f"{label}  ", color=INK, fontsize=9, va="top",
                ha=side, bbox=box, zorder=6)


def plot_deal(f: dict) -> None:
    """Deux panneaux pour un deal : (1) loi de la perte de la tranche sur la duree, avec moyenne,
    VaR et ES ; (2) loi du TRI, avec moyenne, 5e et 1er centiles et rendement exige."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = f["res"][FIGURE_DEAL]
    d, t, i = res.deal, res.tranche, res.irr
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), facecolor=SURFACE)
    ax = axes[0]
    _style(ax)
    tl = 100 * res.paths["tranche_loss"]
    counts, _, _ = ax.hist(tl, bins=np.linspace(0, 100, 51), color=BLUE, edgecolor=SURFACE, linewidth=0.8,
                           weights=np.full(len(tl), 100.0 / len(tl)))
    top = counts.max() * 1.12
    ax.set_ylim(0, top)
    _marks(ax, [(100 * t["mean"], f"moyenne {_pct(t['mean'])}", "-"), (100 * t["var95"], f"VaR 95 % : {_pct(t['var95'])}", (0, (4, 3))),
                (100 * t["es95"], f"ES 95 % : {_pct(t['es95'])}", (0, (1, 2))), (100 * t["var99"], f"VaR 99 % = ES 99 % : {_pct(t['var99'])}"
                 if t["es99"] - t["var99"] < 0.005 else f"VaR 99 % : {_pct(t['var99'])}", (0, (4, 3)))], top)
    ax.set_xlim(-1, 134)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("perte de la tranche sur la duree (% de son nominal)", color=MUTED, fontsize=9.5)
    ax.set_ylabel(f"% des {_int(res.params['n_sims'])} trajectoires", color=MUTED, fontsize=9.5)
    ax.set_title(f"Perte de la tranche : effacee dans {_pct(t['prob_wipeout'], 2)} des cas (barre de droite)",
                 loc="left", color=INK, fontsize=11)

    ax = axes[1]
    _style(ax)
    irr = 100 * res.paths["irr"]
    lo = np.floor(np.quantile(irr, 0.002) / 5) * 5
    hi = 100 * res.coupon_used
    counts, _, _ = ax.hist(np.clip(irr, lo, None), bins=np.linspace(lo, hi, 51), color=BLUE, edgecolor=SURFACE, linewidth=0.8,
                           weights=np.full(len(irr), 100.0 / len(irr)))
    top = counts.max() * 1.12
    ax.set_ylim(0, top)
    y = res.params["required_yield"]
    _marks(ax, [(100 * i["p1"], f"1er centile {_pct(i['p1'])}", (0, (4, 3))), (100 * i["p5"], f"5e centile {_pct(i['p5'])}", (0, (4, 3))),
                (100 * i["mean"], f"moyenne {_pct(i['mean'])}", "-"), (100 * y, f"rendement exige {_pct(y, 0)}", (0, (1, 2)))],
           top, side="right")
    ax.set_xlabel(f"TRI (% par an) ; maximum = le coupon, sans aucune perte ; barre de gauche : {_pct(lo / 100, 0)} ou moins",
                  color=MUTED, fontsize=9.5)
    ax.set_title(f"TRI au coupon juste : sous le rendement exige dans {_pct(i['prob_below_required'], 0)} des cas, "
                 f"negatif dans {_pct(i['prob_negative'])}", loc="left", color=INK, fontsize=11)
    fam = ", ".join(f"{PP.FAMILY_LABELS[k]} {_pct(s, 0)}" for k, s in zip(res.families["family"], res.families["share"]))
    fig.suptitle(f"Brique 6b : {res.bank['name']}, pool de {_musd(d.pool_notional, 0)} ({fam}), tranche {_pct(d.attach, 0)} - "
                 f"{_pct(d.detach, 0)}, {d.maturity} ans ; coupon juste {_pct(res.fair_coupon, 2)}",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG_DEAL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DEAL, dpi=130)
    plt.close(fig)


def plot_sensitivities(f: dict) -> None:
    """Quatre panneaux : coupon juste des 3 deals en fonction de l'attachement (epaisseur gardee), du
    multiplicateur de rho, du multiplicateur de perte attendue, et des degres de liberte de la
    copule de Student (point isole a droite : copule gaussienne)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("attach", "attachement de la tranche (% du pool ; epaisseur inchangee)", 100.0,
               "Attachement : le coupon tombe vite vers le rendement exige"),
              ("rho_multiplier", "multiplicateur de rho", 1.0, "rho : premieres pertes, le coupon BAISSE quand rho monte"),
              ("el_multiplier", "multiplicateur des pertes attendues", 1.0, "Pertes attendues : effet le plus fort"),
              ("student_df", "degres de liberte de la copule de Student (a droite : gaussienne)", 1.0,
               "Student : queue plus epaisse, coupon plus bas")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor=SURFACE)
    names = {k: r.deal.name for k, r in f["res"].items()}
    for ax, (what, xlabel, scale, title) in zip(axes.ravel(), panels):
        _style(ax)
        for (k, s), color in zip(f["sens"].items(), DEAL_COLORS):
            tab = s[what]
            x = np.arange(len(tab)) if what == "student_df" else scale * tab["value"].to_numpy(dtype=float)
            ax.plot(x, 100 * tab["fair_coupon"], color=color, lw=2, marker="o", ms=5.5, mec=SURFACE, mew=1.2,
                    label=names[k] if what == "attach" else None)
            if what == "student_df":
                g = 100 * f["res"][k].fair_coupon
                ax.scatter([len(tab) + 0.6], [g], s=64, color=color, edgecolors=SURFACE, linewidths=1.5, zorder=5)
                ax.set_xticks([*range(len(tab)), len(tab) + 0.6])
                ax.set_xticklabels([f"{v:g}" for v in tab["value"]] + ["gaussienne"])
            else:
                base = 100 * f["res"][k].fair_coupon
                ref = scale * (f["res"][k].deal.attach if what == "attach" else 1.0)
                ax.scatter([ref], [base], s=110, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=6)
            if what == "el_multiplier":                           # etiquette directe au bout de chaque courbe
                ax.text(x[-1] + 0.03, 100 * tab["fair_coupon"].iloc[-1], f"deal {names[k].split('.')[0]}", color=INK, fontsize=9,
                        va="center")
        ax.axhline(100 * f["cfg"]["pricer"]["required_yield"], color=MUTED, lw=1.0, ls=(0, (4, 3)))
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9.5)
        ax.set_ylabel("coupon juste (% par an)", color=MUTED, fontsize=9.5)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[1, 0].set_xlim(right=2.16)
    lo, hi = axes[0, 1].get_xlim()
    axes[0, 1].text(lo + 0.02 * (hi - lo), 100 * f["cfg"]["pricer"]["required_yield"] + 0.2, "rendement exige (pointilles)", color=MUTED,
                    fontsize=9, ha="left")
    fig.legend(loc="lower left", bbox_to_anchor=(0.01, 0.005), frameon=False, fontsize=10, labelcolor=INK, ncol=3,
               title="Un deal par couleur ; cercle noir = reglage du deal", title_fontsize=9.5, alignment="left")
    fig.suptitle("Brique 6b : sensibilite du coupon juste (memes scenarios economiques a chaque point, 50 000 trajectoires)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG_SENS, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tableaux generes
# ---------------------------------------------------------------------------
def rho_table(f: dict) -> list[str]:
    ret = f["ret"].set_index(["region", "family"])
    order = [r for r in PP.REGION_LABELS if r != PP.NATIONAL]
    order = sorted(order, key=lambda r: -ret.loc[(r, "re"), "ratio"])
    out = ["| | " + " | ".join(PP.REGION_LABELS[r] for r in order) + " | moyenne | national |",
           "|---" * (len(order) + 3) + "|"]
    for label, col, fam, nd in (("rapport, cible = national (ancien)", "ratio_national", "re", 2),
                                ("**rapport, cible = moyenne des regions (retenu)**", "ratio", "re", 2),
                                ("rho immobilier : ancien", "rho_national", "re", 3), ("rho immobilier : retenu", "rho", "re", 3),
                                ("rho entreprises : retenu", "rho", "ci", 3)):
        vals = [float(ret.loc[(r, fam), col]) for r in order]
        out.append(f"| {label} | " + " | ".join(_fr(v, nd) for v in vals) + f" | {_fr(float(np.mean(vals)), nd)} | "
                   f"{_fr(float(ret.loc[(PP.NATIONAL, fam), col]), nd)} |")
    return out


def deal_line(res: PX.PricingResult) -> str:
    d, b = res.deal, res.bank
    fam = " ; ".join(
        f"{PP.FAMILY_LABELS[r.family]} {_pct(r.share, 0)} : perte annee 1 {_pct(r.el_year1, 2)}, long terme {_pct(r.longrun, 2)}, "
        f"LGD {_pct(r.lgd, 0)}, rho {_fr(r.rho, 3)} (Bale {_fr(r.rho_basel, 3)})" for r in res.families.itertuples())
    reg = ", ".join(f"{PP.REGION_LABELS[r]} {_pct(w, 0)}" for r, w in res.params["regions"].items())
    group = "top 100" if b["group"] == "top100" else "hors top 100"
    return (f"- **{d.name}** ({b['name']}, CERT {b['cert']}, {group}, {b['risk_rank']}e sur {b['n_group']} par le risque, call "
            f"report du {b['quarter']}) : pool {_musd(d.pool_notional, 0)}, {reg} ; tranche {_pct(d.attach, 0)} - {_pct(d.detach, 0)} = "
            f"{_musd(res.params['tranche_notional_usd'], 0)}, {d.maturity} ans. {fam}.")


def deals_table(f: dict) -> list[str]:
    R = list(f["res"].values())
    out = ["| sortie | " + " | ".join(r.deal.name for r in R) + " |", "|---" * (len(R) + 1) + "|"]

    def row(label: str, fn) -> None:
        out.append(f"| {label} | " + " | ".join(fn(r) for r in R) + " |")

    row("perte attendue du pool par annee (% du pool)", lambda r: " / ".join(_fr(100 * x) for x in r.el_by_year["pool"]))
    row("perte cumulee du pool : attendue / 95e / 99e centile",
        lambda r: f"{_pct(r.pool['expected'], 2)} / {_pct(r.pool['q95'], 2)} / {_pct(r.pool['q99'], 2)}")
    row("**COUPON JUSTE** (± erreur Monte Carlo)", lambda r: f"**{_pct(r.fair_coupon, 2)}** (± {_fr(100 * r.fair_coupon_se)})")
    row("dont remuneration des pertes attendues (coupon juste - rendement exige)",
        lambda r: f"{_fr(1e4 * (r.fair_coupon - r.params['required_yield']), 0)} pb")
    row("coupon propose : decision, marge, valeur actuelle nette",
        lambda r: "aucun" if r.go is None else f"{_pct(r.deal.coupon, 2)} : **{'GO' if r.go else 'NO GO'}**, {_fr(r.margin_bp, 0, sign=True)} pb, "
                                               f"{_fr(r.npv * r.params['tranche_notional_usd'] / 1e6, 1, sign=True)} M$")
    row("perte de la tranche sur la duree (% de son nominal) : moyenne", lambda r: _pct(r.tranche["mean"]))
    row("VaR 95 % / 99 %", lambda r: f"{_pct(r.tranche['var95'])} / {_pct(r.tranche['var99'])}")
    row("ES 95 % / 99 %", lambda r: f"{_pct(r.tranche['es95'])} / {_pct(r.tranche['es99'])}")
    row("probabilite de perte totale de la tranche", lambda r: _pct(r.tranche["prob_wipeout"], 2))
    row("TRI (au coupon propose, sinon au coupon juste) : moyenne / mediane", lambda r: f"{_pct(r.irr['mean'])} / {_pct(r.irr['median'])}")
    row("TRI : 5e centile / 1er centile", lambda r: f"{_pct(r.irr['p5'])} / {_pct(r.irr['p1'])}")
    row("TRI negatif / sous le rendement exige (% des cas)",
        lambda r: f"{_pct(r.irr['prob_negative'])} / {_pct(r.irr['prob_below_required'])}")
    row("avertissements", lambda r: ", ".join(r.warning_codes) or "aucun")
    return out


def cashflow_table(res: PX.PricingResult) -> list[str]:
    c = res.cashflows
    out = ["| annee | perte attendue du pool | perte de la tranche | nominal restant en debut d'annee | coupon | remboursement | flux total | "
           "valeur actuelle |", "|---|---|---|---|---|---|---|---|"]
    for r in c.itertuples():
        out.append(f"| {r.year} | {_musd(r.pool_loss_usd, 2)} | {_musd(r.tranche_loss_usd, 2)} | {_musd(r.notional_begin_usd, 2)} | "
                   f"{_musd(r.coupon_usd, 2)} | {_musd(r.redemption_usd, 2)} | {_musd(r.cash_flow_usd, 2)} | {_musd(r.present_value_usd, 2)} |")
    return out


def options_table(f: dict) -> list[str]:
    R = f["res"]
    out = ["| reglage | " + " | ".join(r.deal.name for r in R.values()) + " |", "|---" * (len(R) + 1) + "|"]

    def cell(x, base=None) -> str:
        gap = "" if base is None else f" ({_fr(1e4 * (x.fair_coupon - base.fair_coupon), 0, sign=True)} pb)"
        return f"{_pct(x.fair_coupon, 2)}{gap} ; {_pct(x.tranche['prob_wipeout'], 2)} ; {_pct(x.pool['q99'], 1)}"

    out.append("| **par defaut** (rho estime, gaussienne, phi " + _fr(f["factor"]["phi"]) + ", demi-vie 2 ans) | "
               + " | ".join(cell(r) for r in R.values()) + " |")
    for name, by_deal in f["options"].items():
        out.append(f"| {name} | " + " | ".join(cell(by_deal[k], R[k]) for k in R) + " |")
    return out


def convergence_table(f: dict) -> list[str]:
    out = ["| trajectoires | coupon juste | tranche : VaR 95 % | ES 95 % | VaR 99 % | ES 99 % | pool : VaR 99 % | ES 99 % | temps d'un pricing |",
           "|---|---|---|---|---|---|---|---|---|"]

    def pm(r, c: str, nd: int = 2) -> str:
        return f"{_fr(100 * r[c], nd)} ± {_fr(100 * r[c + '_sd'], nd)}"

    for _, r in f["conv"].iterrows():
        out.append(f"| {_int(r['n_sims'])} | {pm(r, 'fair_coupon', 3)} | {pm(r, 'tranche_var95')} | "
                   f"{pm(r, 'tranche_es95')} | {pm(r, 'tranche_var99')} | {pm(r, 'tranche_es99')} | {pm(r, 'pool_q99')} | "
                   f"{pm(r, 'pool_es99')} | {_fr(r['seconds'])} s |")
    return out


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def write_report(verbose: bool = True) -> list[str]:
    f = facts()
    plot_deal(f)
    plot_sensitivities(f)
    R, old, opt, fac, cfg = f["res"], f["old_rho"], f["options"], f["factor"], f["cfg"]
    j, v, t = R["jpm_ci"], R["valley_cre"], R["texas_small"]
    ret = f["ret"][(f["ret"]["family"] == "total") & (f["ret"]["region"] != PP.NATIONAL)]
    y = cfg["pricer"]["required_yield"]
    conv = f["conv"].set_index("n_sims")
    per = f["persist"]

    def bp(a, b) -> str:
        return _fr(1e4 * (a.fair_coupon - b.fair_coupon), 0, sign=True) + " pb"

    L: list[str] = []
    L.append("# Brique 6b : pricer Monte Carlo d'une tranche de SRT finance")
    L.append("Genere par `uv run python -m srt_ml.pricer report` (code : src/srt_ml/pricer.py, report_6b.py ; reglages et deals d'exemple : "
             "config/pricer.yaml ; `uv run python -m srt_ml.pricer example` price les 3 deals). Taux en % par an ; pertes de la tranche en % "
             f"de son nominal ; rendement exige {_pct(y, 0)} (total, pas un spread) ; {_int(cfg['pricer']['n_sims'])} trajectoires, graine "
             "fixe. Figures : figures/6b_deal_exemple.png, figures/6b_sensibilites.png.")
    L.append("## 1. Effet de la decision (b) : retrecissement des rho regionaux vers la moyenne des regions")
    L += rho_table(f)
    L.append(f"- Rapport moyen des 9 regions {_fr(ret['ratio_national'].mean())} -> {_fr(ret['ratio'].mean())} : les rho regionaux montent de "
             f"{_fr(100 * (ret['ratio'].mean() / ret['ratio_national'].mean() - 1), 0)} % en moyenne (le plus : Centre nord-est et Atlantique "
             f"sud, mal estimes donc ramenes vers une cible plus haute). « National » ne change pas (pool reparti sur tout le pays). Effet sur "
             f"le coupon juste : deal 2 {_pct(old['valley_cre'].fair_coupon, 2)} -> {_pct(v.fair_coupon, 2)} ({bp(v, old['valley_cre'])}), "
             f"deal 3 {_pct(old['texas_small'].fair_coupon, 2)} -> {_pct(t.fair_coupon, 2)} ({bp(t, old['texas_small'])}) ; tranche effacee : "
             f"{_pct(old['valley_cre'].tranche['prob_wipeout'], 2)} -> {_pct(v.tranche['prob_wipeout'], 2)} et "
             f"{_pct(old['texas_small'].tranche['prob_wipeout'], 2)} -> {_pct(t.tranche['prob_wipeout'], 2)}. Decision (d) : phi = "
             f"{_fr(fac['phi'], 3)} (immobilier {_fr(fac['phi_by_family']['re'])}, entreprises {_fr(fac['phi_by_family']['ci'])}, consommation "
             f"{_fr(fac['phi_by_family']['con'])}, autres {_fr(fac['phi_by_family']['other'])} ; data/processed/pricer_factor.json).")
    L.append("## 2. Methode")
    L.append("- Contrat : l'investisseur verse le nominal de la tranche, (D - A) x pool ; coupon annuel sur le nominal restant en debut "
             "d'annee ; les pertes du pool au-dela de A reduisent ce nominal (capital et coupons futurs perdus) ; le reste est rembourse a "
             "l'echeance. Pas d'amortissement du pool ici (option ajoutee en 6c, desactivee par defaut ; voir docs/pricer_6c.md).")
    L.append("- Perte attendue par famille : annee 1 = `predict_bank` (regle retenue en 5d) ou saisie ; ensuite l'ecart a la perte de long "
             "terme du segment (famille x groupe de la banque, 6a) est divise par 2 tous les 2 ans (demi-vie) ; plancher a 0.")
    L.append("- PD annuelle = perte attendue / LGD. rho de la famille = rho(famille, region) de 6a, pondere par les regions du pool (saisies "
             "en regions ou en Etats) ; option rho de Bale (comparaison) ; multiplicateur.")
    L.append("- Un seul facteur economique pour toutes les familles, persistant : Z(1) ~ N(0, 1), Z(t) = phi Z(t-1) + racine(1 - phi^2) x "
             "alea. Chaque Z(t) reste N(0, 1) : la perte attendue de chaque annee est exactement celle de l'etape precedente, mais les "
             "mauvaises annees se suivent. Option phi = 0.")
    L.append("- Perte du pool de l'annee = somme des parts x LGD x Phi((Phi^-1(PD) - racine(rho) Z) / racine(1 - rho)) (pool de grande "
             "taille) ; pertes cumulees en % du pool initial ; perte de la tranche = min(max(cumul - A, 0), D - A).")
    L.append("- Copule de Student : part en defaut = Phi((racine(W) t_nu^-1(PD) - racine(rho) Z) / racine(1 - rho)), W ~ chi2(nu) / nu commune "
             "a tous les prets. W est tiree CHAQUE ANNEE : dans la copule elle appartient au tirage qui decide des defauts d'une annee (nos "
             "PD sont annuelles), et la persistance est deja portee par Z, estimee sur les donnees ; un W fige pour toute la duree ajouterait "
             f"une persistance qu'aucune donnee ne regle (option student_mixing = path : deal 1 a {_pct(f['path']['jpm_ci'].fair_coupon, 2)}, "
             f"99e centile du pool {_pct(f['path']['jpm_ci'].pool['q99'], 0)}).")
    L.append("- Coupon juste : la valeur actuelle esperee des flux, au rendement exige y, egale le nominal verse. Flux lineaires en coupon, "
             "donc calcul direct : c = (1 - E[nominal final] / (1+y)^T) / somme sur t de E[nominal debut t] / (1+y)^t. Go si coupon propose "
             ">= coupon juste (6c ajoute un second critere : TRI au 5e centile >= plancher) ; marge en points de base.")
    L.append("- TRI de chaque trajectoire par dichotomie vectorisee. Tirages par paires opposees (Z et -Z) : erreur Monte Carlo plus petite "
             "sur le coupon. Meme graine = memes resultats ; les sensibilites reutilisent les memes scenarios (courbes lisses).")
    L.append("- Garde-fous renvoyes comme avertissements : consommation + autres > 50 % du pool ; banque dans le decile le plus risque "
             f"(marge proposee : pertes x {_fr(cfg['pricer']['guards']['top_decile_el_multiplier'], 1)}, mesuree sur les plis 2000-2025 ; "
             "top 100 : « non valide ») ; famille hors du domaine d'entrainement ; perte saisie a plus du double ou moins de la moitie du "
             "modele ; rho de Bale (comparaison) plus bas que le rho estime ; prevision negative ramenee a 0 ; pool de moins de 250 M$ "
             "sans nombre de prets (6c). Tests : tests/test_pricer.py (accord avec "
             "la formule fermee de 6a a un an, a 1 % pres).")
    L.append("## 3. Trois deals d'exemple (vraies banques, pools et tranches inventes)")
    L += [deal_line(r) for r in R.values()]
    L += deals_table(f)
    L.append("- Pertes attendues par annee et par famille, deal 3 (% de l'encours de la famille) : " + " ; ".join(
        f"{PP.FAMILY_LABELS[k]} {' / '.join(_fr(100 * x) for x in t.el_by_year[k])}" for k in t.families["family"])
        + f". Deals 1 et 2 : une seule famille, voir la premiere ligne du tableau. Flux esperes du deal 3 (tranche de "
          f"{_musd(t.params['tranche_notional_usd'], 0)}, coupon juste {_pct(t.fair_coupon, 2)} ; la somme des valeurs actuelles redonne "
          f"le nominal verse) :")
    L += cashflow_table(t)
    L.append(f"- **Lecture : coupon juste = rendement exige ({_pct(y, 0)}) + de quoi compenser les pertes attendues : "
             f"{_fr(1e4 * (v.fair_coupon - y), 0)} a {_fr(1e4 * (j.fair_coupon - y), 0)} pb.** Deals 2 et 3 ({_pct(v.fair_coupon, 1)} et "
             f"{_pct(t.fair_coupon, 1)}) : dans l'ordre de grandeur des SRT de premieres pertes (taux court + 8 a 12 points, de memoire : A "
             f"VERIFIER). Deal 1 ({_pct(j.fair_coupon, 1)}) : trop haut pour un vrai SRT, parce que la tranche est mince pour ce pool : la "
             f"perte attendue cumulee ({_pct(j.pool['expected'], 1)} du pool) mange la moitie des {_pct(j.deal.detach, 0)} ; le modele donne la "
             f"perte de TOUT le portefeuille entreprises de la banque ({_pct(float(j.families['el_year1'].iloc[0]), 2)} par an), alors qu'un "
             f"pool SRT est selectionne : c'est le cas d'usage de la perte saisie (pertes attendues divisees par 3, soit "
             f"{_pct(float(f['selected'].families['el_year1'].iloc[0]), 2)} la premiere annee : coupon juste {_pct(f['selected'].fair_coupon, 1)}).")
    L.append("## 4. Effet de chaque option (coupon juste et ecart au reglage par defaut ; probabilite que la tranche soit effacee ; 99e "
             "centile de la perte cumulee du pool)")
    L += options_table(f)
    L.append(f"- **Pour une tranche de premieres pertes, tout ce qui ajoute de la dispersion (rho plus haut, Student, facteur persistant) "
             f"fait BAISSER le coupon juste et MONTER le risque de queue.** La perte de la tranche est plafonnee a son nominal : les tres "
             f"mauvaises trajectoires ne coutent pas plus, et il y a en echange plus de trajectoires presque sans perte (resultat classique : "
             f"tranche « longue correlation », comme la tranche equity d'un CDO ; valide par Sam le 15/11). Pour une tranche mezzanine c'est l'inverse (deal 1 en 6 % - 12 %, rho "
             f"x 0,5 / 1 / 2 : {' / '.join(_pct(x, 2) for x in f['mezz']['fair_coupon'])}). Le rho de Bale sert donc de COMPARAISON, pas de "
             f"scenario de precaution ; pour l'immobilier il est plus bas que le notre (0,15 contre {_fr(float(v.families['rho'].iloc[0]), 2)} : "
             f"avertissement). Demi-vie : effet fort quand la prevision est loin du long terme (deal 2 : "
             f"{_pct(float(v.families['el_year1'].iloc[0]), 2)} prevu contre {_pct(float(v.families['longrun'].iloc[0]), 2)}).")
    L.append(f"## 5. Convergence et temps de calcul (deal 3, {N_SEEDS} graines par taille ; ± = ecart type entre graines = erreur Monte Carlo)")
    L += convergence_table(f)
    L.append(f"- A 50 000 trajectoires le coupon juste est connu a {_fr(1e4 * conv.loc[50_000, 'fair_coupon_sd'], 1)} pb pres, les mesures de "
             f"queue a {_fr(100 * conv.loc[50_000, 'pool_q99_sd'], 2)} - {_fr(100 * conv.loc[50_000, 'tranche_var95_sd'], 1)} point pres ; "
             f"l'erreur est divisee par 3 environ a 500 000. VaR et ES 99 % de la tranche valent 100 % a toutes les tailles (tranche "
             f"effacee dans plus de 1 % des cas). Temps d'un pricing complet (avec TRI) : {_fr(f['t_50k'])} s a 50 000 trajectoires, "
             f"{_fr(f['t_500k'], 1)} s a 500 000 ({_fr(f['t_500k_student'], 1)} s en Student) ; premier appel : {_fr(f['t_first'], 1)} s de plus "
             f"(chargement des modeles) ; les 4 courbes de sensibilite d'un deal (28 pricings) : {_fr(f['t_sens'], 1)} s.")
    L.append("## Points douteux")
    L.append("- **Le coupon juste ne remunere pas le risque de queue** : flux ESPERES actualises a un rendement exige fixe. Deux deals de "
             "meme perte moyenne mais de queues tres differentes ont le meme coupon ; d'ou le paradoxe de la section 4. A decider : faire "
             "dependre le rendement exige de la queue (ES, probabilite d'effacement), ou ajouter un critere sur le 5e centile du TRI.")
    L.append(f"- **Niveaux probablement trop hauts** : pertes du portefeuille entier appliquees au pool ; encours constant pendant toute la "
             f"duree (un vrai pool s'amortit) ; retour vers une moyenne de long terme tiree par 2008-2011 (immobilier du top 100 : "
             f"{_pct(float(v.families['longrun'].iloc[0]), 2)}, mediane bien plus basse) : le deal 2 depend plus de cette moyenne et de la "
             f"demi-vie que de la prevision du modele. Rendement exige de {_pct(y, 0)} et coupons proposes : choisis pour l'exemple.")
    L.append(f"- **Persistance et correlation** : un AR(1) cale sur le retard 1 exagere les retards 2 et 3 (entreprises : "
             f"{_fr(per['ci']['acf'][1])} et {_fr(per['ci']['acf'][2])} observes contre {_fr(fac['phi'] ** 2)} et {_fr(fac['phi'] ** 3)}), donc "
             f"la queue des pertes cumulees sur 5 ans (ecart type du facteur cumule surestime de {_fr(100 * (per['ci']['ratio'] - 1), 0)} % "
             f"en entreprises, {_fr(100 * (per['re']['ratio'] - 1), 0)} % en immobilier) ; Z(1) est tire dans sa loi de long terme alors que "
             f"la prevision de l'annee 1 connait deja l'etat du cycle (dispersion surestimee) ; rho moyen des regions du pool : ignore la diversification "
             f"entre regions ; Student utilisee avec un rho estime en gaussien ; pool « de grande taille » discutable pour 150 M$ ; phi "
             f"corrige du biais de petit echantillon : {_fr(fac['phi_kendall'])}. Suites donnees en 6c (docs/pricer_6c.md) : qualite du "
             f"pool, critere sur le TRI au 5e centile, amortissement, nombre de prets, moyenne 2000-2025, rejeu des crises, controles.")
    if len(L) > MAX_LINES:
        raise RuntimeError(f"rapport trop long : {len(L)} lignes (maximum {MAX_LINES})")
    REPORT_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")
    if verbose:
        print(f"Rapport : {REPORT_FILE} ({len(L)} lignes) ; figures : {FIG_DEAL.name}, {FIG_SENS.name}")
    return L
