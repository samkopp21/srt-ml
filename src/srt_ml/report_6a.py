"""Brique 6a : RAPPORT (docs/pricer_6a.md) et figures (docs/figures/6a_rho_regions.png,
6a_distribution_pool.png).

Commande : uv run python -m srt_ml.pricer_params report   (apres build)

facts() rassemble les chiffres (relus depuis les fichiers ecrits par pricer_params.build, plus
quelques recalculs de sensibilite) ; tableaux et phrases chiffrees sont generes ; les conclusions
(texte en gras, limites) ont ete redigees a la main apres lecture des resultats.
"""

from __future__ import annotations

import numpy as np

from srt_ml import evaluation as E
from srt_ml import pricer_params as PP
from srt_ml import vasicek as V
from srt_ml.config import ROOT

REPORT_FILE = ROOT / "docs" / "pricer_6a.md"
FIG_RHO = ROOT / "docs" / "figures" / "6a_rho_regions.png"
FIG_POOL = ROOT / "docs" / "figures" / "6a_distribution_pool.png"
MAX_LINES = 60
INK, MUTED, SURFACE, GRID, BLUE, ORANGE, AQUA = E.INK, E.MUTED, E.SURFACE, E.GRID, E.BLUE, E.ORANGE, E.AQUA
N, T, F = PP.NATIONAL, PP.TOTAL, PP.FAMILIES


def _fr(x: float, nd: int = 2, sign: bool = False) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def _pct(x: float, nd: int = 1) -> str:
    return _fr(100.0 * x, nd) + " %"


def _musd(x: float) -> str:
    return _fr(x / 1e6, 1) + " M$"


# ---------------------------------------------------------------------------
# Chiffres
# ---------------------------------------------------------------------------
def example(cfg: dict) -> dict:
    """Exemple chiffre : pool d'une famille, PD = perte de long terme du segment / LGD."""
    ex = cfg["example"]
    lgd = PP.lgd_for(ex["family"])
    loss = PP.longrun_for(ex["family"], ex["group"]) / 100.0
    pd_ = loss / lgd
    rho = PP.rho_for(ex["family"])
    main = V.tranche_summary(ex["attach"], ex["detach"], pd_, lgd, rho, ex["notional"], ex["quantile"])
    alts = {r: V.tranche_summary(ex["attach"], ex["detach"], pd_, lgd, r, ex["notional"], ex["quantile"])
            for r in ex["rho_alternatives"]}
    basel = V.basel_rho(cfg["basel"][ex["family"]]["class"], pd_)
    return {"cfg": ex, "lgd": lgd, "loss": loss, "pd": pd_, "rho": rho, "main": main, "alts": alts,
            "basel_rho": basel,
            "basel": V.tranche_summary(ex["attach"], ex["detach"], pd_, lgd, basel, ex["notional"], ex["quantile"])}


def mixed_pool() -> dict:
    """Pool a la composition moyenne des banques hors top 100, pertes de long terme : PD, LGD et
    rho equivalents, et ecart de la tranche 0-8 % avec le calcul exact a un facteur commun."""
    cfg = PP.load_config()
    w = PP.family_weights(PP.load("annual"), "hors_top100")
    lgds = [PP.lgd_for(f) for f in F]
    pds = [PP.longrun_for(f, "hors_top100") / 100.0 / g for f, g in zip(F, lgds)]
    rhos = [PP.rho_for(f) for f in F]
    eq = V.equivalent_pool(w.to_numpy(), pds, lgds, rhos)
    a, d = cfg["example"]["attach"], cfg["example"]["detach"]
    return {"weights": w, "eq": eq,
            "approx": V.tranche_expected_loss(a, d, eq["pd"], eq["lgd"], eq["rho"]),
            "exact": V.multi_family_tranche_el(a, d, w.to_numpy(), pds, lgds, rhos),
            "var_approx": float(V.loss_var(0.99, eq["pd"], eq["lgd"], eq["rho"])),
            "var_exact": V.multi_family_var(0.99, w.to_numpy(), pds, lgds, rhos)}


def facts() -> dict:
    cfg = PP.load_config()
    a, lr, rho, ret = PP.load("annual"), PP.load("longrun"), PP.load("rho"), PP.load("retained")
    f: dict = {"cfg": cfg, "annual": a, "lr": lr, "rho": rho, "ret": ret, "factor": PP.factor()}
    f["nat"] = rho[rho["region"] == N].set_index(["scope", "family"])
    f["reg"] = rho[(rho["scope"] == cfg["rho"]["region_scope"]) & (rho["region"] != N)].set_index(["region", "family"])
    # sensibilite aux LGD (toutes multipliees par 0,75 ou 1,25) et au plancher, rho national par famille
    scope = cfg["rho"]["family_scope"]
    sub = a[(a["scope"] == scope) & (a["region"] == N)]
    f["lgd_sens"] = {s: PP.estimate_all(sub, lgd_scale=s).set_index("family")["rho_probit"] for s in (0.75, 1.25)}
    f["floor_sens"] = {fl: {k: PP.rho_probit(sub[sub["family"] == k].sort_values("year")["dr"].to_numpy(), fl)[0]
                            for k in PP.SERIES} for fl in (0.0001, 0.0005)}
    f["example"] = example(cfg)
    f["mixed"] = mixed_pool()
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


def plot_rho(f: dict) -> None:
    """Trois panneaux : (1) rho par region sur les pertes totales, brut et retreci ; (2) idem pour
    l'immobilier ; (3) rho national par famille contre les correlations de Bale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    reg, nat, cfg = f["reg"], f["nat"], f["cfg"]
    scope = cfg["rho"]["region_scope"]
    order = reg.xs("re", level="family")["rho_shrunk"].sort_values().index.tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, fam, title in ((axes[0], T, "Pertes totales, par region"), (axes[1], "re", "Immobilier, par region")):
        _style(ax)
        ax.grid(axis="x", color=GRID, alpha=0.6, lw=0.6)
        d = reg.xs(fam, level="family").loc[order]
        y = np.arange(len(order))
        national = float(nat.loc[(scope, fam), "rho_probit"])
        target = float(d["target"].iloc[0])
        ax.axvline(national, color=MUTED, lw=1.0, ls=(0, (2, 3)))
        ax.text(national, -0.42, f"national {_fr(national, 3)} ", color=MUTED, fontsize=9, va="center", ha="right")
        ax.axvline(target, color=INK, lw=1.2, ls=(0, (4, 3)))
        ax.text(target, len(order) - 0.35, f" cible : moyenne des regions {_fr(target, 3)}", color=INK, fontsize=9, va="center")
        ax.hlines(y, d["rho_probit"] - d["se_boot"], d["rho_probit"] + d["se_boot"], color=MUTED, lw=1.4, alpha=0.7)
        ax.scatter(d["rho_probit"], y, s=62, facecolors=SURFACE, edgecolors=MUTED, linewidths=1.8, zorder=3,
                   label="brut (trait : ± 1 erreur type, bootstrap)")
        ax.scatter(d["rho_shrunk"], y, s=62, color=BLUE, edgecolors=SURFACE, linewidths=1.2, zorder=4,
                   label="retreci vers la moyenne des regions")
        ax.set_yticks(y)
        ax.set_yticklabels([PP.REGION_LABELS[r] for r in order] if ax is axes[0] else [], color=INK, fontsize=9.5)
        ax.set_ylim(-0.6, len(order) - 0.1)
        ax.set_xlim(left=0)
        ax.set_xlabel("rho", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0.0, -0.13), frameon=False, fontsize=9.5, labelcolor=INK, ncol=2)

    ax = axes[2]
    _style(ax)
    ax.grid(axis="x", color=GRID, alpha=0.6, lw=0.6)
    y = np.arange(len(F))[::-1]
    for yi, fam in zip(y, F):
        b = cfg["basel"][fam]
        row = nat.loc[(cfg["rho"]["family_scope"], fam)]
        lo, hi = b["low"], max(b["high"], b["low"] + 0.004)
        ax.hlines(yi - 0.16, lo, hi, color=ORANGE, lw=7, alpha=0.9, label="Bale IRB (fourchette)" if fam == F[0] else None)
        ax.hlines(yi + 0.16, row["rho_probit"] - row["se_boot"], row["rho_probit"] + row["se_boot"], color=MUTED, lw=1.4, alpha=0.7)
        ax.scatter([row["rho_probit"]], [yi + 0.16], s=62, color=BLUE, edgecolors=SURFACE, linewidths=1.2, zorder=4,
                   label="notre estimation (± 1 erreur type)" if fam == F[0] else None)
        ax.text(row["rho_probit"] + row["se_boot"] + 0.006, yi + 0.16, _fr(float(row["rho_probit"]), 3), color=INK,
                fontsize=9, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([PP.FAMILY_LABELS[k] for k in F], color=INK, fontsize=9.5)
    ax.set_ylim(-0.7, len(F) - 0.3)
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("rho", color=MUTED, fontsize=9)
    ax.set_title("National, par famille, contre Bale", loc="left", color=INK, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.11), frameon=False, fontsize=9.5, labelcolor=INK, ncol=1)
    fig.suptitle("Brique 6a : correlation rho de Vasicek estimee sur les pertes annuelles 1985-2025 "
                 "(regions : banques hors top 100, Etat du siege)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG_RHO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_RHO, dpi=130)
    plt.close(fig)


def plot_pool(f: dict) -> None:
    """Densite de la perte du pool de l'exemple pour 3 valeurs de rho ; attachement et detachement
    de la tranche marques ; point = VaR 99 % de chaque courbe."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = f["example"]
    c = ex["cfg"]
    rhos = sorted([*c["rho_alternatives"], ex["rho"]])
    colors = dict(zip(rhos, (AQUA, BLUE, ORANGE)))
    x_max = max(c["detach"] * 1.3, 0.10)
    x = np.linspace(1e-5, x_max, 1500)
    fig, ax = plt.subplots(figsize=(11, 6.6), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)
    top = 0.0
    for r in rhos:
        dens = V.loss_pdf(x, ex["pd"], ex["lgd"], r)
        top = max(top, float(dens.max()))
        s = V.tranche_summary(c["attach"], c["detach"], ex["pd"], ex["lgd"], r, c["notional"], c["quantile"])
        kept = " (retenu)" if r == ex["rho"] else ""
        wipe = _pct(s["prob_wipeout"], 3) if s["prob_wipeout"] >= 5e-6 else "moins de 0,001 %"
        label = (f"rho = {_fr(r, 3 if r == ex['rho'] else 2)}{kept} : VaR 99 % du pool {_pct(s['pool_var'])}, "
                 f"probabilite de depasser {_pct(c['detach'], 0)} : {wipe}")
        ax.plot(100 * x, dens, color=colors[r], lw=2.6 if r == ex["rho"] else 1.8, label=label)
        v = s["pool_var"]
        ax.scatter([100 * v], [float(V.loss_pdf(v, ex["pd"], ex["lgd"], r))], s=64, color=colors[r],
                   edgecolors=SURFACE, linewidths=1.5, zorder=5)
    ax.set_ylim(0, top * 1.08)
    ax.axvspan(100 * c["attach"], 100 * c["detach"], color=BLUE, alpha=0.05, lw=0)
    for edge, name in ((c["attach"], "attachement"), (c["detach"], "detachement")):
        ax.axvline(100 * edge, color=INK, lw=1.3, ls=(0, (4, 3)))
        ax.text(100 * edge + 0.08, top * 1.04, f"{name} {_pct(edge, 0)}", color=INK, fontsize=9.5, va="top")
    el = ex["pd"] * ex["lgd"]
    ax.axvline(100 * el, color=MUTED, lw=1.0)
    ax.text(100 * el + 0.08, top * 0.93, f"perte attendue {_pct(el, 2)}\n(la meme pour les 3 rho)", color=MUTED, fontsize=9, va="top")
    ax.set_xlim(-0.15, 100 * x_max)
    ax.set_xlabel("perte du pool sur un an (% du pool)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("densite", color=MUTED, fontsize=9.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.12), frameon=False, fontsize=9.5, labelcolor=INK,
              title="Une courbe par valeur de rho ; le point marque la VaR 99 % du pool", title_fontsize=9.5, alignment="left")
    ax.set_title(f"Brique 6a : loi de la perte d'un pool de prets aux entreprises (PD {_pct(ex['pd'], 2)}, LGD {_pct(ex['lgd'], 0)}), "
                 f"tranche {_pct(c['attach'], 0)} - {_pct(c['detach'], 0)} en bleu clair", loc="left", color=INK, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG_POOL, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tableaux generes
# ---------------------------------------------------------------------------
def lgd_table(f: dict) -> list[str]:
    cfg = f["cfg"]
    out = ["| famille | LGD | source | statut |", "|---|---|---|---|"]
    for k in F:
        s = cfg["lgd_sources"][k]
        out.append(f"| {PP.FAMILY_LABELS[k]} ({k}) | {_pct(PP.lgd_for(k), 0)} | {s['source']} | "
                   f"{'a verifier' if s['verify'] else 'reference reglementaire'} |")
    sub = " ; ".join(f"{PP.FAMILY_LABELS.get(k, 'credit auto')} {_pct(v, 0)}" for k, v in cfg["lgd_subtypes"].items())
    out.append(f"- Sous-types, pour plus tard (tous a verifier, sources dans config/pricer.yaml) : {sub}.")
    return out


def longrun_table(f: dict) -> list[str]:
    lr = f["lr"]
    nat = lr[lr["region"] == N].set_index(["scope", "family"])
    out = ["| famille | top 100 | hors top 100 | toutes | mediane (toutes) | pire annee (toutes) | moyenne 2000-2025 (toutes) | « pooled » (toutes) |",
           "|---|---|---|---|---|---|---|---|"]
    for k in [T, *F]:
        r = nat.loc[("toutes", k)]
        out.append(f"| {PP.FAMILY_LABELS[k]} | {_fr(nat.loc[('top100', k), 'mean'])} | {_fr(nat.loc[('hors_top100', k), 'mean'])} | "
                   f"{_fr(r['mean'])} | {_fr(r['median'])} | {_fr(r['max'])} ({int(r['year_max'])}) | {_fr(r['mean_recent'])} | {_fr(r['pooled'])} |")
    sub = " ; ".join(f"{PP.FAMILY_LABELS[k]} {_fr(nat.loc[('top100', k), 'mean'])} / {_fr(nat.loc[('hors_top100', k), 'mean'])}"
                     for k in PP.SUBTYPES)
    first = f["cfg"]["longrun"]["subtype_first_year"]
    out.append(f"- Sous-types depuis {first} (top 100 / hors top 100) : {sub}.")
    reg = lr[(lr["scope"] == "hors_top100") & (lr["region"] != N)].pivot(index="region", columns="family", values="mean")
    parts = []
    for k in [T, "re", "ci"]:
        parts.append(f"{PP.FAMILY_LABELS[k]} de {_fr(reg[k].min())} ({PP.REGION_LABELS[reg[k].idxmin()]}) a "
                     f"{_fr(reg[k].max())} ({PP.REGION_LABELS[reg[k].idxmax()]})")
    out.append("- Par region (hors top 100, moyenne 1985-2025) : " + " ; ".join(parts) + ".")
    return out


def family_rho_table(f: dict) -> list[str]:
    nat, cfg = f["nat"], f["cfg"]
    scope = cfg["rho"]["family_scope"]
    head = ("| famille | moments Phi^-1 (retenu) | ± erreur type | max. de vraisemblance | moments directs | top 100 / hors top 100 | "
            "corrige de l'autocorrelation | conditionnel a 1 an | Bale IRB |")
    out = [head, "|---|---|---|---|---|---|---|---|---|"]
    for k in [*F, T]:
        r = nat.loc[(scope, k)]
        basel = cfg["basel"][k]["label"] if k in cfg["basel"] else "-"
        out.append(f"| {PP.FAMILY_LABELS[k]} | **{_fr(r['rho_probit'], 3)}** | {_fr(r['se_boot'], 3)} | {_fr(r['rho_mle'], 3)} | "
                   f"{_fr(r['rho_direct'], 3)} | {_fr(nat.loc[('top100', k), 'rho_probit'], 3)} / "
                   f"{_fr(nat.loc[('hors_top100', k), 'rho_probit'], 3)} | {_fr(r['rho_adj'], 3)} | {_fr(r['rho_ar1'], 3)} | {basel} |")
    return out


def region_rho_table(f: dict) -> list[str]:
    reg, ret = f["reg"], f["ret"].set_index(["region", "family"])
    head = ("| region | pertes totales : brut | ± erreur type | poids w | retreci | immobilier : brut | retreci | "
            "rapport retenu | rho retenu immobilier | entreprises | consommation | ancienne version (cible = national) : rapport | "
            "rho immobilier |")
    out = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ret.xs(T, level="family")["ratio"].drop(N).sort_values(ascending=False).index
    for r in order:
        t, re = reg.loc[(r, T)], reg.loc[(r, "re")]
        out.append(f"| {PP.REGION_LABELS[r]} | {_fr(t['rho_probit'], 3)} | {_fr(t['se_boot'], 3)} | {_fr(t['weight'])} | "
                   f"{_fr(t['rho_shrunk'], 3)} | {_fr(re['rho_probit'], 3)} | {_fr(re['rho_shrunk'], 3)} | "
                   f"{_fr(ret.loc[(r, T), 'ratio'])} | {_fr(ret.loc[(r, 're'), 'rho'], 3)} | {_fr(ret.loc[(r, 'ci'), 'rho'], 3)} | "
                   f"{_fr(ret.loc[(r, 'con'), 'rho'], 3)} | {_fr(ret.loc[(r, T), 'ratio_national'])} | "
                   f"{_fr(ret.loc[(r, 're'), 'rho_national'], 3)} |")
    nat = f["nat"]
    scope = f["cfg"]["rho"]["region_scope"]
    out.append(f"| National (pool reparti sur tout le pays) | {_fr(nat.loc[(scope, T), 'rho_probit'], 3)} | "
               f"{_fr(nat.loc[(scope, T), 'se_boot'], 3)} | - | - | "
               f"{_fr(nat.loc[(scope, 're'), 'rho_probit'], 3)} | - | 1,00 | {_fr(ret.loc[(N, 're'), 'rho'], 3)} | "
               f"{_fr(ret.loc[(N, 'ci'), 'rho'], 3)} | {_fr(ret.loc[(N, 'con'), 'rho'], 3)} | 1,00 | {_fr(ret.loc[(N, 're'), 'rho'], 3)} |")
    return out


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def write_report(verbose: bool = True) -> list[str]:
    f = facts()
    plot_rho(f)
    plot_pool(f)
    cfg, nat, reg, ret = f["cfg"], f["nat"], f["reg"], f["ret"].set_index(["region", "family"])
    fs, rs = cfg["rho"]["family_scope"], cfg["rho"]["region_scope"]
    lr = f["lr"][f["lr"]["region"] == N].set_index(["scope", "family"])
    ex, mx = f["example"], f["mixed"]
    m, c = ex["main"], ex["cfg"]
    lo = min(ex["alts"])
    rho_f = {k: float(nat.loc[(fs, k), "rho_probit"]) for k in PP.SERIES}
    floors_re = reg.xs("re", level="family")["n_floored"]
    worst = reg.xs("re", level="family")["rho_probit"].idxmax()
    lowest_total = reg.xs(T, level="family")["rho_probit"].idxmin()
    r2 = f["ret"][(f["ret"]["region"] != N) & f["ret"]["family"].isin(F)]
    ac = nat.loc[fs, "autocorr"]
    w = mx["weights"]

    L: list[str] = []
    L.append("# Brique 6a : formule fermee de Vasicek, LGD, pertes de long terme et correlation rho")
    L.append("Genere par `uv run python -m srt_ml.pricer_params report` (apres `build`, 15 s ; code : src/srt_ml/vasicek.py, "
             "pricer_params.py, report_6a.py ; reglages : config/pricer.yaml). Banques commerciales, groupes du controle 3f, "
             f"{int(nat['n_years'].iloc[0])} annees {cfg['longrun']['first_year']}-{cfg['longrun']['last_year']}. Pertes en % par an. "
             "Figures : figures/6a_rho_regions.png, figures/6a_distribution_pool.png. Fichiers : data/processed/pricer_longrun.parquet, "
             "pricer_annual_rates.parquet, pricer_rho.parquet, pricer_rho_retained.parquet, pricer_factor.json. Mis a jour le 15/11 "
             "(decisions de Sam sur 6a : cible du retrecissement, facteur persistant).")
    L.append("")
    L.append("## 1. LGD de reference (curseurs du dashboard, pas des verites)")
    L += lgd_table(f)
    L.append(f"- Usage : taux de defaut implicite = pertes / LGD (les pertes FDIC sont nettes des recuperations). Valeurs de Bale (45, 40 et 35 %) "
             f"controlees dans le texte consolide (CRE32) ; seule la consommation n'a pas de reference reglementaire. Sensibilite de rho a des LGD "
             f"toutes multipliees par 0,75 ou 1,25 : immobilier {_fr(f['lgd_sens'][0.75]['re'], 3)} / {_fr(f['lgd_sens'][1.25]['re'], 3)}, "
             f"entreprises {_fr(f['lgd_sens'][0.75]['ci'], 3)} / {_fr(f['lgd_sens'][1.25]['ci'], 3)} : le choix de la LGD deplace peu rho.")
    L.append("")
    L.append("## 2. Pertes de long terme (cibles du retour a la moyenne de 6b)")
    L += longrun_table(f)
    L.append(f"- **La moyenne est tiree par les crises : la mediane est bien plus basse (immobilier {_fr(lr.loc[('toutes', 're'), 'median'])} "
             f"contre {_fr(lr.loc[('toutes', 're'), 'mean'])}).** Moyenne = moyenne des 41 taux annuels, chacun calcule en dollars (somme des "
             f"pertes / encours moyen). Le top 100 perd plus que le reste, sauf en entreprises ; « autres » du top 100 est gonfle par 1987-91 "
             f"(dette des pays en developpement : {_fr(lr.loc[('top100', 'other'), 'mean'])} contre {_fr(lr.loc[('top100', 'other'), 'mean_recent'])} "
             f"depuis 2000). Mediane, moyenne recente et « pooled » sont dans le fichier, comme variantes pour 6b.")
    L.append("")
    L.append("## 3. Correlation rho")
    L.append(f"- Series annuelles de taux de defaut implicites, plancher de {_fr(cfg['rho']['dr_floor'] * 1e4, 0)} points de base (une annee "
             f"a pertes nulles ou negatives n'a pas d'image par Phi^-1 ; immobilier : {int(nat.loc[(fs, 're'), 'n_floored'])} annees sur 41 au "
             f"national). Erreur type : bootstrap par blocs de {cfg['rho']['bootstrap']['block_years']} ans, {cfg['rho']['bootstrap']['n']} tirages. "
             f"National par famille, toutes banques :")
    L += family_rho_table(f)
    L.append(f"- **Maximum de vraisemblance et moments de Phi^-1 sont le meme estimateur** : dans le modele, Phi^-1(taux de defaut) suit une "
             f"loi normale de variance v = rho / (1 - rho), donc rho = v / (1 + v) ; la vraisemblance divise la variance par n au lieu de "
             f"n - 1 (ecart de 2 %), ce que l'optimisation numerique confirme. La vraie comparaison est avec les moments directs (variance des "
             f"taux eux-memes) : memes ordres de grandeur, ecart le plus net en immobilier ({_fr(float(nat.loc[(fs, 're'), 'rho_direct']), 3)} "
             f"contre {_fr(rho_f['re'], 3)}), sensible aux annees presque sans perte (plancher a 1 ou 5 points de base : "
             f"{_fr(f['floor_sens'][0.0001]['re'], 3)} / {_fr(f['floor_sens'][0.0005]['re'], 3)}).")
    L.append(f"- **Face a Bale : meme ordre des familles ; immobilier au-dessus ({_fr(rho_f['re'], 2)} contre 0,15), entreprises en dessous "
             f"({_fr(rho_f['ci'], 2)} contre 0,12-0,24), consommation au bas de la fourchette ({_fr(rho_f['con'], 2)} contre 0,03-0,16).** "
             f"Plausible : Bale est volontairement prudent pour les entreprises, et notre immobilier contient construction et immobilier "
             f"commercial, avec 2008-2011. Par region (banques hors top 100), tri par rapport retenu :")
    L += region_rho_table(f)[:-1]
    rt =f["ret"][(f["ret"]["family"] == T) & (f["ret"]["region"] != N)]
    L.append(f"- **Retrecissement vers la MOYENNE DES 9 REGIONS (decision Sam, 15/11), et non plus vers le national** : rho retreci = cible + "
             f"w x (rho region - cible), w = tau2 / (tau2 + erreur type^2), tau2 = dispersion des rho regionaux autour de la cible - moyenne "
             f"des erreurs types^2 (plancher 0) : une region mal estimee est ramenee a la cible. Raison : le rho national (hors top 100 : "
             f"pertes totales {_fr(float(nat.loc[(rs, T), 'rho_probit']), 3)}, immobilier {_fr(float(nat.loc[(rs, 're'), 'rho_probit']), 3)}) "
             f"est abaisse par la diversification entre regions, dont les crises ne tombent pas en meme temps ; la moyenne des regions est plus "
             f"haute ({_fr(reg.xs(T, level='family')['rho_probit'].mean(), 3)} et {_fr(reg.xs('re', level='family')['rho_probit'].mean(), 3)}) "
             f"et un pool SRT est concentre. Effet : rapport moyen des regions {_fr(rt['ratio_national'].mean())} -> {_fr(rt['ratio'].mean())} "
             f"(de {_fr(rt['ratio'].min())} a {_fr(rt['ratio'].max())} ; ancienne version dans les deux dernieres colonnes et dans les fichiers : "
             f"ratio_national, rho_national). « National » (rapport 1) reste le choix d'un pool reparti sur tout le pays.")
    L.append(f"- **rho(region, famille) retenu = rho national de la famille x rapport de la region** (4 + 9 parametres au lieu de 36 ; bornes "
             f"{_fr(cfg['rho']['rho_min'])} - {_fr(cfg['rho']['rho_max'])}). Rapport = moyenne sur les 4 familles, ponderee par les encours "
             f"(immobilier {_pct(w['re'], 0)}), de rho retreci de la famille dans la region / rho national de la famille. Il n'est PAS mesure "
             f"sur les pertes totales, faussees par la composition des portefeuilles : {PP.REGION_LABELS[worst]} a le rho immobilier le plus "
             f"haut ({_fr(float(reg.loc[(worst, 're'), 'rho_probit']), 3)}) mais le rho total le plus bas "
             f"({_fr(float(reg.loc[(lowest_total, T), 'rho_probit']), 3)}), les banques de cartes de l'Utah lissant le total (le rapport y "
             f"vaudrait {_fr(float(ret.loc[(worst, T), 'ratio_total']))} au lieu de {_fr(float(ret.loc[(worst, T), 'ratio']))}). Correlation avec "
             f"les 36 cases estimees directement puis retrecies : {_fr(r2['rho'].corr(r2['rho_direct_shrunk']))}.")
    L.append("")
    L.append("## 4. Formule fermee et exemple chiffre")
    L.append("- vasicek.py : dans l'etat Z de l'economie, part du pool en defaut = Phi((Phi^-1(PD) - racine(rho) Z) / racine(1 - rho)) ; perte "
             "= LGD x cette part. VaR(q) = LGD x Phi((Phi^-1(PD) + racine(rho) Phi^-1(q)) / racine(1 - rho)). ES et perte attendue d'une "
             "tranche [A, D] : formules exactes a la loi normale a deux variables, verifiees par integration numerique et par un Monte Carlo "
             "sur un pool de 5 000 prets (tests/test_vasicek.py).")
    L.append(f"- **Exemple : pool de {_fr(c['notional'] / 1e9, 0)} Md$ de prets aux entreprises d'une banque hors top 100, tranche "
             f"{_pct(c['attach'], 0)} - {_pct(c['detach'], 0)} ({_musd(m['tranche_notional'])}), horizon 1 an.** Perte de long terme "
             f"{_pct(ex['loss'], 2)}, LGD {_pct(ex['lgd'], 0)}, donc PD {_pct(ex['pd'], 2)} ; rho {_fr(ex['rho'], 3)}. Perte attendue de la "
             f"tranche : {_pct(m['tranche_el'])} de son nominal = {_musd(m['tranche_el_usd'])} (toute la perte attendue du pool). VaR 99 % : "
             f"pool {_pct(m['pool_var'], 2)}, tranche {_pct(m['tranche_var'])} = {_musd(m['tranche_var_usd'])}. ES 99 % : tranche "
             f"{_pct(m['tranche_es'])} = {_musd(m['tranche_es_usd'])}. Probabilite d'effacer la tranche : {_pct(m['prob_wipeout'], 3)}. "
             f"Avec le rho de Bale ({_fr(ex['basel_rho'], 3)}) : VaR {_pct(ex['basel']['tranche_var'])}, ES {_pct(ex['basel']['tranche_es'])} ; "
             f"avec rho = {_fr(lo)} : {_pct(ex['alts'][lo]['tranche_var'])} et {_pct(ex['alts'][lo]['tranche_es'])}. La perte attendue de "
             f"cette tranche epaisse ne depend presque pas de rho ; rho joue sur la queue.")
    L.append(f"- Pool de plusieurs familles (equivalent_pool, pour la formule fermee seulement ; 6b simule chaque famille) : PD = moyenne "
             f"ponderee par les encours ; LGD = perte attendue / PD (perte attendue conservee) ; rho = celui qui conserve la variance de la "
             f"perte quand toutes les familles suivent le meme facteur (prudent). Composition moyenne hors top 100 : PD {_pct(mx['eq']['pd'], 2)}, "
             f"LGD {_pct(mx['eq']['lgd'])}, rho {_fr(mx['eq']['rho'], 3)} ; VaR 99 % du pool {_pct(mx['var_approx'], 2)} contre "
             f"{_pct(mx['var_exact'], 2)} pour le calcul exact ({_fr(100 * (mx['var_approx'] / mx['var_exact'] - 1), 0, sign=True)} %).")
    L.append("")
    L.append("## Limites et points douteux")
    L.append(f"- **41 points annuels tres autocorreles ({_fr(ac[F].min(), 2)} a {_fr(ac[F].max(), 2)}) : en pratique 4 ou 5 cycles.** Erreurs "
             f"types de 0,01 a 0,05 ; la variance est sous-estimee d'environ un quart (rho corrige : immobilier "
             f"{_fr(float(nat.loc[(fs, 're'), 'rho_adj']), 2)}, entreprises {_fr(float(nat.loc[(fs, 'ci'), 'rho_adj']), 2)}). A l'inverse, une fois "
             f"connue l'annee precedente, l'alea a un an est bien plus petit (rho conditionnel {_fr(float(nat.loc[fs, 'rho_ar1'][F].min()), 2)} a "
             f"{_fr(float(nat.loc[fs, 'rho_ar1'][F].max()), 2)}). Decision du 15/11 pour 6b : facteur PERSISTANT, Z(t) = phi Z(t-1) + "
             f"racine(1 - phi^2) x alea, phi = {_fr(f['factor']['phi'], 2)} = autocorrelation a un an de Phi^-1(taux de defaut), moyenne des "
             f"familles ponderee par les encours (pricer_factor.json ; corrige du biais de petit echantillon : {_fr(f['factor']['phi_kendall'], 2)}).")
    L.append("- Region = Etat du siege : ne vaut que pour les banques hors top 100, seules utilisees pour les regions. Cible du "
             "retrecissement : reglage rho.shrink_target (regional_mean ou national). rho national de la "
             "famille = toutes banques, proche du top 100 et au-dessus du hors top 100 (prudent pour une petite banque).")
    L.append("- LGD constante : toute la variation des pertes est attribuee aux defauts alors qu'en crise la LGD monte aussi ; c'est un "
             "« rho de pertes », coherent dans le pricer mais pas comparable terme a terme a Bale. LGD consommation et sous-types a verifier "
             "(config/pricer.yaml) ; LGD immobilier 20 % dans Bale III final : non verifie.")
    L.append(f"- Plancher de 2 points de base : pese sur l'immobilier (Montagnes et Pacifique : {int(floors_re.max())} annees planchees). "
             f"« Autres » peu fiable ({_fr(float(nat.loc[('hors_top100', 'other'), 'rho_probit']), 2)} hors top 100, "
             f"{_fr(float(nat.loc[('top100', 'other'), 'rho_probit']), 2)} top 100). Vasicek = loi normale, queue mince : copule de Student en 6b.")
    if len(L) > MAX_LINES:
        raise RuntimeError(f"rapport trop long : {len(L)} lignes (maximum {MAX_LINES})")
    REPORT_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")
    if verbose:
        print(f"Rapport : {REPORT_FILE} ({len(L)} lignes) ; figures : {FIG_RHO.name}, {FIG_POOL.name}")
    return L


def dump_facts() -> None:
    """Affiche les chiffres utiles a la redaction (pas de gros tableau)."""
    f = facts()
    ex, mx = f["example"], f["mixed"]
    for line in lgd_table(f) + longrun_table(f) + family_rho_table(f) + region_rho_table(f):
        print(line)
    print("exemple", {k: round(v, 5) for k, v in ex["main"].items()})
    print("alts", {r: (round(s["pool_var"], 4), round(s["tranche_var"], 3), round(s["tranche_es"], 3), round(s["tranche_el"], 4))
                   for r, s in ex["alts"].items()}, "basel", round(ex["basel_rho"], 3),
          {k: round(ex["basel"][k], 4) for k in ("pool_var", "tranche_var", "tranche_es", "tranche_el")})
    print("mixte", mx["weights"].round(3).to_dict(), {k: round(v, 4) for k, v in mx["eq"].items()},
          round(mx["approx"], 5), round(mx["exact"], 5), round(mx["var_approx"], 5), round(mx["var_exact"], 5))
    print("lgd_sens", {s: v.round(3).to_dict() for s, v in f["lgd_sens"].items()})
    print("floor_sens", {fl: {k: round(v, 3) for k, v in d.items()} for fl, d in f["floor_sens"].items()})
    reg, ret = f["reg"], f["ret"]
    print("moyenne des rho regionaux bruts (total, re)", round(reg.xs(T, level="family")["rho_probit"].mean(), 3),
          round(reg.xs("re", level="family")["rho_probit"].mean(), 3))
    r2 = ret[(ret["region"] != N) & ret["family"].isin(F)]
    print("retenu vs direct retreci : corr", round(r2["rho"].corr(r2["rho_direct_shrunk"]), 3),
          "ecart abs moyen", round((r2["rho"] - r2["rho_direct_shrunk"]).abs().mean(), 3))
    print("ratio vs ratio_total", ret[ret["family"] == T].set_index("region")[["ratio", "ratio_total"]].round(2).to_dict())
    print("autocorr nat", f["nat"]["autocorr"].round(2).to_dict())
    print("floored", f["nat"]["n_floored"].to_dict(), "reg re", reg.xs("re", level="family")["n_floored"].to_dict())


if __name__ == "__main__":
    dump_facts()
