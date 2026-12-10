"""Brique 6c : RAPPORT (docs/pricer_6c.md) et figure (docs/figures/6c_rejeu_crises.png).

Commande : uv run python -m srt_ml.pricer report6c   (~30 s)

facts() rassemble les chiffres : effet des decisions a a f de Sam sur les 3 deals d'exemple
(config/pricer.yaml), rejeu des crises, controles de coherence recalcules ici (les memes que
tests/test_pricer_6c.py, mais sur les vrais deals). Tableaux et phrases chiffrees sont generes ; les
conclusions (texte en gras, limites) ont ete redigees a la main apres lecture des resultats.
"""

from __future__ import annotations

import numpy as np

from srt_ml import evaluation as E
from srt_ml import pricer as PX
from srt_ml import pricer_params as PP
from srt_ml import vasicek as V
from srt_ml.config import ROOT
from srt_ml.report_6b import _fr, _musd, _pct, _style

REPORT_FILE = ROOT / "docs" / "pricer_6c.md"
FIG_REPLAY = ROOT / "docs" / "figures" / "6c_rejeu_crises.png"
MAX_LINES = 60
INK, MUTED, SURFACE, GRID, BLUE, ORANGE, AQUA = E.INK, E.MUTED, E.SURFACE, E.GRID, E.BLUE, E.ORANGE, E.AQUA
CRISIS_COLORS = {"snl": ORANGE, "gfc": BLUE, "covid": AQUA}      # une crise = une couleur, sur les 3 panneaux
SHORT = {"jpm_ci": "1. JPMorgan", "valley_cre": "2. Valley", "texas_small": "3. Texas Bank"}


# ---------------------------------------------------------------------------
# Chiffres
# ---------------------------------------------------------------------------
def facts() -> dict:
    cfg = PP.load_config()
    ex = cfg["examples_6c"]
    deals = PX.example_deals()
    f: dict = {"cfg": cfg, "deals": deals, "ex": ex}
    f["res"] = {k: PX.price_deal(d, sensitivities=False) for k, d in deals.items()}
    # Le rapport documente le rejeu de 6c (base = long terme du segment) ; depuis le 10/12/2026 le rejeu par
    # defaut part de la prevision de la banque : garde a part pour la phrase de mise a jour de la section 2.
    f["replay_bank"] = {k: r.replays for k, r in f["res"].items()}
    for k, r in f["res"].items():
        r.replays = PX.replay_crises(deals[k], r, base="segment")

    def light(d, **ch):
        return PX.price(d.replace(**ch), light=True)

    f["basel"] = {k: light(d, rho_mode="basel") for k, d in deals.items()}
    f["quality"] = {q: {k: PX.price(d.replace(pool_quality=q)) for k, d in deals.items()} for q in ex["quality"]}
    f["recent"] = {k: PX.price(d.replace(longrun_mode="recent")) for k, d in deals.items()}
    f["amort"] = {a: {k: light(d, amortization=a) for k, d in deals.items()} for a in ex["amortization"]}
    f["loans"] = {n: {k: PX.price(d.replace(n_loans=n)) for k, d in deals.items()} for n in ex["n_loans"]}
    f["combo"] = {k: PX.price_deal(d.replace(pool_quality=0.5, amortization=0.15), sensitivities=False) for k, d in deals.items()}
    f["checks"] = checks(f)
    return f


def checks(f: dict) -> list:
    """Controles de coherence sur les deals d'exemple : (controle, resultat chiffre, reussi ou non)."""
    deals, R = f["deals"], f["res"]
    out = []

    att = {k: PX.sensitivity(d, "attach", [0.0, 0.01, 0.02, 0.04, 0.08])["fair_coupon"].to_numpy() for k, d in deals.items()}
    out.append(("coupon juste qui baisse quand l'attachement monte (0 / 1 / 2 / 4 / 8 %, epaisseur gardee)",
                " ; ".join(f"{SHORT[k].split('.')[0]} : " + " > ".join(_fr(100 * x, 1) for x in v) for k, v in att.items()),
                all(np.all(np.diff(v) < 0) for v in att.values())))

    j = deals["jpm_ci"].replace(coupon=None)
    first = PX.sensitivity(j, "rho_multiplier", [0.5, 1.0, 2.0])["fair_coupon"].to_numpy()
    mezz = PX.sensitivity(j.replace(attach=0.06, detach=0.12), "rho_multiplier", [0.5, 1.0, 2.0])["fair_coupon"].to_numpy()
    out.append(("rho x 0,5 / 1 / 2 (deal 1) : la premiere perte baisse, la mezzanine 6-12 % monte",
                f"0-8 % : {' / '.join(_fr(100 * x) for x in first)} ; 6-12 % : {' / '.join(_fr(100 * x) for x in mezz)}",
                bool(np.all(np.diff(first) < 0) and np.all(np.diff(mezz) > 0))))

    t = deals["texas_small"]
    edges = [0.0, 0.03, 0.10, 0.25, 1.0]
    parts = [PX.price(t.replace(attach=a, detach=d), light=True) for a, d in zip(edges[:-1], edges[1:])]
    total = sum(p.tranche["mean"] * (d - a) for p, a, d in zip(parts, edges[:-1], edges[1:]))
    out.append(("somme des pertes esperees des tranches 0-3, 3-10, 10-25, 25-100 % = perte esperee du pool (deal 3)",
                f"{_pct(total, 4)} contre {_pct(parts[0].pool['mean'], 4)}", bool(abs(total / parts[0].pool["mean"] - 1) < 1e-9)))

    one = PX.price(j.replace(maturity=1, phi=0.0, n_sims=500_000), light=True)
    fam = one.families.iloc[0]
    exact = V.tranche_expected_loss(j.attach, j.detach, fam["pd_year1"], fam["lgd"], fam["rho"])
    out.append(("Monte Carlo a T = 1, phi = 0 = formule fermee de 6a (deal 1, 500 000 trajectoires)",
                f"perte de la tranche {_pct(one.tranche['mean'], 3)} contre {_pct(exact, 3)}",
                bool(abs(one.tranche["mean"] / exact - 1) < 0.01)))

    q = f["quality"][0.5]
    out.append(("qualite du pool a 0,5 : le coupon juste baisse",
                " ; ".join(f"{SHORT[k].split('.')[0]} : {_fr(100 * R[k].fair_coupon)} -> {_fr(100 * q[k].fair_coupon)}" for k in deals),
                all(q[k].fair_coupon < R[k].fair_coupon for k in deals)))

    huge = PX.price(t.replace(n_loans=50_000_000), light=True)
    gap = 1e4 * (huge.fair_coupon - R["texas_small"].fair_coupon)
    out.append(("50 millions de prets = grand pool (deal 3)", f"ecart de coupon juste {_fr(gap, 1, sign=True)} pb", bool(abs(gap) < 2)))

    zero = PX.price(t.replace(amortization=0.0))
    out.append(("amortissement a 0 = chiffres de 6b (deal 3 ; moteur de 6b recalcule a la main dans les tests)",
                f"coupon juste {_pct(zero.fair_coupon, 2)}, encours constant", bool(np.allclose(zero.cashflows["pool_balance"], 1.0))))

    g = {k: r.replays[(r.replays["scenario"] == "gfc") & ~r.replays["lead"]].iloc[0] for k, r in R.items()}
    c = {k: r.replays[(r.replays["scenario"] == "covid") & ~r.replays["lead"]].iloc[0] for k, r in R.items()}
    out.append(("rejeu de la crise financiere : perte de la tranche au-dessus de la moyenne du Monte Carlo",
                " ; ".join(f"{SHORT[k].split('.')[0]} : {_pct(g[k]['tranche_loss'], 0)} contre {_pct(R[k].tranche['mean'], 0)}" for k in deals)
                + " (Covid : EN DESSOUS, " + " / ".join(_pct(c[k]["tranche_loss"], 0) for k in deals) + ")",
                all(g[k]["tranche_loss"] > R[k].tranche["mean"] for k in deals)))

    lows = []
    for d in deals.values():
        for ch in ({}, {"amortization": 0.3}, {"n_loans": 300}, {"copula": "student", "el_multiplier": 3.0}):
            cash = PX.price(d.replace(**ch)).cashflows
            lows.append(float(cash[["notional_begin", "redemption", "pool_balance", "tranche_loss", "pool_loss"]].to_numpy().min()))
    out.append(("aucun nominal ni encours negatif (3 deals x 4 reglages ; chaque trajectoire verifiee dans les tests)",
                f"minimum {_fr(min(lows), 4)}", bool(min(lows) >= 0)))
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_replays(f: dict) -> None:
    """Un panneau par deal : perte cumulee de la tranche annee par annee. Fond gris = Monte Carlo
    (bandes mediane - 75e, 75e - 95e, 95e - 99e centile, trait gris = moyenne) ; une ligne par crise
    rejouee (depart au debut de la crise), etiquetee a son extremite."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crises = PX.crises()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), facecolor=SURFACE, sharey=True)
    for ax, (k, res) in zip(axes, f["res"].items()):
        _style(ax)
        by = res.tranche_by_year
        x = np.concatenate([[0], by["year"].to_numpy()])

        def col(name: str) -> np.ndarray:
            return np.concatenate([[0.0], 100 * by[name].to_numpy()])

        for lo, hi, alpha in (("p50", "p75", 0.34), ("p75", "p95", 0.22), ("p95", "p99", 0.11)):
            ax.fill_between(x, col(lo), col(hi), color=MUTED, alpha=alpha, lw=0)
        ax.plot(x, col("mean"), color=MUTED, lw=1.6, ls=(0, (4, 3)))
        rp = res.replays[~res.replays["lead"]]
        ends = []
        for r in rp.itertuples():
            y = np.concatenate([[0.0], 100 * np.asarray(r.tranche_cum_by_year)])
            ax.plot(x, y, color=CRISIS_COLORS[r.scenario], lw=2, marker="o", ms=5.5, mec=SURFACE, mew=1.2)
            ends.append([y[-1], crises[r.scenario]["short"], r])
        ends = [[e[0], f"{e[1]} : {_pct(e[2].tranche_loss, 0)}", INK] for e in ends]
        ends.append([col("mean")[-1], f"moyenne MC : {_pct(res.tranche['mean'], 0)}", MUTED])
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):                               # etiquettes ecartees d'au moins 7 points, vers le haut
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 7.0)
        ends[-1][0] = min(ends[-1][0], 100.0)                       # ... puis vers le bas si on depasse le cadre
        for i in range(len(ends) - 2, -1, -1):
            ends[i][0] = min(ends[i][0], ends[i + 1][0] - 7.0)
        for pos, label, color in ends:
            ax.text(x[-1] + 0.12, pos, label, color=color, fontsize=9.5, va="center")
        ax.set_xlim(0, x[-1] + 2.1)
        ax.set_xticks(x)
        ax.set_ylim(-2, 104)
        ax.set_xlabel("annee du deal", color=MUTED, fontsize=9.5)
        d = res.deal
        ax.set_title(f"{d.name}\ntranche {_pct(d.attach, 0)} - {_pct(d.detach, 0)}, {d.maturity} ans ; "
                     f"{rp['segment'].iloc[0]}", loc="left", color=INK, fontsize=10.5)
    axes[0].set_ylabel("perte cumulee de la tranche (% de son nominal)", color=MUTED, fontsize=9.5)
    handles = [plt.Line2D([], [], color=CRISIS_COLORS[k], lw=2, marker="o", ms=5.5, mec=SURFACE, label=c["label"])
               for k, c in crises.items()]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.6, ls=(0, (4, 3)), label="Monte Carlo : moyenne"),
                plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.3, lw=0, label="Monte Carlo : mediane au 99e centile (3 bandes : 50-75, 75-95, 95-99)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.005), frameon=False, fontsize=9.5, labelcolor=INK, ncol=5)
    fig.suptitle("Brique 6c : rejeu des crises historiques sur les 3 deals d'exemple (pertes reelles du segment, en multiple de sa "
                 "moyenne de long terme), sur fond de Monte Carlo", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    FIG_REPLAY.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_REPLAY, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tableaux
# ---------------------------------------------------------------------------
def decisions_table(f: dict) -> list[str]:
    R, keys = f["res"], list(f["res"])
    out = ["| reglage | " + " | ".join(R[k].deal.name for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]

    def row(label: str, fn) -> None:
        out.append(f"| {label} | " + " | ".join(fn(k) for k in keys) + " |")

    def gap(x, k) -> str:
        return f"{_pct(x.fair_coupon, 2)} ({_fr(1e4 * (x.fair_coupon - R[k].fair_coupon), 0, sign=True)} pb)"

    row("**reglage de 6b** : coupon juste ; tranche effacee", lambda k: f"**{_pct(R[k].fair_coupon, 2)}** ; {_pct(R[k].tranche['prob_wipeout'], 2)}")
    row("(a) rho de Bale (comparaison) : coupon juste ; tranche effacee",
        lambda k: f"{gap(f['basel'][k], k)} ; {_pct(f['basel'][k].tranche['prob_wipeout'], 2)}")
    for q in f["ex"]["quality"][1:]:
        row(f"(b) qualite du pool {_fr(q)} : coupon juste ; tranche effacee",
            lambda k, q=q: f"{gap(f['quality'][q][k], k)} ; {_pct(f['quality'][q][k].tranche['prob_wipeout'], 2)}")
    row("(c) TRI au 5e centile, au coupon juste", lambda k: _pct(PX.price(R[k].deal.replace(coupon=None)).irr["p5"]))
    row("(c) coupon minimal du critere de queue (plancher 0 %) ; avec qualite 0,5",
        lambda k: f"**{_pct(R[k].tail_coupon, 2)}** ; {_pct(f['quality'][0.5][k].tail_coupon, 2)}")
    row("(c) verdict au coupon propose", lambda k: "aucun coupon propose" if R[k].go is None else
        f"{_pct(R[k].deal.coupon, 0)} : **{R[k].verdict}** (coupon juste : {'oui' if R[k].go_fair else 'non'} ; queue : "
        f"{'oui' if R[k].go_tail else 'non'})")
    row("(d) moyenne 2000-2025 : perte de long terme du pool ; coupon juste",
        lambda k: f"{_pct(float(R[k].families['share'] @ R[k].families['longrun']), 2)} -> "
                  f"{_pct(float(f['recent'][k].families['share'] @ f['recent'][k].families['longrun']), 2)} ; {gap(f['recent'][k], k)}")
    for a in f["ex"]["amortization"][1:]:
        row(f"(e) amortissement {_pct(a, 0)} par an : coupon juste ; perte cumulee attendue du pool",
            lambda k, a=a: f"{gap(f['amort'][a][k], k)} ; {_pct(f['amort'][a][k].pool['mean'], 2)}")
    for n in f["ex"]["n_loans"]:
        row(f"(f) {n} prets : coupon juste ; tranche effacee".replace("3000", "3 000"),
            lambda k, n=n: f"{gap(f['loans'][n][k], k)} ; {_pct(f['loans'][n][k].tranche['prob_wipeout'], 2)}")
    row("qualite 0,5 + amortissement 15 % : coupon juste ; coupon minimal de queue",
        lambda k: f"{_pct(f['combo'][k].fair_coupon, 2)} ; {_pct(f['combo'][k].tail_coupon, 2)}")
    return out


def replay_table(f: dict) -> list[str]:
    out = ["| deal | crise | annees rejouees | multiple moyen du pool par annee | perte du pool | perte de la tranche | TRI | rang dans le "
           "Monte Carlo | depart un an avant le pic : annees ; perte de la tranche ; TRI |", "|---" * 9 + "|"]
    for k, res in f["res"].items():
        rp = res.replays
        for key, c in PX.crises().items():
            a = rp[(rp["scenario"] == key) & ~rp["lead"]].iloc[0]
            b = rp[(rp["scenario"] == key) & rp["lead"]].iloc[0]

            def yrs(r) -> str:
                y = [v for v in r["years"] if v is not None]
                return f"{y[0]}-{y[-1]}" + (f" + {len(r['years']) - len(y)} an(s) a la moyenne" if len(y) < len(r["years"]) else "")

            out.append(f"| {SHORT[k]} | {c['short']} | {yrs(a)} | {' / '.join(_fr(m, 1) for m in a['multiples'])} | {_pct(a['pool_loss'], 2)} | "
                       f"**{_pct(a['tranche_loss'], 0)}** = {_musd(a['tranche_loss_usd'], 0)} | {_pct(a['irr'])} | {_fr(100 * a['mc_percentile'], 0)}e "
                       f"centile | {yrs(b)} ; {_pct(b['tranche_loss'], 0)} ; {_pct(b['irr'])} |")
    return out


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def _gfc(replays) -> float:
    return float(replays[(replays["scenario"] == "gfc") & ~replays["lead"]].iloc[0]["tranche_loss"])


def _rr(replays) -> float:
    return float(replays[(replays["scenario"] == "gfc") & ~replays["lead"]].iloc[0]["relative_risk"])


def write_report(verbose: bool = True) -> list[str]:
    f = facts()
    plot_replays(f)
    R, Q, ex = f["res"], f["quality"], f["ex"]
    j, v, t = R["jpm_ci"], R["valley_cre"], R["texas_small"]
    y = f["cfg"]["pricer"]["required_yield"]
    L: list[str] = []
    L.append("# Brique 6c : decisions de Sam sur 6b, rejeu des crises, controles de coherence")
    L.append("Genere par `uv run python -m srt_ml.pricer report6c` (code : src/srt_ml/pricer.py, report_6c.py ; reglages : config/pricer.yaml ; "
             f"tests : tests/test_pricer_6c.py). Memes 3 deals que docs/pricer_6b.md, rendement exige {_pct(y, 0)}, 50 000 trajectoires. "
             "Figure : figures/6c_rejeu_crises.png. Fonction unique pour le dashboard : `PX.price_deal(deal)` (documentee en tete de pricer.py).")
    L.append("## 1. Effet des decisions a a f (un reglage change a la fois ; ecart au reglage de 6b entre parentheses)")
    L += decisions_table(f)
    L.append("- **(a) Premiere perte = tranche « longue correlation »** (comme la tranche equity d'un CDO) : quand rho monte, le coupon juste "
             "BAISSE et la queue s'epaissit. L'option s'appelle desormais « rho de Bale (comparaison) » ; plus aucune mention de precaution.")
    L.append(f"- **(b) Qualite du pool** (`pool_quality`, 0,2 a 2) : multiplie la prevision du modele et la perte de long terme du segment, pas "
             f"les valeurs saisies. JPMorgan, facteurs {' ; '.join(_fr(q) for q in ex['quality'])} : coupon juste "
             f"{' / '.join(_pct(Q[q]['jpm_ci'].fair_coupon, 1) for q in ex['quality'])} ; tranche effacee "
             f"{' / '.join(_pct(Q[q]['jpm_ci'].tranche['prob_wipeout'], 2) for q in ex['quality'])} ; TRI au 5e centile (au coupon propose "
             f"de 20 %) {' / '.join(_pct(Q[q]['jpm_ci'].irr['p5']) for q in ex['quality'])} ; coupon minimal de queue "
             f"{' / '.join(_pct(Q[q]['jpm_ci'].tail_coupon, 1) for q in ex['quality'])}. C'est le reglage qui compte le plus.")
    L.append("- **(c) Deuxieme critere** (`irr_floor`, 0 % par defaut) : GO seulement si coupon propose >= coupon juste ET TRI au 5e centile >= "
             "plancher. Le coupon minimal du critere de queue se calcule directement (95e centile, sur les trajectoires, du coupon qui "
             f"ramene chacune au plancher). **Avec un plancher de 0 % il est bien au-dessus du coupon juste ({_pct(t.tail_coupon, 1)} a "
             f"{_pct(j.tail_coupon, 1)}) : c'est lui qui decide, sauf pour un pool de bonne qualite.**")
    L.append(f"- **(d)** Moyenne 1985-2025 gardee par defaut ; option `longrun_mode=\"recent\"` (2000-2025) : effet faible "
             f"({' / '.join(_fr(1e4 * (f['recent'][k].fair_coupon - R[k].fair_coupon), 0, sign=True) for k in R)} pb). **(e)** Amortissement "
             "(`amortization`) : chaque annee les prets sains sont rembourses a ce taux, les pertes portent sur l'encours restant ; la "
             "tranche de l'investisseur ne s'amortit pas (amortissement sequentiel). Effet fort : a 15 % par an le coupon juste perd "
             f"{' / '.join(_fr(-1e4 * (f['amort'][0.15][k].fair_coupon - R[k].fair_coupon), 0) for k in R)} pb. **(f)** Nombre de prets "
             f"(`n_loans`) : defauts tires dans une loi binomiale sachant le facteur. Deal de 150 M$ : {ex['n_loans'][0]} prets, coupon "
             f"{_fr(1e4 * (f['loans'][ex['n_loans'][0]]['texas_small'].fair_coupon - t.fair_coupon), 0, sign=True)} pb, tranche effacee "
             f"{_pct(t.tranche['prob_wipeout'], 2)} -> {_pct(f['loans'][ex['n_loans'][0]]['texas_small'].tranche['prob_wipeout'], 2)}, ecart "
             f"type de la perte du pool {_pct(t.pool['std'], 2)} -> {_pct(f['loans'][ex['n_loans'][0]]['texas_small'].pool['std'], 2)} ; 3 000 "
             "prets : aucun effet visible. Le risque commun (facteur) domine la chance propre a chaque pret ; avertissement `small_pool` "
             "sous 250 M$ si le nombre de prets n'est pas saisi.")
    L.append("## 2. Rejeu des crises (scenarios deterministes : « et si la crise recommencait au debut du deal »)")
    L.append("- Methode : pertes annuelles reelles du segment (famille x groupe de la banque ; regions du pool pour une banque hors top 100, "
             "serie nationale pour le top 100), divisees par leur moyenne 1985-2025 = multiples ; perte de la famille dans le pool = multiple "
             "x perte de long terme du pool (apres qualite du pool). Crise finie avant l'echeance : retour a la moyenne (multiple 1). La "
             "prevision du modele n'est pas utilisee. TRI au coupon propose (deals 1 et 2 : 20 % et 14 %), sinon au coupon juste (deal 3).")
    gfc = {k: (r.replays, f["replay_bank"][k]) for k, r in R.items()}
    L.append("- Mise a jour 10/12/2026 (decisions Sam) : le rejeu tient desormais compte par defaut du risque de la banque face a "
             "ses pairs d'aujourd'hui (`replay_base=\"bank\"` : multiples x perte de long terme du pool x facteur = prevision de la "
             "banque / prevision moyenne de son segment au meme trimestre, ponderee par les encours, comme l'hybride, borne a "
             "[0,25 ; 3] dans config/pricer.yaml car des pairs aux pertes tres faibles le feraient exploser ; l'ecart au "
             "facteur 1 s'estompe avec la demi-vie ; une banque moyenne rejoue la crise telle quelle, et c'est elle que montre le tableau, "
             "`replay_base=\"segment\"`) : cette correction leve la limite « rejeu independant de la prevision » (crise financiere, "
             "perte de la tranche, banque moyenne -> la banque : " + " ; ".join(
                 f"{SHORT[k].split('. ')[1]} {_pct(_gfc(old), 0)} -> {_pct(_gfc(new), 0)} (facteur {_fr(_rr(new), 2)})"
                 for k, (old, new) in gfc.items()) + ").")
    L += replay_table(f)
    L.append(f"- **Caisses d'epargne et crise financiere : pertes de tranche de {_pct(min(r.replays[r.replays['scenario'].isin(['snl', 'gfc']) & ~r.replays['lead']]['tranche_loss'].min() for r in R.values()), 0)} "
             f"a 100 %, TRI negatif dans {int((np.concatenate([r.replays[r.replays['scenario'].isin(['snl', 'gfc'])]['irr'].to_numpy() for r in R.values()]) < 0).sum())} "
             f"rejeux sur 12 ; le deal immobilier (2) est efface dans les deux cas** (pertes immobilieres du top 100 a 5 "
             "fois leur moyenne en 2009-2010, tranche de 5 %). **Le Covid est un NON-evenement pour le credit bancaire** : pertes sous la "
             "moyenne de long terme, perte de tranche sous la moyenne du Monte Carlo. Deal 3 (Texas) : la crise locale est celle des annees "
             "1980 (petrole, immobilier), deja en cours en 1988, d'ou un depart « avant le pic » plus dur ; la crise de 2008 y a ete moderee. "
             "Les rejeux des deux grandes crises tombent entre le 70e et le 100e centile du Monte Carlo : le Monte Carlo les contient.")
    L.append("## 3. Controles de coherence (recalcules ici sur les deals d'exemple ; les memes, plus stricts, dans tests/test_pricer_6c.py)")
    L.append("| controle | resultat | reussi |")
    L.append("|---|---|---|")
    L += [f"| {a} | {b} | {'oui' if ok else '**NON**'} |" for a, b, ok in f["checks"]]
    L.append("- Autres tests : coupon place au coupon minimal de queue -> TRI au 5e centile = plancher ; verdict GO seulement si les deux "
             "criteres passent ; encours moyen proche de (1 - amortissement)^(t - 1) ; multiples du rejeu = ceux du panel ; peu de prets = "
             "meme perte moyenne, plus de dispersion.")
    L.append("## Limites restantes")
    L.append(f"- **Le plancher de 0 % au 5e centile est tres exigeant pour une premiere perte** : aux reglages de 6b la tranche est effacee dans "
             f"{_pct(t.tranche['prob_wipeout'], 1)} a {_pct(j.tranche['prob_wipeout'], 1)} des cas, il faut un coupon de "
             f"{_pct(t.tail_coupon, 0)} a {_pct(j.tail_coupon, 0)}. Avec un pool de qualite 0,5 amorti a 15 % : "
             f"{' / '.join(_pct(f['combo'][k].tail_coupon, 1) for k in R)} (coupons justes "
             f"{' / '.join(_pct(f['combo'][k].fair_coupon, 1) for k in R)}). Plancher et centile sont a regler par l'investisseur.")
    L.append("- **Qualite du pool et amortissement sont des saisies, pas des estimations** : aucune donnee publique sur les pools SRT ; 0,5 et "
             "15 % sont des illustrations. Ensemble ils divisent la remuneration des pertes (coupon juste - rendement exige) par 2,5 a 3 : le niveau du coupon depend "
             "plus de ces deux curseurs que du modele. Amortissement : sequentiel, taux constant, pas de remboursements anticipes ni de "
             "periode de rechargement.")
    L.append("- **Rejeu** : multiples du segment entier, pas du pool ; top 100 sans regions (deal 2 : immobilier du New Jersey traite comme "
             "l'immobilier national des grandes banques) ; perte de long terme comme base, donc un pool dont la prevision est basse (deal 2 : "
             "0,11 % prevu) est rejoue a partir de 0,49 % ; « un an avant le pic » depend de la fenetre de dates choisie.")
    L.append("- **Nombre de prets** : prets de meme taille, LGD fixe ; un pool concentre sur quelques gros prets est plus risque que ce "
             "tirage. Restent de 6b : AR(1) qui exagere la persistance aux retards 2-3, rho moyen des regions, rendement exige de 10 % et "
             "ordres de grandeur du marche a verifier, LGD consommation a verifier.")
    if len(L) > MAX_LINES:
        raise RuntimeError(f"rapport trop long : {len(L)} lignes (maximum {MAX_LINES})")
    REPORT_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")
    if verbose:
        print(f"Rapport : {REPORT_FILE} ({len(L)} lignes) ; figure : {FIG_REPLAY.name}")
    return L
