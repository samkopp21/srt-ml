"""Brique 5d : RAPPORT (docs/model_5d.md) et figure (docs/figures/5d_familles.png).

Commande : uv run python -m srt_ml.families report   (apres run, ar, hybrid)

facts() rassemble les chiffres (relus depuis les fichiers ecrits par families.py) ; tableaux et
phrases chiffrees sont generes ; les conclusions (COMMENTARY) ont ete redigees a la main apres
lecture des resultats.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml.config import ROOT

REPORT_FILE = ROOT / "docs" / "model_5d.md"
FIGURE_FILE = ROOT / "docs" / "figures" / "5d_familles.png"
MAX_LINES = 60
ALL = "2000-2025"
SUB = [p for p in E.PERIODS if p != ALL]
TOTAL_MODELS = ["naive", "lgbm", "hybrid", "hybrid_small"]
LABELS = {"naive": "naif", "lgbm": "LightGBM (lgbm)", "hybrid": "hybride, deux groupes",
          "hybrid_small": "hybride, hors top 100 seulement", "ar_panel": "AR panel (t)"}
INK, MUTED, SURFACE, GRID, BLUE, ORANGE = E.INK, E.MUTED, E.SURFACE, E.GRID, E.BLUE, E.ORANGE


def facts() -> dict:
    f: dict = {"total": FA.evaluate("total"), "alert": FA.alert(), "fam": {}, "fred": {}, "n": {}, "folds": {}}
    for k in FA.FAMILIES:
        f["fam"][k] = FA.evaluate(k)
        f["n"][k] = int(f["fam"][k]["bank"].loc[(ALL, "lgbm"), "n"])
        f["folds"][k] = pd.read_parquet(FA.folds_file(k))
        if k in FA.FRED_BY_FAMILY:
            f["fred"][k] = FA.fred_comparison(k, f["fam"][k]["series"])
    f["coh"] = FA.coherence_stats(FA.coherence_table())
    f["coh_retained"] = FA.coherence_stats(FA.coherence_table(FA.RETAINED_NAME, FA.RETAINED_NAME))
    return f


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def plot_families(f: dict) -> None:
    """Une ligne par famille, deux colonnes (hors top 100, top 100) : realise du panel et previsions
    agregees en dollars (ponderees par l'encours de la famille), hors echantillon."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [("hors_top100", "hors top 100"), ("top100", "top 100")]
    fig, axes = plt.subplots(len(FA.FAMILIES), 2, figsize=(13.5, 12.5), facecolor=SURFACE, sharex=True)
    for i, k in enumerate(FA.FAMILIES):
        s = f["fam"][k]["series"]
        for j, (g, glabel) in enumerate(cols):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=MUTED, labelsize=8.5)
            ax.grid(axis="y", color=GRID, alpha=0.6, lw=0.6)
            ax.set_axisbelow(True)
            sub = s[s["group"] == g]
            real = sub[sub["model"] == "lgbm"].set_index("REPDTE")["realized"].sort_index()
            ax.plot(real.index, real.to_numpy(), color=INK, lw=2.2, label="realise du panel (t+1..t+4)")
            for m, lab, color in (("lgbm", "LightGBM de la famille, agrege", BLUE),
                                  ("ar_panel", "AR panel de la famille", ORANGE)):
                x = sub[sub["model"] == m].set_index("REPDTE")["forecast"].sort_index()
                ax.plot(x.index, x.to_numpy(), color=color, lw=2.0 if m == "lgbm" else 1.6, label=lab)
            kept = "hybride retenu (niveau = AR panel)" if g in FA.RETAINED.get(k, ()) else "LightGBM retenu"
            ax.set_title(f"{FA.FAMILY_LABELS[k]}, {glabel} : {kept}", loc="left", color=INK, fontsize=10.5)
            ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
            if j == 0:
                ax.set_ylabel("pertes (% annualise)", color=MUTED, fontsize=9)
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel("trimestre de prevision t (la cible porte sur t+1..t+4)", color=MUTED, fontsize=9)
    fig.suptitle("Brique 5d : pertes par famille de prets, prevision agregee en dollars contre le realise, "
                 "hors echantillon 2000-2025", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tableaux et phrases generes
# ---------------------------------------------------------------------------
def _fr(x: float, nd: int = 2, sign: bool = False) -> str:
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace(".", ",")


def hybrid_table(f: dict) -> list[str]:
    t, al = f["total"], f["alert"]
    bank, bg, dol = t["bank"], t["bank_group"], t["dol"]
    lines = ["| modele | par banque RMSE | R2 vs naif | R2 top 100 | R2 hors top 100 | $ toutes | $ top 100 | "
             "$ hors top 100 | AUC faillites | faillites dans le decile le plus risque |", "|---|" + "---|" * 9]
    for m in [*TOTAL_MODELS, "ar_panel"]:
        d = " | ".join(f"{dol.loc[(ALL, g, m), 'rmse']:.3f}" for g in ("toutes", "top100", "hors_top100"))
        if m == "ar_panel":
            lines.append(f"| {LABELS[m]} | - | - | - | - | {d} | - | - |")
            continue
        r2 = ["-" if m == "naive" else f"{x:+.2f}" for x in (
            bank.loc[(ALL, m), "r2_vs_naive"], bg.loc[(ALL, "top100", m), "r2_vs_naive"],
            bg.loc[(ALL, "hors_top100", m), "r2_vs_naive"])]
        lines.append(f"| {LABELS[m]} | {bank.loc[(ALL, m), 'rmse']:.3f} | " + " | ".join(r2) + f" | {d} | "
                     f"{al[m]['auc_fail']:.3f} | {al[m]['fail_top_decile']:.0%} |")
    return lines


def hybrid_period_line(f: dict) -> str:
    bank, dol = f["total"]["bank"], f["total"]["dol"]
    return ("- Par periode (" + " / ".join(SUB) + "). $ toutes : " + " ; ".join(
        f"{LABELS[m].split(' (')[0]} " + " / ".join(f"{dol.loc[(p, 'toutes', m), 'rmse']:.2f}" for p in SUB)
        for m in ("lgbm", "hybrid_small", "ar_panel")) + ". R2 par banque vs naif : " + " ; ".join(
        f"{LABELS[m].split(' (')[0]} " + " / ".join(f"{bank.loc[(p, m), 'r2_vs_naive']:+.2f}" for p in SUB)
        for m in ("lgbm", "hybrid_small")) + ".")


def family_table(f: dict) -> list[str]:
    lines = ["| famille | lignes de test | par banque RMSE naif | lgbm | R2 vs naif | R2 plaf. | $ hors top 100 : "
             "naif | lgbm | AR panel | $ top 100 : naif | lgbm | AR panel | $ toutes : lgbm | retenu |",
             "|---|" + "---|" * 13]
    for k in FA.FAMILIES:
        e = f["fam"][k]
        bank, dol = e["bank"], e["dol"]
        cells = [f"{FA.FAMILY_LABELS[k]} ({k})", f"{f['n'][k]:,}", f"{bank.loc[(ALL, 'naive'), 'rmse']:.3f}",
                 f"{bank.loc[(ALL, 'lgbm'), 'rmse']:.3f}", f"{bank.loc[(ALL, 'lgbm'), 'r2_vs_naive']:+.2f}",
                 f"{e['bank_capped'].loc[(ALL, 'lgbm'), 'r2_vs_naive']:+.2f}"]
        for g in ("hors_top100", "top100"):
            cells += [f"{dol.loc[(ALL, g, m), 'rmse']:.3f}" for m in ("naive", "lgbm", "ar_panel")]
        cells += [f"{dol.loc[(ALL, 'toutes', 'lgbm'), 'rmse']:.3f}",
                  f"{dol.loc[(ALL, 'toutes', FA.RETAINED_NAME), 'rmse']:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def family_period_lines(f: dict) -> list[str]:
    out = []
    for g, lab in (("hors_top100", "hors top 100"), ("top100", "top 100")):
        out.append(f"- $ {lab}, lgbm contre AR panel par periode (" + " / ".join(SUB) + ") : " + " ; ".join(
            f"{k} " + " / ".join(f"{f['fam'][k]['dol'].loc[(p, g, 'lgbm'), 'rmse']:.2f}" for p in SUB) + " contre "
            + " / ".join(f"{f['fam'][k]['dol'].loc[(p, g, 'ar_panel'), 'rmse']:.2f}" for p in SUB)
            for k in FA.FAMILIES) + ".")
    return out


def family_group_line(f: dict) -> str:
    return ("- R2 par banque vs naif, lgbm -> hybride, par groupe : " + " ; ".join(
        f"{k} top 100 {f['fam'][k]['bank_group'].loc[(ALL, 'top100', 'lgbm'), 'r2_vs_naive']:+.2f} -> "
        f"{f['fam'][k]['bank_group'].loc[(ALL, 'top100', 'hybrid'), 'r2_vs_naive']:+.2f}, hors top 100 "
        f"{f['fam'][k]['bank_group'].loc[(ALL, 'hors_top100', 'lgbm'), 'r2_vs_naive']:+.2f} -> "
        f"{f['fam'][k]['bank_group'].loc[(ALL, 'hors_top100', 'hybrid'), 'r2_vs_naive']:+.2f}"
        for k in FA.FAMILIES) + ".")


def rule_lines(f: dict) -> list[str]:
    """Regle par groupe (decision Sam) : phrase + tableau en dollars avec cette regle."""
    evals = {"total": f["total"], **f["fam"]}
    t = FA.retention_table(evals).set_index(["target", "group"])
    lines = [
        "- **Regle retenue (decision Sam, 14/11) : pour les 4 FAMILLES, hybride dans les deux groupes, car l'AR "
        "panel de la famille donne un meilleur niveau en dollars que lgbm agrege dans les 8 cas sur 8 ; pour la "
        "perte TOTALE, hybride hors top 100 et lgbm brut pour le top 100 (valide en 5c).** Effet de l'hybride sur "
        "la RMSE en dollars 2000-2025 (gain / sous-periodes sur 5 ou il fait au moins aussi bien) : hors top 100 "
        + ", ".join(f"{k} {t.loc[(k, 'hors_top100'), 'gain']:+.0%} / {t.loc[(k, 'hors_top100'), 'periods']}"
                    for k in evals)
        + " ; top 100 " + ", ".join(
            f"{k} {t.loc[(k, 'top100'), 'gain']:+.0%} / {t.loc[(k, 'top100'), 'periods']}"
            + ("" if t.loc[(k, "top100"), "retained"] else " (non applique)") for k in evals)
        + ". Tableau en dollars avec cette regle (« retenu » = hybride, sauf total top 100 = lgbm) :",
        "| cible | $ hors top 100 : lgbm | retenu | $ top 100 : lgbm | retenu | $ toutes : lgbm | retenu | AR panel "
        "| R2 par banque vs naif : lgbm | retenu |", "|---|" + "---|" * 9]
    for k, e in evals.items():
        d, b = e["dol"]["rmse"], e["bank"]["r2_vs_naive"]
        r = FA.RETAINED_NAME
        lines.append(f"| {k} | {d[(ALL, 'hors_top100', 'lgbm')]:.3f} | {d[(ALL, 'hors_top100', r)]:.3f} | "
                     f"{d[(ALL, 'top100', 'lgbm')]:.3f} | {d[(ALL, 'top100', r)]:.3f} | "
                     f"{d[(ALL, 'toutes', 'lgbm')]:.3f} | {d[(ALL, 'toutes', r)]:.3f} | "
                     f"{d[(ALL, 'toutes', 'ar_panel')]:.3f} | {b[(ALL, 'lgbm')]:+.2f} | {b[(ALL, r)]:+.2f} |")
    return lines


def production_line() -> str:
    from srt_ml import production as PROD
    hyb = PROD.load_hybrid()
    glab = {"top100": "top 100", "hors_top100": "hors top 100"}
    return (f"- Niveaux au {pd.Timestamp(hyb['quarter']):%d/%m/%Y} (models/hybrid.json ; agregat lgbm / niveau AR "
            "panel / facteur, « * » = facteur applique) : " + " ; ".join(
                f"{k} " + ", ".join(f"{glab[g]} {_fr(p['lgbm_aggregate'])} / {_fr(p['ar_level'])} / "
                                    f"{_fr(p['ar_level'] / p['lgbm_aggregate'])}{'*' if p['applied'] else ''}"
                                    for g, p in groups.items()) for k, groups in hyb["targets"].items()) + ".")


def fred_line(f: dict) -> str:
    return ("- Series Fed par type de pret (hors top 100, desaisonnalisees ; rien pour « autres ») : " + " ; ".join(
        f"{k} / {x['series']} : taux trimestriel du panel contre la Fed depuis 1985, correlation "
        f"{x['rate_corr']:.3f}, ecart absolu moyen {x['rate_mae']:.2f} point ; realise t+1..t+4 du panel contre "
        f"la Fed, correlation {x['target_corr']:.3f}, ecart {x['target_mae']:.2f} ; RMSE de lgbm agrege contre la "
        f"Fed {x['rmse_vs_fed_lgbm']:.3f} (contre le panel {x['rmse_vs_panel_lgbm']:.3f}), AR panel "
        f"{x['rmse_vs_fed_ar_panel']:.3f} ({x['rmse_vs_panel_ar_panel']:.3f})" for k, x in f["fred"].items())
        + ". Les series Fed correspondent donc au panel et classent les modeles de la meme facon.")


def coherence_lines(f: dict) -> list[str]:
    c, r = f["coh"], f["coh_retained"]
    return [
        f"- Mesure sur les {c['n_implied']:,} lignes de test (2000-2025) : prevision totale lgbm contre somme des "
        f"previsions lgbm par famille ponderees par les parts du portefeuille en t (familles sans prevision, trop "
        f"petites, ecartees et parts ramenees a 100 % : {c['covered_mean']:.1f} % du portefeuille couvert en "
        f"moyenne, {c['full_cover']:.0%} des lignes couvertes a plus de 99 %). Ecart reconstitue - total : moyenne "
        f"{_fr(c['gap_mean'], 3, True)} point, ecart absolu moyen {_fr(c['gap_abs'], 3)} (mediane "
        f"{_fr(c['gap_median_abs'], 3)}, 9e decile {_fr(c['gap_p90_abs'], 3)}), correlation {c['corr']:.3f}. En "
        "dollars (ecart absolu moyen de l'agregat) : " + ", ".join(
            f"{g} {_fr(c[f'dol_gap_abs_{g}'], 3)}" for g in E.GROUPS) + ".",
        f"- Meme calcul sur le REALISE (cibles par famille contre cible totale) : ecart moyen "
        f"{_fr(c['gap_real_mean'], 3, True)}, absolu {_fr(c['gap_real_abs'], 3)}, correlation {c['corr_real']:.3f}. "
        f"Le reconstitue comme prevision du total : par banque RMSE {c['rmse_implied']:.3f} (total "
        f"{c['rmse_total']:.3f}) ; en dollars " + ", ".join(
            f"{g} {c[f'dol_rmse_implied_{g}']:.3f} ({c[f'dol_rmse_total_{g}']:.3f})" for g in E.GROUPS)
        + f". Avec les previsions retenues (hybride la ou il est garde) : ecart absolu moyen "
        f"{_fr(r['gap_abs'], 3)}, correlation {r['corr']:.3f}.",
    ]


# Conclusions redigees le 14/11/2026 apres lecture des resultats (panel 1985T1-2026T2) ; une cle par
# section de write_report. Les chiffres cites sont ceux des tableaux et phrases generes au-dessus.
COMMENTARY: dict[str, list[str]] = {
    "hybrid": [
        "- **Hybride retenu pour le hors top 100 seulement.** En dollars il prend le meilleur des deux modeles : "
        "hors top 100 0,148 (lgbm 0,211), top 100 inchange (0,313), toutes banques 0,261 contre 0,286 (lgbm) et "
        "0,279 (AR panel). Par banque : RMSE 0,798 -> 0,786, R2 vs naif +0,24 -> +0,26. Tri des banques : inchange "
        "dans un groupe par construction ; AUC faillites 0,935 et 84 % des futures faillites dans le decile le plus "
        "risque, comme lgbm.",
        "- Dans les deux groupes l'hybride est moins bon : le niveau de l'AR panel degrade lgbm pour le top 100 "
        "(0,313 -> 0,356 en dollars, R2 par banque +0,28 -> +0,22). Limites : le faux pic Covid n'est corrige que "
        "hors top 100 (toutes banques 0,37 contre 0,40) ; par banque le naif reste devant en 2022-25.",
    ],
    "families": [
        "- **Par banque, lgbm bat le naif de la famille en immobilier (R2 +0,36) et en entreprises (+0,38), pas en "
        "consommation (+0,00) ni en « autres » (-0,10)** : ces deux familles sont dominees par quelques preteurs "
        "specialises a pertes extremes (consommation 2022-25 : R2 -0,89 ; autres pendant le Covid : -1,25). Une "
        "fois cible et previsions plafonnees lgbm gagne partout (+0,37 / +0,39 / +0,26 / +0,15), et sa MAE est "
        "meilleure dans les 4 familles.",
        "- **En dollars, lgbm par famille a un probleme de NIVEAU, surtout en entreprises** : biais moyen +0,17 "
        "point hors top 100 et +0,38 pour le top 100 (RMSE 0,455 et 0,857, pire que le naif). Cause probable : "
        "chaque banque pese pareil a l'entrainement, les petits portefeuilles d'entreprises ont des pertes elevees "
        "et tres dispersees (plafond de la cible : 72 % en moyenne) et la fenetre depuis 1985 contient des annees "
        "bien plus dures ; ce niveau applique aux gros encours est trop haut. L'AR panel de la famille fait mieux "
        "ou aussi bien que lgbm agrege dans les 8 cas (4 familles x 2 groupes).",
        "- **Hybride par famille : il ameliore les 4 familles hors top 100 (gain de 11 a 48 % en dollars) ; pour le "
        "top 100 le gain est net en entreprises (0,857 -> 0,317) et en immobilier (0,368 -> 0,296), faible en "
        "consommation et « autres » (1 a 2 %).** $ toutes banques avec l'hybride dans les deux groupes : "
        "immobilier 0,322 -> 0,255, entreprises 0,776 -> 0,293, consommation 0,672 -> 0,638, autres 0,228 -> "
        "0,219. Par banque presque rien ne change (immobilier +0,36 -> +0,39).",
    ],
    "coherence": [
        "- **Par banque l'ecart est petit : 0,08 point en moyenne (mediane 0,04), dont 0,02 vient des definitions "
        "et le reste des modeles.** Definitions : parts mesurees en t alors que la cible porte sur l'encours moyen "
        "t..t+4 ; denominateur de la cible totale = LNLSGR, different de la somme des familles (« autres » "
        "negatifs planches a 0) ; familles trop petites sans prevision. Modeles : 5 modeles entraines separement "
        "(plafond, arbres, arret precoce propres a chacun), rien ne les force a s'additionner.",
        "- **En dollars la somme des familles est au-dessus du total (top 100 +0,09 point) et prevoit moins bien le "
        "total que le modele total** (toutes banques 0,375 contre 0,286) : c'est le biais de niveau des modeles par "
        "famille. Avec les previsions retenues ce biais disparait presque : la somme des familles fait 0,270 "
        "contre 0,261 pour le total retenu (top 100 0,310 contre 0,313 ; hors top 100 0,173 contre 0,148). Pour "
        "le pricer : previsions par famille RETENUES pour repartir le risque entre types de prets, total retenu "
        "comme controle (predict_bank renvoie les deux).",
    ],
    "production": [
        "- `uv run python -m srt_ml.production train` (2,5 min) entraine et sauvegarde dans models/ les 5 modeles "
        "(lgbm_total, lgbm_re, lgbm_ci, lgbm_con, lgbm_other : .txt + .json ; entrainement jusqu'au 30/06/2025 ; "
        "134, 29, 142, 84 et 71 arbres) et hybrid.json (par cible et groupe : AR panel ajuste a la date de decision "
        "du 29/08/2026, niveau, agregat lgbm, facteur ; applique selon le choix 5e de production, docs/model_5e.md).",
        "- `production.predict_bank(CERT)` (terminal : `production predict --cert 628`) : pour le dernier call "
        "report de la banque, perte prevue totale et par famille (retenue et lgbm brut), parts du portefeuille, "
        "famille dans le domaine d'entrainement ou non, total reconstitue depuis les familles, rang parmi les "
        "banques de son groupe (1 = la plus risquee), decile le plus risque du groupe (top_decile) et de toutes les "
        "banques (top_decile_all, celui valide en 5c). JPMorgan (CERT 628) au 30/06/2026 : total 0,71 %, immobilier "
        "0,14, entreprises 0,94, consommation 2,29, autres 0,27 ; 13e sur 111. Premier appel 4 s, puis instantane.",
    ],
    "doubts": [
        "- **Le gain de l'hybride est legerement optimiste : la regle (familles : hybride partout ; total : hybride "
        "hors top 100 seulement) a ete choisie sur les annees de test elles-memes (2000-2025).** Deux choix "
        "simples au lieu de dix limitent ce biais, et les ecarts hors top 100 sont larges (11 a 48 %).",
        "- Top 100 par famille, la regle est moins solide qu'hors top 100 : en immobilier l'AR panel ne gagne que "
        "grace a la crise 2007-10 (0,64 contre 0,91) et perd les annees calmes (2011-19 : 0,23 contre 0,09) ; en "
        "consommation et « autres » le gain est de 1 a 2 % (« autres » : R2 par banque +0,57 -> +0,55).",
        "- En dollars l'hybride EST l'AR panel : il herite de sa desaisonnalisation « maison » (point douteux de "
        "5c). « Autres » du top 100 : facteurs saisonniers inutilisables (taux qui passe par zero), serie brute.",
        "- Facteurs parfois extremes par famille (immobilier : 0,2 a 4,0 selon le trimestre ; total : 0,55 a 1,64) : "
        "quand lgbm et l'AR divergent autant, tout le niveau vient de l'AR. hybrid.json garde les deux niveaux.",
        "- Consommation et « autres » : les moins fiables pour le pricer (par banque, pas mieux que le naif en "
        "RMSE ; top 100 en consommation : 0,7 point d'erreur en dollars, cartes de credit). « Autres » est un "
        "residu heterogene (agricole, credit-bail, prets a des institutions financieres).",
        "- Famille sous les seuils de 3d (moins de 1 M$ de 2026 ou de 2 % du portefeuille) : le modele donne quand "
        "meme une prevision, hors domaine d'entrainement (family_in_domain faux) : le pricer devra avertir. "
        "Previsions par banque non planchees (negatives possibles). top_decile du top 100 = 11 banques, non valide. "
        "Poids recalcules par famille (chaque trimestre pese 1) : seule adaptation des reglages de 5b.",
    ],
}


def write_report(verbose: bool = True) -> list[str]:
    f = facts()
    plot_families(f)
    c = COMMENTARY
    secs = sum(float(x["seconds"].sum()) for x in f["folds"].values())
    wall = max(float(x["seconds"].sum()) for x in f["folds"].values())
    lines = [
        "# Brique 5d : modeles par famille de prets et modele hybride",
        "> **Mise a jour 5e (08/12/2026) : la regle fixe hybride / lgbm brut ci-dessous a ete choisie sur les annees de test ; "
        "elle est remplacee par un choix fait dans chaque pli sur la validation interne. Resultats honnetes et regle de "
        "production : docs/model_5e.md.**",
        "Genere par `uv run python -m srt_ml.families report` (etapes : run, ar, hybrid ; code : "
        "src/srt_ml/families.py, report_5d.py, production.py). Protocole : docs/protocol_5.md (26 plis 2000-2025, "
        "memes reglages que lgbm en 5b). RMSE en points de % ; « $ » = prevision agregee en dollars, planchee a 0, "
        f"102 trimestres 2000T1-2025T2. Calcul des 4 familles : {secs / 60:.0f} min cumulees, {wall / 60:.0f} min "
        "d'horloge (4 processus en parallele).",
        "",
        "## 1. Hybride « niveau descendant, dispersion montante » (cible totale)",
        "- Prevision de la banque = prevision lgbm x (niveau de l'AR panel de son groupe / agregat en dollars des "
        "previsions lgbm du groupe au meme trimestre). Niveau et previsions du MEME pli. Le classement des banques "
        "d'un groupe ne change pas ; les caisses d'epargne recoivent le facteur de leur groupe de taille.",
        *hybrid_table(f), hybrid_period_line(f), *c.get("hybrid", []),
        "",
        "## 2. Modeles par famille (lgbm sur target_re, target_ci, target_con, target_other)",
        "- Lignes ou la cible de la famille existe ; poids = 1 / nombre de ces lignes dans le trimestre. Naif = "
        "pertes passees de la famille (nco_<famille>_rate_4q ; « autres » : nco_rate_4q). $ = pondere par l'encours "
        "de la famille en t ; AR panel = l'AR de 5c sur le taux agrege de la famille ; « R2 plaf. » = indicatif, "
        "cible et previsions ramenees au plafond du pli ; « retenu » = $ toutes banques avec le reglage garde.",
        *family_table(f), *family_period_lines(f), family_group_line(f), fred_line(f),
        *c.get("families", []), *rule_lines(f),
        "",
        "## 3. Coherence familles / total",
        *coherence_lines(f), *c.get("coherence", []),
        "",
        "## 4. Production", *c.get("production", []), production_line(),
        "",
        "## Points douteux", *c.get("doubts", []),
        "",
        f"Figure : figures/{FIGURE_FILE.name} (par famille, hors top 100 et top 100 : realise, lgbm agrege, AR panel).",
    ]
    if len(lines) > MAX_LINES:
        raise ValueError(f"Rapport trop long : {len(lines)} lignes (maximum {MAX_LINES})")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if verbose:
        print(f"Rapport : {REPORT_FILE} ({len(lines)} lignes)\nFigure : {FIGURE_FILE}")
    return lines


def dump_facts(path) -> None:
    """Ecrit les chiffres principaux dans un fichier texte (relecture avant de rediger COMMENTARY)."""
    f = facts()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 300)
    parts = ["TOTAL bank", f["total"]["bank"].round(3).to_string(),
             "TOTAL dollars rmse", f["total"]["dol"]["rmse"].unstack("period")[list(E.PERIODS)].round(3).to_string(),
             "ALERT", json.dumps({m: {k: round(v, 4) for k, v in a.items() if isinstance(v, float)}
                                  for m, a in f["alert"].items()}, indent=1)]
    for k in FA.FAMILIES:
        e = f["fam"][k]
        parts += [f"=== {k} bank", e["bank"][["n", "rmse", "mae", "r2_vs_naive"]].round(3).to_string(),
                  f"{k} bank_group", e["bank_group"].loc[ALL][["n", "rmse", "mae", "r2_vs_naive"]].round(3).to_string(),
                  f"{k} dollars rmse", e["dol"]["rmse"].unstack("period")[list(E.PERIODS)].round(3).to_string(),
                  f"{k} folds", f["folds"][k].groupby("model")["seconds"].sum().round(0).to_string()]
    parts += ["FRED", json.dumps(f["fred"], indent=1, default=float), "COHERENCE", json.dumps(f["coh"], indent=1),
              "COHERENCE retenu", json.dumps(f["coh_retained"], indent=1)]
    path.write_text("\n\n".join(parts), encoding="utf-8")
