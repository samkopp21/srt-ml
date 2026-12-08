"""Brique 5e : rapport docs/model_5e.md (`uv run python -m srt_ml.selection report`, environ 1 min).

Lit les choix des plis (selection_5e_<cible>.parquet), les previsions hors echantillon de 5d
(bank_forecasts_5d_<cible>.parquet, dont « selected ») et models/hybrid.json (choix de production).
Le commentaire (COMMENTARY) est redige apres lecture des resultats."""

from __future__ import annotations

import pandas as pd

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml import production as PROD
from srt_ml import selection as S
from srt_ml.config import ROOT

REPORT_FILE = ROOT / "docs" / "model_5e.md"
MODELS = ["naive", "lgbm", "hybrid", "retained", S.SELECTED]
COMPARED = ["lgbm", "hybrid", "retained", S.SELECTED, "ar_panel"]
LABELS = {"lgbm": "lgbm brut", "hybrid": "hybride partout", "retained": "regle fixe 5d",
          S.SELECTED: "selection 5e", "ar_panel": "AR panel"}
TARGET_LABELS = {"total": "total", "re": "immobilier", "ci": "entreprises", "con": "consommation", "other": "autres"}
GROUP_LABELS = {"top100": "top 100", "hors_top100": "hors top 100", "toutes": "toutes"}
ALL = "2000-2025"
SUB = [p for p in E.PERIODS if p != ALL]

# Redige le 08/12/2026 apres lecture des resultats (panel 1985T1-2026T2)
COMMENTARY: list[str] = [
    "## Conclusion (08/12/2026)",
    "- **Le gain annonce en 5d ne tient qu'en partie sans regarder le futur.** Cible totale, toutes banques : 0,280 "
    "contre 0,261 annonce (lgbm brut 0,286, AR panel 0,279) ; hors top 100 : 0,199 contre 0,148 (lgbm 0,211). Il tient en "
    "immobilier (0,256 contre 0,255) ; il fond en entreprises (0,502 contre 0,293 ; lgbm 0,776) ; consommation et « autres » "
    "a mi-chemin. Par banque et pour l'alerte precoce rien ne change (R2 a 0,02 pres, AUC 0,935, 84 %).",
    "- **L'hybride reste choisi souvent, pas toujours** (6 a 17 plis sur 26 selon la cible et le groupe). Le choix suit le "
    "cycle avec retard : sur 12 trimestres calmes lgbm gagne, puis la crise arrive (total hors top 100 : lgbm choisi en "
    "2006-08 et 2017-21 ; entreprises 2007-10 : 1,08 contre 0,50). La RMSE 2000-2025 est dominee par les crises, ou "
    "l'AR panel gagne : c'est ce que la regle fixe « savait ».",
    "",
    "## Points douteux",
    "- Fenetre de 12 trimestres courte et souvent calme : choix bruite. Une fenetre plus longue (variante ci-dessus) "
    "retrouve le gain hors top 100 et en entreprises mais perd en immobilier et « autres » : aucune regle honnete ne "
    "reproduit 5d partout. Choix de la fenetre a decider par Sam (la changer apres ce resultat serait un nouveau regard sur le test).",
    "- Leger avantage de lgbm sur la validation : son nombre d'arbres y a ete choisi (arret precoce, erreur par banque). "
    "Les exemples chiffres de 6b / 6c (docs/pricer_6b.md, pricer_6c.md) datent de la regle fixe de 5d.",
]


def years_text(years) -> str:
    """2000, 2001, 2002, 2005 -> « 2000-02, 2005 »."""
    years, out, i = sorted(int(y) for y in years), [], 0
    while i < len(years):
        j = i
        while j + 1 < len(years) and years[j + 1] == years[j] + 1:
            j += 1
        out.append(str(years[i]) if i == j else f"{years[i]}-{str(years[j])[2:]}")
        i = j + 1
    return ", ".join(out) if out else "aucun"


MIN_PAST_QUARTERS = 12


def expanding_variant(target: str) -> dict:
    """VARIANTE INDICATIVE, non retenue : dans le pli Y, choix sur TOUT l'historique hors echantillon
    deja publie a la date de decision (previsions des plis precedents dont le realise est connu :
    trimestres <= 31 mars Y-1), au lieu des 12 trimestres de la validation interne ; replis sur le
    choix 5e tant qu'il y a moins de MIN_PAST_QUARTERS trimestres (plis 2000-2002). Aucune donnee de Y.
    Renvoie la RMSE en dollars 2000-2025 par groupe et le nombre de plis ou l'hybride est choisi."""
    path, frame = FA.fc_file(target), FA.frame_for(target)
    s = E.floor_aggregate(E.dollar_series(E.load_forecasts(["lgbm", "hybrid"], path), frame).dropna(subset=["realized"]))
    s = s[(s["REPDTE"] <= FA.last_full_quarter()) & s["group"].isin(FA.GROUP_KEYS)]
    ch = S.load_choices([target]).set_index(["test_year", "group"])["choice"]
    rows = []
    for y in range(E.FIRST_YEAR, E.LAST_YEAR + 1):
        for g in FA.GROUP_KEYS:
            past = s[(s["group"] == g) & (s["REPDTE"] <= pd.Timestamp(f"{y - 1}-03-31"))]
            c = S.choose(past).iloc[0]["choice"] if past["REPDTE"].nunique() >= MIN_PAST_QUARTERS else ch[(y, g)]
            rows.append({"test_year": y, "group": g, "choice": c})
    var = pd.DataFrame(rows)
    sel = S.make_selected(E.load_forecasts(["lgbm"], path), var, FA.ar_levels(target), frame, FA.bank_groups())
    sv = E.dollar_series(sel.assign(model="expanding")[E.FORECAST_COLUMNS], frame).dropna(subset=["realized"])
    sv = E.floor_aggregate(sv[sv["REPDTE"] <= FA.last_full_quarter()])
    m = E.series_metrics(sv, naive="expanding").set_index(["period", "group"])["rmse"]
    return {"rmse": {g: float(m[(ALL, g)]) for g in [*FA.GROUP_KEYS, "toutes"]},
            "n_hybrid": var.groupby("group")["choice"].apply(lambda c: int((c == "hybrid").sum())).to_dict()}


def gather() -> dict:
    evals = {t: FA.evaluate(t, MODELS) for t in S.TARGETS}
    choices = S.load_choices()
    fixed = choices.assign(fixed=[g in FA.RETAINED.get(t, ()) for t, g in zip(choices["target"], choices["group"])])
    return {"evals": evals, "choices": choices,
            "agree": int(((fixed["choice"] == "hybrid") == fixed["fixed"]).sum()),
            "alert": FA.alert(models=("lgbm", "retained", S.SELECTED, "naive")),
            "variant": {t: expanding_variant(t) for t in S.TARGETS},
            "hyb": PROD.load_hybrid() if (PROD.MODEL_DIR / PROD.HYBRID_FILE).exists() else None}


def table_lines(f: dict) -> list[str]:
    ch = f["choices"]
    lines = ["| cible | groupe | hybride choisi (plis) | " + " | ".join(f"$ {LABELS[m]}" for m in COMPARED)
             + " | R2 par banque : fixe 5d -> 5e |", "|---|---|---|" + "---|" * (len(COMPARED) + 1)]
    for t, e in f["evals"].items():
        dol = e["dol"]["rmse"]
        for g in [*FA.GROUP_KEYS, "toutes"]:
            if g == "toutes":
                n, r2 = "-", e["bank"]["r2_vs_naive"]
                r2s = f"{r2[(ALL, 'retained')]:+.2f} -> {r2[(ALL, S.SELECTED)]:+.2f}"
            else:
                c = ch[(ch["target"] == t) & (ch["group"] == g)]
                n = f"{int((c['choice'] == 'hybrid').sum())}/{len(c)}"
                r2 = e["bank_group"]["r2_vs_naive"]
                r2s = f"{r2[(ALL, g, 'retained')]:+.2f} -> {r2[(ALL, g, S.SELECTED)]:+.2f}"
            vals = [dol[(ALL, g, m)] for m in COMPARED]
            best = min(vals[:-1])
            cells = [f"**{v:.3f}**" if m == S.SELECTED and v <= best + 1e-12 else f"{v:.3f}" for m, v in zip(COMPARED, vals)]
            lines.append(f"| {TARGET_LABELS[t]} | {GROUP_LABELS[g]} | {n} | " + " | ".join(cells) + f" | {r2s} |")
    return lines


def write_report(commentary: list[str] | None = None) -> None:
    f = gather()
    commentary = COMMENTARY if commentary is None else commentary
    ch = f["choices"]
    secs = ch.drop_duplicates(["target", "test_year"]).groupby("target")["seconds"].sum()
    when = "; ".join(f"{TARGET_LABELS[t]} {GROUP_LABELS[g]} : {years_text(c.loc[c['choice'] == 'hybrid', 'test_year'])}"
                     for (t, g), c in ch.groupby(["target", "group"], sort=False))
    per = "; ".join(f"{TARGET_LABELS[t]} " + " / ".join(
        f"{e['dol']['rmse'][(p, 'toutes', 'retained')]:.2f}>{e['dol']['rmse'][(p, 'toutes', S.SELECTED)]:.2f}" for p in SUB)
        for t, e in f["evals"].items())
    a = f["alert"]
    lines = [
        "# Brique 5e : choix hybride / LightGBM brut fait dans chaque pli, sans regarder le futur",
        "Genere par `uv run python -m srt_ml.selection report` (etapes : `run --target <cible>` x 5, `apply` ; code : "
        "src/srt_ml/selection.py, report_5e.py). Protocole : docs/protocol_5.md. Calcul des 130 validations : "
        f"{secs.sum() / 60:.0f} min cumulees (5 cibles en parallele). Suite de docs/model_5d.md.",
        "",
        "## Methode",
        "- Dans chaque pli Y (2000-2025), pour chaque cible et chaque groupe, on compare lgbm brut et l'hybride de 5d "
        "(niveau AR panel x risque relatif lgbm) sur la VALIDATION INTERNE du pli, celle des autres hyperparametres : "
        "12 derniers trimestres de la fenetre (jusqu'au 31 mars Y-1), modeles entraines sur les cibles publiees a la "
        "date de decision du premier trimestre de validation (meme trou). lgbm garde les hyperparametres du pli ; l'AR "
        "panel est ajuste a la meme date. Critere : RMSE en dollars (prevision agregee planchee a 0) ; egalite = lgbm brut.",
        "- Le choix gagnant est applique a l'annee Y (« selection 5e »). Rien de Y ni d'apres n'entre dans le choix "
        "(test de troncature : tests/test_selection.py). Production : meme choix sur la validation la plus recente.",
        "",
        "## Comparaison (RMSE en points de %, $ = en dollars, 102 trimestres 2000T1-2025T2 ; en gras : 5e au moins aussi bon "
        "en dollars que les 3 autres regles)",
        *table_lines(f),
        f"- Annees ou l'hybride est choisi (meme choix que la regle fixe de 5d dans {f['agree']} cas sur {len(ch)}, "
        f"pli x cible x groupe) : {when}.",
        "- $ toutes par periode, regle fixe 5d > selection 5e (2000-06 / crise 2007-10 / 2011-19 / Covid 2020-21 / "
        f"2022-25) : {per}.",
        f"- Alerte precoce (plis 2007-11, cible totale) : AUC faillites lgbm {a['lgbm']['auc_fail']:.3f}, regle fixe "
        f"{a['retained']['auc_fail']:.3f}, selection 5e {a[S.SELECTED]['auc_fail']:.3f} ; futures faillites dans le decile "
        f"le plus risque {a['lgbm']['fail_top_decile']:.0%} / {a['retained']['fail_top_decile']:.0%} / "
        f"{a[S.SELECTED]['fail_top_decile']:.0%}.",
        "- Variante indicative, NON retenue (choix sur tout l'historique hors echantillon deja publie, fenetre "
        "croissante) : $ toutes " + ", ".join(f"{TARGET_LABELS[t]} {x['rmse']['toutes']:.3f}" for t, x in f["variant"].items())
        + f" ; total hors top 100 {f['variant']['total']['rmse']['hors_top100']:.3f}.",
    ]
    if f["hyb"] is not None and "selection" in f["hyb"]["targets"]["total"]["top100"]:
        hyb = f["hyb"]
        sel = hyb["targets"]["total"]["top100"]["selection"]
        jpm = PROD.predict_bank(628)
        lines += ["", f"## Production (models/hybrid.json, validation {sel['first_val']} -> {sel['last_val']})",
                  "- " + " ; ".join(
                      f"{TARGET_LABELS[k]} " + ", ".join(
                          f"{GROUP_LABELS[g]} {'hybride' if p['applied'] else 'lgbm brut'} "
                          f"({p['selection']['val_rmse_lgbm']:.3f} / {p['selection']['val_rmse_hybrid']:.3f})"
                          for g, p in v.items()) for k, v in hyb["targets"].items())
                  + f" (RMSE de validation lgbm / hybride). predict_bank applique ce choix : JPMorgan (CERT 628) au "
                  f"{jpm['quarter']}, total lgbm brut {jpm['loss_total_lgbm']:.2f} % -> retenu {jpm['loss_total']:.2f} %."]
    lines += ["", *commentary]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Rapport : {REPORT_FILE} ({len(lines)} lignes)")


if __name__ == "__main__":
    write_report()
