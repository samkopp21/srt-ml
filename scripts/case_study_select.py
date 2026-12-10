"""Brique 8e : choix des deux banques du CAS PRATIQUE GUIDE (onglet Case study) et calibrage des coupons.

Usage :
    uv run python scripts/case_study_select.py            # cherche les paires, ecrit docs/case_study.md et
                                                          # app/case_study.yaml (paire 1 retenue), ~1 min
    uv run python scripts/case_study_select.py --pair 2   # meme calcul, retient la paire 2
    uv run python scripts/case_study_select.py --banks 34742 15614   # retient la paire A = 34742, B = 15614
                                                          # (CERT FDIC), quel que soit son rang
    uv run python scripts/case_study_select.py --check    # verifie seulement que l'histoire tient encore
                                                          # pour la paire retenue (apres un Update data)

Ce que fait le script (criteres detailles dans docs/case_study.md, qu'il ecrit) :
1. Univers : banques hors top 100 du dernier call report, dans le domaine du modele, immobilier et
   entreprises (C&I) dans le domaine avec des previsions positives, encours bruts de 1 a 8 Md$,
   portefeuille de banque regionale classique (immobilier 60-90 %, C&I 8-35 %, consommation + autres
   <= 15 %), nom lisible (pas de mot abrege ou tronque), siege dans un des 50 Etats ou DC.
2. Banque A : decile le plus risque de son groupe (predict_bank, top_decile) ; RISQUEE SUR L'ANNEE (decision
   Sam du 10/12) : au moins une des variables annuelles provision_rate_4q, nco_rate_4q, npl_ratio dans les
   10 % les plus hautes des banques hors top 100 du trimestre ; explication SHAP claire et ANNUELLE : les 3
   plus fortes contributions qui POUSSENT la prevision vers le haut sont des variables bancaires parlantes
   (qualite du credit, pertes passees, capital, rentabilite, croissance) et pesent au moins la moitie de
   toutes les contributions positives ; la plus forte et au moins 2 des 3 sont des variables annuelles
   (CS.ANNUAL_VARS) ; les variables annuelles pesent plus que celles du dernier trimestre (provision_rate,
   nco_rate_q).
3. Banque B : parmi les 15 % les plus sures de son groupe (rang de risque).
4. Paires : taille comparable (encours bruts dans un rapport <= 2,5), repartition immobilier / C&I
   de chaque banque a moins de 12 points de celle du pool. Deal IDENTIQUE pour A et B : pool de
   300 M$, repartition immobilier / C&I = moyenne des deux bilans arrondie a 5 points, tranche de
   premieres pertes 0-8 %, 5 ans, rendement exige 10 %, tous les autres reglages par defaut du pricer.
5. Coupons proposes (pas de 0,25 point) : B = coupon juste + 0,50 a 0,75 point (GO) ; A = coupon juste
   - 1,00 a 1,25 point (NO-GO), plafonne a 16 % ; il faut 10 % <= coupons <= 16 %, A >= B + 1 point et une
   marge de A >= -250 pb (ecart net mais pas caricatural ; marges assez larges pour resister a une mise a
   jour trimestrielle des previsions). Rejeu 2007-2011 (rejeu par banque, defaut du pricer depuis le
   10/12 : crise du segment x risque relatif de la banque face a ses pairs d'aujourd'hui) : perte de la
   tranche A au moins 25 points au-dessus de B.
6. Score (pour classer) : clarte SHAP + part annuelle du SHAP + ecart de rejeu + ecart de rang - ecart de
   taille. On garde les 3 meilleures paires avec des banques A differentes, et des banques B differentes
   quand c'est possible.

Tout est calcule avec les fonctions du dashboard (app/lib/case_study.py : memes deals, meme cache,
memes previsions) : les chiffres sont ceux que l'onglet affichera.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
logging.disable(logging.WARNING)          # Streamlit "no runtime" messages outside the app

from lib import case_study as CS  # noqa: E402
from lib import components as UI  # noqa: E402
from lib import data, explorer, pricing  # noqa: E402

DOC = ROOT / "docs" / "case_study.md"
POOL_AMOUNT, ATTACH, DETACH, MATURITY, REQUIRED = 300.0, 0.0, 8.0, 5, 10.0
LOANS_BN = (1.0, 8.0)
SHORT_WORDS = {"OF", "THE", "AND", "NA"}
SPEAKING_GROUPS = {"qualite", "pertes_passees", "capital", "rentabilite", "croissance"}
STATES_DC = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
                "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())


def readable(name: str) -> bool:
    """FDIC names are upper case and often abbreviated or cut at the field length: keep names whose
    words are all alphabetic and at least 4 letters long, except a few short words."""
    if not isinstance(name, str) or "&" in name or len(name) > 30:
        return False
    return all(w.isalpha() and (len(w) >= 4 or w in SHORT_WORDS) for w in name.split())


def feature_groups() -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "features.yaml").read_text(encoding="utf-8"))
    return {k: v["group"] for k, v in cfg["features"].items()}


def annual_percentiles() -> pd.DataFrame:
    """Percentile of each annual variable among all smaller (hors top 100) banks of the latest quarter."""
    f = data.table("explorer_features.parquet")
    f = f[f["REPDTE"].eq(f["REPDTE"].max()) & ~f["top100"].astype(bool)]
    out = pd.DataFrame({"CERT": f["CERT"].to_numpy()})
    for v in CS.ANNUAL_VARS:
        out[f"pct_{v}"] = f[v].rank(pct=True).to_numpy()
        out[f"val_{v}"] = f[v].to_numpy()
    return out


def universe() -> pd.DataFrame:
    b = data.banks_latest().copy()
    b = b[b["REPDTE"].eq(b["REPDTE"].max()) & b["group"].eq("hors_top100") & b["in_total"].fillna(False)]
    b = b.merge(annual_percentiles(), on="CERT", how="left")
    b["annual_pct"] = b[[f"pct_{v}" for v in CS.ANNUAL_VARS]].max(axis=1)
    b["loans_bn"] = b["LNLSGR"] / 1e6
    b["re_split"] = 100 * b["share_re"] / (b["share_re"] + b["share_ci"])
    keep = (b["loans_bn"].between(*LOANS_BN) & b["share_re"].between(60, 90) & b["share_ci"].between(8, 35)
            & (b["share_con"] + b["share_other"]).le(15) & b["in_re"].fillna(False) & b["in_ci"].fillna(False)
            & b["loss_re"].gt(0) & b["loss_ci"].gt(0) & b["STALP"].isin(STATES_DC) & b["NAME"].map(readable))
    return b[keep].reset_index(drop=True)


def shap_clarity(row, groups: dict) -> dict:
    expl = explorer.local_explanation(int(row.CERT), str(pd.Timestamp(row.REPDTE).date()), "total")
    c = expl["contributions"]
    pos = c[c["contribution"] > 0].sort_values("contribution", ascending=False)
    top = pos.head(3)
    total = float(pos["contribution"].sum()) if len(pos) else 0.0
    share = (lambda names: float(pos[pos["feature"].isin(names)]["contribution"].sum() / total) if total else 0.0)
    return {"clarity": float(top["contribution"].sum() / total) if total else 0.0,
            "top3_speaking": bool(len(top) == 3 and top["feature"].map(groups).isin(SPEAKING_GROUPS).all()),
            "annual_top": CS.annual_drivers([{"feature": n} for n in top["feature"]]),
            "annual_share": share(CS.ANNUAL_VARS), "quarter_share": share(CS.QUARTER_VARS),
            "top3": ", ".join(top["feature"])}


def pool_mix(re_split: float) -> dict:
    re = int(5 * round(re_split / 5))
    return {"re": re, "ci": 100 - re, "con": 0, "other": 0}


def terms(cert_a: int, cert_b: int, mix: dict, coupon_a=15.0, coupon_b=12.0, pid=0) -> dict:
    return {"id": pid, "bank_a": int(cert_a), "bank_b": int(cert_b), "coupon_a": float(coupon_a),
            "coupon_b": float(coupon_b), "pool_amount": POOL_AMOUNT, "mix": mix, "attach": ATTACH,
            "detach": DETACH, "maturity": MATURITY, "required_yield": REQUIRED}


_PRICED: dict = {}


def fair(p: dict, side: str) -> dict:
    """Fair coupon (no coupon proposed), warnings and 2007-2011 replay of one bank's deal."""
    key = (p[f"bank_{side}"], tuple(sorted(p["mix"].items())))
    if key not in _PRICED:
        d = CS.deal(p, side).replace(coupon=None)
        res = pricing.price(d)
        gfc = pricing.crisis_replays(d).set_index("scenario").loc["gfc"]
        old = pricing.crisis_replays(d, base="segment").set_index("scenario").loc["gfc"]
        _PRICED[key] = {"fair": res.fair_coupon, "warnings": list(res.warning_codes),
                        "tranche_el": res.tranche["mean"], "gfc": float(gfc["tranche_loss"]),
                        "gfc_segment": float(old["tranche_loss"]), "relative_risk": float(gfc["relative_risk"])}
    return _PRICED[key]


def calibrate(fair_a: float, fair_b: float) -> tuple[float, float] | None:
    """Offered coupons in %, quarter points: B GO by 50-75 bp, A NO-GO by 100-125 bp (capped at 16 %)."""
    cb = math.ceil(round((100 * fair_b + 0.50) * 4, 6)) / 4
    ca = min(16.0, math.floor(round((100 * fair_a - 1.00) * 4, 6)) / 4)
    if not (10 <= cb <= 16 and 10 <= ca <= 16 and ca >= cb + 1 and (ca - 100 * fair_a) >= -2.5):
        return None
    return ca, cb


def search() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    u = universe()
    groups = feature_groups()
    a = u[u["top_decile"].astype(bool)].copy()
    b = u[u["pct_group"].le(0.15)].copy()
    t0 = time.time()
    clar = pd.DataFrame([shap_clarity(r, groups) for r in a.itertuples()], index=a.index)
    a = a.join(clar)
    n_decile = len(a)
    a = a[a["top3_speaking"] & a["clarity"].ge(0.5) & a["annual_pct"].ge(0.90) & a["annual_top"]
          & (a["annual_share"] > a["quarter_share"])]
    print(f"univers {len(u)} banques ; decile le plus risque {n_decile} ; A possibles {len(a)} "
          f"(SHAP {time.time() - t0:.0f} s) ; B possibles {len(b)}")
    rows = []
    for ra in a.itertuples():
        for rb in b.itertuples():
            ratio = max(ra.loans_bn, rb.loans_bn) / min(ra.loans_bn, rb.loans_bn)
            mix = pool_mix((ra.re_split + rb.re_split) / 2)
            if ratio > 2.5 or max(abs(ra.re_split - mix["re"]), abs(rb.re_split - mix["re"])) > 12:
                continue
            p = terms(ra.CERT, rb.CERT, mix)
            fa, fb = fair(p, "a"), fair(p, "b")
            if set(fa["warnings"]) - {"top_decile"} or fb["warnings"]:
                continue
            coupons = calibrate(fa["fair"], fb["fair"])
            gap = fa["gfc"] - fb["gfc"]
            if coupons is None or gap < 0.25:
                continue
            score = 2 * ra.clarity + ra.annual_share + gap + (ra.pct_group - rb.pct_group) - 0.3 * abs(math.log(ratio))
            rows.append({"cert_a": ra.CERT, "name_a": UI.bank_name(ra.NAME), "st_a": ra.STALP, "cert_b": rb.CERT,
                         "name_b": UI.bank_name(rb.NAME), "st_b": rb.STALP, "loans_a": ra.loans_bn,
                         "loans_b": rb.loans_bn, "rank_a": int(ra.rank_group), "rank_b": int(rb.rank_group),
                         "n_group": int(ra.n_group), "mix_re": mix["re"], "fair_a": fa["fair"], "fair_b": fb["fair"],
                         "coupon_a": coupons[0], "coupon_b": coupons[1], "gfc_a": fa["gfc"], "gfc_b": fb["gfc"],
                         "gfc_old_a": fa["gfc_segment"], "gfc_old_b": fb["gfc_segment"],
                         "rr_a": fa["relative_risk"], "rr_b": fb["relative_risk"],
                         "clarity": ra.clarity, "annual_share": ra.annual_share, "top3": ra.top3,
                         "annual": " ; ".join(f"{v} {getattr(ra, 'val_' + v):.2f} % (centile {100 * getattr(ra, 'pct_' + v):.0f})"
                                              for v in CS.ANNUAL_VARS), "score": score})
    pairs = pd.DataFrame(rows).sort_values("score", ascending=False)
    print(f"paires admissibles {len(pairs)} ({time.time() - t0:.0f} s)")
    best, used_a, used_b = [], set(), set()
    for fresh_b in (True, False):                  # 3 pairs, distinct banks A; new banks B first
        for r in pairs.itertuples():
            if len(best) == 3 or r.cert_a in used_a or (fresh_b and r.cert_b in used_b):
                continue
            best.append(r.Index)
            used_a.add(r.cert_a)
            used_b.add(r.cert_b)
    best = sorted(best, key=lambda i: -pairs.loc[i, "score"])
    return u, pairs, pairs.loc[best].reset_index(drop=True)


def write_config(top: pd.DataFrame, selected: int) -> dict:
    pairs = [terms(r.cert_a, r.cert_b, pool_mix(r.mix_re), r.coupon_a, r.coupon_b, i + 1)
             for i, r in enumerate(top.itertuples())]
    for p, r in zip(pairs, top.itertuples()):
        p["names"] = f"{r.name_a} ({r.st_a}) vs {r.name_b} ({r.st_b})"
    cfg = {"selected": selected, "pairs": pairs}
    header = ("# Cas pratique guide (onglet Case study, brique 8e). ECRIT PAR scripts/case_study_select.py :\n"
              "# criteres et candidats dans docs/case_study.md. Unites du pricer : coupons et rendement en %,\n"
              "# pool en millions de $, repartition en % (re = immobilier, ci = entreprises), tranche en % du pool.\n"
              "# Changer de paire : mettre selected a 2 ou 3 (ou relancer le script avec --pair N), puis\n"
              "# uv run pytest tests/test_dashboard_case_study.py, les captures et docs/case_study.pdf.\n")
    CS.CONFIG_FILE.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cfg


def _pct(x):
    return f"{100 * x:.2f} %"


def write_doc(u: pd.DataFrame, pairs: pd.DataFrame, top: pd.DataFrame, cfg: dict, f: dict) -> None:
    a, b, p = f["a"], f["b"], f["pair"]
    lines = [
        "# Cas pratique guidé (brique 8e) : choix des banques",
        "",
        f"Écrit par `uv run python scripts/case_study_select.py` le {pd.Timestamp.now():%d/%m/%Y} "
        f"(call reports FDIC du {pd.Timestamp(a['quarter']):%d/%m/%Y}). Les chiffres sont ceux du dashboard "
        "(mêmes fonctions : `app/lib/case_study.py`). Paire retenue dans `app/case_study.yaml`.",
        "",
        "## Critères",
        "",
        "- **Univers** : banques hors top 100 du dernier call report, dans le domaine du modèle, immobilier "
        "et entreprises (C&I) dans le domaine avec prévisions positives, encours bruts de 1 à 8 Md$, "
        "portefeuille classique de banque régionale (immobilier 60-90 %, C&I 8-35 %, consommation + autres "
        "≤ 15 %), nom lisible (aucun mot abrégé ou tronqué), siège dans un des 50 États ou DC : "
        f"**{len(u)} banques**.",
        "- **Banque A** : décile le plus risqué de son groupe selon `predict_bank` ; **risquée sur l'année** "
        "(décision du 10/12) : provisions sur 4 trimestres (`provision_rate_4q`), pertes sur 4 trimestres "
        "(`nco_rate_4q`) ou prêts non performants (`npl_ratio`) dans les 10 % les plus hauts des banques hors "
        "top 100 ; SHAP clair : les 3 plus fortes contributions à la hausse sont des variables bancaires "
        "parlantes et font au moins la moitié des contributions positives ; la plus forte et au moins 2 des 3 "
        "sont ces variables annuelles, qui pèsent plus que celles du seul dernier trimestre (`provision_rate`, "
        f"`nco_rate_q`). Banques du décile le plus risqué dans l'univers : {int(u['top_decile'].astype(bool).sum())}.",
        "- **Banque B** : parmi les 15 % les plus sûres de son groupe.",
        "- **Paire** : encours dans un rapport ≤ 2,5 ; répartition immobilier / C&I de chaque banque à moins "
        "de 12 points de celle du pool ; aucun avertissement du pricer sauf « décile le plus risqué » pour A.",
        f"- **Deal identique** : pool de {POOL_AMOUNT:.0f} M$, immobilier / C&I = moyenne des deux bilans "
        f"arrondie à 5 points, tranche {ATTACH:g}-{DETACH:g} %, {MATURITY} ans, rendement exigé {REQUIRED:g} %, "
        "autres réglages par défaut (copule gaussienne, qualité du pool 1, pas d'amortissement, 50 000 trajectoires).",
        "- **Coupons** (pas de 0,25 point) : B = coupon juste + 0,50 à 0,75 point (GO) ; A = coupon juste − 1 "
        "à 1,25 point (NO-GO), plafonné à 16 % ; 10 % ≤ coupons ≤ 16 %, A ≥ B + 1 point, marge de A ≥ −250 pb. "
        "Marges assez larges pour résister à une mise à jour trimestrielle des prévisions.",
        "- **Rejeu 2007-2011** (rejeu par banque, défaut du pricer depuis le 10/12 : multiples de crise de la "
        "région × perte de long terme du pool × risque relatif de la banque face à ses pairs d'aujourd'hui) : "
        "perte de la tranche A au moins 25 points au-dessus de celle de B.",
        "- **Classement** : 2 × clarté SHAP + part annuelle du SHAP + écart de rejeu + écart de rang (percentile) "
        "− 0,3 × |log(rapport "
        f"de taille)| ; 3 paires avec des banques A différentes (et B différentes si possible). Paires admissibles : **{len(pairs)}**.",
        "",
        "## Trois paires candidates",
        "",
        "| # | Banque A (rang) | Banque B (rang) | Encours A / B (Md$) | Pool immo / C&I | Coupon juste A / B "
        "| Coupon proposé A / B | Marge A / B (pb) | Rejeu 2007-11 A / B (banque moyenne) | Risque relatif A / B "
        "| Clarté SHAP A (part annuelle) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(top.itertuples(), 1):
        lines.append(
            f"| {i}{' (retenue)' if i == cfg['selected'] else ''} | {r.name_a} ({r.st_a}, {r.rank_a}/{r.n_group}) "
            f"| {r.name_b} ({r.st_b}, {r.rank_b}/{r.n_group}) | {r.loans_a:.2f} / {r.loans_b:.2f} "
            f"| {r.mix_re} / {100 - r.mix_re} | {_pct(r.fair_a)} / {_pct(r.fair_b)} "
            f"| {r.coupon_a:.2f} % / {r.coupon_b:.2f} % | {100 * (r.coupon_a - 100 * r.fair_a):+.0f} / "
            f"{100 * (r.coupon_b - 100 * r.fair_b):+.0f} | {r.gfc_a:.0%} / {r.gfc_b:.0%} ({r.gfc_old_a:.0%} / "
            f"{r.gfc_old_b:.0%}) | {r.rr_a:.2f} / {r.rr_b:.2f} | {r.clarity:.0%} ({r.annual_share:.0%}) |")
    lines += [
        "",
        "Variables SHAP des banques A (3 plus fortes contributions à la hausse) : "
        + " ; ".join(f"paire {i} : {r.top3}" for i, r in enumerate(top.itertuples(), 1)) + ".",
        "",
        "Variables annuelles des banques A (valeur, centile parmi les banques hors top 100) : "
        + " ; ".join(f"paire {i} : {r.annual}" for i, r in enumerate(top.itertuples(), 1)) + ".",
        "",
        "Risque relatif (année 1) = prévision de la banque / prévision moyenne de ses pairs (banques commerciales "
        "du même groupe, même famille, même trimestre, pondérée par les encours : `pricer.peer_forecasts`), "
        "borné par famille à [0,25 ; 3] (`config/pricer.yaml`), moyenne des familles du pool ; il s'estompe avec la demi-vie. Entre parenthèses : une banque moyenne "
        "(facteur 1, `replay_base=\"segment\"`) avec le même pool.",
        "",
        f"## Paire retenue : {a['name']} ({a['state']}) contre {b['name']} ({b['state']})",
        "",
        f"- **A, {a['name']}** (CERT {a['cert']}, {a['region']}) : rang {a['risk_rank']} sur {a['n_group']} "
        f"(décile le plus risqué), prévision {a['loss_total']:.2f} % ; SHAP : "
        + "; ".join(f"{d['label']} {d['value']} ({d['contribution']:+.3f} pt)" for d in a["drivers"]) + ".",
        f"- **B, {b['name']}** (CERT {b['cert']}, {b['region']}) : rang {b['risk_rank']} sur {b['n_group']}, "
        f"prévision {b['loss_total']:.2f} % ; SHAP vers le bas : "
        + "; ".join(f"{d['label']} {d['value']} ({d['contribution']:+.3f} pt)" for d in b["drivers"]) + ".",
        f"- Deal : pool {p['pool_amount']:.0f} M$, immobilier {p['mix']['re']} % / C&I {p['mix']['ci']} %, tranche "
        f"{p['attach']:g}-{p['detach']:g} %, {p['maturity']} ans, rendement exigé {p['required_yield']:g} %.",
        f"- A propose {_pct(a['coupon'])}, coupon juste {_pct(a['fair_coupon'])} : **{a['verdict']}** "
        f"({a['margin_bp']:+.0f} pb) ; B propose {_pct(b['coupon'])}, coupon juste {_pct(b['fair_coupon'])} : "
        f"**{b['verdict']}** ({b['margin_bp']:+.0f} pb).",
        f"- Perte attendue de la tranche : A {a['tranche_el']:.1%}, B {b['tranche_el']:.1%} ; effacement : "
        f"A {a['wipeout']:.1%}, B {b['wipeout']:.1%}.",
        f"- Rejeu 2007-2011 (départ 2007, risque relatif face aux pairs d'aujourd'hui) : tranche A "
        f"{a['gfc_tranche_loss']:.0%} (TRI {a['gfc_irr']:.1%}), tranche B {b['gfc_tranche_loss']:.0%} (TRI "
        f"{b['gfc_irr']:.1%}). Risque relatif du pool : A {a['relative_risk']:.2f}, B {b['relative_risk']:.2f} "
        f"fois la prévision moyenne des pairs. Une banque moyenne avec le même pool (facteur 1, la crise telle "
        f"qu'elle a eu lieu dans la région : {a['region']} contre {b['region']}) perdrait "
        f"{a['gfc_segment_tranche_loss']:.0%} contre {b['gfc_segment_tranche_loss']:.0%} : l'écart restant vient de la région.",
        f"- Négociation : A devient GO à {_pct(f['negotiation']['coupon'])} (coupon juste arrondi au quart de "
        f"point supérieur, marge {f['negotiation']['margin_bp']:+.0f} pb).",
        "",
        "## Changer de paire",
        "",
        "Mettre `selected: 2` (ou 3) dans `app/case_study.yaml`, ou `uv run python scripts/case_study_select.py "
        "--pair 2` (ou `--banks <CERT A> <CERT B>`) ; puis `uv run pytest tests/test_dashboard_case_study.py`, les captures "
        "(`scripts/capture_case_study.py`) et le PDF (`scripts/build_case_study_pdf.py`).",
        "",
        "Après chaque Update data, les prévisions changent : `uv run python scripts/case_study_select.py --check` "
        "dit si l'histoire tient encore (A NO-GO, B GO, explication SHAP de A sur des variables annuelles, rejeu "
        "nettement pire pour A) ; sinon relancer la sélection.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check() -> int:
    f = CS.facts()
    broken = CS.story_holds(f)
    a, b = f["a"], f["b"]
    print(f"A {a['name']} : {a['coupon']:.2%} propose, juste {a['fair_coupon']:.2%} -> {a['verdict']} ; "
          f"B {b['name']} : {b['coupon']:.2%}, juste {b['fair_coupon']:.2%} -> {b['verdict']} ; "
          f"rejeu 2007-11 {a['gfc_tranche_loss']:.0%} / {b['gfc_tranche_loss']:.0%}")
    print("histoire OK" if not broken else "HISTOIRE CASSEE : " + " ; ".join(broken))
    return 1 if broken else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--banks", type=int, nargs=2, metavar=("CERT_A", "CERT_B"),
                        help="retenir cette paire (banque A, banque B) si elle est admissible")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check()
    u, pairs, top = search()
    selected = args.pair
    if args.banks:
        match = pairs[(pairs["cert_a"] == args.banks[0]) & (pairs["cert_b"] == args.banks[1])]
        if match.empty:
            print(f"Paire {args.banks} non admissible avec les criteres actuels.")
            return 1
        hit = top[(top["cert_a"] == args.banks[0]) & (top["cert_b"] == args.banks[1])]
        if hit.empty:                                  # admissible mais hors des 3 premieres : remplace la 3e
            top = pd.concat([top.iloc[:2], match.iloc[:1]], ignore_index=True)
            hit = top.iloc[[-1]]
        selected = int(hit.index[0]) + 1
    if len(top) < selected:
        print("Pas assez de paires admissibles : elargir les criteres.")
        return 1
    pd.set_option("display.width", 250)
    print(top.drop(columns=["top3"]).to_string())
    cfg = write_config(top, selected)
    CS._config.clear()
    f = CS.facts(CS.pair(cfg))
    write_doc(u, pairs, top, cfg, f)
    broken = CS.story_holds(f)
    print(f"ecrit {CS.CONFIG_FILE.relative_to(ROOT)} et {DOC.relative_to(ROOT)} ; paire {selected} : "
          + ("histoire OK" if not broken else "HISTOIRE CASSEE : " + " ; ".join(broken)))
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
