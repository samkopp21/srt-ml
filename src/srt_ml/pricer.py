"""Briques 6b et 6c : PRICER MONTE CARLO d'une tranche de SRT finance (credit-linked note).

Commandes :
    uv run python -m srt_ml.pricer example    # price les 3 deals d'exemple (config/pricer.yaml), ~10 s
    uv run python -m srt_ml.pricer report     # docs/pricer_6b.md + 2 figures (report_6b.py), ~1 min
    uv run python -m srt_ml.pricer report6c   # docs/pricer_6c.md + 1 figure (report_6c.py), ~30 s

LA FONCTION A APPELER DEPUIS LE DASHBOARD (brique 8) : price_deal
-----------------------------------------------------------------
    from srt_ml import pricer as PX
    deal = PX.Deal(cert=628, pool_notional=2e9, shares={"ci": 1.0}, attach=0.0, detach=0.08,
                   maturity=5, coupon=0.14, pool_quality=0.5)
    res = PX.price_deal(deal)        # ~1 s (premier appel : + 3 a 6 s, chargement des modeles)
    print(res.summary())

price_deal(deal) renvoie un PricingResult qui contient TOUT :
    res.fair_coupon, res.fair_coupon_se      coupon juste et son erreur Monte Carlo
    res.verdict                              "GO", "NO-GO" ou "Fair coupon only" (aucun coupon propose)
    res.go, res.go_fair, res.go_tail         les deux criteres : coupon propose >= coupon juste ET
                                             TRI au 5e centile >= plancher SI tail_enabled=True (defaut False)
    res.tail_coupon, res.min_coupon          coupon minimal qui satisfait le critere de queue ; le plus
                                             grand des deux si tail_enabled, sinon coupon juste = minimum pour GO
    res.margin_bp, res.npv                   marge sur le coupon juste (pb), valeur actuelle nette
    res.tranche, res.pool, res.irr           metriques : pertes de la tranche (moyenne, VaR, ES,
                                             probabilite d'effacement), du pool, loi du TRI
    res.paths, res.tranche_by_year           distributions : trajectoires (pool_loss, tranche_loss,
                                             irr) et centiles de la perte cumulee de la tranche par annee
    res.cashflows, res.el_by_year, res.families   flux esperes par annee, pertes attendues, parametres
    res.sensitivities                        {"attach" | "rho_multiplier" | "pool_quality" |
                                             "half_life" : table du coupon juste}
    res.replays                              rejeu des crises (une ligne par crise et par date de depart) ;
                                             par defaut il tient compte du risque de la banque face a
                                             ses pairs d'aujourd'hui (replay_base="bank", 10/12/2026) ;
                                             "segment" = ancien rejeu de 6c
    res.warnings, res.warning_codes          avertissements (phrases et codes courts)
price(deal) fait la meme chose sans les sensibilites ni les rejeux (plus rapide) ;
replay_crises(deal) et sensitivity(deal, champ, valeurs) peuvent etre appeles seuls.

TOUT EST EN FRACTIONS (0,0094 = 0,94 % par an ; 0,08 = 8 % du pool), montants en dollars.
Attention : production.predict_bank et pricer_params.longrun_for parlent en %, la conversion est faite ici.

LE CONTRAT (specification validee par Sam)
------------------------------------------
L'investisseur verse au depart le nominal de la tranche, (D - A) x pool (A = attachement, D =
detachement). Chaque annee il recoit un coupon calcule sur le NOMINAL RESTANT EN DEBUT D'ANNEE. Les
pertes du pool au-dela de A reduisent ce nominal : le capital correspondant est perdu, et les coupons
futurs sur ce capital aussi. A l'echeance il recupere le nominal restant. Par defaut le pool ne
s'amortit pas ; option amortization (6c) : les prets sains sont rembourses a ce taux chaque annee,
les pertes sont alors calculees sur l'encours RESTANT. Les remboursements reduisent la part gardee
par la banque (amortissement sequentiel) : la tranche de l'investisseur, elle, ne s'amortit pas.

OPTIONS AJOUTEES EN 6c (decision 8b : critere de queue optionnel, DESACTIVE par defaut)
---------------------------------------------------------------------------------------------------------
- pool_quality (0,2 a 2 ; 1 par defaut) : perte attendue du pool = perte prevue du SEGMENT x ce
  facteur (prevision du modele et perte de long terme). Un pool SRT est selectionne, souvent meilleur
  que la moyenne du bilan. Une perte saisie a la main (el_year1, longrun) n'est PAS multipliee : elle
  decrit deja le pool.
- tail_enabled (False par defaut) : active le deuxieme critere, TRI au 5e centile >= irr_floor.
  irr_floor vaut 0 % par defaut ; le coupon minimal de queue reste calcule pour information meme
  quand le critere est desactive. L'ancien irr_floor=-1 force la desactivation (information a 0 %).
- longrun_mode : full (moyenne 1985-2025, par defaut : ancre a travers le cycle) ou recent (2000-2025).
- amortization : taux de remboursement annuel des prets sains (0 par defaut).
- n_loans : nombre de prets du pool (petits pools). Les defauts de l'annee sont alors tires dans une
  loi binomiale, sachant l'etat de l'economie, au lieu de l'hypothese de grand pool (None par defaut).
- rejeu des crises (replay_crises) : scenarios deterministes, en plus du Monte Carlo.
- replay_base (ajoute le 10/12/2026, decisions Sam) : base du rejeu. bank (defaut) = perte de long
  terme du pool x risque relatif de la banque face a ses PAIRS D'AUJOURD'HUI (prevision de la banque /
  prevision moyenne de son segment au meme trimestre, comme l'hybride ; peer_forecasts), borne a
  [replay_factor_min, replay_factor_max] = [0,25 ; 3] (config/pricer.yaml), ecart qui s'estompe avec la
  demi-vie ; une banque moyenne (facteur 1) rejoue la crise historique telle quelle.
  segment = ancien rejeu de 6c (facteur 1 pour toutes les banques).
- rho_mode="basel" s'appelle desormais « rho de Bale (comparaison) » : ce n'est PAS un scenario de
  precaution. Pour une tranche de premieres pertes le coupon juste BAISSE quand rho monte (tranche
  « longue correlation », comme la tranche equity d'un CDO) ; seule la queue s'epaissit.

LE MOTEUR, etape par etape
--------------------------
1. PERTE ATTENDUE par famille de prets et par annee (resolve, el_path). Annee 1 : la prevision du
   modele pour la banque (production.predict_bank, regle retenue en 5d) ou une valeur saisie.
   Annees 2 a T : retour progressif vers la perte de long terme du segment (famille x groupe de
   taille de la banque, 6a) : ecart divise par 2 tous les `half_life` ans (2 ans par defaut).
   Plancher a 0.
2. PD annuelle = perte attendue / LGD. rho par famille = rho(famille, region) de 6a, moyenne
   ponderee par les poids des regions du pool ; ou rho de Bale (comparaison) (rho_mode="basel") ;
   fois rho_multiplier.
3. UN SEUL FACTEUR economique Z_t pour toutes les familles, PERSISTANT d'une annee a l'autre :
       Z_1 ~ N(0, 1),   Z_t = phi x Z_(t-1) + racine(1 - phi^2) x alea_t      (phi estime en 6a)
   Chaque Z_t reste de loi N(0, 1) : la perte attendue de chaque annee est exactement celle de
   l'etape 1, mais une mauvaise annee a toutes les chances d'etre suivie d'une autre. phi = 0 :
   annees independantes (pour comparer).
4. PERTE DU POOL chaque annee (pool de grande taille : la chance propre a chaque pret se compense) :
       part en defaut de la famille f = Phi( (Phi^-1(PD_f,t) - racine(rho_f) Z_t) / racine(1 - rho_f) )
       perte du pool = somme des parts x LGD x part en defaut       (Z tres negatif = mauvaise annee)
   COPULE DE STUDENT (option) : une variable W ~ chi2(nu) / nu, commune a tous les prets, divise la
   « sante » de chaque pret par racine(W) ; W petit = annee ou tout est amplifie. Formule :
       part en defaut = Phi( (racine(W) x t_nu^-1(PD) - racine(rho) Z) / racine(1 - rho) )
   W est tire CHAQUE ANNEE (reglage student_mixing=year), pas une fois par trajectoire : (a) dans la
   copule de Student W fait partie du tirage qui decide des defauts d'UNE annee, et nos PD sont
   annuelles ; (b) la persistance des mauvaises annees est deja portee par Z (phi, estime sur les
   donnees) : un W fige pour 5 ans ajouterait une seconde persistance qu'aucune donnee ne permet
   de regler. L'autre choix (student_mixing=path) existe, pour montrer un cas plus severe.
5. TRANCHE : perte cumulee de la tranche = min(max(perte cumulee du pool - A, 0), D - A) ; nominal
   restant, coupons, remboursement, annee par annee, sur chaque trajectoire.
6. COUPON JUSTE : celui pour lequel la valeur actuelle ESPEREE des flux recus (coupons +
   remboursement), actualises au rendement exige y, egale le nominal verse. Les flux sont lineaires
   en coupon, donc calcul direct :
       coupon juste = (1 - E[nominal final] / (1+y)^T) / somme_t ( E[nominal debut d'annee t] / (1+y)^t )
7. TRI de chaque trajectoire (au coupon propose, sinon au coupon juste), par dichotomie vectorisee.
8. CRITERE DE QUEUE : sur chaque trajectoire, le TRI depasse le plancher p des que le coupon depasse
   c_i = (1 - nominal final / (1+p)^T) / somme_t (nominal debut t / (1+p)^t). Le coupon minimal qui
   met le 5e centile du TRI au-dessus du plancher est donc le 95e centile des c_i (calcul direct).
9. REJEU DES CRISES (replay_crises) : la trajectoire reelle des pertes annuelles du segment pendant
   une crise, en multiple de sa moyenne de long terme, appliquee a la perte de long terme du pool
   corrigee du risque relatif de la banque face a ses pairs d'aujourd'hui (prevision de la famille /
   prevision moyenne du segment au meme trimestre, ponderee par les encours, comme l'hybride) ; l'ecart
   au facteur 1 s'estompe avec la meme demi-vie que dans le Monte Carlo (etape 1). Banque moyenne :
   facteur 1, la crise historique telle quelle. replay_base="segment" : ancien rejeu (facteur 1 partout).

HYPOTHESES A CONNAITRE (reglages par defaut) : pool de grande taille (pas de risque propre a un gros
pret ; option n_loans) ; pertes comptees sur l'encours INITIAL chaque annee (option amortization) ;
LGD constante ; le rendement exige est un rendement total annuel, pas un spread ; esperances sous la
probabilite reelle (celle des donnees), pas sous une probabilite de marche.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm
from scipy.stats import t as student_t

from srt_ml import pricer_params as PP
from srt_ml import vasicek as V
from srt_ml.config import ROOT

FAMILIES = PP.FAMILIES                  # re, ci, con, other
GROUPS = ("top100", "hors_top100")
COPULAS = ("gaussian", "student")
RHO_MODES = ("estimated", "basel")
RHO_MODE_LABELS = {"estimated": "rho estime", "basel": "rho de Bale (comparaison)"}     # libelles du dashboard
REPLAY_BASES = {                                               # base du rejeu des crises (replay_crises)
    "bank": "long terme du pool x risque relatif de la banque face a ses pairs d'aujourd'hui",
    "segment": "perte de long terme du segment (ancien rejeu de 6c)",
}
PEER_FILE = ROOT / "models" / "hybrid.json"     # previsions moyennes des pairs (production.hybrid_params)
LONGRUN_MODES = {"full": "mean", "recent": "mean_recent"}      # colonne de pricer_longrun.parquet
STANDARD_SENSITIVITIES = {                                     # courbes renvoyees par price_deal
    "attach": (0.0, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08),
    "rho_multiplier": (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    "pool_quality": (0.2, 0.33, 0.5, 0.75, 1.0, 1.5, 2.0),
    "half_life": (1.0, 2.0, 3.0, 4.0, 6.0),
}
WEAK_FAMILIES = ("con", "other")        # familles les moins fiables par banque (5d)


# ---------------------------------------------------------------------------
# Description du deal
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Deal:
    """Un deal SRT a pricer. Seuls pool_notional, shares, attach et detach sont obligatoires, plus
    cert (banque de la liste FDIC) OU el_year1 (pertes attendues saisies a la main).

    Banque et pool
    - cert : numero FDIC de la banque (628 = JPMorgan). Donne la perte attendue de l'annee 1 par
      famille (production.predict_bank), le groupe de taille et l'Etat du siege.
    - el_year1 : perte attendue de l'annee 1 par famille, en fraction par an ({"ci": 0.008}). Sans
      cert : obligatoire pour chaque famille du pool. Avec cert : DEROGATION, remplace le modele
      pour les familles citees (override de l'investisseur).
    - group : top100 ou hors_top100 ; seulement pour une banque saisie a la main (defaut hors_top100).
    - pool_notional : montant du pool en dollars.
    - shares : parts du pool par famille (re, ci, con, other) ; ramenees a un total de 1.
    - regions : ou sont les prets : {region ou Etat (code a 2 lettres) : poids}. Regions : national
      ou une des 9 divisions (pacific, mountain, new_england ...). Par defaut : la region du siege
      pour une banque hors top 100, « national » sinon.
    Tranche
    - attach, detach : A et D en fraction du pool (0.00 et 0.08 = tranche 0 % - 8 %).
    - maturity : duree T en annees entieres (4 a 6 pour un SRT).
    - required_yield : rendement annuel exige (defaut : config) ; coupon : coupon propose (optionnel).
    Simulation
    - copula : gaussian ou student ; student_df : degres de liberte ; student_mixing : year ou path.
    - n_sims : nombre de trajectoires (defaut 50 000, maximum 500 000) ; seed : graine.
    Derogations
    - lgd : LGD par famille ; longrun : perte de long terme par famille (fraction par an) ;
    - rho_mode : estimated (6a) ou basel (« rho de Bale (comparaison) » : correlations
      reglementaires, pour comparer, pas un scenario de precaution) ; rho_multiplier ;
      rho_override : rho impose par famille ;
    - half_life : demi-vie du retour a la moyenne, en annees (0 = retour immediat, inf = aucun) ;
    - phi : persistance du facteur (0 = annees independantes) ;
    - el_multiplier : multiplie toutes les pertes attendues (annee 1 et long terme) : test de stress.
    Options de la brique 6c
    - pool_quality : qualite du pool, de 0,2 a 2 (1 = le pool ressemble au portefeuille de la
      banque ; 0,5 = pool selectionne, deux fois moins de pertes). Multiplie la prevision du modele
      et la perte de long terme du segment, PAS les valeurs saisies (el_year1, longrun) ;
    - tail_enabled : active le critere de queue (False par defaut, decision 8b) ;
    - irr_floor : TRI plancher au 5e centile, informatif si inactif (0 % ; -1 = desactive, info a 0 %) ;
    - longrun_mode : full (moyenne 1985-2025) ou recent (moyenne 2000-2025) ;
    - amortization : part des prets sains remboursee chaque annee (0 = pas d'amortissement) ;
    - n_loans : nombre de prets du pool (None = pool de grande taille) : tirage binomial des defauts.
    Rejeu des crises (10/12/2026)
    - replay_base : bank (defaut : le rejeu tient compte du risque de la banque face a ses pairs
      d'aujourd'hui) ou segment (ancien rejeu de 6c, le meme pour toutes les banques du segment). Ne
      change pas le Monte Carlo."""
    pool_notional: float
    shares: dict
    attach: float
    detach: float
    maturity: int = 5
    cert: int | None = None
    el_year1: dict | None = None
    group: str | None = None
    regions: dict | None = None
    required_yield: float | None = None
    coupon: float | None = None
    copula: str = "gaussian"
    student_df: float | None = None
    student_mixing: str | None = None
    n_sims: int | None = None
    seed: int | None = None
    lgd: dict | None = None
    longrun: dict | None = None
    rho_mode: str = "estimated"
    rho_multiplier: float = 1.0
    rho_override: dict | None = None
    half_life: float | None = None
    phi: float | None = None
    el_multiplier: float = 1.0
    amortization: float = 0.0
    pool_quality: float = 1.0
    irr_floor: float | None = None
    tail_enabled: bool = False
    longrun_mode: str | None = None
    n_loans: int | None = None
    replay_base: str = "bank"
    name: str = ""

    def replace(self, **changes) -> "Deal":
        """Copie du deal avec quelques champs changes (les deals ne sont pas modifiables)."""
        return dataclasses.replace(self, **changes)


@dataclass
class PricingResult:
    """Tout ce que renvoie price(). Taux en fractions, montants en dollars.

    - bank : nom, CERT, groupe, trimestre du dernier call report, rang de risque ;
    - params : reglages effectivement utilises (phi, copule, demi-vie, rendement exige, regions ...) ;
    - families : une ligne par famille du pool : part, perte attendue de l'annee 1 (modele et
      retenue), perte de long terme, LGD, PD de l'annee 1, rho ;
    - el_by_year : perte attendue par annee et par famille (en fraction de l'encours de la famille)
      et pour le pool (colonne pool, en fraction du pool) ;
    - cashflows : flux ESPERES par annee : perte du pool, nominal restant de la tranche en debut
      d'annee, coupon, remboursement, facteur d'actualisation, valeur actuelle (fractions du nominal
      de la tranche, et dollars pour les colonnes _usd) ;
    - fair_coupon (et fair_coupon_se, son erreur Monte Carlo) ; coupon_used = coupon propose, sinon
      coupon juste ; go (True / False, None sans coupon propose) ; margin_bp = coupon propose -
      coupon juste, en points de base ; npv = valeur actuelle nette au coupon utilise, en fraction
      du nominal de la tranche ;
    - tranche : perte de la tranche sur la duree, en fraction de son nominal : mean, var95, var99,
      es95, es99, prob_loss (au moins 1 $ perdu), prob_wipeout (tranche effacee) ;
    - pool : loi de la perte cumulee du pool (fraction du pool) : expected (entree), mean, std,
      median, q95, q99, es99, max ;
    - irr : loi du TRI : mean, median, p5, p1, prob_negative, prob_below_required ;
    - mc_error : erreur Monte Carlo estimee de fair_coupon, var99 et es99 ;
    - warnings (phrases) et warning_codes (codes courts, pour le dashboard) ;
    - paths : trajectoires gardees pour les graphiques : pool_loss, tranche_loss, irr ;
    - seconds : temps de calcul.
    Ajouts de la brique 6c
    - irr_floor : TRI plancher au 5e centile ; tail_enabled : False par defaut ; tail_coupon : coupon
      minimal qui met le 5e centile du TRI au-dessus du plancher, toujours calcule pour information ;
      min_coupon = max(coupon juste, tail_coupon) si actif, coupon juste sinon ;
    - go_fair (coupon propose >= coupon juste), go_tail (coupon propose >= tail_coupon), go = les
      deux si tail_enabled, go_fair sinon ; verdict : "GO", "NO-GO" ou "Fair coupon only" ;
    - tranche_by_year : perte cumulee de la tranche par annee (fraction de son nominal) : mean, p50,
      p75, p90, p95, p99 ;
    - replays : rejeu des crises (voir replay_crises) ; sensitivities : {champ : table de
      sensitivity} ; ces deux-la sont remplis par price_deal seulement."""
    deal: Deal
    bank: dict
    params: dict
    families: pd.DataFrame
    el_by_year: pd.DataFrame
    cashflows: pd.DataFrame
    fair_coupon: float
    fair_coupon_se: float
    coupon_used: float
    go: bool | None
    margin_bp: float | None
    npv: float
    tranche: dict
    pool: dict
    irr: dict
    mc_error: dict
    warnings: list = field(default_factory=list)
    warning_codes: list = field(default_factory=list)
    paths: dict | None = None
    seconds: float = 0.0
    irr_floor: float | None = None
    tail_enabled: bool = False
    tail_coupon: float | None = None
    min_coupon: float | None = None
    go_fair: bool | None = None
    go_tail: bool | None = None
    tranche_by_year: pd.DataFrame | None = None
    replays: pd.DataFrame | None = None
    sensitivities: dict | None = None

    @property
    def verdict(self) -> str:
        return "Fair coupon only" if self.go is None else ("GO" if self.go else "NO-GO")

    def summary(self) -> str:
        """Resume en quelques lignes (pas de gros tableau)."""
        d, p, t, i = self.deal, self.params, self.tranche, self.irr
        size = (d.detach - d.attach) * d.pool_notional
        fam = ", ".join(f"{f} {100 * s:.0f} %" for f, s in zip(self.families["family"], self.families["share"]))
        reg = ", ".join(f"{r} {100 * w:.0f} %" for r, w in p["regions"].items())
        el = " / ".join(f"{100 * x:.2f}" for x in self.el_by_year["pool"])
        lines = [
            f"{d.name or 'Deal'} : {self.bank['name']} ({self.bank['group']}) ; pool {d.pool_notional / 1e6:,.0f} M$ ({fam}) ; "
            f"regions : {reg}",
            f"  tranche {100 * d.attach:.1f} % - {100 * d.detach:.1f} % = {size / 1e6:,.1f} M$ ; {d.maturity} ans ; rendement exige "
            f"{100 * p['required_yield']:.1f} % ; copule {p['copula']}"
            + (f" (nu = {p['student_df']:g})" if p["copula"] == "student" else "")
            + f" ; phi {p['phi']:.2f} ; {p['n_sims']:,} trajectoires ({self.seconds:.2f} s)",
            f"  perte attendue du pool par annee (%) : {el} ; cumulee {100 * self.pool['expected']:.2f} % ; "
            f"99e centile {100 * self.pool['q99']:.2f} %",
            f"  COUPON JUSTE {100 * self.fair_coupon:.2f} % (± {100 * self.fair_coupon_se:.2f}) = rendement exige + "
            f"{1e4 * (self.fair_coupon - p['required_yield']):.0f} pb pour les pertes",
        ]
        if self.tail_coupon is not None:
            status = "actif" if self.tail_enabled else "informatif, desactive"
            lines.append(f"  critere de queue ({status}) : TRI au 5e centile >= {100 * self.irr_floor:.1f} % des que le coupon atteint "
                         f"{100 * self.tail_coupon:.2f} % ; coupon minimal pour un GO : {100 * self.min_coupon:.2f} %")
        if self.go is not None:
            why = "" if self.go else " [" + " ; ".join(
                t for ok, t in ((self.go_fair, "coupon sous le coupon juste"),
                               (not self.tail_enabled or self.go_tail, "TRI au 5e centile sous le plancher"))
                if not ok) + "]"
            lines.append(f"  coupon propose {100 * d.coupon:.2f} % : {self.verdict}{why} (marge {self.margin_bp:+.0f} pb ; "
                         f"valeur actuelle nette {self.npv * size / 1e6:+,.1f} M$)")
        lines += [
            f"  perte de la tranche sur {d.maturity} ans (% de son nominal) : moyenne {100 * t['mean']:.1f} ; VaR 95 / 99 "
            f"{100 * t['var95']:.1f} / {100 * t['var99']:.1f} ; ES 95 / 99 {100 * t['es95']:.1f} / {100 * t['es99']:.1f} ; "
            f"tranche effacee {100 * t['prob_wipeout']:.2f} % des cas",
            f"  TRI au coupon de {100 * self.coupon_used:.2f} % : moyenne {100 * i['mean']:.1f} % ; 5e centile {100 * i['p5']:.1f} % ; "
            f"1er centile {100 * i['p1']:.1f} % ; negatif dans {100 * i['prob_negative']:.1f} % des cas",
        ]
        if self.replays is not None:
            rp = self.replays[~self.replays["lead"]]
            lines.append("  rejeu des crises (perte de la tranche ; TRI) : " + " ; ".join(
                f"{r.label} {100 * r.tranche_loss:.0f} % ; {100 * r.irr:.1f} %" for r in rp.itertuples()))
        lines += [f"  ATTENTION : {w}" for w in self.warnings]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Du deal aux entrees du moteur
# ---------------------------------------------------------------------------
def _settings() -> dict:
    return PP.load_config()["pricer"]


def _state_to_region() -> dict:
    from srt_ml import features
    return {s: r for r, lst in features.load_config()["regions"].items() for s in lst}


def region_weights(regions: dict | None, default: str = PP.NATIONAL) -> dict:
    """{region : poids} a partir de regions ou d'Etats (codes a 2 lettres), poids ramenes a 1.
    Plusieurs Etats d'une meme region s'additionnent. Sans saisie : {default: 1}."""
    if not regions:
        return {default: 1.0}
    known = {PP.NATIONAL, *PP.REGION_LABELS}
    to_region = None
    out: dict = {}
    for key, w in regions.items():
        w = float(w)
        if w < 0:
            raise ValueError(f"poids negatif pour {key}")
        if key in known:
            r = key
        else:
            to_region = to_region or _state_to_region()
            if str(key).upper() not in to_region:
                raise ValueError(f"region ou Etat inconnu : {key} (regions : {sorted(known)})")
            r = to_region[str(key).upper()]
        out[r] = out.get(r, 0.0) + w
    total = sum(out.values())
    if total <= 0:
        raise ValueError("poids des regions tous nuls")
    return {r: w / total for r, w in out.items() if w > 0}


def el_path(el1, longrun, maturity: int, half_life: float) -> np.ndarray:
    """Perte attendue par annee (lignes : annees 1 a T ; colonnes : familles).
    Annee t : long terme + (annee 1 - long terme) x 0,5^((t - 1) / demi-vie), plancher a 0.
    demi-vie = 0 : long terme des l'annee 2 ; demi-vie infinie : annee 1 gardee partout."""
    el1, longrun = np.asarray(el1, dtype=float), np.asarray(longrun, dtype=float)
    t = np.arange(int(maturity), dtype=float)
    if half_life is None or np.isinf(half_life):
        decay = np.ones_like(t)
    elif half_life <= 0:
        decay = (t == 0).astype(float)
    else:
        decay = 0.5 ** (t / float(half_life))
    return np.maximum(longrun[None, :] + (el1 - longrun)[None, :] * decay[:, None], 0.0)


def _manual_bank(deal: Deal) -> dict:
    group = deal.group or "hors_top100"
    if group not in GROUPS:
        raise ValueError(f"group doit valoir {GROUPS}")
    return {"cert": None, "name": "banque saisie a la main", "state": None, "quarter": None, "group": group,
            "risk_rank": None, "n_group": None, "top_decile": False, "top_decile_all": False}


def resolve(deal: Deal) -> dict:
    """Transforme un Deal en entrees du moteur, et releve les avertissements (garde-fous).

    Renvoie un dictionnaire : families (liste), shares, el1_model, el1, longrun, lgd, rho (tableaux,
    une valeur par famille), el (T x familles), pd (T x familles), phi, regions, bank, T, attach,
    detach, required_yield, copula, student_df, student_mixing, n_sims, seed, warnings (liste de
    couples (code, phrase))."""
    cfg = _settings()
    g = cfg["guards"]
    warn: list = []

    # --- controles simples
    amort = float(deal.amortization)
    if not (0.0 <= amort < 1.0):
        raise ValueError("amortization : part des prets sains remboursee chaque annee, entre 0 et 1 (exclu)")
    quality = float(deal.pool_quality)
    if not (cfg["pool_quality_min"] <= quality <= cfg["pool_quality_max"]):
        raise ValueError(f"pool_quality doit etre entre {cfg['pool_quality_min']:g} et {cfg['pool_quality_max']:g}")
    lr_mode = deal.longrun_mode or cfg["longrun_mode"]
    if lr_mode not in LONGRUN_MODES:
        raise ValueError(f"longrun_mode doit valoir {tuple(LONGRUN_MODES)}")
    irr_floor = float(deal.irr_floor if deal.irr_floor is not None else cfg["irr_floor_p5"])
    tail_enabled = bool(deal.tail_enabled and irr_floor > -1.0)
    # Compatibilite avec le commutateur historique -1 ; le seuil informatif reste defini.
    if irr_floor == -1.0:
        irr_floor = 0.0
    if not np.isfinite(irr_floor) or irr_floor <= -1.0:
        raise ValueError("irr_floor must be finite and greater than -1 (-1 disables the tail criterion)")
    if deal.n_loans is not None and (deal.n_loans != int(deal.n_loans) or deal.n_loans < 1):
        raise ValueError("n_loans : nombre entier de prets, au moins 1")
    V._check_tranche(deal.attach, deal.detach)
    T = int(deal.maturity)
    if T < 1 or T != deal.maturity:
        raise ValueError("maturity : nombre entier d'annees, au moins 1")
    if not (cfg["maturity_min"] <= T <= cfg["maturity_max"]):
        warn.append(("maturity", f"duree de {T} an(s) hors de l'intervalle habituel d'un SRT "
                                 f"({cfg['maturity_min']} a {cfg['maturity_max']} ans)"))
    if deal.pool_notional <= 0:
        raise ValueError("pool_notional doit etre positif")
    unknown = set(deal.shares) - set(FAMILIES)
    if unknown:
        raise ValueError(f"familles inconnues : {sorted(unknown)} (choix : {FAMILIES})")
    raw = {f: float(deal.shares.get(f, 0.0)) for f in FAMILIES}
    if min(raw.values()) < 0 or sum(raw.values()) <= 0:
        raise ValueError("parts du pool negatives ou toutes nulles")
    fams = [f for f in FAMILIES if raw[f] > 0]
    shares = np.array([raw[f] for f in fams]) / sum(raw.values())
    if deal.copula not in COPULAS:
        raise ValueError(f"copula doit valoir {COPULAS}")
    if deal.rho_mode not in RHO_MODES:
        raise ValueError(f"rho_mode doit valoir {RHO_MODES}")
    if deal.replay_base not in REPLAY_BASES:
        raise ValueError(f"replay_base doit valoir {tuple(REPLAY_BASES)}")
    nu = float(deal.student_df if deal.student_df is not None else cfg["student_df"])
    mixing = deal.student_mixing or cfg["student_mixing"]
    if deal.copula == "student" and nu < 2:
        raise ValueError("student_df doit etre au moins 2")
    if mixing not in ("year", "path"):
        raise ValueError("student_mixing doit valoir year ou path")
    n_sims = int(deal.n_sims if deal.n_sims is not None else cfg["n_sims"])
    if not (2 <= n_sims <= cfg["max_sims"]):
        raise ValueError(f"n_sims doit etre entre 2 et {cfg['max_sims']}")
    n_sims += n_sims % 2                                   # nombre pair (tirages par paires opposees)
    y = float(deal.required_yield if deal.required_yield is not None else cfg["required_yield"])
    if y <= -1:
        raise ValueError("required_yield doit etre superieur a -100 %")

    # --- banque et perte attendue de l'annee 1
    overrides = {f: float(v) for f, v in (deal.el_year1 or {}).items()}
    if set(overrides) - set(FAMILIES):
        raise ValueError(f"el_year1 : familles inconnues {sorted(set(overrides) - set(FAMILIES))}")
    model: dict = {}
    if deal.cert is not None:
        from srt_ml import production as PR        # import tardif : charge LightGBM et les modeles
        b = PR.predict_bank(int(deal.cert))
        bank = {k: b[k] for k in ("cert", "name", "state", "quarter", "group", "risk_rank", "n_group",
                                  "top_decile", "top_decile_all", "is_latest_quarter", "in_domain")}
        model = {f: (None if b["loss_by_family"][f] is None else b["loss_by_family"][f] / 100.0) for f in fams}
        if not b["is_latest_quarter"]:
            warn.append(("stale_bank", f"dernier call report de la banque : {b['quarter']} (banque disparue ou en retard) ; "
                                       "prevision ancienne, sans recalage sur le niveau du groupe"))
        if not b["in_domain"]:
            warn.append(("bank_out_of_domain", "banque hors du domaine d'entrainement (moins de 10 M$ de prets)"))
        for f in fams:
            if f not in overrides and not b["family_in_domain"][f]:
                warn.append((f"family_out_of_domain_{f}",
                             f"famille {PP.FAMILY_LABELS[f]} : pese {b['family_share'][f] or 0:.1f} % du portefeuille de la banque, "
                             "hors du domaine d'entrainement du modele ; saisir une perte attendue (el_year1)"))
        # top 100 : decile de son groupe seulement (parmi toutes les banques, les grandes sont presque
        # toujours dans le haut du classement, a cause des cartes de credit : ce ne serait pas un signal)
        risky = b["top_decile"] if b["group"] == "top100" else (b["top_decile"] or b["top_decile_all"])
        if risky:
            where = "non valide pour le top 100 : 11 banques" if b["group"] == "top100" else \
                "valide en 5c : 84 % des futures faillites y etaient un an avant"
            warn.append(("top_decile",
                         f"banque dans le decile le plus risque ({b['risk_rank']}e sur {b['n_group']} de son groupe ; {where}) ; "
                         f"marge de prudence proposee : pertes attendues x {g['top_decile_el_multiplier']:g} "
                         f"(el_multiplier ; x {g['near_failure_el_multiplier']:g} si la banque parait proche de la faillite)"))
    else:
        bank = _manual_bank(deal)
    group = bank["group"]

    el1_model, el1 = [], []
    for f in fams:
        m = model.get(f)
        if f in overrides:
            v = overrides[f]
            if m is not None:
                ref = max(m, 0.0)
                big = v > g["override_ratio"] * ref or v < ref / g["override_ratio"]
                if big and abs(v - ref) > g["override_min_gap"]:
                    warn.append((f"override_gap_{f}",
                                 f"perte saisie pour {PP.FAMILY_LABELS[f]} ({100 * v:.2f} % par an) tres differente de celle "
                                 f"du modele ({100 * m:.2f} %)"))
        elif m is not None:
            v = m * quality                        # qualite du pool : seulement sur la prevision du modele
        else:
            raise ValueError(f"perte attendue de l'annee 1 manquante pour la famille {f} : donner cert ou el_year1")
        if v < 0:
            warn.append((f"negative_el_{f}", f"perte attendue de {PP.FAMILY_LABELS[f]} negative ({100 * v:.2f} % par an : "
                                             "recuperations nettes prevues) : ramenee a 0"))
        el1_model.append(np.nan if m is None else m)
        el1.append(max(v, 0.0))
    el1 = np.array(el1)

    weak = float(sum(s for f, s in zip(fams, shares) if f in WEAK_FAMILIES))
    if weak > g["weak_family_share"]:
        warn.append(("weak_families", f"consommation + autres = {100 * weak:.0f} % du pool : ce sont les deux familles ou le "
                                      "modele par banque est le moins fiable (5d)"))

    # --- long terme, LGD, trajectoire de perte attendue et de PD
    lr_over = deal.longrun or {}
    longrun = np.array([float(lr_over[f]) if f in lr_over
                        else quality * PP.longrun_for(f, group, column=LONGRUN_MODES[lr_mode]) / 100.0 for f in fams])
    lgd_over = deal.lgd or {}
    lgd = np.array([float(lgd_over[f]) if f in lgd_over else PP.lgd_for(f) for f in fams])
    if ((lgd <= 0) | (lgd > 1)).any():
        raise ValueError("LGD hors de ]0, 1]")
    half_life = float(deal.half_life if deal.half_life is not None else cfg["half_life_years"])
    if deal.el_multiplier < 0:
        raise ValueError("el_multiplier negatif")
    el = el_path(el1, longrun, T, half_life) * float(deal.el_multiplier)
    pd_ = el / lgd[None, :]
    if (pd_ > g["el_cap_pd"]).any():
        warn.append(("pd_cap", f"perte attendue superieure a la LGD : PD annuelle plafonnee a {100 * g['el_cap_pd']:.0f} %"))
        pd_ = np.minimum(pd_, g["el_cap_pd"])
        el = pd_ * lgd[None, :]

    # --- regions et rho
    default_region = PP.NATIONAL
    if deal.regions is None and deal.cert is not None and group == "hors_top100" and bank["state"]:
        default_region = _state_to_region().get(bank["state"], PP.NATIONAL)
    regions = region_weights(deal.regions, default_region)
    rcfg = PP.load_config()["rho"]
    rho_over = deal.rho_override or {}
    rho, rho_est, rho_basel = [], [], []
    for j, f in enumerate(fams):
        b_cfg = PP.load_config()["basel"][f]
        basel = V.basel_rho(b_cfg["class"], float(np.clip(pd_[:, j].mean(), 0.0, 1.0)))
        if f in rho_over:
            est = float(rho_over[f])
            used = est
        else:
            est = float(sum(w * PP.rho_for(f, r) for r, w in regions.items()))
            base = basel if deal.rho_mode == "basel" else est
            used = float(np.clip(base * deal.rho_multiplier, rcfg["rho_min"], rcfg["rho_max"]))
            if deal.rho_mode == "basel" and basel < est:
                warn.append((f"basel_lower_{f}", f"rho de Bale (comparaison) ({basel:.3f}) plus BAS que le rho estime ({est:.3f}) "
                                                 f"pour {PP.FAMILY_LABELS[f]} : la queue des pertes est plus mince qu'avec le rho estime"))
        if not (0.0 <= used <= V.RHO_MAX):
            raise ValueError(f"rho hors de [0, {V.RHO_MAX}] pour {f}")
        rho.append(used)
        rho_est.append(est)
        rho_basel.append(basel)
    phi = float(deal.phi if deal.phi is not None else PP.phi())
    if not (-0.999 <= phi <= 0.999):
        raise ValueError("phi doit etre entre -0,999 et 0,999")

    # --- petits pools : nombre de prets par famille (prets de meme taille)
    n_loans = None
    if deal.n_loans is not None:
        n_loans = np.maximum(1, np.rint(int(deal.n_loans) * shares)).astype(int)
    elif deal.pool_notional < g["small_pool_usd"]:
        warn.append(("small_pool", f"pool de moins de {g['small_pool_usd'] / 1e6:.0f} M$ : l'hypothese de grand pool est "
                                   "discutable ; saisir le nombre de prets (n_loans) pour tirer les defauts pret par pret"))

    return {"amortization": amort, "pool_quality": quality, "longrun_mode": lr_mode, "n_loans": n_loans,
            "irr_floor": irr_floor, "tail_enabled": tail_enabled, "irr_level": float(cfg["irr_floor_level"]),
            "families": fams, "shares": shares, "el1_model": np.array(el1_model), "el1": el1, "longrun": longrun,
            "lgd": lgd, "rho": np.array(rho), "rho_estimated": np.array(rho_est), "rho_basel": np.array(rho_basel),
            "el": el, "pd": pd_, "phi": phi, "half_life": half_life, "regions": regions, "bank": bank, "T": T,
            "attach": float(deal.attach), "detach": float(deal.detach), "required_yield": y, "copula": deal.copula,
            "student_df": nu, "student_mixing": mixing, "n_sims": n_sims,
            "seed": int(deal.seed if deal.seed is not None else cfg["seed"]), "warnings": warn}


# ---------------------------------------------------------------------------
# 2. Moteur de simulation (NumPy vectorise : toutes les trajectoires d'un coup)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def draw_factors(n: int, T: int, phi: float, copula: str = "gaussian", nu: float = 5.0,
                 mixing: str = "year", seed: int = 0) -> tuple:
    """Tire les n trajectoires du facteur economique Z (n x T) et, en Student, de la variable de
    melange W (n x T, ou n x 1 si mixing = path). Renvoie (Z, W) ; W = None en gaussien.

    - Z_1 ~ N(0, 1) ; Z_t = phi Z_(t-1) + racine(1 - phi^2) alea_t : chaque Z_t est N(0, 1).
    - PAIRES OPPOSEES (variables antithetiques) : la trajectoire i + n/2 utilise les aleas de la
      trajectoire i changes de signe. Les deux moities se compensent : erreur Monte Carlo reduite
      sur les moyennes (coupon juste) pour le meme temps de calcul.
    - Meme graine = memes tirages : resultats identiques d'un appel a l'autre, et comparaisons
      (sensibilites, gaussien / Student) faites sur les MEMES scenarios economiques.
    Resultat garde en memoire (les 2 derniers jeux de tirages) et en lecture seule."""
    if n % 2:
        raise ValueError("n doit etre pair")
    rng = np.random.default_rng(seed)
    half = rng.standard_normal((n // 2, T))
    eta = np.concatenate([half, -half])
    z = np.empty_like(eta)
    z[:, 0] = eta[:, 0]
    s = np.sqrt(1.0 - phi * phi)
    for t in range(1, T):
        z[:, t] = phi * z[:, t - 1] + s * eta[:, t]
    w = None
    if copula == "student":
        w = rng.chisquare(nu, size=(n, T if mixing == "year" else 1)) / nu
        w.setflags(write=False)
    z.setflags(write=False)
    return z, w


def remaining_balance(default_share: np.ndarray, amortization: float) -> np.ndarray:
    """Encours restant en DEBUT de chaque annee (meme forme que default_share, annees en colonnes),
    en fraction de l'encours initial. Chaque annee, les prets sains (1 - part en defaut) sont
    rembourses au taux `amortization` : encours(t+1) = encours(t) x (1 - amortization x (1 - part en
    defaut)). amortization = 0 : encours constant, egal a 1 (convention de 6b : les prets en defaut
    ne sortent pas de la base de calcul)."""
    keep = 1.0 - amortization * (1.0 - default_share)
    return np.concatenate([np.ones_like(keep[..., :1]), np.cumprod(keep[..., :-1], axis=-1)], axis=-1)


def pool_paths(pd_, lgd, rho, shares, z, w=None, nu: float | None = None, amortization: float = 0.0,
               n_loans=None, rng=None) -> tuple:
    """Perte du pool chaque annee sur chaque trajectoire (n x T), en fraction du pool INITIAL, et
    encours restant du pool en debut d'annee (n x T, fraction du pool initial).

    pd_ : PD annuelles (T x familles) ; lgd, rho, shares : une valeur par famille ; z : facteur
    (n x T) ; w : variable de melange de Student (None = gaussien) ; nu : degres de liberte.
    Formule : part en defaut = Phi((seuil - racine(rho) z) / racine(1 - rho)), seuil = Phi^-1(PD)
    en gaussien, racine(W) x t_nu^-1(PD) en Student ; perte = somme des parts x LGD x part en defaut.
    n_loans (nombre de prets par famille) : la part en defaut devient k / n, k tire dans une loi
    binomiale(n, part en defaut ci-dessus) : c'est la chance propre a chaque pret, qui ne se compense
    plus dans un petit pool (prets de meme taille). rng : generateur pour ce tirage.
    amortization : voir remaining_balance ; la perte de l'annee est comptee sur l'encours restant."""
    pd_ = np.atleast_2d(np.asarray(pd_, dtype=float))
    out = np.zeros(z.shape)
    balance = np.zeros(z.shape) if amortization > 0 else np.ones(z.shape)
    sqrt_w = None if w is None else np.sqrt(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(pd_.shape[1]):
            if w is None:
                thr = norm.ppf(pd_[:, j])[None, :]
            else:
                thr = student_t.ppf(pd_[:, j], nu)[None, :] * sqrt_w
            share = ndtr((thr - np.sqrt(rho[j]) * z) / np.sqrt(1.0 - rho[j]))
            if n_loans is not None:
                share = rng.binomial(int(n_loans[j]), share) / float(n_loans[j])
            if amortization > 0:
                bal = remaining_balance(share, amortization)
                out += shares[j] * lgd[j] * share * bal
                balance += shares[j] * bal
            else:
                out += shares[j] * lgd[j] * share
    return out, balance


def pool_losses(pd_, lgd, rho, shares, z, w=None, nu: float | None = None, **options) -> np.ndarray:
    """Pertes annuelles du pool seulement (n x T) : premier element de pool_paths."""
    return pool_paths(pd_, lgd, rho, shares, z, w, nu, **options)[0]


def tranche_notional(annual_losses: np.ndarray, attach: float, detach: float) -> tuple:
    """A partir des pertes annuelles du pool (n x T) : nominal restant de la tranche en DEBUT de
    chaque annee (n x T) et en FIN de chaque annee (n x T), en fraction du nominal initial de la
    tranche (1 = intact, 0 = effacee), et perte cumulee du pool (n x T)."""
    cum = np.cumsum(annual_losses, axis=1)
    end = 1.0 - np.clip((cum - attach) / (detach - attach), 0.0, 1.0)
    begin = np.concatenate([np.ones((len(end), 1)), end[:, :-1]], axis=1)
    return begin, end, cum


def fair_coupon_from_paths(begin: np.ndarray, end_last: np.ndarray, required_yield: float) -> tuple:
    """Coupon juste et son erreur Monte Carlo.

    Valeur actuelle esperee des flux pour un coupon c (par dollar de nominal verse) :
        c x somme_t E[nominal debut t] / (1+y)^t  +  E[nominal final] / (1+y)^T
    On cherche c qui la rend egale a 1 : c = (1 - b) / a, avec a = la somme, b = le second terme.
    Erreur type : methode delta sur les moyennes de paires opposees (les deux trajectoires d'une
    paire ne sont pas independantes, les paires le sont). Renvoie (coupon, erreur type, a, b)."""
    n, T = begin.shape
    df = (1.0 + required_yield) ** -np.arange(1, T + 1)
    a_i = begin @ df
    b_i = end_last * df[-1]
    a, b = float(a_i.mean()), float(b_i.mean())
    c = (1.0 - b) / a
    u = b_i + c * a_i
    u = 0.5 * (u[: n // 2] + u[n // 2:])
    se = float(u.std(ddof=1) / np.sqrt(len(u)) / a) if len(u) > 1 else 0.0
    return c, se, a, b


def tail_coupon_from_paths(begin: np.ndarray, end_last: np.ndarray, floor: float, level: float = 0.05) -> float:
    """Coupon minimal pour que le TRI au centile `level` (5e par defaut) soit au moins `floor`.

    Sur une trajectoire, la valeur actuelle des flux au taux `floor` vaut c x a_i + b_i (a_i = somme
    des nominaux de debut d'annee actualises, b_i = nominal final actualise) ; le TRI depasse `floor`
    des que c >= c_i = (1 - b_i) / a_i. Le TRI au 5e centile depasse donc `floor` des que 95 % des
    trajectoires ont c_i <= c : le coupon cherche est le 95e centile des c_i. Calcul direct, exact."""
    T = begin.shape[1]
    df = (1.0 + floor) ** -np.arange(1, T + 1)
    c_i = (1.0 - end_last * df[-1]) / (begin @ df)
    return float(np.quantile(c_i, 1.0 - level, method="higher"))


def irr_paths(begin: np.ndarray, end_last: np.ndarray, coupon: float, iterations: int = 50) -> np.ndarray:
    """TRI de chaque trajectoire pour un coupon donne. Flux par dollar verse : -1 au depart, coupon x
    nominal de debut d'annee chaque annee, plus le nominal restant a l'echeance.
    Dichotomie vectorisee sur toutes les trajectoires a la fois : la valeur actuelle decroit quand le
    taux monte, et le TRI est toujours entre -100 % et le coupon (atteint sans aucune perte).
    Trajectoires sans perte : TRI = coupon, sans calcul. Aucun flux recu : -100 %."""
    n, T = begin.shape
    irr = np.full(n, float(coupon))
    hit = end_last < 1.0
    if not hit.any():
        return irr
    cf = coupon * begin[hit]
    cf[:, -1] += end_last[hit]
    lo = np.full(len(cf), -1.0 + 1e-9)
    hi = np.full(len(cf), max(float(coupon), 0.0) + 1e-12)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        x = 1.0 / (1.0 + mid)
        v = cf[:, -1].copy()
        for t in range(T - 2, -1, -1):
            v = cf[:, t] + x * v
        up = x * v > 1.0                       # valeur actuelle encore positive : le TRI est plus haut
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    r = 0.5 * (lo + hi)
    r[cf.sum(axis=1) <= 0.0] = -1.0
    irr[hit] = r
    return irr


def var_es(x: np.ndarray, q: float) -> tuple:
    """VaR (quantile q) et Expected Shortfall (moyenne des (1 - q) pires cas) d'un echantillon."""
    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    k = max(1, int(round((1.0 - q) * n)))
    return float(xs[n - k]), float(xs[n - k:].mean())


def _batch_se(x: np.ndarray, stat, k: int = 10) -> float:
    """Erreur Monte Carlo d'une statistique de queue : on coupe l'echantillon en k lots (les deux
    trajectoires d'une paire dans le meme lot), on calcule la statistique sur chaque lot ;
    erreur type = ecart type entre lots / racine(k)."""
    half = len(x) // 2
    lot = np.arange(half) % k
    vals = [stat(np.concatenate([x[:half][lot == b], x[half:2 * half][lot == b]])) for b in range(k)]
    return float(np.std(vals, ddof=1) / np.sqrt(k))


# ---------------------------------------------------------------------------
# 3. Pricing complet
# ---------------------------------------------------------------------------
def price(deal: Deal, light: bool = False) -> PricingResult:
    """Price un deal : coupon juste, go / no-go, loi des pertes de la tranche et du pool, loi du
    TRI, flux esperes, avertissements. light=True : sans TRI ni trajectoires gardees ni erreurs de
    queue (plus rapide : pour les sensibilites)."""
    t0 = time.perf_counter()
    r = resolve(deal)
    T, y, n = r["T"], r["required_yield"], r["n_sims"]
    student = r["copula"] == "student"
    z, w = draw_factors(n, T, r["phi"], r["copula"], r["student_df"] if student else 0.0,
                        r["student_mixing"] if student else "year", r["seed"])
    rng = np.random.default_rng([r["seed"], 1]) if r["n_loans"] is not None else None   # tirage des defauts pret par pret
    annual, balance = pool_paths(r["pd"], r["lgd"], r["rho"], r["shares"], z, w, r["student_df"],
                                 amortization=r["amortization"], n_loans=r["n_loans"], rng=rng)
    begin, end, cum = tranche_notional(annual, r["attach"], r["detach"])
    end_last = end[:, -1]
    fair, fair_se, _, _ = fair_coupon_from_paths(begin, end_last, y)
    coupon = float(deal.coupon) if deal.coupon is not None else fair
    floor = r["irr_floor"]
    tail = tail_coupon_from_paths(begin, end_last, floor, r["irr_level"])
    min_coupon = max(float(fair), tail) if r["tail_enabled"] else float(fair)

    tl = 1.0 - end_last                                     # perte de la tranche sur la duree
    var95, es95 = var_es(tl, 0.95)
    var99, es99 = var_es(tl, 0.99)
    tranche = {"mean": float(tl.mean()), "var95": var95, "var99": var99, "es95": es95, "es99": es99,
               "prob_loss": float((tl > 0).mean()), "prob_wipeout": float((tl >= 1.0 - 1e-12).mean()),
               "mean_per_year": float(tl.mean() / T)}
    pl = cum[:, -1]
    scheduled = (1.0 - r["amortization"]) ** np.arange(T)        # encours prevu, sans compter les defauts
    pool = {"expected": float(((r["el"] @ r["shares"]) * scheduled).sum()), "mean": float(pl.mean()), "std": float(pl.std()),
            "median": float(np.median(pl)), "q95": float(np.quantile(pl, 0.95)), "q99": float(np.quantile(pl, 0.99)),
            "es99": var_es(pl, 0.99)[1], "max": float(pl.max())}

    df = (1.0 + y) ** -np.arange(1, T + 1)
    nb = begin.mean(axis=0)
    size = (r["attach"], r["detach"])
    tranche_usd = (size[1] - size[0]) * deal.pool_notional
    redemption = np.zeros(T)
    redemption[-1] = float(end_last.mean())
    flows = coupon * nb + redemption
    cash = pd.DataFrame({
        "year": np.arange(1, T + 1), "pool_loss": annual.mean(axis=0), "pool_loss_cum": cum.mean(axis=0),
        "pool_balance": balance.mean(axis=0),
        "tranche_loss": (begin - end).mean(axis=0), "notional_begin": nb, "coupon": coupon * nb,
        "redemption": redemption, "cash_flow": flows, "discount": df, "present_value": flows * df})
    for c in ("notional_begin", "coupon", "redemption", "cash_flow", "present_value", "tranche_loss"):
        cash[f"{c}_usd"] = cash[c] * tranche_usd
    cash["pool_loss_usd"] = cash["pool_loss"] * deal.pool_notional
    npv = float(cash["present_value"].sum() - 1.0)

    if light:
        irr, irr_stats, paths, by_year = None, {}, None, None
        mc = {"fair_coupon": fair_se}
    else:
        tc = 1.0 - end                                       # perte cumulee de la tranche, annee par annee
        qs = np.quantile(tc, [0.50, 0.75, 0.90, 0.95, 0.99], axis=0)
        by_year = pd.DataFrame({"year": np.arange(1, T + 1), "mean": tc.mean(axis=0), "p50": qs[0], "p75": qs[1],
                                "p90": qs[2], "p95": qs[3], "p99": qs[4]})
        irr = irr_paths(begin, end_last, coupon)
        irr_stats = {"mean": float(irr.mean()), "median": float(np.median(irr)), "p5": float(np.quantile(irr, 0.05)),
                     "p1": float(np.quantile(irr, 0.01)), "prob_negative": float((irr < 0).mean()),
                     "prob_below_required": float((irr < y - 1e-9).mean())}
        paths = {"pool_loss": pl, "tranche_loss": tl, "irr": irr}
        mc = {"fair_coupon": fair_se, "var99": _batch_se(tl, lambda s: var_es(s, 0.99)[0]),
              "es99": _batch_se(tl, lambda s: var_es(s, 0.99)[1])}

    fams = r["families"]
    families = pd.DataFrame({
        "family": fams, "share": r["shares"], "el_year1_model": r["el1_model"], "el_year1": r["el1"] * deal.el_multiplier,
        "longrun": r["longrun"] * deal.el_multiplier, "lgd": r["lgd"], "pd_year1": r["pd"][0], "rho": r["rho"],
        "rho_estimated": r["rho_estimated"], "rho_basel": r["rho_basel"],
        "n_loans": np.nan if r["n_loans"] is None else r["n_loans"]})
    el_by_year = pd.DataFrame(r["el"], columns=fams)
    el_by_year.insert(0, "year", np.arange(1, T + 1))
    el_by_year["pool"] = r["el"] @ r["shares"]
    params = {k: r[k] for k in ("phi", "half_life", "regions", "required_yield", "copula", "student_df",
                                "student_mixing", "n_sims", "seed")}
    params.update(rho_mode=deal.rho_mode, rho_mode_label=RHO_MODE_LABELS[deal.rho_mode], rho_multiplier=deal.rho_multiplier,
                  el_multiplier=deal.el_multiplier, tranche_notional_usd=tranche_usd, pool_quality=r["pool_quality"],
                  longrun_mode=r["longrun_mode"], amortization=r["amortization"], irr_floor=floor,
                  tail_enabled=r["tail_enabled"], irr_level=r["irr_level"],
                  n_loans=None if r["n_loans"] is None else int(r["n_loans"].sum()), replay_base=deal.replay_base)
    # deux criteres : valeur (coupon juste) et queue (TRI au 5e centile au-dessus du plancher, ce qui
    # revient a : coupon propose >= tail_coupon)
    go_fair = None if deal.coupon is None else bool(deal.coupon >= fair)
    go_tail = None if deal.coupon is None else bool(deal.coupon >= tail)
    go = None if deal.coupon is None else bool(go_fair and (not r["tail_enabled"] or go_tail))
    margin = None if deal.coupon is None else float(1e4 * (deal.coupon - fair))
    return PricingResult(
        deal=deal, bank=r["bank"], params=params, families=families, el_by_year=el_by_year, cashflows=cash,
        fair_coupon=float(fair), fair_coupon_se=fair_se, coupon_used=coupon, go=go, margin_bp=margin, npv=npv,
        tranche=tranche, pool=pool, irr=irr_stats, mc_error=mc,
        warnings=[m for _, m in r["warnings"]], warning_codes=[c for c, _ in r["warnings"]],
        paths=paths, seconds=time.perf_counter() - t0, irr_floor=floor, tail_enabled=r["tail_enabled"],
        tail_coupon=tail, min_coupon=min_coupon,
        go_fair=go_fair, go_tail=go_tail, tranche_by_year=by_year)


# ---------------------------------------------------------------------------
# 3 bis. Rejeu des crises historiques (scenarios deterministes, brique 6c)
# ---------------------------------------------------------------------------
def crises() -> dict:
    """Crises rejouables (config/pricer.yaml, section crises) : {cle : {label, first_year, last_year}}."""
    return PP.load_config()["crises"]


def crisis_multiples(key: str, families, group: str, regions: dict, weights=None, lead: bool = False) -> tuple:
    """Trajectoire reelle des pertes d'un segment pendant une crise, en MULTIPLE de sa moyenne de
    long terme (1985-2025). Renvoie (annees, multiples) : liste des annees civiles et tableau
    (annees x familles).

    Segment = groupe de taille de la banque et regions du pool : pour une banque hors top 100, les
    series regionales des banques hors top 100, ponderees par les regions du pool ; pour le top 100,
    la serie nationale du top 100 (le siege d'une banque nationale ne dit rien de la geographie de
    ses prets : pas de series regionales). Multiple negatif (annee de recuperations nettes) : 0.
    lead=True : le deal demarre UN AN AVANT LE PIC de la crise (annee ou la perte du pool, ponderee
    par `weights` = parts x pertes de long terme, est la plus haute), au lieu du debut de la fenetre."""
    c = crises()[key]
    a = PP.load("annual")
    a = a[a["scope"] == group]
    reg = regions if group == "hors_top100" else {PP.NATIONAL: 1.0}
    first = int(a["year"].min())
    years = list(range(max(first, int(c["first_year"]) - 1), int(c["last_year"]) + 1))
    m = np.zeros((len(years), len(families)))
    for j, f in enumerate(families):
        for region, wgt in reg.items():
            s = a[(a["family"] == f) & (a["region"] == region)].set_index("year")["rate"]
            m[:, j] += wgt * s.reindex(years).to_numpy() / s.mean()
    m = np.maximum(m, 0.0)
    wts = np.ones(len(families)) if weights is None else np.asarray(weights, dtype=float)
    in_window = [k for k, yr in enumerate(years) if yr >= c["first_year"]]
    if lead:
        peak = max(in_window, key=lambda k: float(m[k] @ wts))
        start = max(peak - 1, 0)
    else:
        start = in_window[0]
    return years[start:], m[start:]


@lru_cache(maxsize=4)
def _peer_table(mtime: int) -> dict:
    import json
    return json.loads(PEER_FILE.read_text(encoding="utf-8"))["targets"]


def peer_forecasts(group: str) -> dict:
    """Prevision moyenne des PAIRS de la banque au dernier trimestre, par famille (fraction par an) :
    moyenne en dollars, ponderee par les encours de la famille, des previsions RETENUES des banques
    commerciales du meme groupe de taille dans le domaine d'entrainement = agregat LightGBM x facteur de
    l'hybride quand il s'applique (models/hybrid.json, production.hybrid_params ; meme perimetre que
    les pertes de long terme du segment). Recalcule a chaque `production train`."""
    if group not in GROUPS:
        raise ValueError(f"groupe inconnu : {group}")
    t = _peer_table(PEER_FILE.stat().st_mtime_ns)
    out = {}
    for f in FAMILIES:
        p = t[f][group]
        out[f] = float(p["lgbm_aggregate"]) * (float(p["factor"]) if p["applied"] else 1.0) / 100.0
    return out


def replay_factor_bounds() -> tuple[float, float]:
    """Bornes du facteur de risque relatif du rejeu (config/pricer.yaml : replay_factor_min / max)."""
    cfg = _settings()
    lo, hi = float(cfg["replay_factor_min"]), float(cfg["replay_factor_max"])
    if not (0.0 <= lo <= 1.0 <= hi):
        raise ValueError("config/pricer.yaml : il faut 0 <= replay_factor_min <= 1 <= replay_factor_max")
    return lo, hi


def replay_crises(deal: Deal, result: PricingResult | None = None, lead=(False, True),
                  base: str | None = None) -> pd.DataFrame:
    """Rejoue les crises historiques sur le pool du deal : scenarios DETERMINISTES, en plus du
    Monte Carlo. Une ligne par crise et par date de depart (lead = False : debut de la crise ;
    True : un an avant le pic).

    Chaque annee du deal, perte de la famille = BASE de la famille cette annee-la x multiple de
    l'annee de crise (crisis_multiples : perte reelle du segment / sa moyenne 1985-2025). Quand la
    crise est finie avant l'echeance : multiple 1. Amortissement applique s'il est active.
    Base (base, sinon deal.replay_base) :
    - "bank" (defaut, decisions Sam du 10/12/2026) : perte de long terme du pool (segment x
      pool_quality, ou valeur saisie) x RISQUE RELATIF de la banque face a ses pairs d'aujourd'hui,
      comme l'hybride : facteur de la famille = prevision de la banque (predict_bank, ou perte saisie
      / pool_quality) / prevision moyenne de ses pairs au meme trimestre (peer_forecasts : meme groupe,
      meme famille, ponderee par les encours), BORNE a [replay_factor_min, replay_factor_max] de
      config/pricer.yaml (0,25 et 3 : rapporte a des pairs aux pertes tres faibles, comme l'immobilier
      a 0,07 % par an aujourd'hui, il exploserait sinon). L'ecart au facteur 1 s'estompe avec la meme demi-vie
      que dans le Monte Carlo (half_life = inf : facteur constant). Une banque moyenne (facteur 1)
      rejoue donc la crise historique telle quelle ; une banque deux fois plus risquee que ses pairs
      la subit deux fois plus fort au debut du deal. La position dans le cycle (annee calme ou non)
      n'entre pas dans le facteur : elle est au numerateur ET au denominateur.
    - "segment" : ancien rejeu de 6c, facteur 1 pour toutes les banques (base = long terme du pool).

    Colonnes : scenario, label, lead, segment, base (bank / segment), relative_risk (facteur du pool en
    annee 1, moyenne des familles ponderee par parts x long terme ; 1 en mode segment),
    relative_risk_by_family (facteur borne, celui du rejeu), relative_risk_unbounded_by_family (avant
    les bornes) et peer_forecast ({famille : valeur}), base_by_year (base du pool par
    annee, fraction), years (annees civiles rejouees, None = apres la crise), multiples (multiple moyen
    du pool par annee, pondere par la base), pool_loss (perte cumulee, fraction du pool),
    pool_loss_by_year, tranche_loss (fraction du nominal de la tranche), tranche_loss_usd,
    tranche_cum_by_year, wiped (tranche effacee), coupon (propose, sinon coupon juste), irr,
    mc_percentile (part des trajectoires du Monte Carlo dont la perte de tranche est inferieure ou
    egale a celle du rejeu), vs_mc_mean (perte de tranche du rejeu / moyenne du Monte Carlo)."""
    mode = base or deal.replay_base
    if mode not in REPLAY_BASES:
        raise ValueError(f"replay_base doit valoir {tuple(REPLAY_BASES)}")
    res = result if result is not None else price(deal)
    r = resolve(deal)
    T, fams = r["T"], r["families"]
    group = r["bank"]["group"]
    lr = r["longrun"] * float(deal.el_multiplier)
    # facteur de risque relatif par famille : banque / pairs d'aujourd'hui (1 en mode segment)
    peers = peer_forecasts(group)
    peer = np.array([peers[f] for f in fams])
    raw = np.ones(len(fams))
    if mode == "bank":
        own = r["el1"] / r["pool_quality"]               # prevision de la banque (avant qualite du pool)
        ok = peer > 1e-9
        raw[ok] = own[ok] / peer[ok]
    lo, hi = replay_factor_bounds()
    factor = np.clip(raw, lo, hi)                        # bornes : config/pricer.yaml (1 reste 1)
    # base par annee et par famille (T x familles) : long terme x facteur, ecart au facteur 1 qui
    # s'estompe avec la demi-vie du Monte Carlo (meme formule que el_path)
    anchor = el_path(factor * lr, lr, T, r["half_life"])
    pool_lr = max(float(lr @ r["shares"]), 1e-12)
    relative_risk = float(anchor[0] @ r["shares"]) / pool_lr
    anchor_pool = anchor @ r["shares"]
    coupon = res.coupon_used
    size = (r["detach"] - r["attach"]) * deal.pool_notional
    segment = "top 100, national" if group == "top100" else "hors top 100, " + ", ".join(PP.REGION_LABELS.get(k, k) for k in r["regions"])
    mc = None if res.paths is None else np.sort(res.paths["tranche_loss"])
    rows = []
    for key, c in crises().items():
        for ld in lead:
            years, m = crisis_multiples(key, fams, group, r["regions"], r["shares"] * lr, lead=ld)
            mult = np.ones((T, len(fams)))
            k = min(T, len(years))
            mult[:k] = m[:k]
            loss = np.minimum(mult * anchor, r["lgd"][None, :])                       # T x familles, par an
            bal = remaining_balance((loss / r["lgd"][None, :]).T, r["amortization"]).T
            annual = ((loss * bal) @ r["shares"])[None, :]
            begin, end, cum = tranche_notional(annual, r["attach"], r["detach"])
            tl = float(1.0 - end[0, -1])
            rows.append({
                "scenario": key, "label": c["label"], "lead": bool(ld), "segment": segment,
                "base": mode, "relative_risk": relative_risk,
                "relative_risk_by_family": dict(zip(fams, factor.tolist())),
                "relative_risk_unbounded_by_family": dict(zip(fams, raw.tolist())),
                "peer_forecast": dict(zip(fams, peer.tolist())), "base_by_year": anchor_pool.tolist(),
                "years": [int(v) for v in years[:k]] + [None] * (T - k),
                "multiples": ((mult * anchor) @ r["shares"] / np.maximum(anchor_pool, 1e-12)).tolist(),
                "pool_loss": float(cum[0, -1]), "pool_loss_by_year": annual[0].tolist(),
                "tranche_loss": tl, "tranche_loss_usd": tl * size, "tranche_cum_by_year": (1.0 - end[0]).tolist(),
                "wiped": bool(tl >= 1.0 - 1e-12), "coupon": coupon, "irr": float(irr_paths(begin, end[:, -1], coupon)[0]),
                "mc_percentile": np.nan if mc is None else float(np.searchsorted(mc, tl, side="right") / len(mc)),
                "vs_mc_mean": float(tl / res.tranche["mean"]) if res.tranche["mean"] > 0 else np.nan})
    return pd.DataFrame(rows)


def price_deal(deal: Deal, sensitivities: bool = True, replays: bool = True) -> PricingResult:
    """LA fonction du dashboard : resultat complet d'un deal en un appel (voir l'en-tete du module).

    = price(deal) + rejeu des crises (res.replays, base deal.replay_base : par defaut le risque
    relatif de la banque face a ses pairs d'aujourd'hui, "segment" = ancien rejeu de 6c) + courbes de
    sensibilite standard du coupon juste (res.sensitivities : attach, rho_multiplier, pool_quality, half_life ; valeurs dans
    STANDARD_SENSITIVITIES). sensitivities=False ou replays=False : sans ces parties (plus rapide)."""
    t0 = time.perf_counter()
    res = price(deal)
    if replays:
        res.replays = replay_crises(deal, res)
    if sensitivities:
        res.sensitivities = {what: sensitivity(deal, what, values) for what, values in STANDARD_SENSITIVITIES.items()}
    res.seconds = time.perf_counter() - t0
    return res


# ---------------------------------------------------------------------------
# 4. Sensibilites rapides (pour le dashboard) : memes scenarios economiques a chaque point
# ---------------------------------------------------------------------------
def _row(res: PricingResult) -> dict:
    return {"fair_coupon": res.fair_coupon, "tail_coupon": res.tail_coupon, "min_coupon": res.min_coupon, "tranche_mean": res.tranche["mean"], "tranche_var95": res.tranche["var95"],
            "tranche_es95": res.tranche["es95"], "tranche_var99": res.tranche["var99"], "tranche_es99": res.tranche["es99"],
            "prob_wipeout": res.tranche["prob_wipeout"], "pool_q99": res.pool["q99"], "pool_es99": res.pool["es99"]}


def sensitivity(deal: Deal, what: str, values) -> pd.DataFrame:
    """Coupon juste (et pertes de la tranche) quand UN reglage varie, le reste du deal inchange.

    what : attach (la tranche garde la meme epaisseur D - A et se deplace), rho_multiplier,
    el_multiplier, pool_quality, half_life, phi, required_yield, maturity, student_df, amortization,
    n_loans ... (tout champ numerique de Deal). Les tirages sont les memes a chaque point (meme graine), donc la courbe est lisse.
    Renvoie une table : value, fair_coupon, tail_coupon, min_coupon, tranche_mean, tranche_var95, tranche_es95,
    tranche_var99, tranche_es99, prob_wipeout, pool_q99, pool_es99.

    A SAVOIR pour lire les courbes : pour une tranche de PREMIERES PERTES (A = 0), plus de
    dispersion (rho plus haut, Student, facteur persistant) fait BAISSER la perte moyenne de la
    tranche, donc le coupon juste, tout en epaississant la queue (tranche effacee plus souvent) : la
    perte de la tranche est plafonnee a son nominal, les tres mauvaises annees ne coutent pas plus
    cher, et en echange il y a plus d'annees sans perte. Pour une tranche MEZZANINE (A au-dessus de
    la perte attendue du pool), c'est l'inverse : le coupon juste monte avec rho."""
    if what not in {f.name for f in dataclasses.fields(Deal)}:
        raise ValueError(f"champ inconnu : {what}")
    rows = []
    for v in values:
        if what == "attach":
            d = deal.replace(attach=float(v), detach=float(v) + (deal.detach - deal.attach))
        else:
            d = deal.replace(**{what: v})
        rows.append({"value": v, **_row(price(d, light=True))})
    return pd.DataFrame(rows)


def compare_copulas(deal: Deal, dfs=(5,)) -> pd.DataFrame:
    """Meme deal en copule gaussienne puis en Student pour chaque nombre de degres de liberte de dfs.
    Renvoie une table : copula, puis les memes colonnes que sensitivity."""
    rows = [{"copula": "gaussian", **_row(price(deal.replace(copula="gaussian"), light=True))}]
    for nu in dfs:
        rows.append({"copula": f"student nu={nu:g}", **_row(price(deal.replace(copula="student", student_df=nu), light=True))})
    return pd.DataFrame(rows)


def convergence(deal: Deal, sizes=(10_000, 50_000, 200_000, 500_000), n_seeds: int = 20) -> pd.DataFrame:
    """Stabilite des resultats selon le nombre de trajectoires : pour chaque taille, n_seeds pricings
    avec des graines differentes ; moyenne et ECART TYPE ENTRE GRAINES (colonnes _sd = erreur Monte
    Carlo a cette taille) du coupon juste, des VaR et ES de la tranche (95 et 99 %) et de la perte
    cumulee du pool (99 %) ; temps moyen d'un pricing (sans le TRI)."""
    base = resolve(deal)["seed"]
    rows = []
    for n in sizes:
        out, secs = [], []
        for k in range(n_seeds):
            res = price(deal.replace(n_sims=int(n), seed=base + 1000 + k), light=True)
            out.append(_row(res))
            secs.append(res.seconds)
        a = pd.DataFrame(out)
        row = {"n_sims": int(n)}
        for c in a.columns:
            if a[c].isna().any():
                continue
            row[c] = float(a[c].mean())
            row[f"{c}_sd"] = float(a[c].std(ddof=1))
        rows.append({**row, "seconds": float(np.mean(secs))})
    draw_factors.cache_clear()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Deals d'exemple et ligne de commande
# ---------------------------------------------------------------------------
def example_deals() -> dict:
    """Les deals d'exemple de config/pricer.yaml (section examples_6b) : {cle : Deal}."""
    return {k: Deal(**v) for k, v in PP.load_config()["examples_6b"].items()}


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "example"
    if cmd == "example":
        deals = list(example_deals().values())
        resolve(deals[0])                                 # premier appel : charge les modeles (quelques secondes)
        for deal in deals:
            print(price(deal).summary())
            print()
    elif cmd == "report":
        from srt_ml import report_6b
        report_6b.write_report()
    elif cmd == "report6c":
        from srt_ml import report_6c
        report_6c.write_report()
    else:
        raise SystemExit("Commandes : example | report | report6c")


if __name__ == "__main__":
    main(sys.argv)
