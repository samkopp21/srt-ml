"""Brique 6a : FORMULE FERMEE DE VASICEK (un facteur, pool homogene de grande taille, un horizon).

Aucune donnee ici : seulement des formules. Entrees : PD (probabilite de defaut sur l'horizon),
LGD (perte en cas de defaut), rho (correlation). Tout est en FRACTIONS (0,02 = 2 %).

LE MODELE, en clair
-------------------
Chaque pret a une « sante » A = racine(rho) x Z + racine(1 - rho) x e, ou Z est l'etat de l'economie
(le meme pour tous les prets) et e la chance propre au pret, tous deux de loi normale. Le pret fait
defaut si A passe sous un seuil c = Phi^-1(PD). Quand le pool contient beaucoup de prets, la chance
propre a chacun se compense et il ne reste que Z : dans l'etat Z, la part du pool en defaut vaut

    DR(Z) = Phi( (c - racine(rho) x Z) / racine(1 - rho) )        (Z tres negatif = mauvaise annee)

et la perte du pool est L = LGD x DR(Z). rho regle la dispersion : rho = 0, toutes les annees se
ressemblent (perte = PD x LGD, certaine) ; rho eleve, annees presque sans perte et annees tres
mauvaises. La perte MOYENNE ne depend pas de rho (toujours PD x LGD).

CE QUE DONNE CE MODULE
----------------------
- loi de la perte du pool : loss_cdf, loss_pdf, loss_var (quantile = VaR), loss_es (moyenne des
  pertes au-dela de la VaR = Expected Shortfall) ;
- tranche [A, D] (A = attachement, D = detachement, en fraction du pool) : perte attendue
  (tranche_expected_loss, formule exacte a la loi normale a deux variables ;
  tranche_expected_loss_numeric, integration numerique, pour controle), VaR, ES, probabilite
  d'etre touchee ou effacee ; tranche_summary rassemble tout, en fraction et en dollars ;
- pool de plusieurs familles : equivalent_pool (une PD, une LGD et un rho equivalents, approximation
  documentee) et multi_family_* (calcul exact quand toutes les familles suivent le meme facteur) ;
- basel_rho : correlations reglementaires de Bale, pour comparaison ; cumulative_pd : PD sur
  plusieurs annees.

Convention des tranches : la perte d'une tranche est exprimee en fraction de SON nominal
(1 = tranche entierement perdue). Nominal de la tranche = (D - A) x nominal du pool.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

RHO_EPS = 1e-9          # en dessous, rho est traite comme 0 (perte deterministe)
RHO_MAX = 0.999
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(128)


# ---------------------------------------------------------------------------
# Loi normale a deux variables
# ---------------------------------------------------------------------------
def bvn_cdf(a: float, b: float, r: float) -> float:
    """P(X <= a, Y <= b) pour deux normales standard de correlation r.

    Formule : Phi(a) Phi(b) + (1 / 2 pi) x integrale de 0 a asin(r) de
    exp(-(a^2 + b^2 - 2 a b sin t) / (2 cos^2 t)) dt, integree par Gauss-Legendre (128 points).
    Precision ~1e-12 pour |r| <= 0,97 (donc rho <= 0,94), ~1e-7 au-dela."""
    a, b, r = float(a), float(b), float(r)
    if a == -math.inf or b == -math.inf:
        return 0.0
    if a == math.inf:
        return float(norm.cdf(b))
    if b == math.inf:
        return float(norm.cdf(a))
    if abs(r) < 1e-15:
        return float(norm.cdf(a) * norm.cdf(b))
    upper = math.asin(max(-1.0, min(1.0, r)))
    t = 0.5 * upper * (_GL_NODES + 1.0)
    cos2 = np.cos(t) ** 2
    integrand = np.exp(-(a * a + b * b - 2.0 * a * b * np.sin(t)) / (2.0 * np.maximum(cos2, 1e-300)))
    extra = 0.5 * upper * float(np.sum(_GL_WEIGHTS * integrand)) / (2.0 * math.pi)
    return float(min(1.0, max(0.0, norm.cdf(a) * norm.cdf(b) + extra)))


def _check(pd_: float, lgd: float, rho: float) -> None:
    if not (0.0 <= pd_ <= 1.0):
        raise ValueError(f"PD hors de [0, 1] : {pd_}")
    if not (0.0 < lgd <= 1.0):
        raise ValueError(f"LGD hors de ]0, 1] : {lgd}")
    if not (0.0 <= rho <= RHO_MAX):
        raise ValueError(f"rho hors de [0, {RHO_MAX}] : {rho}")


def _degenerate(pd_: float, rho: float) -> bool:
    """Vrai si la perte est certaine : rho = 0, ou PD = 0 ou 1."""
    return rho < RHO_EPS or pd_ <= 0.0 or pd_ >= 1.0


# ---------------------------------------------------------------------------
# Taux de defaut du pool (DR)
# ---------------------------------------------------------------------------
def conditional_default_rate(z, pd_: float, rho: float):
    """Part du pool en defaut dans l'etat de l'economie z (z negatif = mauvaise annee)."""
    _check(pd_, 1.0, rho)
    z = np.asarray(z, dtype=float)
    if _degenerate(pd_, rho):
        return np.full(z.shape, pd_) if z.ndim else float(pd_)
    out = norm.cdf((norm.ppf(pd_) - math.sqrt(rho) * z) / math.sqrt(1.0 - rho))
    return out if z.ndim else float(out)


def dr_cdf(x, pd_: float, rho: float):
    """P(taux de defaut du pool <= x)."""
    _check(pd_, 1.0, rho)
    x = np.asarray(x, dtype=float)
    if _degenerate(pd_, rho):
        out = (x >= pd_).astype(float)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            inner = (math.sqrt(1.0 - rho) * norm.ppf(np.clip(x, 0.0, 1.0)) - norm.ppf(pd_)) / math.sqrt(rho)
        out = np.where(x <= 0.0, 0.0, np.where(x >= 1.0, 1.0, norm.cdf(inner)))
    return out if x.ndim else float(out)


def dr_pdf(x, pd_: float, rho: float):
    """Densite du taux de defaut du pool (0 hors de ]0, 1[ ; non definie si rho = 0)."""
    _check(pd_, 1.0, rho)
    if _degenerate(pd_, rho):
        raise ValueError("densite non definie quand la perte est certaine (rho = 0 ou PD = 0 ou 1)")
    x = np.asarray(x, dtype=float)
    inside = (x > 0.0) & (x < 1.0)
    y = norm.ppf(np.where(inside, x, 0.5))
    log_f = (0.5 * math.log((1.0 - rho) / rho)
             - (math.sqrt(1.0 - rho) * y - norm.ppf(pd_)) ** 2 / (2.0 * rho) + 0.5 * y ** 2)
    out = np.where(inside, np.exp(log_f), 0.0)
    return out if x.ndim else float(out)


def dr_quantile(q, pd_: float, rho: float):
    """Taux de defaut depasse avec une probabilite 1 - q seulement (q = 0,99 : le pire cas sur 100)."""
    _check(pd_, 1.0, rho)
    q = np.asarray(q, dtype=float)
    if _degenerate(pd_, rho):
        return np.full(q.shape, pd_) if q.ndim else float(pd_)
    out = norm.cdf((norm.ppf(pd_) + math.sqrt(rho) * norm.ppf(q)) / math.sqrt(1.0 - rho))
    return out if q.ndim else float(out)


# ---------------------------------------------------------------------------
# Perte du pool (L = LGD x DR), en fraction du pool
# ---------------------------------------------------------------------------
def expected_loss(pd_: float, lgd: float) -> float:
    """Perte attendue du pool = PD x LGD (ne depend pas de rho)."""
    return pd_ * lgd


def loss_cdf(l, pd_: float, lgd: float, rho: float):
    """P(perte du pool <= l)."""
    _check(pd_, lgd, rho)
    return dr_cdf(np.asarray(l, dtype=float) / lgd, pd_, rho)


def loss_pdf(l, pd_: float, lgd: float, rho: float):
    """Densite de la perte du pool."""
    _check(pd_, lgd, rho)
    return dr_pdf(np.asarray(l, dtype=float) / lgd, pd_, rho) / lgd


def loss_var(q, pd_: float, lgd: float, rho: float):
    """VaR au niveau q : perte du pool depassee avec une probabilite 1 - q seulement."""
    _check(pd_, lgd, rho)
    return lgd * dr_quantile(q, pd_, rho)


def _stop_loss(k: float, pd_: float, rho: float, z_cap: float = math.inf) -> float:
    """E[ max(DR - k, 0) x 1{Z <= z_cap} ] : exces du taux de defaut au-dela de k, sur les seuls
    etats de l'economie pires que z_cap (z_cap = +infini : tous les etats).

    DR > k  <=>  Z < z_k = (c - racine(1 - rho) Phi^-1(k)) / racine(rho). Avec m = min(z_k, z_cap) :
    E[DR 1{Z <= m}] = P(pret en defaut et Z <= m) = Phi2(c, m ; racine(rho)), d'ou
    resultat = Phi2(c, m ; racine(rho)) - k Phi(m)."""
    if k >= 1.0:
        return 0.0
    k = max(k, 0.0)
    if _degenerate(pd_, rho):
        return max(pd_ - k, 0.0) * float(norm.cdf(z_cap))
    c = float(norm.ppf(pd_))
    z_k = math.inf if k <= 0.0 else (c - math.sqrt(1.0 - rho) * float(norm.ppf(k))) / math.sqrt(rho)
    m = min(z_k, z_cap)
    return max(0.0, bvn_cdf(c, m, math.sqrt(rho)) - k * float(norm.cdf(m)))


def loss_es(q: float, pd_: float, lgd: float, rho: float) -> float:
    """Expected Shortfall au niveau q : perte moyenne du pool dans les (1 - q) pires cas.
    Formule : LGD x Phi2(Phi^-1(PD), Phi^-1(1 - q) ; racine(rho)) / (1 - q)."""
    _check(pd_, lgd, rho)
    if not (0.0 <= q < 1.0):
        raise ValueError(f"q hors de [0, 1[ : {q}")
    return lgd * _stop_loss(0.0, pd_, rho, z_cap=float(norm.ppf(1.0 - q))) / (1.0 - q)


# ---------------------------------------------------------------------------
# Tranche [attach, detach]
# ---------------------------------------------------------------------------
def _check_tranche(attach: float, detach: float) -> None:
    if not (0.0 <= attach < detach <= 1.0):
        raise ValueError(f"tranche invalide : il faut 0 <= attachement < detachement <= 1 ({attach}, {detach})")


def tranche_loss(l, attach: float, detach: float):
    """Perte de la tranche (fraction de son nominal) pour une perte du pool l."""
    _check_tranche(attach, detach)
    return np.clip((np.asarray(l, dtype=float) - attach) / (detach - attach), 0.0, 1.0)


def tranche_expected_loss(attach: float, detach: float, pd_: float, lgd: float, rho: float) -> float:
    """Perte attendue de la tranche, en fraction de son nominal (formule exacte).

    E[min(max(L - A, 0), D - A)] = E[(L - A)+] - E[(L - D)+], et E[(L - K)+] = LGD x E[(DR - K/LGD)+]
    se calcule avec la loi normale a deux variables (_stop_loss)."""
    _check(pd_, lgd, rho)
    _check_tranche(attach, detach)
    el = lgd * (_stop_loss(attach / lgd, pd_, rho) - _stop_loss(detach / lgd, pd_, rho)) / (detach - attach)
    return float(min(1.0, max(0.0, el)))


def tranche_expected_loss_numeric(attach: float, detach: float, pd_: float, lgd: float, rho: float) -> float:
    """Meme quantite par integration numerique : moyenne de P(L > l) pour l entre A et D.
    Sert de controle independant de la formule exacte."""
    _check(pd_, lgd, rho)
    _check_tranche(attach, detach)
    if _degenerate(pd_, rho):
        return float(tranche_loss(pd_ * lgd, attach, detach))
    hi = min(detach, lgd)
    if hi <= attach:
        return 0.0
    mode = float(loss_var(0.5, pd_, lgd, rho))
    pts = [p for p in (mode,) if attach < p < hi]
    val, _ = integrate.quad(lambda l: 1.0 - loss_cdf(l, pd_, lgd, rho), attach, hi, points=pts or None,
                            limit=400, epsabs=1e-13, epsrel=1e-11)
    return float(val / (detach - attach))


def tranche_prob_hit(attach: float, pd_: float, lgd: float, rho: float) -> float:
    """Probabilite que la tranche perde quelque chose : P(L > A)."""
    return float(1.0 - loss_cdf(attach, pd_, lgd, rho)) if attach > 0 else float(pd_ > 0)


def tranche_prob_wipeout(detach: float, pd_: float, lgd: float, rho: float) -> float:
    """Probabilite que la tranche soit entierement perdue : P(L >= D)."""
    if _degenerate(pd_, rho):
        return float(pd_ * lgd >= detach)
    return float(1.0 - loss_cdf(detach, pd_, lgd, rho))


def tranche_var(q: float, attach: float, detach: float, pd_: float, lgd: float, rho: float) -> float:
    """VaR de la tranche au niveau q (fraction de son nominal)."""
    return float(tranche_loss(loss_var(q, pd_, lgd, rho), attach, detach))


def tranche_es(q: float, attach: float, detach: float, pd_: float, lgd: float, rho: float) -> float:
    """Expected Shortfall de la tranche au niveau q : sa perte moyenne dans les (1 - q) pires etats
    de l'economie (fraction de son nominal). Meme formule que la perte attendue, restreinte a
    Z <= Phi^-1(1 - q)."""
    _check(pd_, lgd, rho)
    _check_tranche(attach, detach)
    if not (0.0 <= q < 1.0):
        raise ValueError(f"q hors de [0, 1[ : {q}")
    z_cap = float(norm.ppf(1.0 - q))
    tail = lgd * (_stop_loss(attach / lgd, pd_, rho, z_cap) - _stop_loss(detach / lgd, pd_, rho, z_cap))
    return float(min(1.0, max(0.0, tail / ((detach - attach) * (1.0 - q)))))


def tranche_summary(attach: float, detach: float, pd_: float, lgd: float, rho: float,
                    notional: float = 1.0, q: float = 0.99) -> dict:
    """Tout sur une tranche, en fraction et en dollars (notional = nominal du POOL)."""
    size = (detach - attach) * notional
    el = tranche_expected_loss(attach, detach, pd_, lgd, rho)
    var = tranche_var(q, attach, detach, pd_, lgd, rho)
    es = tranche_es(q, attach, detach, pd_, lgd, rho)
    return {
        "pd": pd_, "lgd": lgd, "rho": rho, "attach": attach, "detach": detach, "q": q,
        "pool_notional": notional, "tranche_notional": size,
        "pool_el": expected_loss(pd_, lgd), "pool_var": float(loss_var(q, pd_, lgd, rho)),
        "pool_es": loss_es(q, pd_, lgd, rho),
        "tranche_el": el, "tranche_var": var, "tranche_es": es,
        "tranche_el_usd": el * size, "tranche_var_usd": var * size, "tranche_es_usd": es * size,
        "prob_hit": tranche_prob_hit(attach, pd_, lgd, rho),
        "prob_wipeout": tranche_prob_wipeout(detach, pd_, lgd, rho),
    }


# ---------------------------------------------------------------------------
# Pool de plusieurs familles de prets
# ---------------------------------------------------------------------------
def _families(weights, pds, lgds, rhos):
    w, p, g, r = (np.asarray(x, dtype=float) for x in (weights, pds, lgds, rhos))
    if not (w.shape == p.shape == g.shape == r.shape and w.ndim == 1 and len(w) > 0):
        raise ValueError("weights, pds, lgds, rhos : quatre listes de meme longueur")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("poids negatifs ou tous nuls")
    for a, b, c in zip(p, g, r):
        _check(float(a), float(b), float(c))
    return w / w.sum(), p, g, r


def multi_family_loss(z, weights, pds, lgds, rhos):
    """Perte du pool dans l'etat z quand TOUTES les familles suivent le meme facteur Z (hypothese
    prudente : elles vont mal ensemble). Somme des pertes de chaque famille."""
    w, p, g, r = _families(weights, pds, lgds, rhos)
    z = np.asarray(z, dtype=float)
    total = sum(wi * gi * np.asarray(conditional_default_rate(z, float(pi), float(ri)))
                for wi, pi, gi, ri in zip(w, p, g, r))
    return total if z.ndim else float(total)


def multi_family_var(q: float, weights, pds, lgds, rhos) -> float:
    """VaR exacte du pool multi-familles a un facteur commun : la perte croit quand Z baisse, donc
    VaR(q) = perte dans l'etat Z = Phi^-1(1 - q) = somme des VaR des familles."""
    return float(multi_family_loss(float(norm.ppf(1.0 - q)), weights, pds, lgds, rhos))


def multi_family_tranche_el(attach: float, detach: float, weights, pds, lgds, rhos) -> float:
    """Perte attendue exacte de la tranche pour le pool multi-familles a un facteur commun
    (integration sur l'etat de l'economie). Reference pour juger equivalent_pool."""
    _check_tranche(attach, detach)
    w, p, g, r = _families(weights, pds, lgds, rhos)

    def f(u: float) -> float:
        return float(tranche_loss(multi_family_loss(float(norm.ppf(u)), w, p, g, r), attach, detach))

    val, _ = integrate.quad(f, 0.0, 1.0, limit=400, epsabs=1e-12, epsrel=1e-10,
                            points=[1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5])
    return float(val)


def equivalent_pool(weights, pds, lgds, rhos) -> dict:
    """Ramene un pool de plusieurs familles a UN pool homogene (PD, LGD, rho) pour la formule fermee.

    APPROXIMATION (pour la formule fermee seulement ; le Monte Carlo de 6b garde les familles) :
    - PD equivalente = moyenne des PD ponderee par les encours (part du pool en defaut, en moyenne) ;
    - LGD equivalente = perte attendue / PD equivalente (moyenne des LGD ponderee par les defauts) :
      la perte attendue du pool, somme des w x PD x LGD, est donc conservee exactement ;
    - rho equivalent = celui qui donne au pool homogene la MEME VARIANCE de perte que le pool reel
      quand toutes les familles suivent un meme facteur (hypothese prudente). Trouve par recherche
      de racine ; si toutes les familles sont identiques on retrouve exactement leur rho.
    Ce qui est perdu : la forme exacte de la queue (une famille a rho eleve pese plus dans les tres
    mauvaises annees que ne le dit un rho moyen). Ecart a controler avec multi_family_tranche_el."""
    w, p, g, r = _families(weights, pds, lgds, rhos)
    pd_eq = float(np.sum(w * p))
    el = float(np.sum(w * p * g))
    if pd_eq <= 0.0:
        return {"pd": 0.0, "lgd": float(np.sum(w * g)), "rho": float(np.sum(w * r)), "el": 0.0, "loss_std": 0.0}
    lgd_eq = el / pd_eq
    variance = 0.0
    for i in range(len(w)):
        for j in range(len(w)):
            if _degenerate(float(p[i]), float(r[i])) or _degenerate(float(p[j]), float(r[j])):
                continue                                  # famille sans alea : covariance nulle
            joint = bvn_cdf(float(norm.ppf(p[i])), float(norm.ppf(p[j])), math.sqrt(float(r[i] * r[j])))
            variance += w[i] * w[j] * g[i] * g[j] * (joint - p[i] * p[j])
    variance = max(variance, 0.0)
    c = float(norm.ppf(pd_eq))

    def gap(rho: float) -> float:
        return lgd_eq ** 2 * (bvn_cdf(c, c, rho) - pd_eq ** 2) - variance

    if variance <= 0.0 or gap(1e-8) >= 0.0:
        rho_eq = 0.0
    elif gap(RHO_MAX) <= 0.0:
        rho_eq = RHO_MAX
    else:
        rho_eq = float(optimize.brentq(gap, 1e-8, RHO_MAX, xtol=1e-12))
    return {"pd": pd_eq, "lgd": lgd_eq, "rho": rho_eq, "el": el, "loss_std": math.sqrt(variance)}


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
def basel_rho(asset_class: str, pd_: float = 0.01) -> float:
    """Correlation reglementaire de Bale (IRB), pour comparaison avec nos estimations.
    corporate : de 0,24 (PD faible) a 0,12 (PD forte) ; mortgage : 0,15 ; qrre (revolving) : 0,04 ;
    retail (autre clientele de detail) : de 0,16 a 0,03 ; hvcre (immobilier commercial volatil) :
    de 0,30 a 0,12."""
    def mix(low: float, high: float, speed: float) -> float:
        w = (1.0 - math.exp(-speed * pd_)) / (1.0 - math.exp(-speed))
        return low * w + high * (1.0 - w)

    if asset_class == "corporate":
        return mix(0.12, 0.24, 50.0)
    if asset_class == "hvcre":
        return mix(0.12, 0.30, 50.0)
    if asset_class == "retail":
        return mix(0.03, 0.16, 35.0)
    if asset_class == "mortgage":
        return 0.15
    if asset_class == "qrre":
        return 0.04
    raise ValueError(f"classe inconnue : {asset_class}")


def cumulative_pd(annual_pds) -> float:
    """PD cumulee sur plusieurs annees a partir des PD annuelles (conditionnelles a la survie) :
    1 - produit des (1 - PD de l'annee). Pour appliquer la formule fermee a un horizon de N ans."""
    p = np.asarray(annual_pds, dtype=float)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("PD annuelles hors de [0, 1]")
    return float(1.0 - np.prod(1.0 - p))
