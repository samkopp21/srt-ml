"""Tests de la brique 6a : formule fermee de Vasicek (src/srt_ml/vasicek.py) et estimateurs de rho
(fonctions pures de src/srt_ml/pricer_params.py). Aucune donnee necessaire : tout est simule."""

import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from srt_ml import pricer_params as PP
from srt_ml import vasicek as V

PD, LGD, RHO = 0.02, 0.40, 0.10


def simulate_default_rates(pd_: float, rho: float, n: int, seed: int) -> np.ndarray:
    """n annees de taux de defaut d'un grand pool tirees dans le modele de Vasicek."""
    z = np.random.default_rng(seed).standard_normal(n)
    return V.conditional_default_rate(z, pd_, rho)


# ---------------------------------------------------------------- loi normale a deux variables
@pytest.mark.parametrize("a,b,r", [(-2.05, -2.05, 0.3), (-2.3, 0.4, 0.7), (0.0, 0.0, 0.5), (-1.0, -3.0, 0.05),
                                   (-2.0, -1.0, 0.95), (1.2, -0.7, -0.4)])
def test_bvn_cdf_matches_scipy(a, b, r):
    ref = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([a, b])
    assert V.bvn_cdf(a, b, r) == pytest.approx(ref, abs=2e-6)


def test_bvn_cdf_limits():
    assert V.bvn_cdf(-1.0, math.inf, 0.4) == pytest.approx(norm.cdf(-1.0))
    assert V.bvn_cdf(math.inf, 0.3, 0.4) == pytest.approx(norm.cdf(0.3))
    assert V.bvn_cdf(-math.inf, 0.3, 0.4) == 0.0
    assert V.bvn_cdf(-1.0, 0.5, 0.0) == pytest.approx(norm.cdf(-1.0) * norm.cdf(0.5))
    assert V.bvn_cdf(0.0, 0.0, 0.5) == pytest.approx(0.25 + math.asin(0.5) / (2 * math.pi), abs=1e-12)


# ---------------------------------------------------------------- rho -> 0 : perte deterministe
def test_rho_zero_gives_deterministic_loss():
    el = PD * LGD
    for rho in (0.0, 1e-8):
        assert V.loss_var(0.001, PD, LGD, rho) == pytest.approx(el, rel=1e-3)
        assert V.loss_var(0.999, PD, LGD, rho) == pytest.approx(el, rel=1e-3)
        assert V.loss_es(0.99, PD, LGD, rho) == pytest.approx(el, rel=1e-3)
    assert V.loss_cdf(el * 0.99, PD, LGD, 0.0) == 0.0 and V.loss_cdf(el * 1.01, PD, LGD, 0.0) == 1.0
    # tranche : la perte certaine de 0,8 % efface [0, 0,5 %], entame [0,5 %, 1 %] de 60 %, epargne [1 %, 2 %]
    assert V.tranche_expected_loss(0.0, 0.005, PD, LGD, 0.0) == pytest.approx(1.0)
    assert V.tranche_expected_loss(0.005, 0.010, PD, LGD, 0.0) == pytest.approx(0.6)
    assert V.tranche_expected_loss(0.010, 0.020, PD, LGD, 0.0) == 0.0
    assert V.tranche_expected_loss(0.005, 0.010, PD, LGD, 1e-8) == pytest.approx(0.6, abs=1e-3)


# ---------------------------------------------------------------- loi de la perte du pool
def test_cdf_quantile_density_are_consistent():
    for q in (0.01, 0.5, 0.9, 0.99, 0.999):
        assert V.loss_cdf(V.loss_var(q, PD, LGD, RHO), PD, LGD, RHO) == pytest.approx(q, abs=1e-10)
    x = np.linspace(1e-6, LGD - 1e-6, 400001)
    f = V.loss_pdf(x, PD, LGD, RHO)
    assert np.trapezoid(f, x) == pytest.approx(1.0, abs=1e-4)                    # la densite somme a 1
    assert np.trapezoid(f * x, x) == pytest.approx(PD * LGD, rel=1e-4)           # moyenne = PD x LGD
    assert V.loss_cdf(LGD, PD, LGD, RHO) == 1.0 and V.loss_cdf(0.0, PD, LGD, RHO) == 0.0


def test_var_increases_with_rho_for_high_quantile():
    rhos = [0.01, 0.05, 0.10, 0.20, 0.35, 0.50]
    for q in (0.99, 0.999):
        v = [V.loss_var(q, PD, LGD, r) for r in rhos]
        assert all(b > a for a, b in zip(v, v[1:]))
    # la perte moyenne, elle, ne depend pas de rho
    assert all(V.tranche_expected_loss(0.0, 1.0, PD, LGD, r) == pytest.approx(PD * LGD, rel=1e-8) for r in rhos)


def test_expected_shortfall():
    for q in (0.9, 0.99, 0.999):
        es = V.loss_es(q, PD, LGD, RHO)
        assert es > V.loss_var(q, PD, LGD, RHO)
        u = np.linspace(q, 1.0, 200001)[:-1] + (1.0 - q) / 400000                # points milieux
        assert es == pytest.approx(float(np.mean(V.loss_var(u, PD, LGD, RHO))), rel=1e-4)
    assert V.loss_es(0.0, PD, LGD, RHO) == pytest.approx(PD * LGD, rel=1e-9)     # ES a 0 % = perte moyenne


# ---------------------------------------------------------------- tranches
def test_contiguous_tranches_sum_to_pool_expected_loss():
    edges = [0.0, 0.01, 0.03, 0.08, 0.20, 0.50, 1.0]
    for pd_, lgd, rho in ((PD, LGD, RHO), (0.05, 0.70, 0.03), (0.01, 0.35, 0.30), (0.02, 1.0, 0.15)):
        total = sum(V.tranche_expected_loss(a, d, pd_, lgd, rho) * (d - a) for a, d in zip(edges, edges[1:]))
        assert total == pytest.approx(pd_ * lgd, rel=1e-8)


def test_tranche_expected_loss_decreases_with_attachment():
    width = 0.02
    el = [V.tranche_expected_loss(a, a + width, PD, LGD, RHO) for a in np.arange(0.0, 0.20, 0.01)]
    assert all(b < a for a, b in zip(el, el[1:]))
    assert el[0] < 1.0 and el[-1] > 0.0
    # a attachement fixe, une tranche plus epaisse perd une part plus faible de son nominal
    thick = [V.tranche_expected_loss(0.0, d, PD, LGD, RHO) for d in (0.01, 0.03, 0.08, 0.20)]
    assert all(b < a for a, b in zip(thick, thick[1:]))


@pytest.mark.parametrize("a,d", [(0.0, 0.08), (0.0, 0.01), (0.02, 0.05), (0.08, 0.15), (0.30, 0.45)])
@pytest.mark.parametrize("pd_,lgd,rho", [(PD, LGD, RHO), (0.05, 0.70, 0.03), (0.005, 0.35, 0.25)])
def test_closed_form_matches_numerical_integration(a, d, pd_, lgd, rho):
    exact = V.tranche_expected_loss(a, d, pd_, lgd, rho)
    numeric = V.tranche_expected_loss_numeric(a, d, pd_, lgd, rho)
    assert exact == pytest.approx(numeric, rel=1e-6, abs=1e-10)


def test_tranche_above_lgd_never_loses():
    assert V.tranche_expected_loss(0.45, 0.60, PD, LGD, RHO) == 0.0             # la perte du pool plafonne a LGD
    assert V.tranche_var(0.9999, 0.45, 0.60, PD, LGD, RHO) == 0.0


def test_tranche_var_and_es():
    a, d = 0.0, 0.08
    el = V.tranche_expected_loss(a, d, PD, LGD, RHO)
    assert V.tranche_es(0.0, a, d, PD, LGD, RHO) == pytest.approx(el, rel=1e-9)  # ES a 0 % = perte attendue
    var = V.tranche_var(0.99, a, d, PD, LGD, RHO)
    es = V.tranche_es(0.99, a, d, PD, LGD, RHO)
    assert el < var < es <= 1.0
    u = np.linspace(0.99, 1.0, 200001)[:-1] + 0.01 / 400000
    ref = float(np.mean(V.tranche_loss(V.loss_var(u, PD, LGD, RHO), a, d)))
    assert es == pytest.approx(ref, rel=1e-4)
    s = V.tranche_summary(a, d, PD, LGD, RHO, notional=1e9)
    assert s["tranche_notional"] == pytest.approx(8e7)
    assert s["tranche_el_usd"] == pytest.approx(el * 8e7)
    assert s["prob_hit"] == 1.0 and 0.0 < s["prob_wipeout"] < 0.01


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        V.loss_var(0.99, 1.2, LGD, RHO)
    with pytest.raises(ValueError):
        V.loss_var(0.99, PD, 0.0, RHO)
    with pytest.raises(ValueError):
        V.loss_var(0.99, PD, LGD, 1.0)
    with pytest.raises(ValueError):
        V.tranche_expected_loss(0.08, 0.08, PD, LGD, RHO)
    assert V.tranche_expected_loss(0.0, 0.08, 0.0, LGD, RHO) == 0.0             # PD nulle : aucune perte


# ---------------------------------------------------------------- Monte Carlo a une periode
def test_small_monte_carlo_matches_closed_form():
    """Pool FINI de 5 000 prets, 40 000 scenarios : etat de l'economie Z, puis nombre de defauts tire
    dans une binomiale. Doit coller a la formule (qui suppose un pool infiniment grand)."""
    rng = np.random.default_rng(6)
    n_loans, n_sims = 5000, 40000
    p_z = V.conditional_default_rate(rng.standard_normal(n_sims), PD, RHO)
    loss = LGD * rng.binomial(n_loans, p_z) / n_loans
    assert loss.mean() == pytest.approx(PD * LGD, rel=0.02)
    for a, d in ((0.0, 0.08), (0.0, 0.01), (0.01, 0.03), (0.03, 0.08)):
        mc = float(V.tranche_loss(loss, a, d).mean())
        assert mc == pytest.approx(V.tranche_expected_loss(a, d, PD, LGD, RHO), rel=0.05, abs=2e-4)
    assert np.quantile(loss, 0.99) == pytest.approx(V.loss_var(0.99, PD, LGD, RHO), rel=0.05)
    tail = loss[loss >= np.quantile(loss, 0.99)].mean()
    assert tail == pytest.approx(V.loss_es(0.99, PD, LGD, RHO), rel=0.06)
    t = V.tranche_loss(loss, 0.0, 0.08)
    assert t[loss >= np.quantile(loss, 0.99)].mean() == pytest.approx(V.tranche_es(0.99, 0.0, 0.08, PD, LGD, RHO), rel=0.06)


# ---------------------------------------------------------------- pool de plusieurs familles
def test_equivalent_pool_of_identical_families_is_the_family():
    e = V.equivalent_pool([0.3, 0.7], [PD, PD], [LGD, LGD], [RHO, RHO])
    assert e["pd"] == pytest.approx(PD) and e["lgd"] == pytest.approx(LGD)
    assert e["rho"] == pytest.approx(RHO, abs=1e-7)


def test_equivalent_pool_keeps_expected_loss_and_approximates_tranche():
    w, pds, lgds, rhos = [0.5, 0.3, 0.2], [0.010, 0.025, 0.040], [0.35, 0.40, 0.70], [0.20, 0.08, 0.03]
    e = V.equivalent_pool(w, pds, lgds, rhos)
    el = sum(a * b * c for a, b, c in zip(w, pds, lgds))
    assert e["el"] == pytest.approx(el) and e["pd"] * e["lgd"] == pytest.approx(el)
    assert min(rhos) < e["rho"] < max(rhos)
    # le poids est renormalise : memes resultats avec des montants
    e2 = V.equivalent_pool([500, 300, 200], pds, lgds, rhos)
    assert e2["rho"] == pytest.approx(e["rho"])
    # variance conservee, donc tranche first-loss proche du calcul exact a un facteur commun
    exact = V.multi_family_tranche_el(0.0, 0.08, w, pds, lgds, rhos)
    approx = V.tranche_expected_loss(0.0, 0.08, e["pd"], e["lgd"], e["rho"])
    assert approx == pytest.approx(exact, rel=0.02)
    assert V.multi_family_tranche_el(0.0, 1.0, w, pds, lgds, rhos) == pytest.approx(el, rel=1e-6)


def test_multi_family_with_one_family_is_the_closed_form():
    assert V.multi_family_var(0.99, [1.0], [PD], [LGD], [RHO]) == pytest.approx(V.loss_var(0.99, PD, LGD, RHO))
    assert V.multi_family_tranche_el(0.02, 0.06, [1.0], [PD], [LGD], [RHO]) == pytest.approx(
        V.tranche_expected_loss(0.02, 0.06, PD, LGD, RHO), rel=1e-6)


def test_basel_rho_and_cumulative_pd():
    assert V.basel_rho("corporate", 1e-6) == pytest.approx(0.24, abs=1e-3)
    assert V.basel_rho("corporate", 0.5) == pytest.approx(0.12, abs=1e-3)
    assert 0.12 < V.basel_rho("corporate", 0.02) < 0.24
    assert V.basel_rho("mortgage") == 0.15 and V.basel_rho("qrre") == 0.04
    assert 0.03 < V.basel_rho("retail", 0.03) < 0.16
    assert V.cumulative_pd([0.02, 0.02, 0.02]) == pytest.approx(1 - 0.98 ** 3)


# ---------------------------------------------------------------- estimateurs de rho
@pytest.mark.parametrize("pd_,rho", [(0.02, 0.10), (0.01, 0.20), (0.03, 0.04)])
def test_estimators_recover_known_rho_on_long_sample(pd_, rho):
    dr = simulate_default_rates(pd_, rho, 5000, seed=1)
    for estimator in (PP.rho_probit, PP.rho_mle, PP.rho_direct):
        r, p = estimator(dr)
        assert r == pytest.approx(rho, rel=0.08), estimator.__name__
        assert p == pytest.approx(pd_, rel=0.08), estimator.__name__


def test_estimator_on_41_years_is_roughly_unbiased():
    """Avec 41 annees INDEPENDANTES l'estimateur est juste en moyenne, mais chaque estimation est
    imprecise (ecart type ~ racine(2 / 40) x rho (1 - rho))."""
    est = np.array([PP.rho_probit(simulate_default_rates(0.02, 0.10, 41, seed=s))[0] for s in range(600)])
    assert est.mean() == pytest.approx(0.10, abs=0.006)
    assert est.std() == pytest.approx(math.sqrt(2 / 40) * 0.10 * 0.90, rel=0.15)


def test_mle_equals_probit_moments_with_n_denominator():
    """Le maximum de vraisemblance de la loi de Vasicek est l'estimateur des moments de Phi^-1(DR)
    avec une variance divisee par n : l'optimisation numerique doit retomber dessus."""
    dr = simulate_default_rates(0.02, 0.12, 41, seed=3)
    r_mle, p_mle = PP.rho_mle(dr)
    r_closed, p_closed = PP.rho_probit(dr, ddof=0)
    assert r_mle == pytest.approx(r_closed, abs=1e-5) and p_mle == pytest.approx(p_closed, rel=1e-4)
    assert PP.vasicek_loglik(dr, p_mle, r_mle) >= PP.vasicek_loglik(dr, 0.02, 0.12)


def test_floor_handles_zero_and_negative_rates():
    dr = np.array([0.01, 0.02, -0.001, 0.0, 0.015, 0.03])
    r, p = PP.rho_probit(dr, floor=0.0002)
    assert 0.0 < r < 1.0 and 0.0 < p < 1.0
    assert np.isfinite(PP.probit(dr, 0.0002)).all()


def test_autocorrelation_bias_and_conditional_rho():
    """Serie tres persistante : la variance sur 41 ans est sous-estimee (facteur < 1), et le rho
    « conditionnel a un an » est plus petit que le rho de long terme."""
    assert PP.autocorr_variance_factor(0.0, 41) == pytest.approx(1.0)
    assert 0.70 < PP.autocorr_variance_factor(0.85, 41) < 0.82
    rng = np.random.default_rng(5)
    phi, n, rho = 0.85, 4000, 0.10
    e = rng.standard_normal(n) * math.sqrt(1 - phi ** 2)
    z = np.zeros(n)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + e[t]
    dr = V.conditional_default_rate(z, 0.02, rho)
    assert PP.rho_probit(dr)[0] == pytest.approx(rho, rel=0.15)
    r_cond, slope = PP.rho_ar1(dr)
    assert slope == pytest.approx(phi, abs=0.03)
    assert r_cond < 0.5 * PP.rho_probit(dr)[0]


def test_bootstrap_and_shrinkage():
    dr = simulate_default_rates(0.02, 0.10, 41, seed=11)
    b = PP.bootstrap_rho(dr, 1e-6, 500, 5, seed=1)
    assert b.shape == (500,) and (b > 0).all() and (b < 1).all() and b.std() > 0
    assert np.array_equal(b, PP.bootstrap_rho(dr, 1e-6, 500, 5, seed=1))         # reproductible
    raw, target = np.array([0.05, 0.10, 0.20, 0.30]), 0.08
    s = PP.shrink(raw, np.array([0.01, 0.01, 0.05, 0.12]), target)
    assert ((s["weight"] >= 0) & (s["weight"] <= 1)).all()
    assert (np.abs(s["shrunk"] - target) <= np.abs(raw - target) + 1e-12).all()   # jamais plus loin de la cible
    assert s["weight"][0] > 0.95 and s["weight"][0] > s["weight"][2] > s["weight"][3]   # plus precis = moins retreci
    assert s["weight"][3] < 0.5 and target < s["shrunk"][3] < 0.20               # imprecis : ramene vers la cible
    flat = PP.shrink(np.array([0.08, 0.09, 0.07]), np.array([0.05, 0.05, 0.05]), 0.08)
    assert flat["tau2"] == 0.0 and np.allclose(flat["shrunk"], 0.08)             # ecarts = bruit : tout a la cible
