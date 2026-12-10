"""Tests de la brique 6b : pricer Monte Carlo (src/srt_ml/pricer.py).

La plupart des tests utilisent un deal entierement saisi a la main (pertes, LGD, rho, phi) : ils ne
lisent aucune donnee. Les tests sur de vraies banques sont sautes tant que les parametres de 6a
(`pricer_params build`) et les modeles (`production train`) n'existent pas."""

import time

import numpy as np
import pytest
from scipy import optimize

from srt_ml import pricer as PX
from srt_ml import pricer_params as PP
from srt_ml import vasicek as V

needs_params = pytest.mark.skipif(
    not all(p.exists() for p in (PP.LONGRUN_FILE, PP.RETAINED_FILE, PP.FACTOR_FILE)),
    reason="lancer uv run python -m srt_ml.pricer_params build")


def _models_ready() -> bool:
    try:
        from srt_ml import production as PR
        return (PR.MODEL_DIR / PR.HYBRID_FILE).exists() and PP.LONGRUN_FILE.exists() and PP.FACTOR_FILE.exists()
    except Exception:
        return False


needs_models = pytest.mark.skipif(not _models_ready(), reason="lancer production train et pricer_params build")

EL, LGD, RHO = 0.0085, 0.40, 0.083


def manual(**changes) -> PX.Deal:
    """Pool d'entreprises saisi a la main : aucune donnee lue."""
    base = dict(pool_notional=1e9, shares={"ci": 1.0}, attach=0.0, detach=0.08, maturity=5,
                el_year1={"ci": EL}, longrun={"ci": EL}, lgd={"ci": LGD}, rho_override={"ci": RHO},
                phi=0.8, required_yield=0.10, n_sims=50_000, seed=7)
    base.update(changes)
    return PX.Deal(**base)


def mixed(**changes) -> PX.Deal:
    """Pool de trois familles saisi a la main."""
    base = dict(shares={"re": 0.5, "ci": 0.3, "con": 0.2}, el_year1={"re": 0.002, "ci": 0.009, "con": 0.02},
                longrun={"re": 0.004, "ci": 0.008, "con": 0.02}, lgd={"re": 0.35, "ci": 0.40, "con": 0.70},
                rho_override={"re": 0.25, "ci": 0.10, "con": 0.04})
    base.update(changes)
    return manual(**base)


# ---------------------------------------------------------------------------
# Accord avec la formule fermee de 6a
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("attach, detach", [(0.0, 0.08), (0.0, 0.01), (0.005, 0.02), (0.01, 0.03)])
def test_one_year_matches_closed_form(attach, detach):
    """T = 1, phi = 0, gaussien, une famille : perte attendue, VaR et ES de la tranche = formules de 6a."""
    res = PX.price(manual(maturity=1, phi=0.0, attach=attach, detach=detach, n_sims=400_000))
    pd_ = EL / LGD
    exact = V.tranche_expected_loss(attach, detach, pd_, LGD, RHO)
    assert res.tranche["mean"] == pytest.approx(exact, rel=0.01, abs=2e-5)
    assert res.tranche["var99"] == pytest.approx(V.tranche_var(0.99, attach, detach, pd_, LGD, RHO), rel=0.02, abs=1e-4)
    assert res.tranche["es99"] == pytest.approx(V.tranche_es(0.99, attach, detach, pd_, LGD, RHO), rel=0.02, abs=1e-4)
    assert res.pool["q99"] == pytest.approx(float(V.loss_var(0.99, pd_, LGD, RHO)), rel=0.02)
    assert res.pool["mean"] == pytest.approx(EL, rel=0.005)
    # a un an, la persistance du facteur ne change rien
    other = PX.price(manual(maturity=1, phi=0.8, attach=attach, detach=detach, n_sims=400_000))
    assert other.tranche["mean"] == pytest.approx(res.tranche["mean"], rel=1e-12)


def test_multi_family_one_year_matches_exact_integration():
    d = mixed(maturity=1, phi=0.0, attach=0.0, detach=0.03, n_sims=400_000)
    res = PX.price(d)
    f = res.families
    exact = V.multi_family_tranche_el(0.0, 0.03, f["share"], f["pd_year1"], f["lgd"], f["rho"])
    assert res.tranche["mean"] == pytest.approx(exact, rel=0.01)


def test_rho_zero_gives_deterministic_losses():
    res = PX.price(manual(rho_override={"ci": 0.0}))
    assert res.paths["pool_loss"].std() < 1e-12
    assert res.paths["pool_loss"][0] == pytest.approx(5 * EL)
    assert res.tranche["var99"] == pytest.approx(res.tranche["mean"]) == pytest.approx(5 * EL / 0.08)
    assert res.tranche["es99"] == pytest.approx(res.tranche["mean"])
    # coupon juste calcule a la main : nominal de debut d'annee t = 1 - (t - 1) EL / 0,08
    nb = 1 - np.arange(5) * EL / 0.08
    df = 1.1 ** -np.arange(1, 6)
    by_hand = (1 - (1 - 5 * EL / 0.08) * df[-1]) / (nb @ df)
    assert res.fair_coupon == pytest.approx(by_hand, rel=1e-10)
    assert res.fair_coupon_se < 1e-12


def test_no_loss_gives_required_yield():
    res = PX.price(manual(el_year1={"ci": 0.0}, longrun={"ci": 0.0}))
    assert res.fair_coupon == pytest.approx(0.10)
    assert res.tranche["mean"] == 0.0 and np.allclose(res.paths["irr"], res.fair_coupon)


# ---------------------------------------------------------------------------
# Sens de variation du coupon juste
# ---------------------------------------------------------------------------
def test_fair_coupon_decreases_with_attachment():
    s = PX.sensitivity(manual(), "attach", [0.0, 0.01, 0.02, 0.04, 0.06])
    assert (np.diff(s["fair_coupon"]) < 0).all()
    assert (np.diff(s["tranche_mean"]) < 0).all()
    assert s["fair_coupon"].iloc[-1] > 0.10                      # toujours au-dessus du rendement exige


def test_fair_coupon_increases_with_expected_loss():
    for deal in (manual(), manual(attach=0.06, detach=0.12), mixed()):
        s = PX.sensitivity(deal, "el_multiplier", [0.5, 1.0, 1.5, 2.0])
        assert (np.diff(s["fair_coupon"]) > 0).all()


def test_fair_coupon_and_rho_mezzanine_versus_first_loss():
    """rho ne change pas la perte moyenne du pool, seulement sa dispersion.
    - Tranche MEZZANINE (attachement au-dessus de la perte attendue du pool, ici 4,25 % cumules) :
      elle n'est touchee que les mauvaises annees, donc le coupon juste MONTE avec rho.
    - Tranche de PREMIERES PERTES (0 % - 8 %) : sa perte est plafonnee, donc plus de dispersion
      fait BAISSER sa perte moyenne et son coupon juste (resultat classique des CDO : la tranche
      equity gagne quand la correlation monte), alors que sa queue s'epaissit."""
    mults = [0.5, 1.0, 1.5, 2.0, 3.0]
    mezz = PX.sensitivity(manual(attach=0.06, detach=0.12, rho_override=None, longrun={"ci": EL}), "rho_override",
                          [{"ci": RHO * m} for m in mults])
    assert (np.diff(mezz["fair_coupon"]) > 0).all()
    first = PX.sensitivity(manual(), "rho_override", [{"ci": RHO * m} for m in mults])
    assert (np.diff(first["fair_coupon"]) < 0).all()
    assert (np.diff(first["prob_wipeout"]) > 0).all()            # ... mais tranche effacee plus souvent
    assert (np.diff(first["pool_q99"]) > 0).all() and (np.diff(first["pool_es99"]) > 0).all()


def test_persistent_factor_fattens_cumulative_tail_only():
    indep, pers = PX.price(manual(phi=0.0)), PX.price(manual(phi=0.8))
    assert pers.pool["mean"] == pytest.approx(indep.pool["mean"], rel=0.01)      # meme perte attendue
    assert pers.pool["std"] > 1.5 * indep.pool["std"]
    assert pers.pool["q99"] > indep.pool["q99"] and pers.tranche["prob_wipeout"] > indep.tranche["prob_wipeout"]


def test_draw_factors_properties():
    z, w = PX.draw_factors(200_000, 5, 0.8, "gaussian", 0.0, "year", 3)
    assert w is None and z.shape == (200_000, 5)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.01) and np.allclose(z.mean(axis=0), 0.0, atol=1e-12)   # paires opposees
    assert np.corrcoef(z[:, 0], z[:, 1])[0, 1] == pytest.approx(0.8, abs=0.01)
    assert np.corrcoef(z[:, 0], z[:, 3])[0, 1] == pytest.approx(0.8 ** 3, abs=0.01)
    z2, w2 = PX.draw_factors(200_000, 5, 0.8, "student", 5.0, "year", 3)
    assert np.array_equal(z, z2)                                 # memes scenarios economiques en Student
    assert w2.shape == (200_000, 5) and w2.mean() == pytest.approx(1.0, abs=0.01) and (w2 > 0).all()
    assert PX.draw_factors(1000, 4, 0.5, "student", 5.0, "path", 3)[1].shape == (1000, 1)


# ---------------------------------------------------------------------------
# Copule de Student
# ---------------------------------------------------------------------------
def test_student_with_huge_df_is_gaussian():
    g = PX.price(manual())
    s = PX.price(manual(copula="student", student_df=1e7))
    assert s.fair_coupon == pytest.approx(g.fair_coupon, abs=2e-4)
    assert s.tranche["mean"] == pytest.approx(g.tranche["mean"], rel=2e-3)
    assert s.pool["q99"] == pytest.approx(g.pool["q99"], rel=5e-3)


def test_student_low_df_has_fatter_tail():
    thick = manual(detach=0.60, n_sims=200_000)                  # tranche epaisse : l'ES n'est pas plafonnee a 100 %
    g = PX.price(thick)
    s = PX.price(thick.replace(copula="student", student_df=4))
    assert s.tranche["es99"] > 1.2 * g.tranche["es99"]
    assert s.pool["es99"] > 1.2 * g.pool["es99"] and s.pool["q99"] > g.pool["q99"]
    assert s.pool["mean"] == pytest.approx(g.pool["mean"], rel=0.02)             # la perte attendue ne bouge pas
    table = PX.compare_copulas(manual(n_sims=20_000), dfs=(5, 20))
    assert list(table["copula"]) == ["gaussian", "student nu=5", "student nu=20"]
    assert table["pool_es99"].iloc[1] > table["pool_es99"].iloc[2] > table["pool_es99"].iloc[0]
    severe = PX.price(thick.replace(copula="student", student_df=4, student_mixing="path"))
    assert severe.pool["es99"] > s.pool["es99"]                  # W fige sur toute la duree : cas plus severe


def test_expected_loss_per_year_is_preserved():
    """Chaque annee, la perte moyenne simulee = la perte attendue en entree, quels que soient la
    persistance et la copule (Z_t reste N(0, 1), W est tire chaque annee)."""
    for deal in (mixed(n_sims=400_000), mixed(n_sims=400_000, copula="student", student_df=5)):
        res = PX.price(deal)
        assert np.allclose(res.cashflows["pool_loss"], res.el_by_year["pool"], rtol=0.02)
        assert res.pool["expected"] == pytest.approx(res.el_by_year["pool"].sum())


# ---------------------------------------------------------------------------
# Coupon juste, flux, TRI
# ---------------------------------------------------------------------------
def test_fair_coupon_gives_zero_net_present_value():
    for deal in (manual(), mixed(maturity=4), manual(copula="student", student_df=5, attach=0.02, detach=0.07)):
        fair = PX.price(deal).fair_coupon
        res = PX.price(deal.replace(coupon=fair))
        assert res.npv == pytest.approx(0.0, abs=1e-12)
        assert res.cashflows["present_value"].sum() == pytest.approx(1.0, abs=1e-12)
        assert res.margin_bp == pytest.approx(0.0, abs=1e-9)
        # recalcul independant : valeur actuelle moyenne des flux de chaque trajectoire
        r = PX.resolve(deal)
        z, w = PX.draw_factors(r["n_sims"], r["T"], r["phi"], r["copula"], r["student_df"] if w_needed(r) else 0.0,
                               r["student_mixing"] if w_needed(r) else "year", r["seed"])
        begin, end, _ = PX.tranche_notional(PX.pool_losses(r["pd"], r["lgd"], r["rho"], r["shares"], z, w, r["student_df"]),
                                            r["attach"], r["detach"])
        df = 1.1 ** -np.arange(1, r["T"] + 1)
        pv = (fair * begin * df).sum(axis=1) + end[:, -1] * df[-1]
        assert pv.mean() == pytest.approx(1.0, abs=1e-10)


def w_needed(r: dict) -> bool:
    return r["copula"] == "student"


def test_go_no_go_and_margin():
    fair = PX.price(manual()).fair_coupon
    # Decision 8b : critere de queue desactive par defaut, seul le coupon juste decide.
    high, low = PX.price(manual(coupon=fair + 0.02)), PX.price(manual(coupon=fair - 0.01))
    assert high.go is True and high.margin_bp == pytest.approx(200.0) and high.npv > 0
    assert low.go is False and low.margin_bp == pytest.approx(-100.0) and low.npv < 0
    none = PX.price(manual())
    assert none.go is None and none.margin_bp is None and none.coupon_used == none.fair_coupon


def test_same_seed_same_results():
    a, b, c = PX.price(manual()), PX.price(manual()), PX.price(manual(seed=8))
    assert a.fair_coupon == b.fair_coupon and a.tranche == b.tranche and a.irr == b.irr
    assert np.array_equal(a.paths["tranche_loss"], b.paths["tranche_loss"])
    PX.draw_factors.cache_clear()                                # meme resultat sans les tirages gardes en memoire
    assert PX.price(manual()).fair_coupon == a.fair_coupon
    assert c.fair_coupon != a.fair_coupon and c.fair_coupon == pytest.approx(a.fair_coupon, abs=5 * a.fair_coupon_se + 1e-4)


def test_cash_flows_are_coherent():
    for deal in (manual(), mixed(attach=0.01, detach=0.05), manual(copula="student", student_df=3)):
        res = PX.price(deal)
        r = PX.resolve(deal)
        z, w = PX.draw_factors(r["n_sims"], r["T"], r["phi"], r["copula"], r["student_df"] if w_needed(r) else 0.0,
                               r["student_mixing"] if w_needed(r) else "year", r["seed"])
        annual = PX.pool_losses(r["pd"], r["lgd"], r["rho"], r["shares"], z, w, r["student_df"])
        begin, end, cum = PX.tranche_notional(annual, r["attach"], r["detach"])
        assert (annual >= 0).all() and (annual <= 1).all()
        assert (begin >= 0).all() and (begin <= 1).all() and (end >= 0).all()   # nominal jamais negatif
        assert (np.diff(begin, axis=1) <= 1e-15).all() and (end <= begin + 1e-15).all()   # il ne remonte jamais
        assert (begin[:, 0] == 1.0).all()
        tl = res.paths["tranche_loss"]
        assert tl.min() >= 0 and tl.max() <= 1.0                                  # perte bornee par D - A
        size = (deal.detach - deal.attach) * deal.pool_notional
        c = res.cashflows
        assert c["tranche_loss_usd"].sum() <= size + 1e-6
        assert c["tranche_loss"].sum() == pytest.approx(res.tranche["mean"])
        assert c["notional_begin"].iloc[0] == 1.0 and (np.diff(c["notional_begin"]) <= 0).all()
        assert c["redemption"].iloc[-1] == pytest.approx(1 - res.tranche["mean"]) and (c["redemption"].iloc[:-1] == 0).all()
        assert np.allclose(c["coupon"], res.coupon_used * c["notional_begin"])
        assert c["notional_begin_usd"].iloc[0] == pytest.approx(size)
        assert c["pool_loss_cum"].iloc[-1] == pytest.approx(res.pool["mean"])
        assert res.tranche["var95"] <= res.tranche["var99"] <= res.tranche["es99"] <= 1.0
        assert res.tranche["var95"] <= res.tranche["es95"] <= res.tranche["es99"]
        assert 0 <= res.tranche["prob_wipeout"] <= res.tranche["prob_loss"] <= 1


def test_irr_against_root_finder():
    rng = np.random.default_rng(0)
    T, c = 5, 0.15
    end = np.sort(rng.uniform(0, 1, size=(200, T)), axis=1)[:, ::-1].copy()      # nominal qui ne remonte jamais
    end[:20] = 1.0                                                               # trajectoires sans perte
    end[20:25] = 0.0                                                             # tranche effacee des la premiere annee
    begin = np.concatenate([np.ones((200, 1)), end[:, :-1]], axis=1)
    irr = PX.irr_paths(begin, end[:, -1], c)
    assert np.allclose(irr[:20], c)
    assert np.allclose(irr[20:25], c - 1.0, atol=1e-9)                           # un seul coupon recu : TRI = c - 1
    for i in range(25, 200, 7):
        cf = c * begin[i]
        cf[-1] += end[i, -1]
        root = optimize.brentq(lambda r: (cf / (1 + r) ** np.arange(1, T + 1)).sum() - 1.0, -0.999999, 1.0, xtol=1e-13)
        assert irr[i] == pytest.approx(root, abs=1e-9)
    assert (irr <= c + 1e-9).all() and (irr >= -1.0).all()
    assert np.allclose(PX.irr_paths(np.ones((3, 1)), np.zeros(3), 0.0), -1.0)   # rien recu : -100 %


def test_irr_distribution_in_result():
    res = PX.price(manual())
    i = res.irr
    assert i["p1"] <= i["p5"] <= i["median"] <= res.coupon_used + 1e-9 and i["mean"] <= res.coupon_used
    assert 0 <= i["prob_negative"] <= i["prob_below_required"] <= 1
    assert len(res.paths["irr"]) == res.params["n_sims"]
    light = PX.price(manual(), light=True)
    assert light.paths is None and light.irr == {} and light.fair_coupon == res.fair_coupon


# ---------------------------------------------------------------------------
# Perte attendue, regions, garde-fous, saisies invalides
# ---------------------------------------------------------------------------
def test_el_path_mean_reversion():
    p = PX.el_path([0.02, 0.001], [0.01, 0.005], 5, 2.0)
    assert np.allclose(p[0], [0.02, 0.001])
    assert p[2, 0] == pytest.approx(0.015) and p[4, 0] == pytest.approx(0.0125)   # ecart divise par 2 tous les 2 ans
    assert p[2, 1] == pytest.approx(0.003)
    assert np.allclose(PX.el_path([0.02], [0.01], 4, 0.0)[:, 0], [0.02, 0.01, 0.01, 0.01])
    assert np.allclose(PX.el_path([0.02], [0.01], 4, float("inf"))[:, 0], 0.02)
    assert (PX.el_path([-0.01], [-0.002], 4, 2.0) == 0).all()                    # plancher a 0
    res = PX.price(manual(el_year1={"ci": 0.02}, longrun={"ci": 0.01}, half_life=1.0, n_sims=2000))
    assert np.allclose(res.el_by_year["ci"], 0.01 + 0.01 * 0.5 ** np.arange(5))
    assert np.allclose(res.el_by_year["pool"], res.el_by_year["ci"])


def test_negative_expected_loss_is_floored_with_warning():
    res = PX.price(manual(el_year1={"ci": -0.002}, n_sims=2000))
    assert "negative_el_ci" in res.warning_codes and res.el_by_year["ci"].iloc[0] == 0.0


def test_region_weights():
    w = PX.region_weights({"NJ": 5, "NY": 3, "FL": 2})
    assert w == pytest.approx({"middle_atlantic": 0.8, "south_atlantic": 0.2})
    assert PX.region_weights(None) == {"national": 1.0}
    assert PX.region_weights({"pacific": 1, "ca": 1, "national": 2}) == pytest.approx({"pacific": 0.5, "national": 0.5})
    with pytest.raises(ValueError):
        PX.region_weights({"ZZ": 1.0})
    with pytest.raises(ValueError):
        PX.region_weights({"pacific": -1.0})


def test_guards_on_manual_deal():
    res = PX.price(mixed(shares={"re": 0.3, "con": 0.4, "other": 0.3}, el_year1={"re": 0.002, "con": 0.02, "other": 0.003},
                         longrun={"re": 0.004, "con": 0.02, "other": 0.003}, lgd={"re": 0.35, "con": 0.7, "other": 0.45},
                         rho_override={"re": 0.2, "con": 0.03, "other": 0.1}, n_sims=2000))
    assert "weak_families" in res.warning_codes                  # consommation + autres > 50 %
    assert "weak_families" not in PX.price(mixed(n_sims=2000)).warning_codes
    assert "maturity" in PX.price(manual(maturity=1, n_sims=2000)).warning_codes
    assert "maturity" not in PX.price(manual(maturity=6, n_sims=2000)).warning_codes
    assert "pd_cap" in PX.price(manual(el_year1={"ci": 0.5}, n_sims=2000)).warning_codes
    assert len(res.warnings) == len(res.warning_codes)


def test_invalid_inputs():
    for bad in (dict(attach=0.08, detach=0.05), dict(shares={"ci": 0.0}), dict(shares={"xx": 1.0}), dict(maturity=0),
                dict(maturity=2.5), dict(copula="clayton"), dict(rho_mode="other"), dict(n_sims=10 ** 7),
                dict(lgd={"ci": 0.0}), dict(pool_notional=0), dict(copula="student", student_df=1), dict(phi=1.0),
                dict(group="moyenne"), dict(el_multiplier=-1.0), dict(rho_override={"ci": 1.0}),
                dict(amortization=1.0), dict(amortization=-0.1), dict(pool_quality=0.1), dict(pool_quality=2.5),
                dict(longrun_mode="mediane"), dict(n_loans=0), dict(n_loans=12.5),
                dict(irr_floor=-1.1), dict(irr_floor=float("nan")), dict(irr_floor=float("inf"))):
        with pytest.raises(ValueError):
            PX.price(manual(**bad))
    with pytest.raises(ValueError):                              # ni banque ni perte saisie
        PX.price(manual(el_year1=None))


def test_shares_are_normalised_and_dollars_scale():
    a = PX.price(mixed(n_sims=4000))
    b = PX.price(mixed(n_sims=4000, shares={"re": 50, "ci": 30, "con": 20}, pool_notional=2e9))
    assert a.fair_coupon == pytest.approx(b.fair_coupon, rel=1e-12)
    assert b.params["tranche_notional_usd"] == pytest.approx(2 * a.params["tranche_notional_usd"])
    assert b.cashflows["coupon_usd"].sum() == pytest.approx(2 * a.cashflows["coupon_usd"].sum())


def test_speed_50000_simulations_under_two_seconds():
    deal = mixed(copula="student", student_df=5, maturity=6, shares={"re": 0.4, "ci": 0.3, "con": 0.2, "other": 0.1},
                 el_year1={"re": 0.002, "ci": 0.009, "con": 0.02, "other": 0.003},
                 longrun={"re": 0.004, "ci": 0.008, "con": 0.02, "other": 0.003},
                 lgd={"re": 0.35, "ci": 0.40, "con": 0.70, "other": 0.45},
                 rho_override={"re": 0.25, "ci": 0.10, "con": 0.04, "other": 0.14})
    PX.draw_factors.cache_clear()
    t0 = time.perf_counter()
    res = PX.price(deal)                                         # cas le plus lourd : 6 ans, 4 familles, Student, TRI
    assert time.perf_counter() - t0 < 2.0 and res.params["n_sims"] == 50_000


def test_convergence_table():
    c = PX.convergence(manual(), sizes=(2_000, 32_000), n_seeds=8)
    assert list(c["n_sims"]) == [2_000, 32_000]
    assert c["fair_coupon_sd"].iloc[1] < c["fair_coupon_sd"].iloc[0]             # l'erreur baisse avec le nombre de trajectoires
    assert c["pool_q99_sd"].iloc[1] < c["pool_q99_sd"].iloc[0]
    assert c["fair_coupon"].iloc[0] == pytest.approx(c["fair_coupon"].iloc[1], abs=4 * c["fair_coupon_sd"].iloc[0])
    # l'erreur annoncee par un seul pricing est du meme ordre que la dispersion entre graines
    one = PX.price(manual(n_sims=32_000))
    assert 0.4 < one.fair_coupon_se / c["fair_coupon_sd"].iloc[1] < 2.5


# ---------------------------------------------------------------------------
# Avec les parametres de 6a et les vraies banques
# ---------------------------------------------------------------------------
@needs_params
def test_defaults_come_from_6a():
    d = PX.Deal(pool_notional=1e9, shares={"re": 0.5, "ci": 0.5}, attach=0.0, detach=0.06, group="hors_top100",
                el_year1={"re": 0.002, "ci": 0.006}, regions={"CA": 0.5, "national": 0.5}, n_sims=4000)
    res = PX.price(d)
    f = res.families.set_index("family")
    assert res.params["phi"] == PP.phi() and res.params["half_life"] == 2.0 and res.params["required_yield"] == 0.10
    assert f.loc["ci", "longrun"] == pytest.approx(PP.longrun_for("ci", "hors_top100") / 100)
    assert f.loc["re", "lgd"] == PP.lgd_for("re")
    assert f.loc["re", "rho"] == pytest.approx(0.5 * PP.rho_for("re", "pacific") + 0.5 * PP.rho_for("re"))
    assert res.params["regions"] == pytest.approx({"pacific": 0.5, "national": 0.5})
    # option Bale : correlations reglementaires ; avertissement quand elles sont plus basses que les notres
    b = PX.price(d.replace(rho_mode="basel"))
    fb = b.families.set_index("family")
    assert fb.loc["re", "rho"] == pytest.approx(0.15) and fb.loc["ci", "rho"] == pytest.approx(fb.loc["ci", "rho_basel"])
    assert 0.12 <= fb.loc["ci", "rho"] <= 0.24
    assert "basel_lower_re" in b.warning_codes and "basel_lower_ci" not in b.warning_codes
    # multiplicateur de rho, borne par rho_max
    m = PX.price(d.replace(rho_multiplier=1.5)).families.set_index("family")
    assert m.loc["ci", "rho"] == pytest.approx(1.5 * f.loc["ci", "rho"])
    assert PX.price(d.replace(rho_multiplier=10)).families["rho"].max() == PP.load_config()["rho"]["rho_max"]
    # groupe de la banque saisie a la main : change la perte de long terme
    top = PX.price(d.replace(group="top100")).families.set_index("family")
    assert top.loc["re", "longrun"] == pytest.approx(PP.longrun_for("re", "top100") / 100)


@pytest.mark.full_data
@needs_models
def test_real_bank_uses_predict_bank():
    from srt_ml import production as PR

    b = PR.predict_bank(628)
    res = PX.price(PX.Deal(cert=628, pool_notional=2e9, shares={"ci": 0.7, "re": 0.3}, attach=0.0, detach=0.08, n_sims=10_000))
    f = res.families.set_index("family")
    assert res.bank["name"] == b["name"] and res.bank["group"] == "top100"
    for k in ("ci", "re"):
        assert f.loc[k, "el_year1_model"] == pytest.approx(b["loss_by_family"][k] / 100)
        assert f.loc[k, "el_year1"] == pytest.approx(max(b["loss_by_family"][k], 0) / 100)
        assert f.loc[k, "longrun"] == pytest.approx(PP.longrun_for(k, "top100") / 100)
    assert res.params["regions"] == {"national": 1.0}            # banque du top 100 : pool national par defaut
    assert 0.10 < res.fair_coupon < 0.60 and 0 < res.tranche["mean"] < 1
    # derogation : perte saisie tres differente de celle du modele -> avertissement, et elle est utilisee
    over = PX.price(PX.Deal(cert=628, pool_notional=2e9, shares={"ci": 1.0}, attach=0.0, detach=0.08, n_sims=10_000,
                            el_year1={"ci": 0.0025}))
    assert "override_gap_ci" in over.warning_codes
    assert over.families["el_year1"].iloc[0] == 0.0025 and over.fair_coupon < res.fair_coupon
    close = PX.price(PX.Deal(cert=628, pool_notional=2e9, shares={"ci": 1.0}, attach=0.0, detach=0.08, n_sims=10_000,
                             el_year1={"ci": b["loss_by_family"]["ci"] / 100 * 1.1}))
    assert "override_gap_ci" not in close.warning_codes


@pytest.mark.full_data
@needs_models
def test_real_bank_guards():
    from srt_ml import production as PR

    t = PR.bank_table()
    risky = t[(t["group"] == "hors_top100") & t["top_decile"] & t["in_re"].fillna(False) & t["in_total"].fillna(False)]
    cert = int(risky["CERT"].iloc[0])
    res = PX.price(PX.Deal(cert=cert, pool_notional=1e8, shares={"re": 1.0}, attach=0.0, detach=0.10, n_sims=4000))
    assert "top_decile" in res.warning_codes and res.bank["group"] == "hors_top100"
    state_region = PX._state_to_region().get(res.bank["state"], "national")
    assert res.params["regions"] == {state_region: 1.0}          # hors top 100 : region du siege par defaut
    calm = t[(t["group"] == "hors_top100") & ~t["top_decile"] & ~t["top_decile_all"] & t["in_re"].fillna(False)
             & ~t["in_con"].fillna(True)]
    cert = int(calm["CERT"].iloc[0])
    res = PX.price(PX.Deal(cert=cert, pool_notional=1e8, shares={"re": 0.8, "con": 0.2}, attach=0.0, detach=0.10, n_sims=4000))
    assert "top_decile" not in res.warning_codes
    assert "family_out_of_domain_con" in res.warning_codes       # famille trop petite dans cette banque
    fixed = PX.price(PX.Deal(cert=cert, pool_notional=1e8, shares={"re": 0.8, "con": 0.2}, attach=0.0, detach=0.10,
                             n_sims=4000, el_year1={"con": 0.02}))
    assert "family_out_of_domain_con" not in fixed.warning_codes  # la saisie a la main leve l'avertissement
    with pytest.raises(KeyError):
        PX.price(PX.Deal(cert=999_999_999, pool_notional=1e8, shares={"re": 1.0}, attach=0.0, detach=0.1))


@pytest.mark.full_data
@needs_models
def test_example_deals_price():
    deals = PX.example_deals()
    assert len(deals) == 3
    for d in deals.values():
        res = PX.price(d.replace(n_sims=20_000))
        assert 0.10 < res.fair_coupon < 0.50
        assert res.bank["cert"] == d.cert and res.summary().count("\n") >= 5
        assert res.seconds < 2.0
