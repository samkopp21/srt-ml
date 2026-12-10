"""Tests de la brique 6c : decisions de Sam sur 6b (qualite du pool, critere de queue, moyenne de
long terme, amortissement, nombre de prets), rejeu des crises, price_deal, et CONTROLES DE COHERENCE
du pricer. La premiere partie ne lit aucune donnee (deals saisis a la main)."""

from __future__ import annotations

import numpy as np
import pytest

from srt_ml import pricer as PX
from srt_ml import pricer_params as PP
from srt_ml import vasicek as V
from test_pricer import EL, LGD, RHO, manual, mixed, needs_models, needs_params


# ---------------------------------------------------------------------------
# Controles de coherence (liste de la sous-etape 6c)
# ---------------------------------------------------------------------------
def test_fair_coupon_decreases_when_attachment_rises():
    s = PX.sensitivity(mixed(), "attach", [0.0, 0.01, 0.02, 0.04, 0.08])
    assert np.all(np.diff(s["fair_coupon"]) < 0)
    assert s["fair_coupon"].iloc[-1] > 0.10                      # jamais sous le rendement exige


def test_mezzanine_rises_with_rho_and_first_loss_falls():
    def curve(attach: float, detach: float) -> list:
        return [PX.price(manual(attach=attach, detach=detach, rho_override={"ci": RHO * m}), light=True) for m in (0.5, 1.0, 1.5, 2.0)]

    first, mezz = curve(0.0, 0.05), curve(0.08, 0.14)
    assert np.all(np.diff([r.fair_coupon for r in first]) < 0)   # premiere perte : « longue correlation »
    assert np.all(np.diff([r.fair_coupon for r in mezz]) > 0)    # mezzanine : l'inverse
    assert np.all(np.diff([r.pool["q99"] for r in first]) > 0)   # ... mais la queue des pertes du pool s'epaissit


@pytest.mark.parametrize("options", [{}, {"amortization": 0.2}, {"n_loans": 400}, {"copula": "student"}])
def test_contiguous_tranches_sum_to_pool_loss(options):
    """Tranches 0-3, 3-8, 8-20, 20-100 % : la somme des pertes esperees (en % du pool) = perte
    esperee du pool, trajectoire par trajectoire (memes tirages)."""
    edges = [0.0, 0.03, 0.08, 0.20, 1.0]
    total, pool = 0.0, None
    for a, d in zip(edges[:-1], edges[1:]):
        res = PX.price(mixed(attach=a, detach=d, n_sims=20_000, **options))
        total += res.tranche["mean"] * (d - a)
        pool = res.pool["mean"]
    assert total == pytest.approx(pool, rel=1e-10)


def test_one_year_no_persistence_matches_closed_form():
    res = PX.price(manual(maturity=1, phi=0.0, attach=0.0, detach=0.02, n_sims=400_000))
    exact = V.tranche_expected_loss(0.0, 0.02, EL / LGD, LGD, RHO)
    assert res.tranche["mean"] == pytest.approx(exact, rel=0.01)
    # a un an : coupon juste = (rendement exige + perte) / (1 - 0) ... = y + perte x (1 + y) / 1, verifie directement
    assert res.fair_coupon == pytest.approx(1.10 - (1.0 - res.tranche["mean"]), rel=1e-9)


def test_zero_amortization_gives_back_6b():
    """amortization = 0 : memes chiffres que le moteur de 6b, recalcule ici a la main."""
    d = mixed()
    r = PX.resolve(d)
    z, _ = PX.draw_factors(r["n_sims"], r["T"], r["phi"], "gaussian", 0.0, "year", r["seed"])
    old = np.zeros(z.shape)
    from scipy.special import ndtr
    from scipy.stats import norm
    for j in range(len(r["families"])):
        x = (norm.ppf(r["pd"][:, j])[None, :] - np.sqrt(r["rho"][j]) * z) / np.sqrt(1 - r["rho"][j])
        old += r["shares"][j] * r["lgd"][j] * ndtr(x)
    begin, end, _ = PX.tranche_notional(old, r["attach"], r["detach"])
    fair_6b = PX.fair_coupon_from_paths(begin, end[:, -1], r["required_yield"])[0]
    res = PX.price(d.replace(amortization=0.0))
    assert res.fair_coupon == pytest.approx(fair_6b, rel=1e-12)
    assert np.allclose(res.cashflows["pool_balance"], 1.0)


def test_amortization_lowers_losses_and_coupon():
    base = PX.price(manual())
    prev = base
    for a in (0.1, 0.3, 0.6):
        res = PX.price(manual(amortization=a))
        assert res.fair_coupon < prev.fair_coupon and res.pool["mean"] < prev.pool["mean"]
        assert np.all(np.diff(res.cashflows["pool_balance"]) < 0)            # l'encours baisse chaque annee
        # encours moyen proche de (1 - a)^(t - 1) : un peu au-dessus, les prets en defaut ne remboursent pas
        sched = (1 - a) ** np.arange(5)
        assert np.all(res.cashflows["pool_balance"] >= sched - 1e-12)
        assert np.allclose(res.cashflows["pool_balance"], sched, rtol=0.15)
        assert res.pool["mean"] == pytest.approx(res.pool["expected"], rel=0.05)
        prev = res
    assert PX.remaining_balance(np.array([[0.0, 0.0, 0.0]]), 0.5).tolist() == [[1.0, 0.5, 0.25]]
    assert PX.remaining_balance(np.array([[1.0, 0.0, 0.0]]), 0.5).tolist() == [[1.0, 1.0, 0.5]]


def test_many_loans_converges_to_large_pool():
    big = PX.price(mixed())
    huge = PX.price(mixed(n_loans=50_000_000))
    assert huge.fair_coupon == pytest.approx(big.fair_coupon, abs=2e-4)
    assert huge.pool["q99"] == pytest.approx(big.pool["q99"], rel=0.005)
    # peu de prets : meme perte moyenne du pool, mais plus de dispersion (chance propre a chaque pret)
    few = PX.price(mixed(n_loans=60))
    assert few.pool["mean"] == pytest.approx(big.pool["mean"], rel=0.02)
    assert few.pool["std"] > 1.05 * big.pool["std"]
    assert list(few.families["n_loans"]) == [30, 18, 12] and few.params["n_loans"] == 60
    assert np.isnan(big.families["n_loans"]).all() and big.params["n_loans"] is None
    again = PX.price(mixed(n_loans=60))
    assert again.fair_coupon == few.fair_coupon                  # meme graine = meme resultat


@pytest.mark.parametrize("options", [{}, {"amortization": 0.3}, {"n_loans": 50}, {"copula": "student", "student_df": 3},
                                     {"el_multiplier": 6.0, "rho_multiplier": 1.0}])
def test_no_negative_notional(options):
    d = mixed(n_sims=20_000, detach=0.03, **options)
    r = PX.resolve(d)
    student = r["copula"] == "student"
    z, w = PX.draw_factors(r["n_sims"], r["T"], r["phi"], r["copula"], r["student_df"] if student else 0.0, "year", r["seed"])
    annual, balance = PX.pool_paths(r["pd"], r["lgd"], r["rho"], r["shares"], z, w, r["student_df"],
                                    amortization=r["amortization"], n_loans=r["n_loans"], rng=np.random.default_rng(1))
    begin, end, cum = PX.tranche_notional(annual, r["attach"], r["detach"])
    assert annual.min() >= 0 and balance.min() >= 0 and balance.max() <= 1 + 1e-12
    assert begin.min() >= 0 and end.min() >= 0 and begin.max() <= 1 and np.all(np.diff(end, axis=1) <= 1e-15)
    res = PX.price(d)
    c = res.cashflows
    assert (c[["notional_begin", "coupon", "redemption", "pool_balance", "tranche_loss"]].to_numpy() >= 0).all()
    assert res.tranche_by_year[["mean", "p50", "p99"]].to_numpy().min() >= 0
    assert np.all(np.diff(res.tranche_by_year["mean"]) >= 0)     # la perte cumulee ne recule jamais


# ---------------------------------------------------------------------------
# Decision c : critere de queue
# ---------------------------------------------------------------------------
def test_tail_coupon_puts_irr_p5_at_the_floor():
    for floor in (0.0, 0.05, -0.10):
        base = PX.price(manual(irr_floor=floor, detach=0.12))
        at = PX.price(manual(irr_floor=floor, detach=0.12, coupon=base.tail_coupon))
        below = PX.price(manual(irr_floor=floor, detach=0.12, coupon=base.tail_coupon - 0.002))
        assert at.irr["p5"] >= floor - 1e-6 and at.go_tail is True
        assert below.irr["p5"] < floor and below.go_tail is False
        assert at.irr["p5"] == pytest.approx(floor, abs=2e-3)    # c'est bien le coupon MINIMAL
    hi = PX.price(manual(irr_floor=0.05, detach=0.12)).tail_coupon
    assert hi > PX.price(manual(irr_floor=0.0, detach=0.12)).tail_coupon     # plancher plus haut = coupon plus haut


def test_verdict_needs_both_criteria_when_tail_enabled():
    d = manual(detach=0.12, tail_enabled=True)
    base = PX.price(d)
    assert base.verdict == "Fair coupon only" and base.go is None and base.go_fair is None
    assert base.min_coupon == max(base.fair_coupon, base.tail_coupon) and base.irr_floor == 0.0
    lo, hi = sorted([base.fair_coupon, base.tail_coupon])
    mid = PX.price(d.replace(coupon=0.5 * (lo + hi)))            # un seul des deux criteres est satisfait
    assert mid.go is False and mid.verdict == "NO-GO" and (mid.go_fair != mid.go_tail)
    ok = PX.price(d.replace(coupon=hi + 0.001))
    assert ok.go is True and ok.verdict == "GO" and ok.go_fair and ok.go_tail
    off = PX.price(d.replace(coupon=base.fair_coupon + 0.0001, irr_floor=-1.0))   # critere de queue desactive
    assert off.tail_coupon == base.tail_coupon and off.irr_floor == 0.0 and off.go is True
    assert off.min_coupon == off.fair_coupon and not off.tail_enabled
    assert "critere de queue (actif)" in ok.summary() and "informatif, desactive" in off.summary()


def test_tail_is_optional_by_default_but_coupon_remains_informative():
    d = manual(detach=0.12)
    base = PX.price_deal(d, sensitivities=False, replays=False)
    assert d.tail_enabled is False and base.tail_enabled is False
    assert base.params["tail_enabled"] is False and base.irr_floor == 0.0
    assert np.isfinite(base.tail_coupon) and base.tail_coupon > base.fair_coupon
    assert base.min_coupon == base.fair_coupon
    assert base.verdict == "Fair coupon only" and base.margin_bp is None
    coupon = (base.fair_coupon + base.tail_coupon) / 2
    off = PX.price(d.replace(coupon=coupon))
    on = PX.price(d.replace(coupon=coupon, tail_enabled=True))
    assert off.go_fair is True and off.go_tail is False and off.verdict == "GO"
    assert on.verdict == "NO-GO" and on.margin_bp == off.margin_bp
    assert on.tail_coupon == off.tail_coupon and on.fair_coupon == off.fair_coupon
    assert on.min_coupon == max(on.fair_coupon, on.tail_coupon)


# ---------------------------------------------------------------------------
# Decisions a, b, d (avec les parametres de 6a)
# ---------------------------------------------------------------------------
def segment(**changes) -> PX.Deal:
    """Banque saisie a la main, mais pertes de long terme, LGD, rho et phi lus dans les fichiers de 6a."""
    base = dict(pool_notional=1e9, shares={"re": 0.5, "ci": 0.5}, attach=0.0, detach=0.06, group="hors_top100",
                el_year1={"re": 0.002, "ci": 0.006}, regions={"pacific": 1.0}, n_sims=20_000, maturity=5)
    base.update(changes)
    return PX.Deal(**base)


@needs_params
def test_pool_quality_scales_segment_losses_only():
    base, half = PX.price(segment()), PX.price(segment(pool_quality=0.5))
    f0, f1 = base.families.set_index("family"), half.families.set_index("family")
    assert f1.loc["ci", "longrun"] == pytest.approx(0.5 * f0.loc["ci", "longrun"])
    assert f1.loc["ci", "el_year1"] == f0.loc["ci", "el_year1"]  # perte SAISIE : pas multipliee
    assert half.fair_coupon < base.fair_coupon and half.params["pool_quality"] == 0.5
    fixed = PX.price(segment(pool_quality=0.5, longrun={"re": 0.003, "ci": 0.008}))
    assert fixed.families.set_index("family").loc["ci", "longrun"] == 0.008  # long terme SAISI : pas multiplie


@needs_params
def test_longrun_mode_recent():
    full, recent = PX.price(segment()), PX.price(segment(longrun_mode="recent"))
    f = recent.families.set_index("family")
    for k in ("re", "ci"):
        assert f.loc[k, "longrun"] == pytest.approx(PP.longrun_for(k, "hors_top100", column="mean_recent") / 100)
    assert full.params["longrun_mode"] == "full" and recent.params["longrun_mode"] == "recent"
    assert recent.fair_coupon != full.fair_coupon


@needs_params
def test_basel_option_is_a_comparison_not_a_cautious_scenario():
    b = PX.price(segment(rho_mode="basel"))
    assert b.params["rho_mode_label"] == "rho de Bale (comparaison)"
    assert PX.price(segment()).params["rho_mode_label"] == "rho estime"
    assert any("comparaison" in w for w in b.warnings) and not any("prudent" in w for w in b.warnings)
    assert "small_pool" in PX.price(segment(pool_notional=1e8)).warning_codes
    assert "small_pool" not in PX.price(segment(pool_notional=1e8, n_loans=500)).warning_codes


# ---------------------------------------------------------------------------
# Rejeu des crises
# ---------------------------------------------------------------------------
@needs_params
def test_crisis_multiples_come_from_the_panel():
    a = PP.load("annual")
    years, m = PX.crisis_multiples("gfc", ["re", "ci"], "top100", {"pacific": 1.0})
    assert years == [2007, 2008, 2009, 2010, 2011] and m.shape == (5, 2)
    s = a[(a["scope"] == "top100") & (a["region"] == "national") & (a["family"] == "re")].set_index("year")["rate"]
    assert m[2, 0] == pytest.approx(s[2009] / s.mean())          # top 100 : serie nationale, regions ignorees
    assert m[:, 0].max() > 3                                     # immobilier en 2009-2010 : plus de 3 fois la moyenne
    # hors top 100 : series regionales, ponderees par les regions du pool
    _, mr = PX.crisis_multiples("gfc", ["re"], "hors_top100", {"pacific": 0.5, "national": 0.5})
    sp = a[(a["scope"] == "hors_top100") & (a["region"] == "pacific") & (a["family"] == "re")].set_index("year")["rate"]
    sn = a[(a["scope"] == "hors_top100") & (a["region"] == "national") & (a["family"] == "re")].set_index("year")["rate"]
    assert mr[2, 0] == pytest.approx(0.5 * s_ratio(sp, 2009) + 0.5 * s_ratio(sn, 2009))
    # depart un an avant le pic
    yl, ml = PX.crisis_multiples("gfc", ["re"], "top100", {"national": 1.0}, lead=True)
    peak = int(s.loc[2007:2011].idxmax())
    assert yl[0] == peak - 1 and yl[-1] == 2011 and ml.min() >= 0
    assert set(PX.crises()) == {"snl", "gfc", "covid"}


def s_ratio(s, year: int) -> float:
    return max(float(s[year] / s.mean()), 0.0)


@needs_params
def test_replay_gfc_is_worse_than_monte_carlo_mean():
    d = segment(coupon=0.14)
    res = PX.price(d)
    rp = PX.replay_crises(d, res)
    assert len(rp) == 6 and set(rp["scenario"]) == {"snl", "gfc", "covid"} and rp["lead"].sum() == 3
    g = rp[(rp["scenario"] == "gfc") & ~rp["lead"]].iloc[0]
    assert g["tranche_loss"] > res.tranche["mean"] and g["vs_mc_mean"] > 1 and g["mc_percentile"] > 0.5
    assert g["irr"] < res.irr["mean"] and g["coupon"] == 0.14
    assert rp["tranche_loss"].between(0, 1).all() and (rp["pool_loss"] >= 0).all()
    for r in rp.itertuples():
        assert len(r.years) == 5 and len(r.tranche_cum_by_year) == 5 and len(r.pool_loss_by_year) == 5
        assert np.all(np.diff(r.tranche_cum_by_year) >= 0) and r.tranche_cum_by_year[-1] == pytest.approx(r.tranche_loss)
        assert sum(r.pool_loss_by_year) == pytest.approx(r.pool_loss)
    c = rp[(rp["scenario"] == "covid") & ~rp["lead"]].iloc[0]
    assert c["years"] == [2020, 2021, 2022, None, None]          # crise de 3 ans : ensuite retour a la moyenne
    assert c["multiples"][3] == pytest.approx(1.0) and c["multiples"][4] == pytest.approx(1.0)
    # perte du pool du rejeu = somme des (base de l'annee x multiple), sans amortissement ; par defaut la
    # base part de la prevision de la banque (rejeu par banque, 10/12/2026)
    assert g["base"] == "bank" and d.replay_base == "bank"
    assert g["pool_loss"] == pytest.approx(float(np.dot(g["base_by_year"], g["multiples"])))
    # ancien rejeu de 6c (replay_base="segment") : base = perte de long terme du pool
    old = PX.replay_crises(d, res, base="segment")
    go = old[(old["scenario"] == "gfc") & ~old["lead"]].iloc[0]
    lr = float(res.families["share"] @ res.families["longrun"])
    assert go["pool_loss"] == pytest.approx(lr * sum(go["multiples"])) and go["relative_risk"] == 1.0
    assert go["base"] == "segment" and go["tranche_loss"] > res.tranche["mean"]
    # pool de meilleure qualite ou amorti : le rejeu coute moins
    better = PX.replay_crises(d.replace(pool_quality=0.5))
    amort = PX.replay_crises(d.replace(amortization=0.3))
    assert (better["pool_loss"].to_numpy() < rp["pool_loss"].to_numpy()).all()
    assert (amort["pool_loss"].to_numpy() < rp["pool_loss"].to_numpy()).all()


@needs_params
def test_replay_compares_the_bank_to_its_peers():
    """Rejeu par banque (decisions Sam du 10/12/2026) : multiples de crise x perte de long terme du pool
    x risque relatif de la banque face a ses PAIRS D'AUJOURD'HUI (prevision / prevision moyenne du
    segment au meme trimestre, comme l'hybride), ecart qui s'estompe avec la demi-vie du Monte Carlo ;
    une banque moyenne (facteur 1) rejoue la crise telle quelle ; replay_base="segment" = ancien rejeu."""
    d = segment(coupon=0.14)
    res = PX.price(d)
    rp = PX.replay_crises(d, res, lead=(False,)).set_index("scenario")
    fam = res.families
    peers = PX.peer_forecasts("hors_top100")
    lo, hi = PX.replay_factor_bounds()
    assert (lo, hi) == (0.25, 3.0)                                           # config/pricer.yaml
    raw = np.array([d.el_year1[f] / peers[f] for f in fam["family"]])
    k = np.clip(raw, lo, hi)                                                 # facteur par famille, borne
    lr = fam["longrun"].to_numpy()
    shares = fam["share"].to_numpy()
    g = rp.loc["gfc"]
    assert g["relative_risk_by_family"] == pytest.approx(dict(zip(fam["family"], k)))
    assert g["relative_risk_unbounded_by_family"] == pytest.approx(dict(zip(fam["family"], raw)))
    assert g["peer_forecast"] == pytest.approx({f: peers[f] for f in fam["family"]})
    assert g["relative_risk"] == pytest.approx(float(shares @ (k * lr)) / float(shares @ lr))
    # base de l'annee 1 = long terme x facteur ; ensuite l'ecart au facteur 1 s'estompe (demi-vie 2 ans)
    half = res.params["half_life"]
    expected = [float(shares @ (lr * (1 + (k - 1) * 0.5 ** (t / half)))) for t in range(d.maturity)]
    assert g["base_by_year"] == pytest.approx(expected)
    # banque moyenne (prevision = celle de ses pairs) : facteur 1, la crise telle quelle = ancien rejeu
    neutral = d.replace(el_year1={f: peers[f] for f in d.el_year1})
    same = PX.replay_crises(neutral, lead=(False,))
    seg = PX.replay_crises(neutral, lead=(False,), base="segment")
    assert same["relative_risk"].to_numpy() == pytest.approx(1.0)
    assert same["tranche_loss"].to_numpy() == pytest.approx(seg["tranche_loss"].to_numpy())
    assert same["pool_loss"].to_numpy() == pytest.approx(seg["pool_loss"].to_numpy())
    # banque deux fois plus risquee : facteur double (dans les bornes), rejeu plus lourd ; l'ancien rejeu ne voit rien
    risky = d.replace(el_year1={f: 2 * v for f, v in d.el_year1.items()})
    hard = PX.replay_crises(risky, lead=(False,)).set_index("scenario")
    k2 = np.clip(2 * raw, lo, hi)
    assert hard.loc["gfc", "relative_risk"] == pytest.approx(float(shares @ (k2 * lr)) / float(shares @ lr))
    assert hard.loc["gfc", "relative_risk"] > g["relative_risk"]
    assert (hard["pool_loss"] > rp["pool_loss"]).all() and (hard["tranche_loss"] >= rp["tranche_loss"]).all()
    assert PX.replay_crises(risky, base="segment")["pool_loss"].to_numpy() == pytest.approx(
        PX.replay_crises(d, base="segment")["pool_loss"].to_numpy())
    # le facteur ne depend pas de la qualite du pool (elle est deja dans le long terme du pool)
    better = PX.replay_crises(d.replace(pool_quality=0.5), lead=(False,)).iloc[0]
    assert better["relative_risk_unbounded_by_family"]["re"] == pytest.approx(d.el_year1["re"] / (0.5 * peers["re"]))
    assert better["relative_risk_by_family"]["re"] == pytest.approx(min(d.el_year1["re"] / (0.5 * peers["re"]), hi))
    # bornes : une banque tres risquee plafonne a 3, une banque sans pertes garde un quart de la crise
    extreme = PX.replay_crises(d.replace(el_year1={"re": 100 * peers["re"], "ci": 0.0}), lead=(False,)).iloc[0]
    assert extreme["relative_risk_by_family"] == pytest.approx({"re": hi, "ci": lo})
    assert extreme["relative_risk_unbounded_by_family"] == pytest.approx({"re": 100.0, "ci": 0.0})
    # demi-vie infinie : facteur constant sur toute la duree
    const = PX.replay_crises(d.replace(half_life=float("inf")), lead=(False,)).iloc[0]
    assert const["base_by_year"] == pytest.approx([float(shares @ (k * lr))] * d.maturity)
    # option sur le deal, transmise par price_deal ; valeur inconnue refusee
    assert set(PX.price_deal(d.replace(replay_base="segment"), sensitivities=False).replays["base"]) == {"segment"}
    with pytest.raises(ValueError):
        PX.price(d.replace(replay_base="region"))
    with pytest.raises(ValueError):
        PX.replay_crises(d, res, base="region")


@pytest.mark.full_data
def test_peer_forecasts_are_the_segment_average_of_today():
    """Prevision des pairs = moyenne, ponderee par les encours de la famille, des previsions retenues des
    banques commerciales du groupe dans le domaine, au dernier trimestre : la banque moyenne a un facteur 1."""
    import pandas as pd
    from srt_ml.config import ROOT
    path = ROOT / "data" / "dashboard" / "banks_latest.parquet"
    if not path.exists():
        pytest.skip("data/dashboard absent")
    b = pd.read_parquet(path)
    b = b[(b["REPDTE"] == b["REPDTE"].max()) & b["commercial"].fillna(False)]
    for group in PX.GROUPS:
        peers = PX.peer_forecasts(group)
        for f in PX.FAMILIES:
            x = b[(b["group"] == group) & b[f"in_{f}"].fillna(False) & b[f"loss_{f}"].notna()]
            w = x["LNLSGR"] * x[f"share_{f}"]
            factor = x[f"loss_{f}"] / 100 / peers[f]
            assert float((factor * w).sum() / w.sum()) == pytest.approx(1.0, abs=0.01), (group, f)


# ---------------------------------------------------------------------------
# price_deal : la fonction unique du dashboard
# ---------------------------------------------------------------------------
@needs_params
def test_price_deal_returns_everything():
    d = segment(coupon=0.16, pool_quality=0.8)
    res = PX.price_deal(d)
    assert isinstance(res, PX.PricingResult) and res.verdict in ("GO", "NO-GO")
    assert res.fair_coupon == PX.price(d).fair_coupon            # memes chiffres que price
    assert set(res.sensitivities) == set(PX.STANDARD_SENSITIVITIES)
    for what, tab in res.sensitivities.items():
        assert len(tab) == len(PX.STANDARD_SENSITIVITIES[what]) and tab["fair_coupon"].notna().all()
    assert np.all(np.diff(res.sensitivities["pool_quality"]["fair_coupon"]) > 0)
    assert len(res.replays) == 6 and res.tranche_by_year is not None and res.paths is not None
    assert res.tail_coupon is not None and res.min_coupon >= res.fair_coupon
    assert "rejeu des crises" in res.summary()
    quick = PX.price_deal(d, sensitivities=False, replays=False)
    assert quick.sensitivities is None and quick.replays is None


@pytest.mark.full_data
@needs_models
def test_example_deals_with_6c_options():
    deals = PX.example_deals()
    j = deals["jpm_ci"].replace(n_sims=20_000)
    coupons = [PX.price(j.replace(pool_quality=q), light=True).fair_coupon for q in (1.0, 0.5, 0.33)]
    assert coupons[0] > coupons[1] > coupons[2] > 0.10           # qualite du pool : le coupon juste baisse
    model = PX.price(j.replace(pool_quality=0.5)).families
    assert model["el_year1"].iloc[0] == pytest.approx(0.5 * max(model["el_year1_model"].iloc[0], 0.0))
    res = PX.price_deal(deals["valley_cre"].replace(n_sims=20_000))
    g = res.replays[(res.replays["scenario"] == "gfc") & ~res.replays["lead"]].iloc[0]
    assert g["tranche_loss"] > res.tranche["mean"] and g["segment"] == "top 100, national"
    assert res.go is False
