"""Tests de la brique 6a sur les vraies donnees : pertes de long terme et rho
(src/srt_ml/pricer_params.py). Sautes tant que `uv run python -m srt_ml.pricer_params build`
n'a pas ete lance."""

import numpy as np
import pytest

from srt_ml import pricer_params as PP

needs_files = pytest.mark.skipif(
    not all(p.exists() for p in (PP.ANNUAL_FILE, PP.LONGRUN_FILE, PP.RHO_FILE, PP.RETAINED_FILE, PP.FACTOR_FILE)),
    reason="lancer uv run python -m srt_ml.pricer_params build")


def test_config_lgd_and_bounds():
    cfg = PP.load_config()
    for f in PP.FAMILIES:
        assert 0.0 < PP.lgd_for(f) <= 1.0
    for f in cfg["lgd_subtypes"]:
        assert 0.0 < PP.lgd_for(f) <= 1.0
    assert 0.0 < cfg["rho"]["rho_min"] < cfg["rho"]["rho_max"] < 1.0
    assert cfg["longrun"]["first_year"] == 1985 and set(cfg["basel"]) == set(PP.FAMILIES)


@needs_files
def test_annual_rates_structure_and_additivity():
    a = PP.load("annual")
    cfg = PP.load_config()["longrun"]
    assert not a.duplicated(["year", "scope", "region", "family"]).any()
    assert a["year"].min() == cfg["first_year"] and a["year"].max() == cfg["last_year"]
    main = a[a["family"].isin(PP.SERIES)]
    assert (main.groupby(["scope", "region", "family"])["year"].nunique() == 41).all()
    assert set(main[main["scope"] == "top100"]["region"]) == {PP.NATIONAL}
    assert set(main[main["scope"] == "hors_top100"]["region"]) == {PP.NATIONAL, *PP.regions()}
    nat = a[a["region"] == PP.NATIONAL].pivot_table(index=["year", "family"], columns="scope", values="nco")
    assert np.allclose(nat["toutes"], nat["top100"] + nat["hors_top100"], rtol=1e-9)      # groupes additifs
    reg = a[(a["scope"] == "toutes") & (a["region"] != PP.NATIONAL)].groupby(["year", "family"])["loans"].sum()
    tot = a[(a["scope"] == "toutes") & (a["region"] == PP.NATIONAL)].set_index(["year", "family"])["loans"]
    share = (reg / tot.reindex(reg.index))
    assert share.min() > 0.97 and share.max() <= 1.0 + 1e-9      # regions = national moins les territoires
    # les 4 familles reconstruisent le total (a « autres » negatifs pres)
    fam = a[(a["scope"] == "toutes") & (a["region"] == PP.NATIONAL) & a["family"].isin(PP.FAMILIES)]
    total = a[(a["scope"] == "toutes") & (a["region"] == PP.NATIONAL) & (a["family"] == PP.TOTAL)].set_index("year")["nco"]
    assert np.allclose(fam.groupby("year")["nco"].sum(), total, rtol=0.02)


@needs_files
def test_annual_rates_reproduce_known_history():
    a = PP.load("annual")
    s = a[(a["region"] == PP.NATIONAL) & (a["family"] == PP.TOTAL)].pivot(index="year", columns="scope", values="rate")
    assert 2.3 < s.loc[2009, "toutes"] < 3.0 and 2.3 < s.loc[2010, "toutes"] < 3.0   # pic de la crise financiere (Fed : ~2,5-2,7 %)
    assert s["toutes"].idxmax() in (2009, 2010)
    assert s.loc[2006, "toutes"] < 0.6 and s.loc[2021, "toutes"] < 0.5
    re = a[(a["scope"] == "hors_top100") & (a["family"] == "re")].pivot(index="year", columns="region", values="rate")
    assert re.loc[2009, "pacific"] > re.loc[2009, "west_north_central"]           # Californie plus touchee en 2009
    assert re.loc[1991, "new_england"] > 2 * re.loc[1991, PP.NATIONAL]            # crise de Nouvelle-Angleterre
    # taux de defaut implicite = taux de pertes / LGD
    x = a[(a["family"] == "ci")].iloc[0]
    assert x["dr"] == pytest.approx(x["rate"] / 100 / PP.lgd_for("ci"))


@needs_files
def test_longrun_table():
    lr = PP.load("longrun")
    nat = lr[lr["region"] == PP.NATIONAL]
    for scope in PP.SCOPES:
        assert set(PP.SERIES) <= set(nat[nat["scope"] == scope]["family"])
    main = lr[lr["family"].isin(PP.SERIES)]
    assert (main["n_years"] == 41).all()
    assert ((main["mean"] > 0) & (main["mean"] < 6)).all() and (main["max"] >= main["mean"]).all()
    assert (main["min"] <= main["median"]).all()
    assert 0.4 < PP.longrun_for("total", "hors_top100") < 0.8 < PP.longrun_for("total", "top100") < 1.2
    assert PP.longrun_for("con", "toutes") > PP.longrun_for("ci", "toutes") > PP.longrun_for("re", "toutes")
    assert PP.longrun_for("re", "hors_top100", "pacific") > 0
    # total = moyenne des familles ponderee par les encours : forcement entre la plus basse et la plus haute
    for scope in PP.SCOPES:
        fam = [PP.longrun_for(f, scope) for f in PP.FAMILIES]
        assert min(fam) < PP.longrun_for("total", scope) < max(fam)
    with pytest.raises(KeyError):
        PP.longrun_for("re", "top100", "pacific")


@needs_files
def test_rho_estimates():
    rho = PP.load("rho")
    cfg = PP.load_config()["rho"]
    assert len(rho) == 105 and (rho["n_years"] == 41).all()
    for c in ("rho_probit", "rho_mle", "rho_direct", "rho_ar1", "rho_adj"):
        assert ((rho[c] > 0) & (rho[c] < 0.6)).all(), c
    assert np.allclose(rho["rho_mle"], rho["rho_probit"] * 0 + rho["rho_mle"])   # pas de valeur manquante
    v = rho["rho_probit"] / (1 - rho["rho_probit"]) * 40 / 41                    # variance divisee par n
    assert np.allclose(rho["rho_mle"], v / (1 + v), atol=2e-4)                   # maximum de vraisemblance = moments
    assert (rho["rho_ar1"] < rho["rho_probit"]).all()                            # pertes persistantes
    assert (rho["rho_adj"] >= rho["rho_probit"] - 1e-12).all()
    assert (rho["autocorr"] > 0.3).all() and (rho["se_boot"] > 0).all()
    assert (rho["n_floored"] <= 12).all()
    reg = rho[rho["region"] != PP.NATIONAL]
    assert reg["rho_shrunk"].notna().all() and ((reg["weight"] >= 0) & (reg["weight"] <= 1)).all()
    lo = np.minimum(reg["rho_probit"], reg["target"]) - 1e-12
    hi = np.maximum(reg["rho_probit"], reg["target"]) + 1e-12
    assert ((reg["rho_shrunk"] >= lo) & (reg["rho_shrunk"] <= hi)).all()         # entre le brut et la cible
    # les deux cibles du retrecissement sont calculees ; la colonne sans suffixe = celle de la configuration
    nat = rho[rho["region"] == PP.NATIONAL].set_index(["scope", "family"])["rho_probit"]
    assert np.allclose(reg["target_national"], [nat[(s, f)] for s, f in zip(reg["scope"], reg["family"])])
    mean = reg.groupby(["scope", "family"])["rho_probit"].transform("mean")
    assert np.allclose(reg["target_regional_mean"], mean)
    assert cfg["shrink_target"] == "regional_mean"                               # decision du 15/11
    assert np.allclose(reg["target"], reg["target_regional_mean"])
    assert np.allclose(reg["rho_shrunk"], reg["rho_shrunk_regional_mean"])
    # la moyenne des regions est au-dessus du national (diversification) pour les 4 familles hors top 100
    h = reg[(reg["scope"] == "hors_top100") & reg["family"].isin(PP.FAMILIES)]
    assert (h["target_regional_mean"] > h["target_national"]).all()


@needs_files
def test_factor_phi():
    fac = PP.factor()
    cfg = PP.load_config()
    assert cfg["factor"]["phi_min"] <= PP.phi() <= cfg["factor"]["phi_max"]
    assert 0.6 < PP.phi() < 0.95                                                 # pertes annuelles tres persistantes
    assert set(fac["phi_by_family"]) == set(PP.FAMILIES)
    assert min(fac["phi_by_family"].values()) <= PP.phi() <= max(fac["phi_by_family"].values())
    assert sum(fac["weights"].values()) == pytest.approx(1.0)
    assert fac["phi_kendall"] >= fac["phi"]


@needs_files
def test_retained_rho():
    ret = PP.load("retained")
    cfg = PP.load_config()["rho"]
    assert len(ret) == 50 and not ret.duplicated(["region", "family"]).any()
    assert ((ret["rho"] >= cfg["rho_min"]) & (ret["rho"] <= cfg["rho_max"])).all()
    nat = ret[ret["region"] == PP.NATIONAL]
    assert (nat["ratio"] == 1.0).all() and np.allclose(nat["rho"], nat["rho_family"])
    assert ((ret["ratio"] > 0.5) & (ret["ratio"] < 2.5)).all()
    # decision du 15/11 : rapport retenu = retrecissement vers la moyenne des regions ; l'ancien est garde
    assert np.allclose(ret["ratio"], ret["ratio_regional_mean"])
    reg = ret[ret["region"] != PP.NATIONAL]
    assert reg["ratio_regional_mean"].mean() > reg["ratio_national"].mean() > 1.0
    assert ((reg["rho_national"] >= cfg["rho_min"]) & (reg["rho_national"] <= cfg["rho_max"])).all()
    # un seul rapport par region, le meme pour toutes les familles
    assert (ret.groupby("region")["ratio"].nunique() == 1).all()
    # ordre des familles : immobilier > entreprises > consommation, comme dans Bale (0,15 / 0,12-0,24 / 0,03-0,16)
    assert PP.rho_for("re") > PP.rho_for("ci") > PP.rho_for("con")
    assert PP.rho_for("re", "pacific") == pytest.approx(
        np.clip(PP.rho_for("re") * float(ret[ret["region"] == "pacific"]["ratio"].iloc[0]), cfg["rho_min"], cfg["rho_max"]))
    w = PP.family_weights(PP.load("annual"), cfg["region_scope"])
    assert w.sum() == pytest.approx(1.0) and w["re"] > 0.5


def test_estimate_all_on_synthetic_panel():
    """Petit panel simule (national + 2 regions, 41 ans) : la chaine estimate_all -> retained tourne
    et retrouve l'ordre des rho."""
    import pandas as pd

    from srt_ml import vasicek as V

    rng = np.random.default_rng(0)
    true = {PP.NATIONAL: 0.08, "pacific": 0.25, "mountain": 0.08}
    rows = []
    for scope in ("toutes", "hors_top100"):
        for region, rho in true.items():
            for fam in PP.SERIES:
                dr = V.conditional_default_rate(rng.standard_normal(41), 0.02, rho)
                rows += [{"year": 1985 + i, "scope": scope, "region": region, "family": fam, "dr": d,
                          "loans": 100.0, "nco": d * 40.0, "rate": d * 40.0} for i, d in enumerate(dr)]
    out = PP.estimate_all(pd.DataFrame(rows))
    assert len(out) == 2 * 3 * 5
    reg = out[(out["scope"] == "hors_top100") & (out["region"] != PP.NATIONAL)]
    assert reg.groupby("region")["rho_probit"].mean()["pacific"] > reg.groupby("region")["rho_probit"].mean()["mountain"]
    assert reg["rho_shrunk"].notna().all()
