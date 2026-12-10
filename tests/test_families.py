"""Tests de la brique 5d (src/srt_ml/families.py et la partie 5d de production.py) : hybride sans
fuite, modeles par famille sur panel tronque, coherence familles / total, predict_bank.
Necessitent data/processed/panel.parquet ; les tests « fichier » sont sautes tant que les commandes
`srt_ml.families ...` et `srt_ml.production train` n'ont pas ete lancees."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml import models as M
from srt_ml import panel as P
from srt_ml import production as PROD
from srt_ml import robustness as R

needs_panel = pytest.mark.skipif(not P.OUT_FILE.exists(),
                                 reason="panel.parquet absent : uv run python -m srt_ml.panel build")
needs_hybrid = pytest.mark.skipif(
    not (FA.fc_file("total").exists() and R.AR_PANEL_FILE.exists() and E.FOLDS_FILE.exists()),
    reason="lancer srt_ml.robustness ar puis srt_ml.families hybrid")
needs_families = pytest.mark.skipif(
    not (all(FA.fc_file(f).exists() for f in FA.FAMILIES) and FA.fc_file("total").exists()),
    reason="lancer srt_ml.families run / ar / hybrid")
needs_production = pytest.mark.skipif(
    not all((PROD.MODEL_DIR / f"{n}.txt").exists() for n in PROD.MODEL_NAMES.values())
    or not (PROD.MODEL_DIR / PROD.HYBRID_FILE).exists(), reason="lancer srt_ml.production train")
D = pd.Timestamp("2010-03-31")


# ---------------------------------------------------------------- 1. hybride
def _toy():
    """Un trimestre, 5 banques : 1 et 2 dans le top 100, 3 et 4 hors top 100, 5 = caisse d'epargne
    hors top 100 (absente des encours des banques commerciales)."""
    fc = pd.DataFrame({"CERT": [1, 2, 3, 4, 5], "REPDTE": D, "test_year": 2010, "model": "lgbm",
                       "forecast": [1.0, 3.0, 2.0, 4.0, 6.0], "realized": 0.0})
    frame = pd.DataFrame({"CERT": [1, 2, 3, 4], "REPDTE": D, "group": ["top100", "top100", "hors_top100", "hors_top100"],
                          "loans_total": [300.0, 100.0, 10.0, 30.0]})
    groups = pd.DataFrame({"CERT": [1, 2, 3, 4, 5], "REPDTE": D,
                           "group": ["top100", "top100", "hors_top100", "hors_top100", "hors_top100"]})
    level = pd.DataFrame({"group": ["top100", "hors_top100"], "REPDTE": D, "test_year": 2010, "forecast": [3.0, 1.75]})
    return fc, frame, groups, level


def test_hybrid_by_hand():
    """Agregat lgbm : top 100 (1x300 + 3x100) / 400 = 1,5 ; hors top 100 (2x10 + 4x30) / 40 = 3,5.
    Niveaux AR 3,0 et 1,75 -> facteurs 2 et 0,5. Le risque relatif de chaque banque est conserve,
    l'agregat de l'hybride retombe sur le niveau AR, la caisse d'epargne recoit le facteur de son groupe."""
    fc, frame, groups, level = _toy()
    fac = FA.group_factors(fc, level, frame).set_index("group")
    assert fac["aggregate"].to_dict() == {"top100": 1.5, "hors_top100": 3.5}
    assert fac["factor"].to_dict() == {"top100": 2.0, "hors_top100": 0.5} and fac["defined"].all()
    h = FA.make_hybrid(fc, level, frame, groups).set_index("CERT")
    assert h["forecast"].to_dict() == {1: 2.0, 2: 6.0, 3: 1.0, 4: 2.0, 5: 3.0}
    assert (h["forecast"] / h["base"]).groupby(h["group"]).nunique().eq(1).all()       # un seul facteur par groupe
    agg = E.dollar_series(h.reset_index().assign(model="h")[E.FORECAST_COLUMNS], frame.assign(target_avg_loans=1.0))
    assert agg.set_index("group")["forecast"].to_dict() == pytest.approx({"top100": 3.0, "hors_top100": 1.75, "toutes": 3.0 * 400 / 440 + 1.75 * 40 / 440})
    small = FA.make_hybrid(fc, level, frame, groups, apply_to=("hors_top100",)).set_index("CERT")
    assert small["forecast"].to_dict() == {1: 1.0, 2: 3.0, 3: 1.0, 4: 2.0, 5: 3.0}     # top 100 : lgbm inchange


def test_hybrid_ignores_levels_from_other_folds_and_degenerate_cases():
    """Le niveau AR n'est pris que s'il vient du MEME pli (test_year) ; sans niveau, ou si l'agregat
    lgbm est negatif, le facteur vaut 1 ; un niveau AR negatif est ramene a 0."""
    fc, frame, groups, level = _toy()
    other_fold = level.assign(test_year=2011)
    h = FA.make_hybrid(fc, other_fold, frame, groups)
    assert np.array_equal(h["forecast"], fc["forecast"]) and (h["factor"] == 1.0).all()
    assert not FA.group_factors(fc, other_fold, frame)["defined"].any()
    neg = fc.assign(forecast=[-1.0, -3.0, 2.0, 4.0, 6.0])
    fac = FA.group_factors(neg, level, frame).set_index("group")
    assert fac.loc["top100", "factor"] == 1.0 and not fac.loc["top100", "defined"]
    low = FA.group_factors(fc, level.assign(forecast=[-0.5, 1.75]), frame).set_index("group")
    assert low.loc["top100", "level"] == 0.0 and low.loc["top100", "factor"] == 0.0


@needs_hybrid
def test_hybrid_without_leak_on_real_folds():
    """Hybride SANS FUITE : (1) pour chaque pli, le niveau AR panel et les previsions lgbm ont la
    meme date limite d'entrainement (31 mars Y-1) ; (2) l'hybride du pli 2009 recalcule avec les
    SEULES lignes du pli 2009 (lgbm et AR) redonne le fichier ; (3) si l'on change les previsions
    lgbm et les niveaux AR de tous les AUTRES plis, l'hybride du pli 2009 ne bouge pas."""
    ar = pd.read_parquet(R.AR_PANEL_FILE)
    ar = ar[ar["model"] == "ar_panel"]
    folds = E.load_folds()
    lim = folds[folds["model"] == "lgbm"].set_index("test_year")["train_limit"]
    ar_lim = ar.groupby("test_year")["train_limit"].agg(["min", "max"])
    assert (ar_lim["min"] == ar_lim["max"]).all() and (ar_lim["max"] == lim.reindex(ar_lim.index)).all()
    assert (ar["REPDTE"].dt.year == ar["test_year"]).all()
    year = 2009
    lgbm = E.load_forecasts(["lgbm"], FA.fc_file("total"))
    assert (lgbm["REPDTE"].dt.year == lgbm["test_year"]).all()
    level, frame, groups = FA.ar_levels("total"), E.commercial_groups(), FA.bank_groups()
    stored = E.load_forecasts(["hybrid_small"], FA.fc_file("total"))
    stored = stored[stored["test_year"] == year].set_index(FA.KEYS)["forecast"].sort_index()
    only = FA.make_hybrid(lgbm[lgbm["test_year"] == year], level[level["test_year"] == year], frame, groups,
                          FA.HYBRIDS["hybrid_small"]).set_index(FA.KEYS)
    assert len(stored) > 25_000 and np.allclose(only["forecast"].reindex(stored.index), stored, rtol=0, atol=1e-12)
    assert only.loc[only["group"] == "top100", "factor"].eq(1.0).all()
    assert only.loc[only["group"] == "hors_top100", "factor"].ne(1.0).all()
    other = lgbm["test_year"] != year
    lgbm2 = lgbm.assign(forecast=lgbm["forecast"].where(~other, lgbm["forecast"] * 3 + 1))
    level2 = level.assign(forecast=level["forecast"].where(level["test_year"] == year, 99.0))
    alt = FA.make_hybrid(lgbm2, level2, frame, groups, FA.HYBRIDS["hybrid_small"])
    alt = alt[alt["test_year"] == year].set_index(FA.KEYS)["forecast"]
    assert np.array_equal(alt.reindex(stored.index).to_numpy(), only["forecast"].reindex(stored.index).to_numpy())


@needs_hybrid
def test_hybrid_aggregate_equals_ar_level():
    """En dollars, hors top 100, l'hybride agrege EST le niveau de l'AR panel (par construction)."""
    s = E.dollar_series(E.load_forecasts(["hybrid_small"], FA.fc_file("total")))
    s = s[s["group"] == "hors_top100"].set_index("REPDTE")["forecast"]
    a = FA.ar_levels("total")
    a = a[a["group"] == "hors_top100"].set_index("REPDTE")["forecast"].clip(lower=0)
    assert len(s) == 104 and np.abs(s - a.reindex(s.index)).max() < 1e-9


@needs_panel
def test_bank_groups_and_ar_fit():
    """Groupes : commerciales = groupes 3f (100 banques dans le top 100 par trimestre) ; les autres
    classees par l'actif. ar_fit a la date de decision d'un pli = le pli de R.ar_panel_forecasts."""
    g = FA.bank_groups()
    assert not g.duplicated(FA.KEYS).any() and set(g["group"]) == set(FA.GROUP_KEYS)
    c = g[g["commercial"]]
    assert (c[c["group"] == "top100"].groupby("REPDTE").size() == 100).all()
    ref = E.commercial_groups().set_index(FA.KEYS)["group"]
    assert (c.set_index(FA.KEYS)["group"].reindex(ref.index) == ref).all()
    rates, real = R.panel_rates(), R.panel_realized()
    base = R.ar_panel_forecasts(rates, real, "x", 0, True, years=[2009])
    for grp in FA.GROUP_KEYS:
        fit = FA.ar_fit(rates[grp], real[real["group"] == grp].set_index("REPDTE")["realized"],
                        E.fold_decision_date(2009))
        b = base[base["group"] == grp].sort_values("REPDTE")
        mine = [FA.ar_predict(fit, rates[grp], f"2009Q{q}") for q in (1, 2, 3, 4)]
        assert fit["train_limit"] == "2008-03-31" and fit["n_lags"] == b["n_lags"].iloc[0]
        assert np.abs(np.array(mine) - b["forecast"].to_numpy()).max() < 1e-12


# ---------------------------------------------------------------- 2. familles
def test_family_naive_by_hand():
    X = pd.DataFrame({"nco_rate_4q": [0.5, np.nan, np.nan], "nco_rate_q": [9.0, 0.7, np.nan]})
    m = FA.FamilyNaiveModel(FA.NAIVE_COLUMNS["other"]).fit(X, np.array([0.1, 0.2, 0.9]))
    assert m.predict(X).tolist() == [0.5, 0.7, 0.2] and m.info()["n_mediane"] == 1


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return P.load(eligible_only=True)


@needs_panel
def test_family_panel_rows_and_weights(panel):
    """Lignes = eligibles avec cible de la famille ; chaque trimestre pese 1 ; variables inchangees."""
    for f in ("con", "other"):
        fp = FA.family_panel(f, panel)
        assert len(fp) == int(panel[FA.target_column(f)].notna().sum()) and fp["eligible"].all()
        assert np.allclose(fp.groupby("REPDTE")[E.WEIGHT].sum(), 1.0)
        assert (fp[E.WEIGHT] >= fp[FA.KEYS].merge(panel[[*FA.KEYS, E.WEIGHT]], on=FA.KEYS)[E.WEIGHT] - 1e-15).all()
    assert np.allclose(panel.groupby("REPDTE")[E.WEIGHT].sum(), 1.0)             # le panel d'origine n'est pas touche


@needs_panel
def test_family_model_identical_on_truncated_panel(panel):
    """Troncature par famille, pli 2008, famille immobilier : le modele de la famille refait sur un
    panel reconstruit comme si FDIC et FRED s'arretaient au 31 mars 2008 a les memes lignes
    d'entrainement, le meme plafond, les memes hyperparametres et donne les memes previsions pour
    le trimestre teste. Fenetre depuis 2000 pour garder un test court (comme en 5b)."""
    asof, year, start, fam = pd.Timestamp("2008-03-31"), 2008, "2000-01-01", "re"
    tcol, feats = FA.target_column(fam), P.feature_columns()
    trunc = E.panel_asof(asof)
    assert trunc["REPDTE"].max() == asof and trunc.loc[trunc["REPDTE"] == asof, tcol].isna().all()
    full_fp, trunc_fp = FA.family_panel(fam, panel), FA.family_panel(fam, trunc)
    full_model, info = E.fit_fold(full_fp, M.LgbmModel(), year, tcol, train_start=start)
    model, info_t = E.fit_fold(trunc_fp, M.LgbmModel(), year, tcol, train_start=start)
    assert info_t == info and info["train_limit"] == pd.Timestamp("2007-03-31")
    assert model.info() == full_model.info()
    rows_full = full_fp[full_fp["REPDTE"] == asof].sort_values("CERT")
    rows = trunc[trunc["REPDTE"] == asof].set_index("CERT").loc[rows_full["CERT"]]
    forecast = model.predict(rows[feats])
    assert len(rows) > 7000 and np.isfinite(forecast).all() and forecast.std() > 0.1
    assert np.abs(forecast - full_model.predict(rows_full[feats])).max() < 1e-9
    naive = FA.FamilyNaiveModel(FA.NAIVE_COLUMNS[fam])
    a, _ = E.fit_fold(full_fp, naive, year, tcol)
    b, _ = E.fit_fold(trunc_fp, FA.FamilyNaiveModel(FA.NAIVE_COLUMNS[fam]), year, tcol)
    assert a.median_ == b.median_ and np.array_equal(a.predict(rows_full[feats]), b.predict(rows[feats]))


@needs_panel
def test_family_frame_weights_rebuild_the_family_target():
    """Les encours moyens par famille recalcules ici sont ceux de la cible 3d : pour JPMorgan (CERT
    628) au 31/12/2019, cible immobilier x encours moyen = pertes immobilieres des 4 trimestres suivants."""
    fl = FA._family_loans()
    b = fl[fl["CERT"] == 628].set_index("REPDTE")
    q = pd.Timestamp("2019-12-31")
    nxt = pd.period_range("2020Q1", "2020Q4", freq="Q").end_time.normalize()
    target = pd.read_parquet(P.OUT_FILE, columns=[*FA.KEYS, "target_re"], filters=[("CERT", "==", 628)])
    target = target.set_index("REPDTE").loc[q, "target_re"]
    assert target * b.loc[q, "avg_re"] / 100 == pytest.approx(b.loc[nxt, "nco_re"].sum())
    fr = FA.family_frame("re")
    row = fr[(fr["CERT"] == 628) & (fr["REPDTE"] == q)].iloc[0]
    assert row["group"] == "top100" and row["loans_total"] == b.loc[q, "loans_re"]
    assert row["target_avg_loans"] == b.loc[q, "avg_re"]


@needs_families
def test_family_forecast_files(panel):
    """Un fichier par famille : naif et lgbm sur les memes lignes (toutes les lignes de test ou la
    cible de la famille existe), realise = cible de la famille, pas de doublon. Exact sur les annees
    closes ; derniere annee de test a 1 % pres apres une mise a jour des donnees (tests/backtest_vintage.py)."""
    from backtest_vintage import check_last_year, settled
    for f in FA.FAMILIES:
        fc = pd.read_parquet(FA.fc_file(f))
        assert {"naive", "lgbm", *FA.HYBRIDS} <= set(fc["model"]) and np.isfinite(fc["forecast"]).all()
        assert not fc.duplicated(["model", *FA.KEYS]).any()
        test = panel[panel[FA.target_column(f)].notna() & panel["REPDTE"].dt.year.between(E.FIRST_YEAR, E.LAST_YEAR)]
        check_last_year(fc[fc["model"] == "naive"], test)
        test = test[settled(test["REPDTE"])]
        for m in ("naive", "lgbm"):
            x = fc[(fc["model"] == m) & settled(fc["REPDTE"])].set_index(FA.KEYS)["realized"]
            assert len(x) == len(test)
            assert np.array_equal(x.reindex(pd.MultiIndex.from_frame(test[FA.KEYS])).to_numpy(),
                                  test[FA.target_column(f)].to_numpy())


# ---------------------------------------------------------------- 3. coherence
def test_implied_total_by_hand():
    """60 % d'immobilier a 1 %, 30 % d'entreprises a 2 %, 10 % de consommation a 5 %, pas d'« autres » :
    0,6 + 0,6 + 0,5 = 1,7 %. Si la consommation n'a pas de prevision : (0,6 + 0,6) / 0,9 et 90 % couverts."""
    shares = pd.DataFrame({"re": [60.0, 60.0], "ci": [30.0, 30.0], "con": [10.0, 10.0], "other": [0.0, 0.0]})
    values = pd.DataFrame({"re": [1.0, 1.0], "ci": [2.0, 2.0], "con": [5.0, np.nan], "other": [np.nan, np.nan]})
    implied, covered = FA.implied_total(values, shares)
    assert implied.tolist() == pytest.approx([1.7, 1.2 / 0.9]) and covered.tolist() == [100.0, 90.0]
    nothing, cov = FA.implied_total(values.assign(re=np.nan, ci=np.nan, con=np.nan), shares)
    assert nothing.isna().all() and (cov == 0).all()


@needs_families
def test_coherence_on_a_real_bank():
    """JPMorgan (CERT 628), 31/12/2019 : la somme des previsions par famille ponderees par les parts
    du portefeuille reste proche de la prevision totale (moins d'un demi-point), et la meme somme
    sur les cibles realisees retombe sur la cible totale a 0,15 point pres."""
    d = FA.coherence_table()
    r = d[(d["CERT"] == 628) & (d["REPDTE"] == "2019-12-31")].iloc[0]
    shares = [r[FA.SHARE_COLUMNS[f]] for f in FA.FAMILIES]
    by_hand = sum(s * r[f"fc_{f}"] for s, f in zip(shares, FA.FAMILIES)) / sum(shares)
    assert r["covered"] > 99.0 and r["implied"] == pytest.approx(by_hand)
    assert abs(r["implied"] - r["forecast"]) < 0.5
    assert abs(r["implied_realized"] - r["realized"]) < 0.15
    s = FA.coherence_stats(d)
    assert s["corr"] > 0.9 and s["gap_abs"] < 0.25 and s["corr_real"] > 0.95


# ---------------------------------------------------------------- 4. production : predict_bank
@pytest.mark.full_data
@needs_production
def test_predict_bank_jpmorgan():
    """JPMorgan (CERT 628) : dernier trimestre du panel, top 100, previsions finies et plausibles
    pour le total et les 4 familles, total reconstitue proche du total, hybride du top 100 applique ou
    non selon le choix de production (5e, models/hybrid.json)."""
    last, _ = PROD.latest_decision_date()
    p = PROD.predict_bank(628)
    par = PROD.load_hybrid()["targets"]["total"]["top100"]
    assert p["cert"] == 628 and "JPMORGAN" in p["name"].upper() and p["state"] == "OH"
    assert p["quarter"] == str(last.date()) and p["is_latest_quarter"]
    assert p["group"] == "top100" and p["commercial"] and p["in_domain"]
    assert 0.1 < p["loss_total"] < 3.0 and p["hybrid_applied"] == par["applied"]
    assert p["loss_total"] == pytest.approx(p["loss_total_lgbm"] * par["factor"])
    assert set(p["loss_by_family"]) == set(FA.FAMILIES) and all(np.isfinite(v) for v in p["loss_by_family"].values())
    assert p["loss_by_family"]["con"] > p["loss_by_family"]["re"]              # cartes de credit > immobilier
    assert all(p["family_in_domain"].values()) and sum(p["family_share"].values()) == pytest.approx(100.0, abs=0.01)
    assert abs(p["loss_total_from_families"] - p["loss_total"]) < 0.6
    assert 1 <= p["risk_rank"] <= p["n_group"] <= 130 and 0 < p["risk_percentile"] <= 1
    assert p["top_decile"] == (p["risk_percentile"] > 0.9)


@pytest.mark.full_data
@needs_production
def test_predict_bank_small_bank_and_table():
    """Une petite banque (celle du milieu du classement de risque du hors top 100) : hybride applique
    selon le choix de production 5e (prevision retenue = lgbm x facteur du groupe), rang dans son groupe coherent
    avec la table ; une banque disparue garde son dernier trimestre et le dit ; CERT inconnu : erreur."""
    t = PROD.bank_table()
    hyb = PROD.load_hybrid()
    small = t[(t["group"] == "hors_top100") & t["in_total"].fillna(False).astype(bool)].sort_values("lgbm_total")
    row = small.iloc[len(small) // 2]
    p = PROD.predict_bank(int(row["CERT"]))
    par = hyb["targets"]["total"]["hors_top100"]
    assert p["group"] == "hors_top100" and p["is_latest_quarter"] and p["in_domain"]
    assert p["hybrid_applied"] == par["applied"] == ("hors_top100" in PROD.hybrid_apply(hyb)["total"])
    assert p["loss_total"] == pytest.approx(p["loss_total_lgbm"] * par["factor"])
    assert 0.3 < par["factor"] < 3.0 and par["ar_level"] > 0 and par["lgbm_aggregate"] > 0
    assert p["n_group"] == len(small) > 3000 and abs(p["risk_percentile"] - 0.5) < 0.01 and not p["top_decile"]
    assert p["risk_rank"] == int((small["lgbm_total"] >= row["lgbm_total"]).sum())
    dom = t[t["in_total"].fillna(False)]
    assert abs(dom["top_decile"].mean() - 0.1) < 0.01 and abs(dom["top_decile_all"].mean() - 0.1) < 0.01
    riskiest = dom[dom["group"] == "hors_top100"].sort_values("lgbm_total").iloc[-1]
    top = PROD.predict_bank(int(riskiest["CERT"]))
    assert top["risk_rank"] == 1 and top["top_decile"] and top["top_decile_all"]
    for k in FA.FAMILIES:                                                      # familles : facteur du groupe ou 1
        f = hyb["targets"][k]["hors_top100"]["factor"]
        assert p["loss_by_family"][k] == pytest.approx(p["loss_by_family_lgbm"][k] * f)
    wamu = PROD.predict_bank(32633)                                            # Washington Mutual Bank, saisie en 2008
    assert wamu["quarter"] == "2008-06-30" and not wamu["is_latest_quarter"] and not wamu["hybrid_applied"]
    assert wamu["loss_total"] == wamu["loss_total_lgbm"] and np.isfinite(wamu["loss_total"])
    with pytest.raises(KeyError):
        PROD.predict_bank(-1)


@pytest.mark.full_data
@needs_production
def test_production_hybrid_parameters():
    """hybrid.json : meme trimestre et meme date de decision que les modeles ; AR entraine sur des
    cibles entierement publiees ; facteur = niveau AR / agregat lgbm quand il est applique, 1 sinon."""
    hyb = PROD.load_hybrid()
    last, date = PROD.latest_decision_date()
    assert hyb["quarter"] == str(last.date()) and hyb["decision_date"] == str(date.date())
    assert set(hyb["targets"]) == set(PROD.MODEL_NAMES)
    for k, name in PROD.MODEL_NAMES.items():
        meta = PROD.load(name)[1]
        assert meta["target"] == ("target_total" if k == "total" else FA.target_column(k))
        for g, p in hyb["targets"][k].items():
            assert p["ar"]["train_limit"] == meta["train_limit"] and p["ar"]["last_known_quarter"] == str(last.to_period("Q"))
            expected = p["ar_level"] / p["lgbm_aggregate"] if p["applied"] else 1.0
            assert p["factor"] == pytest.approx(expected) and p["applied"] == (g in PROD.hybrid_apply(hyb)[k])
