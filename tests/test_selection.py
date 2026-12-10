"""Tests de la brique 5e (src/srt_ml/selection.py) : choix hybride / lgbm brut fait dans chaque pli sur
la validation interne, sans information de l'annee de test ; previsions « selected » ; choix de
production enregistre dans models/hybrid.json et utilise par predict_bank.
Necessitent data/processed/panel.parquet ; les tests « fichier » sont sautes tant que
`srt_ml.selection run / apply` et `srt_ml.production train` n'ont pas ete lances. Le test de
troncature reconstruit le panel au 31 mars 2008 (une trentaine de secondes)."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import evaluation as E
from srt_ml import families as FA
from srt_ml import panel as P
from srt_ml import production as PROD
from srt_ml import selection as S

needs_panel = pytest.mark.skipif(not P.OUT_FILE.exists(),
                                 reason="panel.parquet absent : uv run python -m srt_ml.panel build")
needs_choices = pytest.mark.skipif(not all(S.choice_file(t).exists() for t in S.TARGETS),
                                   reason="lancer srt_ml.selection run")
needs_selected = pytest.mark.skipif(
    not all(FA.fc_file(t).exists() for t in S.TARGETS)
    or any(S.SELECTED not in set(pd.read_parquet(FA.fc_file(t), columns=["model"])["model"])
           for t in S.TARGETS if FA.fc_file(t).exists()), reason="lancer srt_ml.selection apply")
needs_production = pytest.mark.skipif(not (PROD.MODEL_DIR / PROD.HYBRID_FILE).exists()
                                      or "selection" not in str(PROD.load_hybrid()["targets"]),
                                      reason="lancer srt_ml.production train")
D = pd.Timestamp("2010-03-31")


# ---------------------------------------------------------------- choix : a la main
def _series(lgbm, hybrid, realized, group="hors_top100"):
    q = pd.period_range("2005Q1", periods=len(realized), freq="Q").end_time.normalize()
    return pd.concat([pd.DataFrame({"model": m, "group": group, "REPDTE": q, "forecast": f, "realized": realized})
                      for m, f in (("lgbm", lgbm), ("hybrid", hybrid))], ignore_index=True)


def test_choose_by_hand():
    """RMSE en dollars sur les trimestres de validation : lgbm (0,1 d'erreur partout) contre hybride
    (0,2 puis 0) ; l'hybride n'est choisi que s'il est STRICTEMENT meilleur (egalite : lgbm brut)."""
    real = np.array([1.0, 1.0, 1.0, 1.0])
    c = S.choose(_series(real + 0.1, real + np.array([0.2, 0.0, 0.0, 0.0]), real)).iloc[0]
    assert c["rmse_lgbm"] == pytest.approx(0.1) and c["rmse_hybrid"] == pytest.approx(0.1)
    assert c["choice"] == "lgbm" and c["n_quarters"] == 4                       # egalite -> lgbm brut
    c = S.choose(_series(real + 0.1, real + np.array([0.15, 0.0, 0.0, 0.0]), real)).iloc[0]
    assert c["rmse_hybrid"] == pytest.approx(0.075) and c["choice"] == "hybrid"
    two = pd.concat([_series(real + 0.3, real, real, "top100"), _series(real, real + 0.3, real)])
    assert S.choose(two).set_index("group")["choice"].to_dict() == {"top100": "hybrid", "hors_top100": "lgbm"}


def test_validation_series_hybrid_equals_ar_level_by_hand():
    """Sur un trimestre de validation, l'agregat en dollars de l'hybride retombe sur le niveau de l'AR
    panel (plancher 0) ; lgbm brut garde son agregat ; le realise est pondere par l'encours moyen."""
    fc = pd.DataFrame({"CERT": [1, 2, 3, 4], "REPDTE": D, "forecast": [1.0, 3.0, 2.0, 4.0],
                       "realized": [1.0, 2.0, 0.0, 6.0]})
    frame = pd.DataFrame({"CERT": [1, 2, 3, 4], "REPDTE": D, "group": ["top100", "top100", "hors_top100", "hors_top100"],
                          "loans_total": [300.0, 100.0, 10.0, 30.0], "target_avg_loans": [300.0, 100.0, 20.0, 20.0]})
    levels = pd.DataFrame({"group": ["top100", "hors_top100"], "REPDTE": D, "forecast": [3.0, -0.5]})
    s = S.validation_series(fc, levels, frame, frame[["CERT", "REPDTE", "group"]], 2012).set_index(["group", "model"])
    assert s.loc[("top100", "lgbm"), "forecast"] == pytest.approx(1.5)
    assert s.loc[("top100", "hybrid"), "forecast"] == pytest.approx(3.0)
    assert s.loc[("hors_top100", "lgbm"), "forecast"] == pytest.approx(3.5)
    assert s.loc[("hors_top100", "hybrid"), "forecast"] == pytest.approx(0.0)    # niveau AR plancher a 0
    assert s.loc[("top100", "lgbm"), "realized"] == pytest.approx(1.25)
    assert s.loc[("hors_top100", "lgbm"), "realized"] == pytest.approx(3.0)
    assert set(s.index.get_level_values("group")) == {"top100", "hors_top100"}  # pas de groupe « toutes »


def test_make_selected_by_hand():
    """Deux annees de test : en 2010 l'hybride gagne hors top 100 seulement, en 2011 dans le top 100
    seulement. La prevision « selected » = lgbm x facteur dans les groupes choisis, lgbm ailleurs."""
    q10, q11 = pd.Timestamp("2010-03-31"), pd.Timestamp("2011-03-31")
    fc = pd.DataFrame({"CERT": [1, 2, 1, 2], "REPDTE": [q10, q10, q11, q11], "test_year": [2010, 2010, 2011, 2011],
                       "model": "lgbm", "forecast": [1.0, 2.0, 1.0, 2.0], "realized": 0.0})
    frame = pd.DataFrame({"CERT": [1, 2, 1, 2], "REPDTE": [q10, q10, q11, q11],
                          "group": ["top100", "hors_top100"] * 2, "loans_total": 1.0})
    level = pd.DataFrame({"group": ["top100", "hors_top100"] * 2, "REPDTE": [q10, q10, q11, q11],
                          "test_year": [2010, 2010, 2011, 2011], "forecast": [2.0, 1.0, 3.0, 4.0]})
    choices = pd.DataFrame({"test_year": [2010, 2010, 2011, 2011], "group": ["top100", "hors_top100"] * 2,
                            "choice": ["lgbm", "hybrid", "hybrid", "lgbm"]})
    sel = S.make_selected(fc, choices, level, frame, frame[["CERT", "REPDTE", "group"]]).set_index(["CERT", "test_year"])
    assert sel["forecast"].to_dict() == {(1, 2010): 1.0, (2, 2010): 1.0, (1, 2011): 3.0, (2, 2011): 2.0}
    with pytest.raises(ValueError, match="Choix manquant"):
        S.make_selected(fc, choices[choices["test_year"] == 2010], level, frame, frame[["CERT", "REPDTE", "group"]])


# ---------------------------------------------------------------- pas d'information du futur
@pytest.fixture(scope="module")
def trunc_2008() -> pd.DataFrame:
    """Panel reconstruit comme si FDIC et FRED s'arretaient au 31 mars 2008 (decision du pli 2008 : 30 mai)."""
    return E.panel_asof(pd.Timestamp("2008-03-31"))


@needs_panel
def test_fold_choice_uses_only_published_data(trunc_2008):
    """Pli 2008 (decision 30 mai 2008, fenetre jusqu'au 31 mars 2007) : le choix est refait (1) avec le
    panel complet, (2) avec le panel TRONQUE au 31 mars 2008 et toutes les donnees agregees posterieures
    a la date limite FALSIFIEES (cibles x 1000 + 50, encours x 7, taux trimestriels x 10 apres le dernier
    trimestre connu). Memes dates internes, memes previsions de validation, meme RMSE, meme choix : le
    choix d'un pli ne lit que des donnees publiees avant sa date de decision. Fenetre depuis 2000 pour
    garder un test court (comme le test de troncature de 5a)."""
    year, start = 2008, pd.Timestamp("2000-01-01")
    date, limit = E.fold_decision_date(year), pd.Timestamp("2007-03-31")
    hyper = S.fold_hyperparameters("total")[year]
    full = P.load(eligible_only=True)
    full = full[full["REPDTE"] >= start]
    trunc = trunc_2008[trunc_2008["REPDTE"] >= start]
    rates, real = S.ar_inputs("total")
    frame, groups = FA.frame_for("total"), FA.bank_groups()
    c1, s1, i1 = S.select_at("total", full, hyper, date, year, (rates, real, frame, groups))
    fake_rates = rates.copy()
    fake_rates.loc[rates.index > pd.Period("2008Q1", "Q")] *= 10
    late_real, late_frame = real["REPDTE"] > limit, frame["REPDTE"] > limit
    fake = (fake_rates, real.assign(realized=real["realized"].where(~late_real, real["realized"] * 1000 + 50)),
            frame.assign(target_avg_loans=frame["target_avg_loans"].where(~late_frame, frame["target_avg_loans"] * 7),
                         loans_total=frame["loans_total"].where(frame["REPDTE"] <= pd.Timestamp("2008-03-31"), frame["loans_total"] * 7)),
            groups)
    c2, s2, i2 = S.select_at("total", trunc, hyper, date, year, fake)
    assert i1 == i2
    assert i1["last_val"] == i1["train_limit"] == limit and i1["first_val"] == pd.Timestamp("2004-06-30")
    assert i1["inner_train_limit"] == pd.Timestamp("2003-06-30") and i1["inner_date"] == pd.Timestamp("2004-08-29")
    assert s1["REPDTE"].max() == limit and s1["REPDTE"].nunique() == 12
    pd.testing.assert_frame_equal(s1, s2, check_exact=False, rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(c1, c2, check_exact=False, rtol=1e-12, atol=1e-12)
    # temoin : la meme falsification portee sur des donnees PUBLIEES (cibles de l'AR jusqu'a
    # l'entrainement interne) change bien le resultat : le test detecterait une fuite
    used = real["REPDTE"] <= i1["inner_train_limit"]
    bad = (rates, real.assign(realized=real["realized"].where(~used, real["realized"] * 3)), frame, groups)
    c3, _, _ = S.select_at("total", full, hyper, date, year, bad)
    assert not np.allclose(c3["rmse_hybrid"], c1["rmse_hybrid"])
    assert np.allclose(c3["rmse_lgbm"], c1["rmse_lgbm"])


@needs_panel
def test_inner_forecasts_use_the_protocol_split():
    """Pli 2010 : la validation de 5e est exactement la validation interne du protocole (12 trimestres
    2006T2-2009T1, entrainement interne jusqu'au 2005T2) ; le modele recoit les hyperparametres du pli."""
    panel = P.load(eligible_only=True)
    panel = panel[panel["REPDTE"] >= pd.Timestamp("2003-01-01")]
    hyper = S.fold_hyperparameters("total")[2010]
    fc, info = S.inner_forecasts(panel, hyper, E.fold_decision_date(2010), E.TARGET)
    assert info["first_val"] == pd.Timestamp("2006-06-30") and info["last_val"] == pd.Timestamp("2009-03-31")
    assert info["inner_train_limit"] == pd.Timestamp("2005-06-30")
    val = panel[(panel["REPDTE"] >= info["first_val"]) & (panel["REPDTE"] <= info["last_val"])]
    assert len(fc) == len(val) == info["n_val"] and fc["REPDTE"].nunique() == 12
    assert info["n_inner_train"] == (panel["REPDTE"] <= info["inner_train_limit"]).sum()
    assert np.isfinite(fc["forecast"]).all() and fc["forecast"].std() > 0.1
    assert info["n_trees"] == hyper["n_trees"]


# ---------------------------------------------------------------- fichiers des 26 plis
@needs_choices
def test_choice_files_dates_and_criterion():
    """Pour chaque cible, 26 plis x 2 groupes ; dates internes conformes au protocole (validation =
    12 trimestres finissant au 31 mars Y-1, entrainement interne 4 trimestres avant, tout avant la
    date de decision) ; le choix enregistre est bien le meilleur sur les series de validation."""
    for t in S.TARGETS:
        c = pd.read_parquet(S.choice_file(t))
        assert len(c) == 52 and set(c["test_year"]) == set(range(2000, 2026)), t
        assert set(c["choice"]) <= set(S.CHOICES) and (c["n_quarters"] == 12).all(), t
        y = c["test_year"]
        assert (c["decision_date"] == y.map(E.fold_decision_date)).all()
        assert (c["last_val"] == c["train_limit"]).all()
        assert (c["train_limit"] == pd.to_datetime(y.astype(str) + "-03-31") - pd.DateOffset(years=1)).all()
        q = c["last_val"].dt.to_period("Q")
        assert ((q - 11).dt.end_time.dt.normalize() == c["first_val"]).all()
        assert ((c["first_val"].dt.to_period("Q") - 4).dt.end_time.dt.normalize() == c["inner_train_limit"]).all()
        assert (c["inner_date"] == c["first_val"] + E.decision_lag()).all()
        assert (c["inner_date"] < c["decision_date"]).all() and (c["last_val"] < pd.to_datetime(y.astype(str) + "-01-01")).all()
        s = pd.read_parquet(S.series_file(t))
        assert s["REPDTE"].max() <= c["last_val"].max() and len(s) == 26 * 2 * 2 * 12
        again = pd.concat([S.choose(x).assign(test_year=yy) for yy, x in s.groupby("test_year")])
        m = c.merge(again, on=["test_year", "group"], suffixes=("", "_again"))
        assert (m["choice"] == m["choice_again"]).all() and np.allclose(m["rmse_lgbm"], m["rmse_lgbm_again"])


@needs_selected
@needs_choices
def test_selected_forecasts_follow_the_fold_choice():
    """« selected » = lgbm brut la ou lgbm a gagne la validation du pli, et exactement l'hybride de 5d
    (model « hybrid », deux groupes) la ou l'hybride a gagne ; memes lignes que lgbm."""
    groups = FA.bank_groups()
    for t in S.TARGETS:
        fc = E.load_forecasts(["lgbm", "hybrid", S.SELECTED], FA.fc_file(t))
        w = fc.pivot(index=["CERT", "REPDTE", "test_year"], columns="model", values="forecast").reset_index()
        w = w.merge(groups[["CERT", "REPDTE", "group"]], on=["CERT", "REPDTE"], how="left")
        w = w.merge(pd.read_parquet(S.choice_file(t))[["test_year", "group", "choice"]], on=["test_year", "group"])
        assert w[["lgbm", "hybrid", S.SELECTED]].notna().all().all() and len(w) == (fc["model"] == "lgbm").sum(), t
        h = w["choice"] == "hybrid"
        assert np.allclose(w.loc[h, S.SELECTED], w.loc[h, "hybrid"]), t
        assert (w.loc[~h, S.SELECTED] == w.loc[~h, "lgbm"]).all(), t


# ---------------------------------------------------------------- production
@needs_production
def test_production_choice_saved_and_used():
    """hybrid.json : un choix par cible et par groupe fait sur la validation interne la plus recente
    (12 trimestres finissant a la date limite d'entrainement du modele de production) ; « applied » =
    hybride choisi et agregat lgbm > 0 ; « apply » le resume ; facteur 1 si non applique."""
    hyb = PROD.load_hybrid()
    assert hyb["rule"].startswith("5e")
    apply = PROD.hybrid_apply(hyb)
    for k, name in PROD.MODEL_NAMES.items():
        meta = PROD.load(name)[1]
        for g in FA.GROUP_KEYS:
            p = hyb["targets"][k][g]
            sel = p["selection"]
            assert sel["choice"] in S.CHOICES and sel["n_quarters"] == 12
            assert sel["last_val"] == meta["train_limit"]
            last = pd.Timestamp(sel["last_val"]).to_period("Q")
            assert sel["first_val"] == str((last - 11).end_time.date())
            assert pd.Timestamp(sel["inner_date"]) < pd.Timestamp(meta["decision_date"])
            better = sel["val_rmse_hybrid"] < sel["val_rmse_lgbm"] * (1 - S.TIE_TOL)
            assert (sel["choice"] == "hybrid") == better
            assert p["applied"] == (better and p["lgbm_aggregate"] > 0) == (g in apply[k])
            if not p["applied"]:
                assert p["factor"] == 1.0


@pytest.mark.full_data
@needs_production
def test_predict_bank_uses_the_production_choice():
    """predict_bank suit le choix enregistre : JPMorgan (top 100) et une petite banque (hors top 100),
    pour le total et chaque famille : prevision retenue = lgbm brut x facteur du groupe si l'hybride est
    applique, lgbm brut sinon."""
    hyb = PROD.load_hybrid()
    t = PROD.bank_table()
    small = t[(t["group"] == "hors_top100") & t["in_total"].fillna(False).astype(bool)].sort_values("lgbm_total")
    for cert in (628, int(small.iloc[len(small) // 2]["CERT"])):
        p = PROD.predict_bank(cert)
        g = p["group"]
        assert p["is_latest_quarter"] and p["in_domain"]
        par = hyb["targets"]["total"][g]
        assert p["hybrid_applied"] == par["applied"]
        assert p["loss_total"] == pytest.approx(p["loss_total_lgbm"] * (par["factor"] if par["applied"] else 1.0))
        for f in FA.FAMILIES:
            pf = hyb["targets"][f][g]
            assert p["loss_by_family"][f] == pytest.approx(p["loss_by_family_lgbm"][f] * (pf["factor"] if pf["applied"] else 1.0))
    assert PROD.predict_bank(628)["group"] == "top100"
