"""Historical scopes, source reconciliation, and working model-performance filters."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data, performance as P


@pytest.fixture(scope="module")
def saved():
    if any(not (data.DASH / n).exists() for n in P.SNAPSHOTS):
        pytest.skip("Build dashboard snapshots from the existing forecasts first")
    return {n: pd.read_parquet(data.DASH / n) for n in P.SNAPSHOTS}


@pytest.mark.full_data
def test_bank_errors_reconcile_to_saved_retained_forecasts(saved):
    # "Retained rule" of the dashboard = brick 5e selection, stored as "selected"
    fc = pd.read_parquet(ROOT / "data/processed/bank_forecasts_5d_total.parquet",
                         filters=[("model", "==", P.RETAINED_SOURCE)])
    weights = pd.read_parquet(ROOT / "data/processed/panel.parquet",
                              columns=["CERT", "REPDTE", "weight_quarter"])
    d = fc.merge(weights, on=["CERT", "REPDTE"], validate="one_to_one")
    error = d.forecast - d.realized
    expected_rmse = np.sqrt(np.average(error ** 2, weights=d.weight_quarter))
    expected_mae = np.average(error.abs(), weights=d.weight_quarter)
    got = saved[P.SNAPSHOTS[0]].set_index(["group", "period", "model"]).loc[
        ("toutes", "2000-2025", "retained")]
    assert got.rmse == pytest.approx(expected_rmse)
    assert got.mae == pytest.approx(expected_mae)
    assert got.n == len(d)
    assert got["last"] == pd.Timestamp("2025-12-31")


@pytest.mark.full_data
def test_dollar_rates_reconcile_current_and_future_loan_weights(saved):
    from srt_ml import evaluation as E
    q = pd.Timestamp("2020-03-31")
    fc = pd.read_parquet(ROOT / "data/processed/bank_forecasts_5d_total.parquet",
                         filters=[("model", "==", P.RETAINED_SOURCE), ("REPDTE", "==", q)])
    scope = E.commercial_groups()
    d = fc.merge(scope[scope.REPDTE.eq(q)], on=["CERT", "REPDTE"], validate="one_to_one")
    d = d[d.group.eq("hors_top100")]
    expected_forecast = max(0, np.average(d.forecast, weights=d.loans_total))
    expected_realized = np.average(d.realized, weights=d.target_avg_loans)
    got = saved[P.SNAPSHOTS[1]].set_index(["group", "REPDTE", "model"]).loc[
        ("hors_top100", q, "retained")]
    assert got.forecast == pytest.approx(expected_forecast)
    assert got.realized == pytest.approx(expected_realized)


def test_historical_periods_and_models_are_real_filters(saved):
    all_series = saved[P.SNAPSHOTS[1]]
    covid = P.select_dollars(all_series, "hors_top100", "Covid 2020-21")
    pre_gfc = P.select_dollars(all_series, "top100", "2000-06")
    assert covid.REPDTE.dt.year.between(2020, 2021).all()
    assert covid.REPDTE.nunique() == 8 and set(covid.group) == {"hors_top100"}
    assert pre_gfc.REPDTE.nunique() == 28 and set(pre_gfc.group) == {"top100"}
    assert all_series.REPDTE.max() == pd.Timestamp("2025-06-30")
    assert all_series.groupby(["group", "model"]).size().eq(102).all()
    lightgbm, forest = P.plot_frame(covid, "lgbm"), P.plot_frame(covid, "rf")
    assert "lgbm" in lightgbm and "rf" not in lightgbm
    assert "rf" in forest and "lgbm" not in forest
    assert not np.allclose(lightgbm.lgbm, forest.rf)
    fed = P.plot_frame(covid, "b4_ar")
    assert "fed_realized" in fed and not np.allclose(fed.realized, fed.fed_realized)
    assert np.isnan(P.dollar_metrics(covid).set_index("model").loc["b4_ar", "r2_vs_naive"])


@pytest.mark.full_data
def test_failure_evidence_matches_original_bank_quarter_scope(saved):
    from sklearn.metrics import roc_auc_score
    fc = pd.read_parquet(ROOT / "data/processed/bank_forecasts.parquet",
                         filters=[("model", "==", "lgbm"), ("test_year", ">=", 2007),
                                  ("test_year", "<=", 2011)])
    flags = pd.read_parquet(ROOT / "data/processed/panel.parquet",
                            columns=["CERT", "REPDTE", "eval_failure_within_4q"])
    d = fc.merge(flags, on=["CERT", "REPDTE"], validate="one_to_one")
    ranks = d.groupby("REPDTE").forecast.rank(pct=True)
    failure = d.eval_failure_within_4q.astype(bool)
    got = saved[P.SNAPSHOTS[3]].set_index("model").loc["lgbm"]
    assert got.n == len(d) == 154686
    assert got.n_fail == failure.sum() == 917
    assert got.n_failure_banks == d.loc[failure, "CERT"].nunique() == 464
    assert got.auc == pytest.approx(roc_auc_score(failure, ranks))
    assert got.top_decile_share == pytest.approx((ranks[failure] > 0.9).mean())
    assert round(100 * got.top_decile_share) == 84
    roc = saved[P.SNAPSHOTS[2]]
    plotted = P.roc_frame(roc, "lgbm").dropna(subset=["lgbm"])
    original = roc[roc.model.eq("lgbm")]
    assert np.array_equal(plotted.false_positive, original.fpr)
    assert np.array_equal(plotted.lgbm, original.tpr)


@pytest.mark.parametrize("light", [False, True])
def test_performance_page_controls_change_displayed_data(saved, light):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app/app_pages/3_Model_performance.py"), default_timeout=60)
    at.session_state["light_mode"] = light
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    initial = json.loads(at.get("plotly_chart")[0].proto.spec)
    at.selectbox(key="performance_group").set_value("hors_top100").run()
    grouped = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert grouped["data"] != initial["data"]
    at.session_state["backtest_model"] = "rf"
    at.run()
    assert json.loads(at.get("plotly_chart")[0].proto.spec)["data"][2]["name"] == "Random forest"
    at.selectbox(key="performance_period").set_value("Covid 2020-21").run()
    covid = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert covid["data"] != grouped["data"]
    at.selectbox(key="performance_model").set_value("b4_ar").run()
    fed = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert len(fed["data"]) == 5
    assert "Realised Fed losses" in [series["name"] for series in fed["data"]]
    at.selectbox(key="performance_warning_model").set_value("rf").run()
    assert not at.exception, [e.message for e in at.exception]
    assert "Random forest" in json.loads(at.get("plotly_chart")[-1].proto.spec)["data"][0]["name"]


def test_missing_historical_files_have_specific_message(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from lib import components
    monkeypatch.setattr(data, "DASH", tmp_path)
    monkeypatch.setattr(components, "require_data", lambda: True)
    at = AppTest.from_file(str(ROOT / "app/app_pages/3_Model_performance.py")).run()
    assert not at.exception
    assert "Historical evaluation tables are missing" in at.error[0].value
