"""Check saved-SHAP scope, reconciliation, English catalogue and effective page filters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))


@pytest.fixture(scope="module")
def snapshots():
    from lib import feature_views
    return feature_views.build_snapshots()


@pytest.mark.full_data
def test_catalogue_covers_model_inputs_and_searches_literal_text(snapshots):
    from lib import feature_views as F
    from srt_ml import panel
    catalog = snapshots["feature_catalog_en.parquet"]
    assert len(catalog) == 52
    assert set(catalog.feature) == set(panel.feature_columns())
    assert catalog[["name", "definition", "source", "unit", "publication_lag"]].notna().all().all()
    assert F.search_catalog(catalog, "nonperforming").feature.tolist() == ["npl_ratio", "npl_change_yoy"]
    assert F.search_catalog(catalog, "[.*").empty  # search is literal, not a regex
    assert set(F.search_catalog(catalog, group="Capital").feature) == {
        "lev_ratio", "eq_assets", "tier1_rwa", "total_rwa", "cblr_flag"}
    assert catalog.set_index("feature").loc["hpi_growth_yoy", "lag_quarters"] == 1


@pytest.mark.full_data
def test_shap_summaries_reconcile_with_original_5c_weights_and_scope(snapshots):
    from lib import feature_views as F
    from srt_ml import panel
    raw = pd.read_parquet(ROOT / "data/processed/shap_values_5c.parquet",
                          columns=["CERT", "REPDTE", "test_year", "shap_provision_rate_4q"])
    cols = ["CERT", "REPDTE", "weight_quarter", "top100", "provision_rate_4q"]
    source = pd.read_parquet(panel.OUT_FILE, columns=cols, filters=[("REPDTE", "in", raw.REPDTE.unique().tolist())])
    joined = raw.merge(source, on=["CERT", "REPDTE"], validate="one_to_one")
    importance = snapshots["feature_importance.parquet"]
    samples = snapshots["feature_samples.parquet"]
    overall = F.select(samples, "all", "all").iloc[0]
    assert overall.n_rows == len(raw)
    assert overall.n_quarters == raw.REPDTE.nunique() == 12
    assert set(raw.test_year) == {2008, 2015, 2025}
    for scope, d in [("all", joined), ("top100", joined[joined.top100]),
                     ("hors_top100", joined[~joined.top100])]:
        if scope == "all":
            expected = np.mean([np.average(g.shap_provision_rate_4q.abs(), weights=g.weight_quarter)
                                for _, g in d.groupby("test_year")])
        else:
            expected = np.average(d.shap_provision_rate_4q.abs(), weights=d.weight_quarter)
        observed = F.select(importance, scope, "all").set_index("feature").loc["provision_rate_4q", "mean_abs_shap"]
        assert observed == pytest.approx(expected)
    effect = F.select(snapshots["feature_effects.parquet"], "all", "2008")
    effect = effect[effect.feature.eq("provision_rate_4q")].set_index("decile")
    d = joined[joined.test_year.eq(2008)].dropna(subset=["provision_rate_4q", "shap_provision_rate_4q"])
    decile = pd.qcut(d.provision_rate_4q.rank(method="first"), 10, labels=False) + 1
    expected = d.shap_provision_rate_4q.groupby(decile).mean()
    assert np.allclose(effect.contribution, expected)
    assert effect.n_rows.sum() == len(d)


@pytest.mark.full_data
@pytest.mark.parametrize("light", [False, True])
def test_features_page_filters_change_charts_and_catalogue(snapshots, tmp_path, monkeypatch, light):
    from lib import data
    from streamlit.testing.v1 import AppTest
    for name, frame in snapshots.items():
        frame.to_parquet(tmp_path / name, index=False)
    monkeypatch.setattr(data, "DASH", tmp_path)
    data._parquet.clear()
    at = AppTest.from_file(str(ROOT / "app/app_pages/4_Features.py"), default_timeout=30)
    at.session_state["light_mode"] = light
    at.run()
    assert not at.exception
    before = at.get("plotly_chart")[0].proto.spec
    at.selectbox(key="features_scope").set_value("top100").run()
    assert not at.exception
    after_size = at.get("plotly_chart")[0].proto.spec
    assert before != after_size
    at.selectbox(key="features_fold").set_value("2008").run()
    assert not at.exception
    assert at.get("plotly_chart")[0].proto.spec != after_size
    before_effect = at.get("plotly_chart")[1].proto.spec
    at.selectbox(key="features_effect").set_value("npl_ratio").run()
    assert not at.exception
    assert at.get("plotly_chart")[1].proto.spec != before_effect
    at.text_input(key="features_search").set_value("nonperforming").run()
    assert not at.exception
    assert any("2 of 52 inputs" in item.value for item in at.caption)
    at.text_input(key="features_search").set_value("no matching variable").run()
    assert any("No variables match" in item.value for item in at.info)


def test_features_missing_saved_data_has_specific_message(tmp_path, monkeypatch):
    from lib import data
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(data, "DASH", tmp_path)
    at = AppTest.from_file(str(ROOT / "app/app_pages/4_Features.py"), default_timeout=10).run()
    assert not at.exception
    assert any("Feature summaries are unavailable" in item.value for item in at.warning)
    assert not at.get("plotly_chart")
