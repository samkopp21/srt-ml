"""Bank explorer: source reconciliation, SHAP bridge and real selector interactions."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data, explorer, pricing


@pytest.fixture(scope="module")
def jpmorgan():
    return pricing.bank_prediction(628)


@pytest.mark.full_data
def test_known_bank_profile_matches_production(jpmorgan):
    from srt_ml import production
    actual = production.predict_bank(628)
    assert jpmorgan == actual
    profile = explorer.bank_profile(628, actual["quarter"])
    assert profile["NAME"] == actual["name"]
    assert profile["STALP"] == actual["state"]
    assert profile["loss_total"] == pytest.approx(actual["loss_total"])
    assert profile["equity_ratio"] == pytest.approx(100 * profile["EQ"] / profile["ASSET"])
    assert profile["npl_ratio"] == pytest.approx(100 * profile["NCLNLS"] / profile["LNLSGR"])
    for family in explorer.FAMILIES:
        assert profile[f"loss_{family}"] == pytest.approx(actual["loss_by_family"][family])


@pytest.mark.full_data
def test_history_rates_and_dates_reconcile(jpmorgan):
    from srt_ml import families
    h = explorer.bank_history(628, jpmorgan["group"])
    q = pd.Timestamp(jpmorgan["quarter"])
    assert h["REPDTE"].min() == pd.Timestamp("1985-03-31")
    assert h["REPDTE"].max() == q
    assert h["REPDTE"].is_unique
    # 8d : historique lu dans le fichier prepare (taux en float32) ; on le recalcule depuis la source
    src = pd.read_parquet(ROOT / "data/processed/nco_quarterly.parquet", columns=["CERT", "REPDTE", "nco_total",
                          "loans_total"], filters=[("CERT", "==", 628)]).set_index("REPDTE").reindex(h["REPDTE"])
    expected = 400 * src["nco_total"] / src["loans_total"].where(src["loans_total"].gt(0))
    assert np.allclose(h["bank_rate"].to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-6, equal_nan=True)
    n = pd.read_parquet(ROOT / "data/processed/nco_quarterly.parquet",
                        columns=["CERT", "REPDTE", "nco_total", "loans_total"], filters=[("REPDTE", "==", q)])
    groups = families.bank_groups()
    n = n.merge(groups[groups["REPDTE"].eq(q)], on=["CERT", "REPDTE"], validate="one_to_one")
    n = n[n["group"].eq("top100") & n["nco_total"].notna() & n["loans_total"].gt(0)]
    row = h[h["REPDTE"].eq(q)].iloc[0]
    assert row["peer_rate"] == pytest.approx(400 * n["nco_total"].sum() / n["loans_total"].sum())
    assert row["n_banks"] == len(n)


@pytest.mark.parametrize("cert,target", [(628, "total"), (628, "ci"), (21074, "total")])
def test_local_shap_explains_raw_and_separates_hybrid(cert, target):
    p = pricing.bank_prediction(cert)
    e = explorer.local_explanation(cert, p["quarter"], target)
    b = explorer.explanation_bridge(e, p, target).set_index("Step")["Loss rate / change (pp)"]
    raw = p["loss_total_lgbm"] if target == "total" else p["loss_by_family_lgbm"][target]
    retained = p["loss_total"] if target == "total" else p["loss_by_family"][target]
    assert e["base"] + e["contributions"]["contribution"].sum() == pytest.approx(raw)
    assert b["Raw LightGBM forecast"] == pytest.approx(raw)
    assert b["Hybrid adjustment (separate from SHAP)"] == pytest.approx(retained - raw)
    assert b["Retained production forecast"] == pytest.approx(retained)
    # hybride applique ou non : choix de production 5e enregistre dans models/hybrid.json
    from srt_ml import production
    par = production.load_hybrid()["targets"][target][p["group"]]
    if not par["applied"]:
        assert retained == pytest.approx(raw)
    elif abs(par["factor"] - 1) > 1e-3:
        assert abs(retained - raw) > 1e-5
    bad = {**e, "raw": e["raw"] + 1}
    with pytest.raises(ValueError, match="does not match"):
        explorer.explanation_bridge(bad, p, target)


def test_search_and_guard_messages(jpmorgan):
    index = data.bank_index()
    assert explorer.search_banks(index, "628", True)["CERT"].tolist() == [628]
    assert 628 in explorer.search_banks(index, "jpmorgan", True)["CERT"].tolist()
    assert explorer.search_banks(index, "[not a regex]", False).empty
    former = index.loc[~index["in_latest"]].iloc[0]
    assert explorer.search_banks(index, str(former["CERT"]), True).empty
    assert not explorer.search_banks(index, str(former["CERT"]), False).empty
    p = copy.deepcopy(jpmorgan)
    p.update(is_latest_quarter=False, in_domain=False, top_decile=True)
    p["family_in_domain"]["ci"] = False
    warnings = explorer.forecast_warnings(p, active=0)
    assert any("not a contemporaneous or out-of-sample" in x for x in warnings)
    assert any("inactive" in x for x in warnings)
    assert any("Outside model domain" in x for x in warnings)
    assert any("Insufficiently represented loan families: C&I" in x for x in warnings)
    assert not any("Riskiest decile" in x for x in warnings)
    p["in_domain"] = True
    assert any("Riskiest decile" in x for x in explorer.forecast_warnings(p))


def test_missing_peer_data_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "DASH", tmp_path)
    with pytest.raises(FileNotFoundError, match="explorer_peers.parquet is unavailable"):
        explorer.bank_history(628, "top100")


@pytest.mark.full_data
def test_real_inactive_bank_uses_old_report_without_hybrid():
    p = pricing.bank_prediction(32633)  # Washington Mutual, last report before failure.
    assert p["quarter"] == "2008-06-30"
    assert not p["is_latest_quarter"]
    assert not p["hybrid_applied"]
    assert p["loss_total"] == pytest.approx(p["loss_total_lgbm"])
    profile = explorer.bank_profile(32633, p["quarter"])
    assert profile["REPDTE"] == pd.Timestamp("2008-06-30")
    assert profile["LNLSGR"] > 0
    assert any("Historical bank" in x for x in explorer.forecast_warnings(p, active=0))


def _app(light=False):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=60)
    app.session_state["light_mode"] = light
    app.run().switch_page("app_pages/2_Bank_explorer.py").run()
    assert not app.exception, [x.message for x in app.exception]
    return app


def _history_chart(at):
    """The loss-history chart, found by its key (dense layout: it is no longer the last chart)."""
    return next(c for c in at.get("plotly_chart") if c.proto.id.endswith("explorer_history"))


@pytest.mark.parametrize("light", [False, True])
def test_explorer_filters_and_on_demand_shap(light):
    at = _app(light)
    assert at.selectbox(key="explorer_cert").value == 628
    assert "explorer_explanation_request" not in at.session_state
    first_spec = _history_chart(at).proto.spec
    at.selectbox(key="explorer_history_start_628").set_value(2020).run()
    assert not at.exception
    assert first_spec != _history_chart(at).proto.spec
    at.text_input(key="explorer_query").set_value("21074").run()
    assert not at.exception
    assert at.selectbox(key="explorer_cert").value == 21074
    at.button(key="explorer_explain").click().run()
    assert not at.exception, [x.message for x in at.exception]
    assert any("Hybrid adjustment (separate from SHAP)" in str(x.proto) for x in at.get("html"))
    assert any("Contributions to raw LightGBM" in x.proto.spec for x in at.get("plotly_chart"))
    at.selectbox(key="explorer_shap_target").set_value("ci").run()
    assert not at.exception
    assert not any("Contributions to raw LightGBM" in x.proto.spec for x in at.get("plotly_chart"))
    at.text_input(key="explorer_query").set_value("no such bank xyz").run()
    assert not at.exception
    assert any("No FDIC bank" in x.value for x in at.info)
