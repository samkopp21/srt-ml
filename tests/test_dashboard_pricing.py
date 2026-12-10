"""Dashboard adapter: allocation, cache validity, English exports and guardrails."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from srt_ml import pricer as PX


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "app"))
    from lib import pricing
    pricing._price.clear()
    pricing._analysis.clear()
    yield pricing
    pricing._price.clear()
    pricing._analysis.clear()


@pytest.fixture
def manual_deal():
    return PX.Deal(
        pool_notional=150e6, shares={"re": 0.6, "ci": 0.3, "con": 0.1},
        el_year1={"re": 0.003, "ci": 0.008, "con": 0.02},
        longrun={"re": 0.003, "ci": 0.008, "con": 0.02},
        lgd={"re": 0.35, "ci": 0.4, "con": 0.7},
        rho_override={"re": 0.2, "ci": 0.1, "con": 0.04}, phi=0.8,
        attach=0.0, detach=0.08, maturity=5, n_sims=2_000, seed=8,
    )


def test_allocation_keeps_selected_slider_and_exact_total(adapter):
    rng = np.random.default_rng(8)
    for initial in ({f: 0 for f in adapter.FAMILIES}, {"re": 100},
                    {"re": 60, "ci": 30, "con": 10, "other": 0}):
        for changed in adapter.FAMILIES:
            for value in (0, 1, 33, 99, 100):
                mix = adapter.rebalance_mix(initial, changed, value)
                assert sum(mix.values()) == 100
                assert mix[changed] == value
                assert all(isinstance(v, int) and 0 <= v <= 100 for v in mix.values())
    mix = {"re": 60, "ci": 30, "con": 10, "other": 0}
    for i in range(1_000):
        field, value = adapter.FAMILIES[i % 4], int(rng.integers(0, 101))
        mix = adapter.rebalance_mix(mix, field, value)
        assert sum(mix.values()) == 100 and mix[field] == value


def test_manual_pricing_default_tail_is_informational(adapter, manual_deal):
    result = adapter.price(manual_deal)
    assert result.verdict == "Fair coupon only"
    assert result.go is None and result.margin_bp is None
    assert result.tail_enabled is False and result.tail_coupon > 0
    assert result.min_coupon == result.fair_coupon
    assert len(result.paths["irr"]) == manual_deal.n_sims


def test_exports_reconcile_to_priced_deal(adapter, manual_deal):
    result = adapter.price(manual_deal.replace(coupon=0.20))
    exports = adapter.export_files(result.deal, result)
    all_metrics = pd.read_csv(io.BytesIO(exports["metrics.csv"]))
    families = all_metrics[all_metrics.section == "loan_type"].set_index("metric")
    rates = all_metrics[all_metrics.section == "annual_loss_rate"].set_index("metric")
    assert float(families.loc["ci.el_year1", "value"]) == pytest.approx(0.008)
    assert float(rates.loc["year_1.pool", "value"]) == pytest.approx(result.el_by_year.pool.iloc[0])
    metrics = all_metrics[all_metrics.section == "pricing"].set_index("metric")
    assert float(metrics.loc["fair_coupon", "value"]) == pytest.approx(result.fair_coupon)
    assert float(metrics.loc["margin", "value"]) == pytest.approx(result.margin_bp)
    assert metrics.loc["fair_coupon", "unit"] == "fraction"
    assert metrics.loc["margin", "unit"] == "basis points"
    cash = pd.read_csv(io.BytesIO(exports["cashflows.csv"]))
    assert len(cash) == manual_deal.maturity
    assert cash.present_value_usd.sum() == pytest.approx(
        (1 + result.npv) * result.params["tranche_notional_usd"])
    assert cash.coupon_usd.sum() == pytest.approx(result.cashflows.coupon_usd.sum())
    summary = exports["summary.txt"].decode("utf-8")
    assert result.verdict in summary and "Tail criterion: Disabled" in summary
    assert "Seed: 8" in summary and "IRR evaluated at coupon: 20.0000%" in summary


def test_cache_depends_on_seed_inputs_and_source_version(adapter, manual_deal, monkeypatch):
    calls = []
    original = PX.price_deal

    def counted(deal, **options):
        calls.append(deal)
        return original(deal, **options)

    monkeypatch.setattr(PX, "price_deal", counted)
    stamp = [(("test_source", 1, 100),)]
    monkeypatch.setattr(adapter, "fingerprint", lambda: stamp[0])
    first = adapter.price(manual_deal)
    expected = first.fair_coupon
    first.fair_coupon = -999  # cached results must be isolated from caller edits
    again = adapter.price(manual_deal.replace())
    assert len(calls) == 1 and again.fair_coupon == expected
    changed_seed = adapter.price(manual_deal.replace(seed=9))
    assert len(calls) == 2
    assert not np.array_equal(changed_seed.paths["pool_loss"], again.paths["pool_loss"])
    proposed = adapter.price(manual_deal.replace(coupon=0.20))
    assert len(calls) == 3 and proposed.margin_bp is not None
    stamp[0] = (("test_source", 2, 100),)
    refreshed = adapter.price(manual_deal)
    assert len(calls) == 4 and refreshed.fair_coupon == expected


def test_source_key_changes_with_models_and_pricer_data(adapter, tmp_path, monkeypatch):
    monkeypatch.setattr(adapter.data, "ROOT", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    before = adapter.fingerprint()
    model = tmp_path / "models" / "lgbm_total.txt"
    model.write_text("model version one", encoding="utf-8")
    after_model = adapter.fingerprint()
    assert before != after_model
    model.write_text("model version two, different size", encoding="utf-8")
    assert after_model != adapter.fingerprint()
    after_model = adapter.fingerprint()
    (tmp_path / "data" / "processed" / "pricer_longrun.parquet").write_bytes(b"updated fixture")
    assert after_model != adapter.fingerprint()


def test_every_guard_family_has_an_english_message(adapter, manual_deal):
    result = adapter.price(manual_deal)
    codes = ["maturity", "stale_bank", "bank_out_of_domain", "top_decile", "weak_families", "pd_cap", "small_pool"]
    codes += [f"{prefix}_{family}" for prefix in (
        "family_out_of_domain", "override_gap", "negative_el", "basel_lower") for family in adapter.FAMILIES]
    result.warning_codes = codes
    result.warnings = ["Texte moteur français"] * len(codes)
    messages = adapter.warning_messages(result)
    assert len(messages) == len(codes)
    assert all("Model guard triggered:" not in message for message in messages)
    assert all("français" not in message for message in messages)
    assert any("Basel ρ (comparison) is lower" in message for message in messages)
    assert any("Riskiest decile" in message for message in messages)


def test_scenarios_keep_the_current_deal_inputs(adapter, manual_deal, monkeypatch):
    calls = []

    def sensitivity(deal, field, values):
        calls.append((deal, field))
        assert all(v + deal.detach - deal.attach <= 1.0 for v in values) if field == "attach" else True
        return pd.DataFrame({"value": values, "fair_coupon": [0.1] * len(values)})

    def copulas(deal, dfs):
        calls.append((deal, "copulas"))
        return pd.DataFrame({"copula": ["gaussian", "student nu=5"], "fair_coupon": [0.1, 0.09]})

    def replay(deal, result, base=None):
        calls.append((deal, f"replay {base}"))
        return pd.DataFrame({"scenario": ["snl", "gfc", "covid"], "label": ["a", "b", "c"]})

    monkeypatch.setattr(PX, "sensitivity", sensitivity)
    monkeypatch.setattr(PX, "compare_copulas", copulas)
    monkeypatch.setattr(PX, "replay_crises", replay)
    deal = manual_deal.replace(attach=0.70, detach=1.0, seed=42, n_sims=4_000)
    result = adapter.analysis(deal)
    assert set(result["sensitivities"]) == {"attach", "rho_multiplier", "el_multiplier"}
    assert result["replays"].label.tolist() == ["S&L", "GFC", "Covid"]
    assert result["replays_segment"].label.tolist() == ["S&L", "GFC", "Covid"]
    assert {c for _, c in calls if str(c).startswith("replay")} == {"replay None", "replay segment"}
    assert all(d.seed == 42 and d.n_sims == 4_000 and d.attach == 0.70 for d, _ in calls)
