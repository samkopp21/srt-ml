"""Dashboard adapter for the unchanged production forecasts and Monte Carlo engine.

Bank forecasts: banks of the latest call report are read from the prepared table
banks_latest.parquet (the output of production.bank_table, so values are identical to
production.predict_bank) without importing or running the models; older banks fall back to
production.predict_bank and need the local panel. Pricing and the more expensive scenario
analysis have separate caches, invalidated by input data/model/config dates.
Rates passed to the engine are fractions; the UI and exports label their units.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import sys
import threading

import numpy as np
import pandas as pd
import streamlit as st

from lib import data
from srt_ml import pricer as PX
from srt_ml import pricer_params as PP

data.use_deploy_pricer_files(PP)        # online: calibration tables from deploy/ (no-op locally)

FAMILIES = ("re", "ci", "con", "other")
FAMILY_LABELS = {"re": "Real estate", "ci": "C&I", "con": "Consumer", "other": "Other"}
GROUP_LABELS = {"top100": "Top 100", "hors_top100": "Smaller banks"}
REGION_LABELS = {
    "national": "National", "new_england": "New England", "middle_atlantic": "Middle Atlantic",
    "east_north_central": "East North Central", "west_north_central": "West North Central",
    "south_atlantic": "South Atlantic", "east_south_central": "East South Central",
    "west_south_central": "West South Central", "mountain": "Mountain", "pacific": "Pacific",
}
CRISIS_LABELS = {"snl": "S&L", "gfc": "GFC", "covid": "Covid"}
# Column names of production.bank_table() kept in banks_latest.parquet (checked against
# srt_ml.families.SHARE_COLUMNS in the tests; not imported here because srt_ml.families pulls in
# scikit-learn, about 4 s at the first page load).
SHARE_COLUMNS = {f: f"share_{f}" for f in FAMILIES}


class LocalDataRequired(FileNotFoundError):
    """The request needs the full local data (panel), absent from the online version."""


def fingerprint() -> tuple:
    """Cheap file metadata key: recalculations cannot reuse old model/data results."""
    paths = [data.ROOT / "config" / f for f in ("pricer.yaml", "features.yaml")]
    paths += sorted((data.ROOT / "models").glob("*"))
    paths += [data.ROOT / "data" / "processed" / f for f in (
        "panel.parquet", "nco_quarterly.parquet", "targets.parquet", *data.PRICER_FILES.values())]
    paths += [data.ROOT / "data" / "raw" / "fdic" / "manifest.json", data.DASH / "banks_latest.parquet"]
    if data.ONLINE:
        paths += [data.DEPLOY / "data" / "processed" / f for f in data.PRICER_FILES.values()]

    def name(p):
        return str(p.relative_to(data.ROOT)) if p.is_relative_to(data.ROOT) else str(p)
    return tuple((name(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file())


@st.cache_resource(show_spinner=False)
def _runtime() -> dict:
    return {"stamp": None, "lock": threading.RLock()}


def _synchronize(stamp: tuple) -> None:
    """Also invalidate the engine's in-process read caches after a data update."""
    runtime = _runtime()
    with runtime["lock"]:
        if runtime["stamp"] == stamp:
            return
        # Manual pricing must not import/train/load production models. Clear only
        # modules already used in this process; fresh imports have empty caches.
        for module, functions in {
            "production": ("_bank_table", "last_quarter_by_bank"),
            "families": ("bank_groups", "_family_loans", "last_full_quarter"),
            "panel": ("feature_columns",),
        }.items():
            loaded = sys.modules.get(f"srt_ml.{module}")
            if loaded is not None:
                for name in functions:
                    getattr(loaded, name).cache_clear()
        PP.load_config.cache_clear()
        PP.load.cache_clear()
        PP.factor.cache_clear()
        runtime["stamp"] = stamp


_REAL: dict = {}               # the unpatched production.predict_bank (see _engine_banks)


@st.cache_data(show_spinner=False, max_entries=128)
def _bank_prediction(cert: int, stamp: tuple) -> dict:
    from srt_ml import production
    return _REAL.get("predict_bank", production.predict_bank)(cert)


def prediction_from_row(r: pd.Series, latest_quarter: pd.Timestamp) -> dict:
    """The dictionary of production.predict_bank, rebuilt from one row of production.bank_table()
    (same columns in banks_latest.parquet). Percentages, None for missing values."""
    def num(v):
        return None if pd.isna(v) else float(v)

    def flag(v):
        return bool(v) if pd.notna(v) else False

    q = pd.Timestamp(r["REPDTE"])
    return {
        "cert": int(r["CERT"]), "name": None if pd.isna(r["NAME"]) else str(r["NAME"]),
        "state": None if pd.isna(r["STALP"]) else str(r["STALP"]),
        "quarter": str(q.date()), "is_latest_quarter": bool(q == latest_quarter),
        "group": str(r["group"]), "commercial": bool(r["commercial"]),
        "loss_total": num(r["loss_total"]), "loss_total_lgbm": num(r["lgbm_total"]),
        "hybrid_applied": bool(r["hybrid_applied"]),
        "loss_by_family": {f: num(r[f"loss_{f}"]) for f in FAMILIES},
        "loss_by_family_lgbm": {f: num(r[f"lgbm_{f}"]) for f in FAMILIES},
        "family_share": {f: num(r[SHARE_COLUMNS[f]]) for f in FAMILIES},
        "family_in_domain": {f: flag(r[f"in_{f}"]) for f in FAMILIES},
        "loss_total_from_families": num(r["loss_total_from_families"]),
        "risk_rank": None if pd.isna(r["rank_group"]) else int(r["rank_group"]),
        "n_group": None if pd.isna(r["n_group"]) else int(r["n_group"]),
        "risk_percentile": num(r["pct_group"]), "top_decile": bool(r["top_decile"]),
        "risk_percentile_all": num(r["pct_all"]), "top_decile_all": bool(r["top_decile_all"]),
        "in_domain": flag(r["in_total"]),
    }


@st.cache_data(show_spinner=False, max_entries=256)
def _snapshot_prediction(cert: int, stamp: tuple) -> dict | None:
    latest = data.banks_latest()
    rows = latest[latest["CERT"].eq(cert)]
    return None if rows.empty else prediction_from_row(rows.iloc[0], latest["REPDTE"].max())


def bank_prediction(cert: int) -> dict:
    """Same output as production.predict_bank (percentage units, risk ranking). Latest-report
    banks come from the prepared table (fast, also online) unless it predates a model or data
    change; older banks are computed by production.predict_bank from the local panel."""
    cert = int(cert)
    if data.ONLINE or not data.snapshots_stale():
        snap = _snapshot_prediction(cert, data._mtime("banks_latest.parquet"))
        if snap is not None:
            return snap
    if not data.has_local_sources():
        raise LocalDataRequired(f"CERT {cert} has no report in the latest quarter. Forecasts for former banks "
                                "and older call reports need the full local data; run the app locally.")
    stamp = fingerprint()
    _synchronize(stamp)
    return _bank_prediction(cert, stamp)


@contextlib.contextmanager
def _engine_banks(deal: PX.Deal):
    """price_deal looks the bank up with srt_ml.production.predict_bank. During a dashboard call it
    uses bank_prediction instead: the same numbers as the page shows, read from the prepared table
    (no panel needed online, no 5-second bank-table rebuild locally). Restored afterwards; the
    lock keeps concurrent sessions from interleaving the swap."""
    if deal.cert is None:          # manual losses: production is never imported
        yield
        return
    from srt_ml import production as PR
    with _runtime()["lock"]:
        original = PR.predict_bank
        _REAL.setdefault("predict_bank", original)
        PR.predict_bank = bank_prediction
        try:
            yield
        finally:
            PR.predict_bank = original


@st.cache_data(show_spinner=False, max_entries=12)
def _price(deal: PX.Deal, stamp: tuple) -> PX.PricingResult:
    with _engine_banks(deal):
        return PX.price_deal(deal, sensitivities=False, replays=False)


def price(deal: PX.Deal) -> PX.PricingResult:
    """Fast complete deal result; supplementary scenarios are loaded separately."""
    stamp = fingerprint()
    _synchronize(stamp)
    return _price(deal, stamp)


@st.cache_data(show_spinner=False, max_entries=12)
def _analysis(deal: PX.Deal, stamp: tuple) -> dict:
    result = _price(deal, stamp)
    thickness = deal.detach - deal.attach
    # Keep tranche thickness constant and include the actual attachment in the curve.
    attach = sorted({0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, float(deal.attach)})
    attach = [v for v in attach if v + thickness <= 1.0]
    grids = {
        "attach": attach,
        "rho_multiplier": sorted({0.5, 0.75, 1.0, 1.25, 1.5, 2.0, float(deal.rho_multiplier)}),
        "el_multiplier": sorted({0.5, 0.75, 1.0, 1.25, 1.5, 2.0, float(deal.el_multiplier)}),
    }
    with _engine_banks(deal):
        sensitivities = {field: PX.sensitivity(deal, field, values) for field, values in grids.items()}
        copulas = PX.compare_copulas(deal, dfs=(deal.student_df or PP.load_config()["pricer"]["student_df"],))
        replays = PX.replay_crises(deal, result)
        replays_segment = PX.replay_crises(deal, result, base="segment")
    group = GROUP_LABELS.get(result.bank["group"], result.bank["group"])
    regions = ", ".join(REGION_LABELS.get(k, k) for k in result.params["regions"])
    for table in (replays, replays_segment):
        table["label"] = table["scenario"].map(CRISIS_LABELS)
        table["segment"] = f"{group}, {'National' if result.bank['group'] == 'top100' else regions}"
    # replays: from the bank's own forecast (default); replays_segment: former 6c replay, for comparison
    return {"sensitivities": sensitivities, "copulas": copulas, "replays": replays, "replays_segment": replays_segment}


def analysis(deal: PX.Deal) -> dict:
    """Same simulation count/seed as the priced deal, cached per set of inputs."""
    stamp = fingerprint()
    _synchronize(stamp)
    return _analysis(deal, stamp)


@st.cache_data(show_spinner=False, max_entries=24)
def _replays(deal: PX.Deal, stamp: tuple, base: str | None) -> pd.DataFrame:
    result = _price(deal, stamp)
    with _engine_banks(deal):
        return PX.replay_crises(deal, result, lead=(False,), base=base)


def crisis_replays(deal: PX.Deal, base: str | None = None) -> pd.DataFrame:
    """Crisis replays only (one row per crisis, starting at the crisis's first year), without the
    sensitivities of analysis(): deterministic and fast. Used by the case study. `base`: None = the
    deal's replay_base (bank forecast by default), "segment" = the former segment long-run replay."""
    stamp = fingerprint()
    _synchronize(stamp)
    return _replays(deal, stamp, base)


def rebalance_mix(shares: dict[str, int], changed: str, value: int) -> dict[str, int]:
    """Keep the selected slider fixed; redistribute the remainder proportionally.

    Largest-remainder rounding makes the four displayed integer percentages sum to
    exactly 100, including all-zero previous weights and a 100% single-family pool.
    """
    if changed not in FAMILIES:
        raise ValueError("Unknown loan type")
    value = int(np.clip(value, 0, 100))
    other = [f for f in FAMILIES if f != changed]
    weights = np.array([max(0.0, float(shares.get(f, 0))) for f in other])
    if weights.sum() == 0:
        weights[:] = 1
    exact = (100 - value) * weights / weights.sum()
    counts = np.floor(exact).astype(int)
    for j in np.argsort(-(exact - counts), kind="stable")[:100 - value - int(counts.sum())]:
        counts[j] += 1
    out = {changed: value, **dict(zip(other, map(int, counts)))}
    return {f: out[f] for f in FAMILIES}


def warning_messages(result: PX.PricingResult) -> list[str]:
    """Translate every guard code; French engine strings never reach the dashboard."""
    cfg = PP.load_config()["pricer"]["guards"]
    plain = {
        "maturity": "Maturity is outside the usual 4–6 year SRT range.",
        "stale_bank": f"The bank's latest call report is {result.bank.get('quarter')}; its forecast is stale "
                      "and has no current group-level calibration.",
        "bank_out_of_domain": "This bank is outside the training domain: less than $10m of loans "
                              "in 2026 dollars.",
        "top_decile": f"Riskiest decile: rank {result.bank.get('risk_rank')} of {result.bank.get('n_group')} "
                      f"in its size group. Consider a {cfg['top_decile_el_multiplier']:g}× loss stress "
                      f"({cfg['near_failure_el_multiplier']:g}× near failure); no stress is applied automatically. "
                      "The failure-warning evidence was not validated separately for the top 100.",
        "weak_families": "Consumer and other loans exceed 50% of the pool: these are the least reliable "
                         "loan-type forecasts at bank level.",
        "pd_cap": f"Expected losses exceed the LGD-based limit. Annual default probability is capped "
                  f"at {cfg['el_cap_pd']:.0%} in the simulation.",
        "small_pool": f"Pool below ${cfg['small_pool_usd'] / 1e6:g}m: the large-pool assumption may be weak. "
                      "Enter the number of loans to include individual default risk.",
    }
    messages = []
    for code in result.warning_codes:
        if code in plain:
            messages.append(plain[code])
            continue
        family = code.rsplit("_", 1)[-1]
        label = FAMILY_LABELS.get(family, family)
        if code.startswith("family_out_of_domain_"):
            message = f"{label}: this loan type is outside the bank's training domain. " \
                      "Enter an investor estimate for its annual expected loss."
        elif code.startswith("override_gap_"):
            message = f"{label}: the investor loss estimate differs materially from the bank forecast."
        elif code.startswith("negative_el_"):
            message = f"{label}: a negative forecast (net recoveries) is floored at zero for pricing."
        elif code.startswith("basel_lower_"):
            message = f"{label}: Basel ρ (comparison) is lower than estimated ρ and gives a thinner loss tail."
        else:
            message = f"Model guard triggered: {code.replace('_', ' ')}. Review the deal assumptions."
        messages.append(message)
    return messages


def comparison_row(deal: PX.Deal, result: PX.PricingResult) -> dict:
    """A compact, English snapshot suitable for a transposed side-by-side table."""
    return {
        "Bank / CERT": f"{result.bank.get('name') or 'Manual inputs'} / {deal.cert or 'Manual'}"
                       if deal.cert is not None else "Manual inputs",
        "Pool ($m)": f"{deal.pool_notional / 1e6:,.1f}",
        "Loan mix": " / ".join(f"{FAMILY_LABELS[f]} {v:.0%}" for f, v in deal.shares.items() if v),
        "Regions": ", ".join(f"{REGION_LABELS.get(k, k)} {v:.0%}" for k, v in result.params["regions"].items()),
        "Attachment / detachment": f"{deal.attach:.2%} / {deal.detach:.2%}",
        "Maturity": f"{deal.maturity} years",
        "Required yield": f"{result.params['required_yield']:.2%}",
        "Pool quality": f"{deal.pool_quality:.2f}×",
        "Amortization": f"{deal.amortization:.1%}",
        "Copula": "Gaussian" if deal.copula == "gaussian" else f"Student ν={result.params['student_df']:g}",
        "ρ multiplier": f"{deal.rho_multiplier:.2f}×",
        "Loss multiplier": f"{deal.el_multiplier:.2f}×",
        "Simulations": f"{result.params['n_sims']:,}",
        "Tail criterion": "Enabled" if getattr(result, "tail_enabled", False) else "Disabled",
        "Fair coupon": f"{result.fair_coupon:.2%}",
        "Proposed coupon": "Not proposed" if deal.coupon is None else f"{deal.coupon:.2%}",
        "Verdict": result.verdict,
        "Margin (bp)": "—" if result.margin_bp is None else f"{result.margin_bp:+.1f}",
        "Expected tranche loss": f"{result.tranche['mean']:.2%}",
        "VaR / ES 95": f"{result.tranche['var95']:.2%} / {result.tranche['es95']:.2%}",
        "VaR / ES 99": f"{result.tranche['var99']:.2%} / {result.tranche['es99']:.2%}",
        "Wipeout probability": f"{result.tranche['prob_wipeout']:.2%}",
        "Mean / p5 / p1 IRR": " / ".join(f"{result.irr[k]:.2%}" for k in ("mean", "p5", "p1")),
        "Tail-implied coupon": f"{result.tail_coupon:.2%}" if result.tail_coupon is not None else "—",
    }


def export_files(deal: PX.Deal, result: PX.PricingResult) -> dict[str, bytes]:
    """Metrics with explicit units, annual cash flows, and a reproducible text summary."""
    rows = []

    def metric(scope, name, value, unit):
        rows.append({"section": scope, "metric": name, "value": value, "unit": unit})

    for name in ("fair_coupon", "fair_coupon_se", "coupon_used", "tail_coupon", "min_coupon", "irr_floor", "npv"):
        metric("pricing", name, getattr(result, name), "fraction")
    metric("pricing", "proposed_coupon", deal.coupon, "fraction")
    metric("pricing", "margin", result.margin_bp, "basis points")
    metric("pricing", "verdict", result.verdict, "text")
    metric("pricing", "tail_criterion_enabled", getattr(result, "tail_enabled", False), "boolean")
    for scope in ("tranche", "pool", "irr"):
        for name, value in getattr(result, scope).items():
            metric(scope, name, value, "fraction")
    for name, value in dataclasses.asdict(deal).items():
        if isinstance(value, dict):
            for key, v in value.items():
                metric("input", f"{name}.{key}", v, "fraction" if name in {
                    "shares", "regions", "el_year1", "longrun", "lgd", "rho_override"} else "value")
        else:
            unit = "USD" if name == "pool_notional" else "years" if name == "maturity" else "value"
            metric("input", name, value, unit)
    # Values used by the engine are useful when the Deal contains None/defaults.
    for name, value in result.params.items():
        if name == "rho_mode_label":
            value = "Basel ρ (comparison)" if deal.rho_mode == "basel" else "Estimated ρ"
        metric("resolved", name, json.dumps(value) if isinstance(value, dict) else value, "value")
    for _, row in result.families.iterrows():
        for name, value in row.items():
            if name != "family":
                metric("loan_type", f"{row['family']}.{name}", value,
                       "loans" if name == "n_loans" else "fraction")
    for _, row in result.el_by_year.iterrows():
        for name, value in row.items():
            if name != "year":
                metric("annual_loss_rate", f"year_{int(row['year'])}.{name}", value, "fraction per year")
    metrics_csv = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
    cashflows = result.cashflows.rename(columns={
        "pool_loss": "pool_loss_fraction_initial_pool", "pool_loss_cum": "cumulative_pool_loss_fraction",
        "pool_balance": "pool_balance_fraction_initial_pool", "tranche_loss": "tranche_loss_fraction_initial_tranche",
        "notional_begin": "beginning_notional_fraction_initial_tranche",
        "coupon": "coupon_fraction_initial_tranche", "redemption": "redemption_fraction_initial_tranche",
        "cash_flow": "cash_flow_fraction_initial_tranche", "present_value": "present_value_fraction_initial_tranche",
        "discount": "discount_factor",
    })
    lines = ["SRT-ML | DEAL PRICING SUMMARY", "", *[f"{k}: {v}" for k, v in comparison_row(deal, result).items()],
             "", f"IRR evaluated at coupon: {result.coupon_used:.4%}",
             f"Tail floor (p5 IRR): {result.irr_floor:.2%}" if result.irr_floor is not None else "Tail floor: disabled",
             f"Monte Carlo standard error of fair coupon: {result.fair_coupon_se * 1e4:.2f} bp",
             f"Seed: {result.params['seed']}", "", "INPUTS (rates in fractions, amounts in USD):",
             json.dumps(dataclasses.asdict(deal), indent=2, ensure_ascii=False),
             "", "GUARDRAILS:", *(warning_messages(result) or ["No model guardrails triggered."]),
             "", "Annual coupons are paid on beginning-of-year remaining tranche principal.",
             "The required yield is a total annual return, not a spread.",
             "Forecasts and scenarios describe physical probabilities; this is not a market quote.",
             "Tail-implied coupon is informational unless the optional tail criterion is enabled."]
    return {"metrics.csv": metrics_csv, "cashflows.csv": cashflows.to_csv(index=False).encode("utf-8-sig"),
            "summary.txt": ("\n".join(lines) + "\n").encode("utf-8")}
