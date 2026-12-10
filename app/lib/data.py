"""Data access of the dashboard (brique 8a, online mode 8d): reads ONLY small prepared files.

Local run: data/dashboard/, built by scripts/build_dashboard_data.py (about a minute). Online run
(Streamlit Community Cloud, no data/raw nor data/processed): deploy/data/dashboard/, a versioned copy
made by scripts/build_deploy.py. The pricer's calibration tables are then read from
deploy/data/processed/ (see use_deploy_pricer_files). Every read is cached with st.cache_data and
keyed on the file's modification time, so a rebuild (Update data button) is picked up without
restarting the app. Models (pricer, bank forecasts on demand) are loaded once per process.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
ONLINE_ENV = "SRT_DASHBOARD_ONLINE"
# Pricer calibration tables (brick 6a) needed online, copied to deploy/data/processed/.
PRICER_FILES = {"ANNUAL_FILE": "pricer_annual_rates.parquet", "LONGRUN_FILE": "pricer_longrun.parquet",
                "RHO_FILE": "pricer_rho.parquet", "RETAINED_FILE": "pricer_rho_retained.parquet",
                "FACTOR_FILE": "pricer_factor.json"}
REQUIRED = ["meta.json", "losses_history.parquet", "group_forecast.parquet", "banks_latest.parquet",
            "bank_index.parquet", "state_forecast.parquet", "macro.parquet", "model_metrics.parquet",
            "model_dollar_series.parquet", "feature_catalog.parquet"]
BUILD_COMMAND = "uv run python scripts/build_dashboard_data.py"
AGGREGATE_FORECAST_HELP = (
    "The aggregate forecast is the gross-loan-weighted mean of retained bank forecasts for the "
    "next four quarters, using banks in the model domain with positive gross loans and an available "
    "forecast on the latest call-report date. Each bank's weight is its FDIC gross loan balance "
    "(LNLSGR) on that date. The retained forecast includes the production hybrid adjustment. "
    "The state map uses the median bank forecast by default; it is a separate geographic view."
)


def is_online() -> bool:
    """True when the app runs without the raw data (online deployment with light data) or when
    SRT_DASHBOARD_ONLINE=1 (to preview the online version locally): the Update data button is then
    disabled and every read goes to deploy/."""
    if os.environ.get(ONLINE_ENV) == "1":
        return True
    return not (ROOT / "data" / "raw" / "fdic" / "manifest.json").exists()


def is_hosted() -> bool:
    """True on Streamlit Community Cloud (the repository is mounted under /mount/src) or when
    SRT_DASHBOARD_ONLINE=1. A fresh local copy also runs on the light data (ONLINE) but is not hosted:
    there the Update data button stays available, and asks for a FRED key."""
    return os.environ.get(ONLINE_ENV) == "1" or ROOT.as_posix().startswith("/mount/src")


ONLINE = is_online()
HOSTED = is_hosted()
DASH =DEPLOY / "data" / "dashboard" if ONLINE else ROOT / "data" / "dashboard"


def use_deploy_pricer_files(pricer_params) -> None:
    """Online only: point the pricer's calibration paths (srt_ml.pricer_params constants, read at
    call time) to deploy/data/processed/. The brick 6 module itself is unchanged."""
    if not ONLINE:
        return
    for attr, name in PRICER_FILES.items():
        setattr(pricer_params, attr, DEPLOY / "data" / "processed" / name)


def missing_files() -> list[str]:
    return [f for f in REQUIRED if not (DASH / f).exists()]


def _mtime(name: str) -> tuple[int, int]:
    p = DASH / name
    return (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else (0, 0)


def source_fingerprint() -> list[list]:
    """Metadata only: detect a changed source without loading or rebuilding the panel."""
    paths = list((ROOT / "models").glob("*"))
    paths += list((ROOT / "config").glob("*.yaml"))
    paths += list((ROOT / "data" / "processed").glob("*.parquet"))
    paths += list((ROOT / "data" / "raw").glob("*/manifest.json"))
    return [[p.relative_to(ROOT).as_posix(), p.stat().st_mtime_ns, p.stat().st_size]
            for p in sorted(paths) if p.is_file()]


def snapshots_stale() -> bool:
    previous = meta().get("source_fingerprint")
    # A hosted deployment intentionally has no local source panel.
    return bool(previous and not ONLINE and previous != source_fingerprint())


def has_local_sources() -> bool:
    """The full local data (panel, raw call reports) exist: historical banks and rebuilds possible."""
    return not ONLINE and (ROOT / "data" / "processed" / "panel.parquet").exists()


@st.cache_data(show_spinner=False, max_entries=64)
def _parquet(name: str, mtime: tuple) -> pd.DataFrame:
    return pd.read_parquet(DASH / name)


@st.cache_data(show_spinner=False, max_entries=16)
def _json(name: str, mtime: tuple) -> dict:
    return json.loads((DASH / name).read_text(encoding="utf-8"))


def table(name: str) -> pd.DataFrame:
    """Any parquet file of data/dashboard/ (cached). Do not modify the returned frame in place."""
    return _parquet(name, _mtime(name))


def meta() -> dict:
    return _json("meta.json", _mtime("meta.json")) if (DASH / "meta.json").exists() else {}


def losses_history() -> pd.DataFrame:
    """Fed charge-off rate by size, wide: date, top100, hors_top100, toutes (% annualised, SA)."""
    h = table("losses_history.parquet")
    return h.pivot_table(index="date", columns="series", values="value").reset_index()


def group_forecast() -> pd.DataFrame:
    return table("group_forecast.parquet").set_index("group")


def banks_latest() -> pd.DataFrame:
    return table("banks_latest.parquet")


def bank_index() -> pd.DataFrame:
    return table("bank_index.parquet")


def state_forecast(scope: str = "hors_top100", aggregation: str = "median") -> pd.DataFrame:
    """State-of-headquarters view: median by default, loan-weighted mean on request."""
    if aggregation not in ("median", "weighted"):
        raise ValueError("State aggregation must be 'median' or 'weighted'.")
    s = table("state_forecast.parquet")
    s = s[s["scope"] == scope].copy()
    s["forecast"] = s[f"forecast_{aggregation}"]
    return s


def macro() -> pd.DataFrame:
    return table("macro.parquet")


def model_metrics() -> pd.DataFrame:
    return table("model_metrics.parquet")


def model_dollar_series() -> pd.DataFrame:
    return table("model_dollar_series.parquet")


def feature_catalog() -> pd.DataFrame:
    return table("feature_catalog.parquet")


@st.cache_resource(show_spinner="Loading production models…")
def production_models() -> dict:
    """The 5 LightGBM production models (total + 4 loan families), loaded once per process."""
    from srt_ml import production
    return production.load_all()


def clear_caches() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()


# --------------------------------------------------------------------------------------------
# Formatting helpers for timestamps
# --------------------------------------------------------------------------------------------
def fmt_date(s: str | None, with_time: bool = False) -> str:
    if not s:
        return "–"
    t = pd.Timestamp(s)
    return t.strftime("%d %b %Y %H:%M") if with_time else t.strftime("%d %b %Y")


def fmt_quarter(s: str | None) -> str:
    if not s:
        return "–"
    if "Q" in str(s):
        y, q = str(s).split("Q")
        return f"Q{q} {y}"
    t = pd.Timestamp(s)
    return f"Q{t.quarter} {t.year}"
