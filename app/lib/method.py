"""Small, reproducible method snapshots; read-only access to the existing source data."""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from lib import data


def cleaning_funnel(targets: pd.DataFrame, raw_count: int) -> pd.DataFrame:
    """Ordered, overlapping-condition filters, computed from actual target rows."""
    if raw_count != len(targets):
        raise ValueError("Raw FDIC and target row counts differ; rebuild the panel before dashboard data.")
    scope = ~(targets.BKCLASS.isin(["SB", "SL"]) & targets.REPDTE.lt("1989-10-01"))
    available = scope & targets.target_total.notna()
    domain = available & targets.eligible
    if int(domain.sum()) != int(targets.eligible.sum()):
        raise ValueError("Target eligibility is inconsistent with the dashboard funnel.")
    return pd.DataFrame([
        {"stage": "Raw call reports", "rows": raw_count,
         "definition": "All downloaded FDIC bank-quarter records; one CERT × report date."},
        {"stage": "Reporting scope", "rows": int(scope.sum()),
         "definition": "Exclude SB/SL thrifts whose future loss window starts before 1990."},
        {"stage": "Target available", "rows": int(available.sum()),
         "definition": "At least two consecutive future quarters and a computable loss/loan ratio."},
        {"stage": "Model domain", "rows": int(domain.sum()),
         "definition": "Eligible target rows, including the $10m gross-loan floor in 2026 dollars."},
    ])


def build_snapshots() -> dict[str, pd.DataFrame]:
    from srt_ml import panel as P
    raw = data.ROOT / "data" / "raw"
    targets = pd.read_parquet(P.TARGETS_FILE, columns=["CERT", "REPDTE", "BKCLASS", "target_total", "eligible"])
    count = sum(pq.ParquetFile(p).metadata.num_rows for p in (raw / "fdic" / "financials").glob("*.parquet"))
    funnel = cleaning_funnel(targets, count)
    panel, fed = P.commercial_rates(), P.fed_rates()
    parts = []
    for key, group in [("all", "toutes"), ("top100", "top100"), ("rest", "hors_top100")]:
        joined = pd.concat([panel[key].rename("panel"), fed[key].rename("fed")], axis=1).dropna()
        joined.index = joined.index.to_timestamp(how="end").normalize()
        parts.append(joined.rename_axis("date").reset_index().assign(group=group, series_id=P.FED_SERIES[key]))
    coverage = [{"source": "FDIC call reports", "first": targets.REPDTE.min(), "last": targets.REPDTE.max(),
                 "frequency": "Quarterly", "role": "Bank accounts, loan losses, exposures and model features"}]
    fred = pd.read_parquet(raw / "fred" / "fred_long.parquet", columns=["date"])
    coverage.append({"source": "FRED", "first": pd.to_datetime(fred.date).min(),
                     "last": pd.to_datetime(fred.date).max(), "frequency": "Daily / weekly / monthly / quarterly",
                     "role": "Fed loss benchmarks; labour market, interest rates, prices and state macro"})
    # 10/12 evening: the market-price axis (trading-signal study) is abandoned; its cached prices are still
    # downloaded by the data pipeline but are no longer listed on the dashboard (see visible_sources).
    return {"method_funnel.parquet": funnel, "method_control.parquet": pd.concat(parts, ignore_index=True),
            "method_sources.parquet": pd.DataFrame(coverage)}


# Sources shown on Data and method. Snapshots built before 10/12 evening (data/dashboard, deploy/) still hold a
# market-price row: it is dropped at display time, so no rebuild is needed.
HIDDEN_SOURCE_WORDS = ("Yahoo", "yfinance", "KRE", "SPY", "HYG")
SOURCE_DOWNLOAD_KEY = {"FDIC call reports": "fdic", "FRED": "fred"}     # meta.json entry of each source's download


def visible_sources(sources: pd.DataFrame) -> pd.DataFrame:
    """Coverage rows shown on the page: the abandoned market-price source is left out."""
    pattern = r"\b(?:" + "|".join(HIDDEN_SOURCE_WORDS) + r")\b"
    keep = ~sources["source"].astype(str).str.contains(pattern, case=False, regex=True)
    return sources[keep].reset_index(drop=True)


HYBRID_TARGETS = {"total": "total loss", "re": "real estate", "ci": "C&I", "con": "consumer", "other": "other loans"}
HYBRID_GROUPS = {"top100": "top 100", "hors_top100": "smaller banks"}
HYBRID_RULE = ("Hybrid versus raw LightGBM is treated as a hyperparameter (brick 5e): in every historical fold it "
               "is chosen separately for each target and size group on that fold's internal validation window "
               "(the last 12 training quarters, same publication gap), by dollar-weighted error, then applied to "
               "the test year. Production repeats the choice on the most recent window.")


def hybrid_choice_text(hybrid: dict | None) -> str:
    """Current production choice (models/hybrid.json, copied into meta.json by the data builder)."""
    apply = (hybrid or {}).get("apply")
    if not apply:
        return "The current hybrid choice is unavailable: rebuild the dashboard data after `production train`."
    parts = []
    for key, name in HYBRID_TARGETS.items():
        groups = [g for g in HYBRID_GROUPS if g in apply.get(key, [])]
        if len(groups) == len(HYBRID_GROUPS):
            parts.append(f"{name}: hybrid in both groups")
        elif not groups:
            parts.append(f"{name}: raw LightGBM in both groups")
        else:
            parts.append(f"{name}: hybrid for {HYBRID_GROUPS[groups[0]]} only")
    first, last = (hybrid.get("validation") or [None, None])[:2]
    window = f" ({first} to {last})" if first and last else ""
    return f"Current choice on the latest validation window{window}: " + "; ".join(parts) + "."


def control_stats(frame: pd.DataFrame) -> dict:
    matched = frame[["panel", "fed"]].dropna()
    return {"n": len(matched), "corr": matched.panel.corr(matched.fed),
            "mae": (matched.panel - matched.fed).abs().mean()}
