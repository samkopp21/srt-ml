"""Prepared historical evaluation tables; no training or prediction at page load.

Only build_snapshots reads the large stored forecast files. Page interactions read the
small tables through lib.data, invalidated by their modification time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from lib import charts as C, components, data, sidebar

KEYS = ["CERT", "REPDTE"]
GROUPS = {"toutes": "All banks", "top100": "Top 100", "hors_top100": "Smaller banks"}
MODELS = {"retained": "Retained rule", "lgbm": "Raw LightGBM", "rf": "Random forest",
          "lasso": "LASSO", "naive": "Naive bank forecast", "ar_panel": "AR panel (t)",
          "ar_panel_lag1": "AR panel (t−1)", "b4_ar": "Fed AR (t−1)"}
PERIODS = {"2000-2025": "Full sample · 2000–2025", "2000-06": "Before GFC · 2000–2006",
           "crise 2007-10": "GFC · 2007–2010", "2011-19": "After GFC · 2011–2019",
           "Covid 2020-21": "Covid · 2020–2021", "2022-25": "Recent · 2022–2025"}
YEARS = {"2000-2025": (2000, 2025), "2000-06": (2000, 2006), "crise 2007-10": (2007, 2010),
         "2011-19": (2011, 2019), "Covid 2020-21": (2020, 2021), "2022-25": (2022, 2025)}
SNAPSHOTS = ("performance_bank_metrics.parquet", "performance_dollars.parquet",
             "performance_roc.parquet", "performance_alerts.parquet")
# Stored model shown as "Retained rule": since brick 5e, the hybrid-or-raw choice made in each fold on
# its internal validation window ("selected" in bank_forecasts_5d_total.parquet), not the fixed 5d rule.
RETAINED_SOURCE = "selected"


def build_snapshots() -> dict[str, pd.DataFrame]:
    """Use saved OOS forecasts with the original evaluation definitions."""
    from srt_ml import evaluation as E, families as F, robustness as R

    base = E.load_forecasts(["naive", "lgbm", "rf", "lasso"])
    retained = E.load_forecasts([RETAINED_SOURCE], F.fc_file("total")).assign(model="retained")
    fc = pd.concat([base, retained], ignore_index=True)
    weights = pd.read_parquet(E.P.OUT_FILE, columns=[*KEYS, E.WEIGHT])
    groups = F.bank_groups()[[*KEYS, "group"]]
    grouped = fc.merge(groups, on=KEYS, how="left", validate="many_to_one")
    metric_parts = []
    for group in GROUPS:
        selected = grouped if group == "toutes" else grouped[grouped["group"] == group]
        metrics = E.bank_metrics(selected[E.FORECAST_COLUMNS], weights).assign(group=group)
        bounds = selected.groupby("model")["REPDTE"].agg(first="min", last="max")
        metric_parts.append(metrics.join(bounds, on="model"))
    metrics = pd.concat(metric_parts, ignore_index=True)
    dollars = R.dollar_all(fc)
    dollars = dollars[dollars["model"].isin(MODELS)].reset_index(drop=True)
    alert_frame = R.alert_frame(fc, models=("lgbm", "naive", "rf", "retained"))
    stats = R.alert_stats(alert_frame)
    roc_parts, alert_rows = [], []
    for model, values in stats.items():
        rows = alert_frame[alert_frame["model"] == model]
        fail_rows = rows[rows["failure"].astype(bool)]
        alert_rows.append({"model": model, "n": values["n"], "n_fail": values["n_fail"],
                           "n_failure_banks": fail_rows["CERT"].nunique(),
                           "auc": values["auc_fail"], "top_decile_share": values["fail_top_decile"],
                           "first": rows["REPDTE"].min(), "last": rows["REPDTE"].max()})
        fpr, tpr = values["roc_fail"]
        roc_parts.append(pd.DataFrame({"model": model, "fpr": fpr, "tpr": tpr}))
    return dict(zip(SNAPSHOTS, (metrics, dollars, pd.concat(roc_parts, ignore_index=True),
                               pd.DataFrame(alert_rows))))


def select_dollars(series: pd.DataFrame, group: str, period: str) -> pd.DataFrame:
    """Filter by forecast-origin date, not the end of the future loss window."""
    a, b = YEARS[period]
    return series[(series["group"] == group) & series["REPDTE"].dt.year.between(a, b)].copy()


def dollar_metrics(series: pd.DataFrame) -> pd.DataFrame:
    """Errors of stored aggregate rates, with each quarter equally weighted."""
    from srt_ml import evaluation as E
    result = E.series_metrics(series, periods={"selected": (1900, 2200)})
    # The Fed AR has a different realised target from the bank naive. A relative R²
    # against that naive would mix target definitions, so keep its absolute errors only.
    result.loc[result["model"] == "b4_ar", "r2_vs_naive"] = np.nan
    return result


def plot_frame(series: pd.DataFrame, comparison: str) -> pd.DataFrame:
    """Keep the distinct Fed realised target visible whenever Fed AR is selected."""
    wanted = list(dict.fromkeys(["retained", comparison, "ar_panel"]))
    wide = series[series["model"].isin(wanted)].pivot(index="REPDTE", columns="model", values="forecast")
    wide["realized"] = series[series["model"] == "retained"].set_index("REPDTE")["realized"]
    if comparison == "b4_ar":
        wide["fed_realized"] = series[series["model"] == "b4_ar"].set_index("REPDTE")["realized"]
    return wide.reset_index()


def roc_frame(roc: pd.DataFrame, chosen: str) -> pd.DataFrame:
    """Keep every stored ROC point, including vertical segments at tied FPR values."""
    pieces = [roc.loc[roc.model == model, ["fpr", "tpr"]].rename(
        columns={"fpr": "false_positive", "tpr": model}) for model in (chosen, "naive")]
    pieces.append(pd.DataFrame({"false_positive": [0.0, 1.0], "chance": [0.0, 1.0]}))
    return pd.concat(pieces, ignore_index=True)


def _metric_table(metrics: pd.DataFrame, models: list[str], *, bank: bool) -> None:
    m = metrics[metrics["model"].isin(models)].copy()
    m["Model"] = m["model"].map(MODELS)
    m = m.rename(columns={"n": "Bank-quarters" if bank else "Quarters", "rmse": "RMSE (pp)",
                          "mae": "MAE (pp)", "r2_vs_naive": "R² vs naive"})
    cols = ["Model", "RMSE (pp)", "MAE (pp)", "R² vs naive", "Bank-quarters" if bank else "Quarters"]
    components.html_table(m[cols], {"RMSE (pp)": "{:.3f}", "MAE (pp)": "{:.3f}",
                                    "R² vs naive": "{:+.2f}", cols[-1]: "{:,.0f}"})


LIMITS = ("Limits: the models did not anticipate the onset of the GFC; they reacted with a lag. "
          "During Covid, rising macro stress produced a loss surge that did not materialise. "
          "Extreme specialist lenders dominate some bank-level errors. Hybrid choices use each fold's "
          "past validation window only; results are historical evidence, not a guarantee for a new crisis.")


def render() -> None:
    if not components.require_data():
        return
    missing = [name for name in SNAPSHOTS if not (data.DASH / name).exists()]
    if missing:
        st.error("Historical evaluation tables are missing: " + ", ".join(missing) +
                 ". Rebuild the dashboard files from the existing saved forecasts.")
        return
    bank, dollars = data.table(SNAPSHOTS[0]), data.table(SNAPSHOTS[1])
    from lib import case_study
    alerts_first = case_study.focus("Model performance")      # step 6 of the case study: the 84% first
    if alerts_first:
        a, b = st.columns([1, 1.25])
        _render_alerts(a, b)
    # ---------- one line: selectors and key figures ----------
    left, middle, right, band = st.columns([0.85, 1.05, 1.05, 3.4], vertical_alignment="bottom")
    with left:
        group = st.selectbox("Bank group", list(GROUPS), format_func=GROUPS.get, key="performance_group",
                             help="Banks whose forecasts are evaluated: all banks, the 100 largest or the smaller banks.")
    with middle:
        period = st.selectbox("Forecast-origin period", list(PERIODS), format_func=PERIODS.get,
                              key="performance_period",
                              help="Dates at which the forecasts were made (not the dates of the losses). Each "
                                   "test year was forecast by a model trained only on earlier data.")
    with right:
        comparison_key = st.selectbox(
            "Comparison model", ["sidebar", "lgbm", "rf", "lasso", "naive", "ar_panel_lag1", "b4_ar"],
            format_func=lambda m: "Sidebar back-test model" if m == "sidebar" else MODELS[m],
            key="performance_model",
            help="Model drawn in blue next to the retained rule (amber) and the AR panel benchmark (violet).")
    comparison = sidebar.selected_model() if comparison_key == "sidebar" else comparison_key
    selected = select_dollars(dollars, group, period)
    needed = {"retained", comparison, "ar_panel", "naive"}
    if not needed <= set(selected["model"]):
        st.warning("No complete historical comparison is available for this selection. Missing models: " +
                   ", ".join(MODELS[m] for m in sorted(needed - set(selected["model"]))) + ".")
        return
    dm = dollar_metrics(selected)
    bm = bank[(bank["group"] == group) & (bank["period"] == period)]
    if "retained" not in set(bm["model"]):
        st.warning("Retained bank-level metrics are unavailable for this group and period.")
        return
    dr, br = dm.set_index("model").loc["retained"], bm.set_index("model").loc["retained"]
    with band:
        C.kpi_tiles([
            C.Tile("Retained · dollar RMSE", f"{dr.rmse:.3f}", "pp", "l", f"{int(dr.n)} quarters · {GROUPS[group]}", "accent"),
            C.Tile("Retained · bank RMSE", f"{br.rmse:.3f}", "pp", "m", f"{int(br.n):,} bank-quarters"),
            C.Tile("Retained · bank R²", f"{br.r2_vs_naive:+.2f}", "", "m", "vs naive bank forecast"),
        ])

    # ---------- main chart and the two error tables ----------
    frame = plot_frame(selected, comparison)
    lines = [C.Series("realized", "Realised panel losses", "gray", dash="dash"),
             C.Series("retained", "Retained rule", emphasis=True),
             C.Series(comparison, MODELS[comparison], "blue"),
             C.Series("ar_panel", "AR panel (t)", "violet", dash="dot")]
    if comparison == "b4_ar":
        lines.append(C.Series("fed_realized", "Realised Fed losses", "teal", dash="dash"))
    start, end = selected["REPDTE"].min(), selected["REPDTE"].max()
    models = list(dict.fromkeys(["retained", comparison, "naive", "ar_panel"]))
    chart, tables = st.columns([1.6, 1])
    with chart:
        C.show(C.line_chart(frame, "REPDTE", lines, title="Forecasts and subsequent realised losses",
                            subtitle=f"{GROUPS[group]} · %, next four quarters · origins {data.fmt_quarter(str(start))}–{data.fmt_quarter(str(end))}",
                            y_title="Annualised net charge-off rate (%)", end_labels=False, crises=True,
                            source="Saved out-of-sample forecasts, bricks 4 / 5c / 5d", height=360),
               key="performance_history")
    with tables:
        components.section("Errors per bank", "uncapped targets · quarter weights")
        _metric_table(bm, models, bank=True)
        components.section("Errors in dollars", "commercial-bank aggregate rates")
        _metric_table(dm, models, bank=False)

    # ---------- periods and early warning side by side ----------
    period_names = ["2000–06", "GFC 2007–10", "2011–19", "Covid 2020–21", "2022–25"]
    comparison_table = pd.DataFrame([
        dollar_metrics(select_dollars(dollars, group, p)).set_index("model")["rmse"]
        for p in list(PERIODS)[1:]], index=period_names)
    plot_models = list(dict.fromkeys(["retained", comparison, "ar_panel"]))
    periods_col, alerts_col = st.columns([1, 1]) if not alerts_first else (st.container(), None)
    with periods_col:
        C.show(C.bar_chart(period_names, {MODELS[m]: comparison_table[m].tolist() for m in plot_models},
                           title="Errors by forecast-origin period",
                           subtitle=f"{GROUPS[group]} · dollar RMSE, percentage points · lower is better",
                           unit="pp", colors={"Retained rule": "amber", MODELS[comparison]: "blue", "AR panel (t)": "violet"},
                           source="Saved forecasts; full future windows through Q2 2025", height=350),
               key="performance_periods")
    if alerts_col is not None:
        _render_alerts(alerts_col, alerts_col)

    # ---------- About this view ----------
    with components.about():
        components.about_section("Benchmarks")
        st.caption("AR panel (t) uses the same quarter of call-report information as the bank models: "
                   "this is the fair aggregate benchmark. Fed AR (t−1) and AR panel (t−1) have one quarter "
                   "less information. Fed AR is evaluated against the Fed's own realised series; "
                   "the other models use the panel target.")
        components.about_section("Error tables")
        st.caption("Errors per bank: includes eligible commercial banks and thrifts. AR models have no bank-level "
                   "predictions. Top 100 uses the commercial-bank asset threshold for thrifts too.")
        st.caption("Errors in dollars: loan-weighted rates, not dollar amounts. Commercial banks only (N, NM, SM); "
                   "top 100 is recomputed by assets each quarter.")
        _render_definitions()
        components.about_section("Limits")
        st.caption(LIMITS)


def _render_definitions() -> None:
    """Metric definitions (inside the About this view menu)."""
    components.about_section("Metric definitions, dates and retained rule")
    st.markdown("**RMSE** is the square root of the weighted mean squared error; **MAE** is the weighted "
                "mean absolute error. Both are in percentage points (pp): lower is better. "
                "**R² vs naive** = 1 − model squared error / naive squared error; positive means improvement.")
    st.markdown("Bank metrics retain the original `weight_quarter` weights (each quarter has equal total "
                "weight before selecting a size group). They run through Q4 2025; the final Q3/Q4 2025 "
                "targets use three/two future quarters and are annualised. Dollar metrics stop at Q2 2025 "
                "so every target window has four quarters. Periods refer to the forecast origin, not the "
                "loss-realisation date.")
    st.markdown("For historical dollar forecasts, each bank is weighted by its loans at the forecast origin. "
                "Realised losses use average loans over the future target window; aggregate forecasts are "
                "floored at zero. Unlike the production Overview, this evaluation uses the historical "
                "commercial-bank scope of control 3f. Fed targets are the mean of seasonally adjusted "
                "quarterly rates and use a changing holding-company population.")
    st.markdown("**Retained total-loss rule (brick 5e):** in each test fold, separately for the top 100 "
                "and smaller banks, either raw LightGBM or the hybrid (LightGBM multiplied by the same-fold "
                "AR-panel / LightGBM aggregate ratio) is chosen on that fold's internal validation window "
                "only (dollar error over the last 12 training quarters, same publication gap). No test-year "
                "data enters the choice. The fixed rule of brick 5d, picked after inspecting test periods, "
                "is no longer used.")


def _render_alerts(head, chart_col) -> None:
    """Early-warning block: section, selector and tiles in `head`, ROC chart in `chart_col` (the same
    column on the normal layout; side by side at the top for step 6 of the case study)."""
    alerts, roc = data.table(SNAPSHOTS[3]), data.table(SNAPSHOTS[2])
    with head:
        if alerts.empty or roc.empty:
            components.section("Early warning", "fixed evaluation scope · 2007–2011 test folds")
            st.warning("The stored early-warning evaluation is unavailable; no failure statistic can be displayed.")
            return
        a = alerts.set_index("model")
        if not {"lgbm", "naive"} <= set(a.index) or not {"lgbm", "naive"} <= set(roc.model):
            components.section("Early warning", "fixed evaluation scope · 2007–2011 test folds")
            st.warning("The LightGBM / naive early-warning comparison is incomplete in the stored results.")
            return
        raw = a.loc["lgbm"]
        x, y = st.columns([1.6, 1], vertical_alignment="bottom")
        with x:
            components.section("Early warning", "fixed scope · 2007–2011 test folds")
        available = [m for m in ("lgbm", "retained", "rf") if m in a.index and m in set(roc.model)]
        chosen = y.selectbox("Warning score", available, format_func=MODELS.get,
                             key="performance_warning_model", label_visibility="collapsed",
                             help="Forecast used to rank banks from most to least risky in the failure test below.")
        C.kpi_tiles([
            C.Tile("Future failures in riskiest decile", f"{raw.top_decile_share:.0%}", "", "l",
                   "Raw LightGBM · bank-quarter rows", "accent"),
            C.Tile("Failure-ranking AUC", f"{raw.auc:.3f}", "", "m", "Raw LightGBM"),
            C.Tile("Naive · riskiest decile", f"{a.loc['naive', 'top_decile_share']:.0%}", "", "m", "same rows"),
        ])
    # ROC has a numeric x axis. Keep the shared chart template, formatting and series colours.
    frame = roc_frame(roc, chosen)
    lines = [C.Series(chosen, f"{MODELS[chosen]} · AUC {a.loc[chosen, 'auc']:.3f}", emphasis=True),
             C.Series("naive", f"Naive · AUC {a.loc['naive', 'auc']:.3f}", "gray", dash="dash"),
             C.Series("chance", "Chance ranking", "gray", dash="dot")]
    fig = C.line_chart(frame, "false_positive", lines, title="ROC of the quarterly risk ranking",
                       subtitle="Failure within the next four quarters · all eligible banks", unit="", decimals=3,
                       end_labels=False, source="Brick 5c failure flags and saved out-of-sample predictions",
                       height=270 if head is chart_col else 330)
    fig.update_layout(xaxis=dict(title="False-positive rate", tickformat=".0%", range=[0, 1], hoverformat=".1%"),
                      yaxis=dict(title="True-positive rate", tickformat=".0%", range=[0, 1]),
                      margin=dict(r=48))                    # 8d: room for the last tick label (100%)
    fig.update_traces(hovertemplate="False-positive rate %{x:.1%}<br>True-positive rate %{y:.1%}<extra>%{fullData.name}</extra>")
    with chart_col:
        C.show(fig, key="performance_roc")
    with components.about():
        components.about_section("Early warning")
        st.caption(f"{int(raw.n_fail):,} positive bank-quarter rows out of {int(raw.n):,}, representing "
                   f"{int(raw.n_failure_banks):,} distinct banks that subsequently failed. The same bank can appear "
                   "more than once. The naive tile uses the same rows, horizon and quarterly ranking.")
        st.caption("The 84% result uses the raw LightGBM ranking among all eligible banks in each quarter of "
                   "the 2007–2011 test folds. Failure is observed within the next four quarters; eligibility "
                   "leaves leads of three or four quarters (the last two pre-failure quarters have no eligible "
                   "target). This is a share of future-failure bank-quarter observations, not 84% of all unique "
                   "failures dated 2007–2011. The group and loss-period selectors of this page do not change this fixed "
                   "study. Evidence comes from one crisis; a top-100-only signal was not validated. "
                   "A risk rank is not a probability of failure.")
