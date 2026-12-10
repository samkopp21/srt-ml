"""Sources, observed cleaning counts, comparable aggregates and model limitations (dense layout: sources and
target side by side, the two charts right under them, long method texts collapsed or in About this view)."""
import pandas as pd
import streamlit as st

from lib import charts as C, components, data, method, theme

if not components.require_data():
    st.stop()
required = ["method_funnel.parquet", "method_control.parquet", "method_sources.parquet"]
missing = [f for f in required if not (data.DASH / f).exists()]
if missing:
    st.error("Method data are unavailable: " + ", ".join(missing) + ". Rebuild the dashboard snapshots.")
    st.stop()

meta = data.meta()

# ---------- row 1: sources | target ----------
left, right = st.columns([1.35, 1])
with left:
    components.section("Sources and coverage", "existing local data · no live market feed")
    sources = data.table("method_sources.parquet")
    refresh = [data.fmt_date(meta.get(k, {}).get("updated_at")) for k in ("fdic", "fred", "market")]
    tab = sources.rename(columns={"source": "Source", "first": "First observation", "last": "Last observation",
                                  "frequency": "Frequency", "role": "Role"}).copy()
    for col in ("First observation", "Last observation"):
        tab[col] = pd.to_datetime(tab[col]).dt.strftime("%d %b %Y")
    tab["Downloaded"] = refresh[:len(tab)]
    components.html_table(tab)
    if not sources.source.str.contains("Yahoo").any():
        st.info("The local market-price file is missing; no market coverage is reported.")
with right:
    components.section("The target", "four consecutive future quarters")
    components.note("<b>Net charge-offs</b> = loans written off minus recoveries. The four-quarter loss rate is "
                    "their sum over t+1 to t+4, divided by average gross loans from t to t+4, × 100. "
                    "With only n = 2 or 3 consecutive future quarters, the ratio is annualised by 4/n; a missing "
                    "quarter ends the window, and fewer than two future quarters cannot enter the evaluation.")
    components.note("<b>Eligibility</b>: families require at least $1m in 2026 dollars and 2% of the loan-family "
                    "portfolio at t; the total model at least $10m of gross loans in 2026 dollars. Family "
                    "forecasts need not sum exactly to the independently estimated total.")

# ---------- row 2: cleaning funnel | panel against Fed ----------
left, right = st.columns([1, 1.3])
with left:
    components.section("Cleaning funnel", "bank-quarter observations · all stored dates")
    funnel = data.table("method_funnel.parquet")
    funnel_chart = C.bar_chart(funnel.stage.tolist(), funnel.rows.tolist(), title="From raw records to model domain",
                               subtitle="Actual row counts · historical target eligibility", unit="rows", decimals=0,
                               orientation="h", source="FDIC files / targets.parquet", height=300)
    funnel_chart.update_layout(margin=dict(l=150, r=105), xaxis=dict(range=[0, float(funnel.rows.max()) * 1.08]))
    C.show(funnel_chart, key="method_funnel")
    with st.expander("Filter definitions and counts"):
        components.html_table(funnel.rename(columns={"stage": "Stage", "rows": "Rows", "definition": "Definition"}),
                              {"Rows": "{:,.0f}"})
        st.caption("These are cumulative masks, not a sum of the original first-exclusion codes. The last stage is "
                   "the historical training domain; current production rows do not need a future realised target.")
with right:
    head, pick, stats_col = st.columns([1.5, 0.8, 1.3], vertical_alignment="bottom")
    with head:
        components.section("Panel against Federal Reserve", "observed losses · commercial banks")
    scope = pick.selectbox("Control group", ["toutes", "top100", "hors_top100"],
                           format_func=theme.GROUP_LABELS.get, key="method_group", label_visibility="collapsed",
                           help="Size group whose panel losses (rebuilt from FDIC call reports) are compared with the "
                                "Federal Reserve's published series.")
    control = data.table("method_control.parquet")
    control = control[control.group == scope].sort_values("date")
    if control.empty:
        st.info("No matched panel/Fed observations are available for this group.")
    else:
        stats = method.control_stats(control)
        with stats_col:
            components.info_line([f"Correlation <b>{stats['corr']:.3f}</b>",
                                  f"mean absolute gap <b>{stats['mae']:.3f}</b> pp"])
        C.show(C.line_chart(control, "date", [C.Series("panel", "FDIC panel", emphasis=True),
                                             C.Series("fed", "Fed (NSA)", "blue", dash="dash")],
                            title=f"{theme.GROUP_LABELS[scope]}: panel / Fed check",
                            subtitle=f"% annualised · not seasonally adjusted · {stats['n']} matched quarters",
                            source=f"FDIC commercial call reports / FRED {control.series_id.iloc[0]}",
                            y_title="Annualised loss rate (%)", crises=True, height=300), key="method_control")

# ---------- row 3: limits (decision-relevant, kept visible) | method details collapsed ----------
left, right = st.columns([1, 1.3])
with left:
    components.section("Limits that affect a decision", "model and SRT pricer")
    components.note("The models did not anticipate the onset of the GFC and produced a false loss surge during Covid. "
                    "The hybrid-or-raw choice uses past validation windows only; a 12-quarter window is short, so "
                    "the choice can switch from one year to the next. "
                    "A risk rank is not a failure probability; reported loan losses can be much smaller than eventual "
                    "resolution costs.", "warn")
    components.note("The pricer inherits the quality of the entered pool: bank-level forecasts are a starting point "
                    "for a specific securitised portfolio. Pool quality and amortisation are assumptions; loan "
                    "concentration is simplified, and the loan-count option treats loans as equal-sized. Headquarters "
                    "and regional averages approximate loan geography. Correlation, loss reversion, recoveries and "
                    "crisis behaviour remain uncertain.")
with right:
    components.section("Method details", "one click away")
    with st.expander("Publication delays and chronological validation"):
        st.write("A decision is dated 60 days after the call-report quarter ends. Call reports normally arrive in "
                 "30–45 days; aggregate FDIC reporting around 55 days. State unemployment has about a three-week "
                 "delay; FHFA house prices about eight weeks. The feature catalogue records the additional quarterly "
                 "lags used by this project, including one quarter for house prices and Fed loss series.")
        st.write("Test years run from 2000 to 2025. Each annual fold trains on an expanding history since 1985. "
                 "Every training target must have its entire t+4 window published by the decision date, including "
                 "for banks exiting earlier. This leaves at least four quarters between training origins and test "
                 "origins. Hyperparameters use the last 12 training quarters with the same gap; no random time split.")
        st.write("Training targets are clipped at training-only 0.1 / 99.9 percentiles. Evaluation uses unclipped "
                 "targets. Each quarter has equal total training weight. The surviving-future rule accepts two or "
                 "three quarters to retain some exiting banks, but still excludes the last observations before failure.")
        st.caption("FRED data use the downloaded revised history, not vintage data. Publication lags reduce leakage "
                   "but cannot undo revisions. The conservative Fed t−1 lag may give bank models an extra quarter; "
                   "AR panel (t) is therefore the fair dollar benchmark.")
    with st.expander("Production forecast and hybrid adjustment"):
        st.write(data.AGGREGATE_FORECAST_HELP)
        st.write(method.HYBRID_RULE + " " + method.hybrid_choice_text(meta.get("hybrid")) + " Factor = group AR "
                 "panel level / gross-loan-weighted raw LightGBM group forecast, using commercial banks for "
                 "calibration. The factor is 1 if the raw aggregate is non-positive. The AR level is floored at zero.")
        st.write("The group factor preserves within-group ordering when positive. It adjusts level, not the model's "
                 "feature contributions: the Bank explorer separates raw TreeSHAP from this adjustment. Historical "
                 "banks without a current report receive no current hybrid calibration. Separate family models "
                 "and eligibility rules can leave a gap between their weighted sum and the total model.")
        st.caption("Historical dollar evaluation uses eligible commercial banks and target-window loan weights for "
                   "realised losses. Current dashboard forecasts use all eligible production banks, including thrifts, "
                   "and latest-report LNLSGR weights. State maps default to the bank median, a different statistic.")
    with st.expander("Technical audit trail"):
        st.write("Sources: FDIC BankFind call reports, institution directory and failures; FRED/Federal Reserve, BLS "
                 "and FHFA series; cached Yahoo Finance KRE, SPY and HYG prices. Market prices support the deferred "
                 "signal study and do not feed the bank-loss model.")
        st.code("docs/control_3f.md\ndocs/model_4.md\ndocs/protocol_5.md\ndocs/model_5c.md\ndocs/model_5d.md\n"
                "docs/model_5e.md")
        st.caption(f"Production model trained {data.fmt_date(meta.get('model', {}).get('trained_at'))}; "
                   f"training origins through {data.fmt_date(meta.get('model', {}).get('train_limit'))}. "
                   f"Dashboard snapshots built {data.fmt_date(meta.get('built_at'), with_time=True)}.")

# ---------- About this view ----------
with components.about():
    components.about_section("What the model does")
    st.caption("The model forecasts net loan losses over the next four quarters, not bank failure probabilities. "
               "LightGBM provides bank-level dispersion; a group AR forecast adjusts the level where the retained "
               "hybrid rule applies. Evaluation uses chronological, out-of-sample predictions.")
    components.about_section("Coverage dates")
    st.caption("Coverage dates refer to observations. Download dates are not publication dates. Individual FRED series "
               "end on different dates; the Overview macro table shows each selected series' latest observation.")
    components.about_section("Units")
    st.caption("FDIC amounts: thousands of US dollars. Dashboard balances: $m / $bn. Losses: % of loans; "
               "differences and SHAP contributions: percentage points. 1 percentage point = 100 basis points.")
    components.about_section("Panel against Federal Reserve")
    if not control.empty:
        st.caption(f"Correlation {stats['corr']:.3f} · mean absolute gap {stats['mae']:.3f} percentage points. "
                   f"Matched observations: {control.date.min():%d %b %Y}–{control.date.max():%d %b %Y}.")
    st.caption("Both series cover commercial banks (FDIC classes N, NM, SM), with no seasonal adjustment. "
               "The panel uses 400 × quarterly net charge-offs / quarter-end gross loans and ranks the top 100 "
               "by commercial-bank assets each quarter. The Fed groups by holding and uses average loans. "
               "These remaining differences matter around mergers and in the 1980s.")
