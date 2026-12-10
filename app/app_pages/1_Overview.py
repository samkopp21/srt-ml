"""Observed bank losses, retained production forecasts and current macro context (dense layout:
band of key figures, loss cycles with macro context, map with macro history; notes in About this view)."""
import pandas as pd
import streamlit as st

from lib import charts as C, components, data, theme

if not components.require_data():
    st.stop()

groups = data.group_forecast()
quarter = pd.Timestamp(groups.iloc[0].quarter).to_period("Q")
history = data.losses_history()
macro = data.macro()
latest = macro.sort_values("date").groupby("series_id").tail(1)

# ---------- row 1: compact band of key figures ----------
tiles = []
for group in ("toutes", "top100", "hors_top100"):
    row = groups.loc[group]
    tiles.append(C.Tile(theme.GROUP_LABELS[group], f"{row.forecast:.2f}", "%", "l",
                        f"next 4 quarters · observed {row.realized_q:.2f}% · {int(row.n_banks):,} banks",
                        "accent" if group == "toutes" else ""))
tiles.append(C.Tile("Forecast window", f"{quarter + 1}–{quarter + 4}", "", "s",
                    f"from {data.fmt_quarter(str(groups.iloc[0].quarter))} call reports"))
C.kpi_tiles(tiles)

# ---------- row 2: loss cycles (2/3) and macro context (1/3) ----------
left, right = st.columns([2, 1])
with left:
    a, b = st.columns([1, 1.15], vertical_alignment="bottom")
    with a:
        components.section("Loss cycles", "observed · Federal Reserve · since 1985")
    with b:
        years = st.slider("History years", int(history.date.dt.year.min()), int(history.date.dt.year.max()),
                          (int(history.date.dt.year.min()), int(history.date.dt.year.max())), key="overview_years",
                          label_visibility="collapsed",
                          help="First and last year shown on the loss-cycle chart below.")
    h = history[history.date.dt.year.between(*years)]
    C.show(C.line_chart(h, "date", [C.Series("toutes", "All banks", emphasis=True),
                                   C.Series("top100", "Top 100", "blue"),
                                   C.Series("hors_top100", "Smaller banks", "teal")],
                        title="Net charge-off rates", subtitle="% annualised · seasonally adjusted",
                        y_title="Annualised loss rate (%)", source="FRED: CORALACBS / CORALT100S / CORALOBS",
                        crises=True, height=330), key="overview_history")
with right:
    components.section("Macro context", "latest available observations")
    tab = pd.DataFrame({"Indicator": latest.label, "Value": latest.value,
                        "Unit": latest.series_id.map(lambda x: "1980 Q1=100" if x == "USSTHPI" else "%"),
                        "As of": latest.date.dt.strftime("%d %b %Y")})
    components.html_table(tab, {"Value": "{:,.2f}"})

# ---------- row 3: map and macro history side by side ----------
left, right = st.columns([1.15, 1])
with left:
    a, b, c = st.columns([1.05, 1, 1], vertical_alignment="bottom")
    with a:
        components.section("Geography of forecast risk", "state of headquarters")
    scope = b.selectbox("Bank group", ["hors_top100", "toutes", "top100"],
                        format_func=theme.GROUP_LABELS.get, key="overview_group", label_visibility="collapsed",
                        help="Banks included in the map: smaller banks (default), all banks or the 100 largest.")
    statistic = c.selectbox("State statistic", ["median", "weighted"],
                            format_func=lambda v: "Median bank forecast" if v == "median" else "Loan-weighted mean",
                            key="overview_statistic", label_visibility="collapsed",
                            help="Median: the typical bank of the state, each bank counts once. Loan-weighted mean: "
                                 "large lenders weigh more, closer to the state's dollar losses.")
    sf = data.state_forecast(scope, statistic)
    label = "Median bank forecast" if statistic == "median" else "Loan-weighted mean"
    if sf.empty:
        st.info("No state forecasts are available for this bank group in the prepared dashboard data.")
    else:
        sf = sf.assign(loans_bn=sf.loans / 1e6)
        fig = C.choropleth_us(sf, "STALP", "forecast", title="Next-year loss rate by state",
                             subtitle=f"{label} · {theme.GROUP_LABELS[scope]} · %",
                             hover_cols={"n_banks": ("Banks", ",.0f"), "loans_bn": ("Gross loans ($bn)", ",.1f")},
                             source=f"FDIC / retained forecasts · {quarter}", height=340)
        fig.data[0].hovertemplate = fig.data[0].hovertemplate.replace("<br>", f"<br>{label}: ", 1)
        C.show(fig, key="overview_map")
with right:
    a, b = st.columns([1, 1], vertical_alignment="bottom")
    with a:
        components.section("Macro history", "since 2000 · FRED")
    series = b.selectbox("Macro history", list(latest.series_id), label_visibility="collapsed",
                         format_func=dict(zip(latest.series_id, latest.label)).get, key="overview_macro",
                         help="Macro series drawn below, since 2000 (FRED data).")
    d = macro[macro.series_id == series].sort_values("date")
    if d.empty:
        st.info("No observations are available for this macro series.")
    else:
        unit = "index" if series == "USSTHPI" else "%"
        C.show(C.line_chart(d, "date", [C.Series("value", d.label.iloc[0], emphasis=True)],
                            title=d.label.iloc[0], subtitle="Index, 1980 Q1=100" if unit == "index" else "%",
                            unit=unit, y_title="Index (1980 Q1=100)" if unit == "index" else "Rate (%)",
                            source=f"FRED: {series}", end_labels=False, height=340), key="overview_macro_chart")

# ---------- About this view: every note of 8c-8e, one click away ----------
with components.about():
    components.about_section("Key figures")
    st.caption(f"Forecast window: {quarter + 1}–{quarter + 4}. Observed = latest quarter annualised, not next-year "
               "realised losses.")
    if "n_observed" in groups and (groups.n_observed != groups.n_banks).any():
        st.caption("Observed-rate coverage: " + " · ".join(
            f"{theme.GROUP_LABELS[g]} {int(groups.loc[g, 'n_observed']):,} / {int(groups.loc[g, 'n_banks']):,} banks"
            for g in ("toutes", "top100", "hors_top100")) + ". Missing observed rates are excluded and weights "
            "renormalised.")
    components.about_section("How to read the aggregate forecast")
    st.write(data.AGGREGATE_FORECAST_HELP)
    st.write("The observed tiles use FDIC NTLNLSQR (quarterly net charge-offs, annualised) with the same "
             "gross-loan weights within the forecast domain; banks with missing observed rates are excluded "
             "from the observed calculation. Forecasts cover the following four quarters and include "
             "the production hybrid rule. The Fed history is seasonally adjusted and covers commercial "
             "banks, grouped by holding; the production domain also includes eligible thrifts. These levels "
             "are not interchangeable. Production size groups use the asset threshold of the 100th commercial bank.")
    components.about_section("Map")
    st.caption("Selectors above the map: bank group (smaller banks by default, all banks or the 100 largest) and "
               "state statistic. Median bank forecast: the typical bank of the state, each bank counts once. "
               "Loan-weighted mean: large lenders weigh more, closer to the state's dollar losses.")
    st.caption("Headquarters are not necessarily where the loans are located. Median gives each bank equal "
               "weight; the weighted mean can be dominated by large card lenders. Blank states have no eligible "
               "bank in this group. The map displays the 50 states and DC; territories and unknown headquarters "
               "are omitted. Colours are capped at the 95th percentile; hover values are exact.")
    components.about_section("Macro")
    st.caption("Monthly unemployment and interest rates; quarterly FHFA house prices. Dates denote the observation "
               "period, not the release date. The latest macro values are context, not a new forecast run.")
