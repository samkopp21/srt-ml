"""Style preview (brique 8a, TEMPORARY: to be removed in 8d).

Four real charts of the project in the final style, to be validated by Sam before 8b:
key-figure tiles, loss history by size with crises, US map of forecast losses, tranche loss
distribution of an example deal (price_deal, pre-computed) with expected loss, VaR and ES.
Plus the dense table style and the colour palette. Switch Light mode in the sidebar to check both themes.
"""

import html

import pandas as pd
import streamlit as st

from lib import charts as C
from lib import components, data, theme

components.page_head("Style preview", "Temporary page to validate the final look before 8b (removed in 8d). "
                     "Switch Light mode in the sidebar to check the projection theme.")
if not components.require_data():
    st.stop()

meta = data.meta()
hist = data.losses_history()
grp = data.group_forecast()
banks = data.banks_latest()
last = hist.dropna(subset=["top100"]).iloc[-1]
q_label = data.fmt_quarter(str(last["date"].date()))


def _delta(fcst: float, now: float) -> str:
    d = fcst - now
    cls = "up" if d > 0.005 else ("down" if d < -0.005 else "flat")
    return (f"Fed {q_label} <span class='srt-num'>{now:.2f}%</span> · "
            f"<span class='srt-num {cls}'>{d:+.2f} pp</span>")


# ---------------------------------------------------------------------------- 1. tiles
components.section("Key figures", f"Forecast = loan-weighted average of bank forecasts, next 4 quarters, "
                                  f"from call reports of {data.fmt_quarter(meta['panel']['last_quarter'])}")
dom = banks[banks["in_total"].fillna(False)]
C.kpi_tiles([
    C.Tile("Next-year loss rate · all banks", f"{grp.loc['toutes', 'forecast']:.2f}", "%", "xl",
           _delta(grp.loc["toutes", "forecast"], last["toutes"]), "accent"),
    C.Tile("Top 100 banks", f"{grp.loc['top100', 'forecast']:.2f}", "%", "l",
           _delta(grp.loc["top100", "forecast"], last["top100"])),
    C.Tile("Smaller banks", f"{grp.loc['hors_top100', 'forecast']:.2f}", "%", "l",
           _delta(grp.loc["hors_top100", "forecast"], last["hors_top100"])),
    C.Tile("Banks covered", f"{len(dom):,}", "", "m", f"of {len(banks):,} filing"),
    C.Tile("Riskiest decile", f"{int(dom['top_decile_all'].sum()):,}", "banks", "m", "flagged by the model"),
    C.Tile("Loans covered", f"{dom['LNLSGR'].sum() / 1e9:,.1f}", "$tn", "s", "gross loans"),
])

# ---------------------------------------------------------------------------- 2. history
components.section("Loss history by bank size", "Federal Reserve series, seasonally adjusted")
fig = C.line_chart(
    hist, "date",
    [C.Series("top100", "Top 100 banks", emphasis=True), C.Series("hors_top100", "Smaller banks", color="blue")],
    title="Net charge-off rate, top 100 vs smaller banks",
    subtitle="% of average loans, annualised, quarterly, 1985-2026",
    source="Federal Reserve via FRED (CORALT100S, CORALOBS)", crises=True, height=430)
C.show(fig, key="hist")

# ---------------------------------------------------------------------------- 3. map + 4. tranche
left, right = st.columns([1.12, 1], gap="medium")
with left:
    components.section("Forecast losses by state", "headquarters state, loan-weighted")
    scope = st.segmented_control("Scope", ["hors_top100", "toutes"], key="sp_scope", default="hors_top100",
                                 format_func={"hors_top100": "Smaller banks", "toutes": "All banks"}.get,
                                 label_visibility="collapsed") or "hors_top100"
    sf = data.state_forecast(scope).assign(loans_bn=lambda d: d["loans"] / 1e6)
    fig = C.choropleth_us(
        sf, "STALP", "forecast", title="Next-year loss rate by state",
        subtitle=f"{'Smaller banks' if scope == 'hors_top100' else 'All banks'}, % of loans, next 4 quarters",
        hover_cols={"n_banks": ("Banks", ",.0f"), "loans_bn": ("Loans $bn", ",.1f")},
        source="FDIC call reports, SRT-ML LightGBM forecasts", height=402)
    C.show(fig, key="map")
    if scope == "toutes":
        components.note("All banks: card lenders headquartered in Virginia, Utah, Delaware and South Dakota "
                        "dominate their state. The colour scale is capped at the 95th percentile; tooltips show "
                        "exact values.", "warn")

with right:
    deal, paths = data.example_deal()
    tr = deal["tranche"]
    d = deal["deal"]
    components.section("Tranche loss distribution", "example deal, Monte Carlo")
    fig = C.histogram_with_markers(
        paths["tranche_loss"], title="Loss of the first-loss tranche",
        subtitle=(f"Texas Bank, {d['pool_notional'] / 1e6:,.0f} M$ mixed pool, tranche "
                  f"{d['attach']:.0%}-{d['detach']:.0%}, {d['maturity']} years · % of tranche notional"),
        markers=[C.Marker(tr["mean"], "Expected loss", "accent", "solid"),
                 C.Marker(tr["var95"], "VaR 95", "reference"),
                 C.Marker(tr["es95"], "ES 95", "reference", "dot"),
                 C.Marker(tr["var99"], "VaR 99", "alert")],
        bin_width=2.5, wipeout_at=1.0, x_title="Cumulative tranche loss",
        source=f"SRT-ML pricer (price_deal), {len(paths):,} simulated paths", height=440)
    C.show(fig, key="tranche")

C.kpi_tiles([
    C.Tile("Fair coupon", f"{deal['fair_coupon'] * 100:.2f}", "%", "l", "example deal, required yield 10 %",
           "accent"),
    C.Tile("Expected tranche loss", f"{tr['mean'] * 100:.1f}", "%", "m", "of tranche notional"),
    C.Tile("VaR 95 / ES 95", f"{tr['var95'] * 100:.0f} / {tr['es95'] * 100:.0f}", "%", "m", "of tranche notional"),
    C.Tile("Wipe-out probability", f"{tr['prob_wipeout'] * 100:.2f}", "%", "m", "tranche fully lost", "alert"),
    C.Tile("Verdict", "GO" if deal["verdict"] == "GO" else ("NO GO" if deal["verdict"] == "NO GO" else "NO COUPON"),
           "", "m", "no coupon proposed: fair coupon only" if deal["verdict"] not in ("GO", "NO GO") else "",
           "go" if deal["verdict"] == "GO" else ("alert" if deal["verdict"] == "NO GO" else "")),
])

# ---------------------------------------------------------------------------- table style
components.section("Dense table style", "ten largest banks, latest call report")
top = banks.sort_values("ASSET", ascending=False).head(10)
t = pd.DataFrame({
    "Bank": top["NAME"].map(components.bank_name), "State": top["STALP"], "CERT": top["CERT"].astype(int).astype(str),
    "Assets $bn": top["ASSET"] / 1e6, "Loans $bn": top["LNLSGR"] / 1e6, "Loss fcst": top["loss_total"],
    "Real estate": top["loss_re"], "C&I": top["loss_ci"], "Consumer": top["loss_con"],
    "Rank in group": top["rank_group"].astype("Int64").astype(str) + " / " + top["n_group"].astype("Int64").astype(str),
})
components.html_table(t, {"Assets $bn": "{:,.0f}", "Loans $bn": "{:,.0f}", "Loss fcst": "{:.2f}%",
                          "Real estate": "{:.2f}%", "C&I": "{:.2f}%", "Consumer": "{:.2f}%", "Rank in group": "{}"})

# ---------------------------------------------------------------------------- palette
components.section("Colour meaning", "fixed across the whole application")
tk = theme.tokens()
sw = [("Highlighted series / retained model", tk["amber"]), ("Real estate", tk["blue"]),
      ("Commercial & industrial", tk["amber"]), ("Consumer", tk["teal"]), ("Other loans", tk["violet"]),
      ("Reference / benchmark / naive", tk["gray"]), ("GO / favourable (only)", tk["green"]),
      ("Alert / wipe-out / crisis (only)", tk["red"])]
st.html("<div style='display:flex;flex-wrap:wrap;gap:8px 22px'>" + "".join(
    f"<div style='display:flex;align-items:center;gap:8px;font-size:0.86rem'>"
    f"<span style='width:22px;height:10px;background:{c};display:inline-block'></span>"
    f"<span>{html.escape(n)}</span><span class='srt-tag'>{c}</span></div>" for n, c in sw) + "</div>")
