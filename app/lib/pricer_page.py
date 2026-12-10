"""SRT desk: editable inputs and a separate, immutable last-priced result."""
from __future__ import annotations

import html
import time

import pandas as pd
import streamlit as st

from lib import charts as C
from lib import components as UI
from lib import data, pricing, theme
from srt_ml import pricer as PX
from srt_ml import pricer_params as PP

FAMILIES = tuple(theme.FAMILY_LABELS)
INPUT_KEYS = ("loss_source", "bank_cert", "manual_group", "override_losses", "pool_amount", "pool_states",
              "attach", "detach", "maturity", "required_yield", "has_coupon", "coupon", "quality",
              "amortization", "finite_pool", "n_loans", "rho_multiplier", "rho_mode", "copula", "student_df",
              "phi", "half_life", "longrun", "n_sims", "tail_enabled", "irr_floor",
              *[f"{prefix}_{f}" for prefix in ("mix", "loss", "lgd") for f in FAMILIES])


# Help bubbles (8d): plain English, one or two sentences per input.
HELP = {
    "loss_source": "Where next-year losses come from: the model forecast for an FDIC bank, or your own loss "
                   "rates for each loan type.",
    "bank_cert": "Bank whose latest call report drives the loss forecast. Type part of its name or its FDIC "
                 "certificate number (CERT).",
    "manual_group": "Bank size group used for the long-run loss averages and the crisis history when losses are "
                    "entered by hand: top 100 banks or smaller banks.",
    "override_losses": "Replace the model's next-year loss rates with your own estimates, loan type by loan type.",
    "loss": "Expected net loss on {label} loans over the next year, in % of their balance (negative = net "
            "recoveries). From year 2 the rate moves back towards the segment's long-run average.",
    "pool_amount": "Size of the loan pool whose first losses the investor covers, in millions of dollars. It is "
                   "entered separately from the bank's balance sheet.",
    "mix": "Share of {label} loans in the pool. The other sliders adjust so the four shares always add up "
           "to 100%.",
    "pool_states": "States where the pooled loans are located; each selected state gets the same weight. They set "
                   "the regional correlation and crisis history. Empty: the bank's headquarters region for smaller "
                   "banks, national for the top 100 and manual deals.",
    "attach": "Pool loss level at which the tranche starts to lose money, in % of the pool. 0% means a first-loss "
              "tranche.",
    "detach": "Pool loss level at which the tranche is wiped out, in % of the pool. Tranche size = detachment "
              "minus attachment.",
    "maturity": "Life of the protection in years (4 to 6 for a typical SRT). Losses are simulated year by year "
                "over this period.",
    "required_yield": "The minimum annual return the investor wants for this risk (risk-free rate plus a risk "
                      "premium, typically 10-15% for first-loss SRT). The fair coupon is the coupon that makes the "
                      "expected cash flows, discounted at this yield, worth exactly the notional invested. A higher "
                      "required yield raises the fair coupon but does not change the loss distribution (VaR, ES, "
                      "wipe-out probability).",
    "has_coupon": "Tick to enter the coupon offered by the bank. The verdict then compares it with the fair "
                  "coupon (GO / NO-GO).",
    "coupon": "Annual coupon offered on the tranche, in %, paid on the tranche notional still outstanding. "
              "GO when it is at least the fair coupon; the margin is shown in basis points.",
    "quality": "Your view of the pool against the bank's whole loan book: 1 = same quality, 0.5 = half the "
               "losses. It scales the model forecast and the long-run average, not losses you type in.",
    "amortization": "Share of performing loans repaid each year: losses then apply to a shrinking pool. The "
                    "investor tranche itself does not amortize (sequential structure).",
    "finite_pool": "Tick to give the number of loans, for small pools where single defaults matter. Unticked, "
                   "the pool is treated as very large (smooth losses).",
    "n_loans": "Number of equal-sized loans in the pool. Adds the randomness of individual defaults on top of "
               "the economic factor.",
    "lgd": "Loss given default for {label} loans: the share of a loan that is lost when the borrower defaults. "
           "It turns expected losses into default probabilities.",
    "rho_multiplier": "Scales the asset correlation (ρ). Higher correlation makes losses arrive together: a "
                      "fatter tail and, for a first-loss tranche, often a lower fair coupon.",
    "rho_mode": "Estimated: correlation measured on US bank loss history by loan type and region. Basel: the "
                "regulatory formula, shown for comparison only.",
    "copula": "How defaults cluster. Gaussian is the standard Vasicek model; Student produces more extreme "
              "joint losses (fatter tails).",
    "student_df": "Degrees of freedom of the Student copula, used only when Copula = Student. Lower values "
                  "mean more extreme joint losses.",
    "phi": "How much a bad year tends to be followed by another bad year (0 = independent years). The default "
           "is estimated on US bank loss history.",
    "half_life": "Speed at which the year-one loss rate returns to the segment's long-run average: number of "
                 "years to close half of the gap.",
    "longrun": "Period of the long-run average loss rate the forecast reverts to: 1985-2025 (includes the S&L "
               "and 2008 crises) or 2000-2025.",
    "n_sims": "Number of Monte Carlo paths. More paths give more stable figures but take longer.",
    "tail_enabled": "Also require the 5th-percentile IRR to reach the floor below before giving GO. Off by "
                    "default: the tail-floor coupon is then shown for information only.",
    "irr_floor": "Minimum annual return accepted in the worst 5% of paths. The tail-floor coupon is the coupon "
                 "that reaches it; it changes the verdict only when the box above is ticked.",
    "result_view": "Choose which analysis of the priced deal to display.",
    "replay_lead": "Start each crisis replay one year before the worst year of the crisis instead of at its "
                   "first year.",
    "replay_segment": "By default each crisis replay is scaled to this bank's risk against its peers today: its "
                      "forecast divided by the average forecast of banks of the same size group, loan type by loan "
                      "type, bounded to 0.25–3 (peers' losses can be tiny in calm years). An average bank replays the "
                      "crisis as it happened; a bank twice as risky as its peers goes through it twice as hard at first "
                      "(the gap fades with the half-life). Tick to replay the crisis as it happened, the same for every bank.",
    "price_deal": "Runs the Monte Carlo simulation with the inputs on the left. Identical inputs reuse the "
                  "previous result.",
    "add_comparison": "Keeps this deal's key figures in a side-by-side table for the current session.",
    "clear_comparison": "Empties the comparison table.",
    "export": {"metrics.csv": "Every input and result of the priced deal, one row each, with its unit.",
               "cashflows.csv": "Expected cash flows of the tranche year by year (losses, coupons, principal).",
               "summary.txt": "A readable text summary of the deal, its verdict and its guardrails."},
}

HOW_TO_READ = """
**Fair coupon.** The annual coupon that makes the investor's expected cash flows, discounted at the required
yield, worth exactly the amount invested in the tranche. A coupon above it pays more than required on average.

**Decision.** With a proposed coupon: **GO** if it is at least the minimum coupon (the fair coupon, and the
tail-floor coupon when the optional tail criterion is on), otherwise **NO-GO**; the margin is proposed minus fair,
in basis points. Without a proposed coupon the page shows the fair coupon only.

**Tranche risk.** Losses over the whole life, in % of the tranche. *Expected loss* is the average over all
paths. *VaR 95 / 99* is the loss not exceeded in 95% / 99% of paths; *ES* is the average loss in the worst 5% /
1%. *Wipeout probability* is the share of paths where the tranche loses everything.

**IRR.** The investor's annual return on each simulated path, at the proposed coupon (or the fair coupon).
*p5* and *p1* are the returns in bad cases: only 5% / 1% of paths do worse.

**Where the losses come from.** Year 1 uses the bank forecast of the model (or your inputs) times the pool
quality, then moves back to the segment's long-run average (half-life). A one-factor Vasicek model with
regional correlation and a persistent economic factor spreads these expected losses into a distribution, using
the LGD of each loan type.

**Caution.** Probabilities are estimated from US bank history, not market prices: this is an analysis tool,
not a market quote. Read the guardrails before using a price.
"""


def rebalance(changed):
    mix = {f: st.session_state[f"mix_{f}"] for f in FAMILIES}
    for f, value in pricing.rebalance_mix(mix, changed, mix[changed]).items():
        st.session_state[f"mix_{f}"] = value


def pct(value):
    return "—" if value is None else f"{100 * value:,.2f}"


def render_inputs():
    for f, value in zip(FAMILIES, (60, 30, 10, 0)):
        st.session_state.setdefault(f"mix_{f}", value)
    source = st.radio("Loss forecast source", ["FDIC bank", "Manual losses"], horizontal=True, key="loss_source",
                      help=HELP["loss_source"])
    bank, cert, group = None, None, "hors_top100"
    if source == "FDIC bank":
        index = data.bank_index()
        if data.ONLINE:                       # online copy: forecasts for latest-report banks only
            index = index[index["in_latest"]]
        labels = dict(zip(index.CERT.astype(int), index.label))
        certs = list(labels)
        cert = st.selectbox("Bank · search name or CERT", certs, key="bank_cert",
                            index=certs.index(21074) if 21074 in certs else 0, format_func=labels.get,
                            help=HELP["bank_cert"])
        try:
            with st.spinner("Loading bank forecast…"):
                bank = pricing.bank_prediction(cert)
        except pricing.LocalDataRequired as exc:
            st.warning(str(exc))
        except (KeyError, ValueError, ImportError, OSError):
            st.error("Bank forecast unavailable. Select another bank or use manual losses.")
        if bank:
            loss = "—" if bank['loss_total'] is None else f"{bank['loss_total']:.2f}%"
            UI.note(f"<b>{html.escape(UI.bank_name(bank['name']))}</b> · {data.fmt_quarter(bank['quarter'])} · "
                    f"next-year loss <b>{loss}</b> · risk rank <b>{bank['risk_rank'] or '—'} / "
                    f"{bank['n_group'] or '—'}</b> ({theme.GROUP_LABELS[bank['group']]}; rank 1 is highest risk)")
            if bank["top_decile"] or (bank["group"] != "top100" and bank["top_decile_all"]):
                UI.note("<b>Riskiest decile</b> · review the forecast and pool selection.", "alert")
            if not bank["is_latest_quarter"]:
                st.warning("This bank's call report is older than the current reporting date.")
            if not bank["in_domain"]:
                st.warning("This bank is outside the model's training domain.")
            group = bank["group"]
    else:
        group = st.selectbox("Reference segment", ["hors_top100", "top100"],
                             format_func=theme.GROUP_LABELS.get, key="manual_group", help=HELP["manual_group"])
    identity = (source, cert)
    if (st.session_state.get("forecast_identity") != identity
            or any(f"loss_{f}" not in st.session_state for f in FAMILIES)):
        for f, fallback in zip(FAMILIES, (0.4, 0.8, 1.5, 0.5)):
            value = bank["loss_by_family"].get(f) if bank else fallback
            st.session_state[f"loss_{f}"] = float(value if value is not None else fallback)
        st.session_state["forecast_identity"] = identity if bank or source == "Manual losses" else None
        st.session_state["override_losses"] = False
    override = source == "Manual losses" or st.checkbox("Override model losses", key="override_losses",
                                                        help=HELP["override_losses"])
    with st.expander("Next-year losses by loan type", expanded=source == "Manual losses"):
        st.caption("Annual % of each loan type's balance. Negative forecasts mean net recoveries; pricing floors them at zero.")
        losses = {f: st.number_input(theme.FAMILY_LABELS[f] + " loss (%)", -10.0, 100.0,
                                     step=0.05, format="%.3f", key=f"loss_{f}", disabled=not override,
                                     help=HELP["loss"].format(label=theme.FAMILY_LABELS[f].lower()))
                  for f in FAMILIES}
        if bank:
            missing = [theme.FAMILY_LABELS[f] for f in FAMILIES if not bank["family_in_domain"][f]]
            if missing:
                st.caption("Outside this bank model's domain: " + ", ".join(missing) + ". Review the pool allocation.")
    UI.section("Reference pool", "separate from the bank balance sheet · allocations always total 100%")
    a, b = st.columns([1, 1.6], vertical_alignment="bottom")
    amount = a.number_input("Pool amount ($ million)", 1.0, 100000.0, 150.0, step=50.0, key="pool_amount",
                            help=HELP["pool_amount"])
    states = b.multiselect("Pool states", list(C.STATE_NAMES), key="pool_states",
        format_func=lambda code: f"{C.STATE_NAMES[code]} ({code})",
        help=HELP["pool_states"])
    for row in (FAMILIES[:2], FAMILIES[2:]):
        for col, f in zip(st.columns(2, vertical_alignment="bottom"), row):
            col.slider(theme.FAMILY_LABELS[f] + " allocation (%)", 0, 100, key=f"mix_{f}", on_change=rebalance,
                       args=(f,), help=HELP["mix"].format(label=theme.FAMILY_LABELS[f].lower()))
    UI.section("Tranche & return")
    c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
    attach = c1.number_input("Attachment (%)", 0.0, 99.0, 0.0, step=0.5, key="attach", help=HELP["attach"])
    detach = c2.number_input("Detachment (%)", 0.1, 100.0, 10.0, step=0.5, key="detach", help=HELP["detach"])
    maturity = c3.slider("Maturity (years)", 4, 6, 4, key="maturity", help=HELP["maturity"])
    c1, c2 = st.columns(2, vertical_alignment="bottom")
    required = c1.number_input("Required annual yield (%)", 0.0, 100.0, 10.0, step=0.5, key="required_yield",
                               help=HELP["required_yield"])
    coupon = c2.number_input("Proposed annual coupon (%)", 0.0, 200.0, 15.0, step=0.25,
                             disabled=not st.session_state.get("has_coupon", False), key="coupon",
                             help=HELP["coupon"])
    has_coupon = st.checkbox("Enter a proposed coupon", key="has_coupon", help=HELP["has_coupon"])
    with st.expander("Advanced assumptions"):
        st.caption("Pool quality and amortization are investor assumptions, not model estimates.")
        c1, c2 = st.columns(2)
        quality = c1.slider("Pool quality multiplier", 0.2, 2.0, 1.0, step=0.05, key="quality", help=HELP["quality"])
        amort = c2.slider("Annual amortization (%)", 0, 50, 0, key="amortization", help=HELP["amortization"])
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        finite = c1.checkbox("Specify number of loans", key="finite_pool", help=HELP["finite_pool"])
        loans = c2.number_input("Number of equal-sized loans", 1, 50_000_000, 3000, step=100,
                                disabled=not finite, key="n_loans", help=HELP["n_loans"])
        lgd = {}
        for row in (FAMILIES[:2], FAMILIES[2:]):
            for col, f in zip(st.columns(2, vertical_alignment="bottom"), row):
                lgd[f] = col.slider(theme.FAMILY_LABELS[f] + " LGD (%)", 1, 100, round(PP.lgd_for(f) * 100),
                                    key=f"lgd_{f}",
                                    help=HELP["lgd"].format(label=theme.FAMILY_LABELS[f].lower())) / 100
        c1, c2 = st.columns(2)
        rho = c1.slider("ρ multiplier", 0.25, 3.0, 1.0, step=0.05, key="rho_multiplier", help=HELP["rho_multiplier"])
        rho_mode = c2.selectbox("Correlation estimate", ["estimated", "basel"], key="rho_mode",
            format_func=lambda v: "Estimated regional ρ" if v == "estimated" else "Basel ρ (comparison)",
            help=HELP["rho_mode"])
        c1, c2 = st.columns(2)
        copula = c1.selectbox("Copula", ["gaussian", "student"], format_func=str.title, key="copula",
                              help=HELP["copula"])
        nu = c2.slider("Student degrees of freedom (ν)", 2, 30, 5, key="student_df", help=HELP["student_df"])
        c1, c2 = st.columns(2)
        phi = c1.slider("Factor persistence (φ)", 0.0, 0.95, round(PP.phi(), 2), step=0.01, key="phi",
                        help=HELP["phi"])
        half = c2.slider("Mean-reversion half-life (years)", 0.0, 10.0, 2.0, step=0.5, key="half_life",
                         help=HELP["half_life"])
        c1, c2 = st.columns(2)
        longrun = c1.selectbox("Long-run loss average", ["full", "recent"], key="longrun",
                               format_func=lambda v: "1985–2025" if v == "full" else "2000–2025", help=HELP["longrun"])
        sims = c2.select_slider("Simulations", [10_000, 25_000, 50_000, 100_000, 200_000, 500_000],
                                value=50_000, format_func=lambda v: f"{v:,}", key="n_sims", help=HELP["n_sims"])
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        enabled = c1.checkbox("Require p5 IRR to meet the floor", value=False, key="tail_enabled",
                              help=HELP["tail_enabled"])
        floor = c2.number_input("p5 IRR floor (%)", -99.0, 100.0, 0.0, step=1.0, key="irr_floor",
                                help=HELP["irr_floor"])
    values = {k: st.session_state[k] for k in INPUT_KEYS if k in st.session_state}
    problem = input_problem(values, bank)
    if problem:
        if problem != NO_BANK:                     # a missing bank forecast is already explained above
            st.error(problem)
        return None
    return deal_from_inputs(values, bank)


NO_BANK = "Bank forecast unavailable. Select another bank or use manual losses."


def input_problem(v: dict, bank: dict | None) -> str | None:
    """Why these inputs cannot be priced, or None. Shared by the setup panel and the hidden-panel bar."""
    if v["attach"] >= v["detach"]:
        return "Detachment must be above attachment."
    if v["loss_source"] == "FDIC bank" and not bank:
        return NO_BANK
    override = v["loss_source"] == "Manual losses" or v.get("override_losses", False)
    if bank and not override and any(v[f"mix_{f}"] > 0 and bank["loss_by_family"][f] is None for f in FAMILIES):
        return "A loan type has no forecast. Enable overrides and enter its expected loss."
    return None


def default_inputs() -> dict:
    """Widget values of a fresh pricer page (same defaults as render_inputs). The case study starts
    from these and changes only the deal terms, so its deals are reproduced exactly on this page."""
    values = {"loss_source": "FDIC bank", "manual_group": "hors_top100", "override_losses": False,
              "pool_amount": 150.0, "pool_states": [], "attach": 0.0, "detach": 10.0, "maturity": 4,
              "required_yield": 10.0, "has_coupon": False, "coupon": 15.0, "quality": 1.0, "amortization": 0,
              "finite_pool": False, "n_loans": 3000, "rho_multiplier": 1.0, "rho_mode": "estimated",
              "copula": "gaussian", "student_df": 5, "phi": round(PP.phi(), 2), "half_life": 2.0,
              "longrun": "full", "n_sims": 50_000, "tail_enabled": False, "irr_floor": 0.0}
    for f, value in zip(FAMILIES, (60, 30, 10, 0)):
        values[f"mix_{f}"] = value
    for f in FAMILIES:
        values[f"lgd_{f}"] = round(PP.lgd_for(f) * 100)
    return values


def deal_from_inputs(v: dict, bank: dict | None) -> PX.Deal:
    """The Deal priced by this page, from widget values in display units (%, $ million, sliders).
    bank = pricing.bank_prediction(cert) for an FDIC bank, None for manual losses."""
    override = v["loss_source"] == "Manual losses" or v.get("override_losses", False)
    states = v.get("pool_states") or []
    return PX.Deal(cert=v.get("bank_cert") if bank else None,
        name=UI.bank_name(bank["name"]) if bank else "Manual pool",
        pool_notional=v["pool_amount"] * 1e6, shares={f: v[f"mix_{f}"] / 100 for f in FAMILIES},
        regions={s: 1 / len(states) for s in states} or None,
        el_year1={f: v[f"loss_{f}"] / 100 for f in FAMILIES} if override else None,
        group=bank["group"] if bank else v["manual_group"],
        attach=v["attach"] / 100, detach=v["detach"] / 100, maturity=v["maturity"],
        required_yield=v["required_yield"] / 100, coupon=v["coupon"] / 100 if v["has_coupon"] else None,
        pool_quality=v["quality"], amortization=v["amortization"] / 100,
        n_loans=int(v["n_loans"]) if v["finite_pool"] else None,
        lgd={f: v[f"lgd_{f}"] / 100 for f in FAMILIES}, rho_multiplier=v["rho_multiplier"],
        rho_mode=v["rho_mode"], copula=v["copula"], student_df=v["student_df"], phi=v["phi"],
        half_life=v["half_life"], longrun_mode=v["longrun"], n_sims=v["n_sims"],
        tail_enabled=v["tail_enabled"], irr_floor=v["irr_floor"] / 100)


def render_charts(res):
    deal = res.deal
    view = st.radio("Result view", ["Distributions", "Cash flows", "Sensitivities", "Copulas & crises"],
                     horizontal=True, key="result_view", label_visibility="collapsed", help=HELP["result_view"])
    if view == "Distributions":
        main, a, b = st.columns([1.3, 1, 1])
        with main:
            C.show(C.histogram_with_markers(res.paths["tranche_loss"], title="Tranche loss distribution",
                subtitle="% of original tranche · frequency in % of paths", height=330,
                markers=[C.Marker(res.tranche["mean"], "EL", "accent"), C.Marker(res.tranche["var95"], "VaR 95"),
                         C.Marker(res.tranche["es95"], "ES 95", "reference"), C.Marker(res.tranche["var99"], "VaR 99"),
                         C.Marker(res.tranche["es99"], "ES 99", "reference")], wipeout_at=1,
                source="SRT Monte Carlo · retained forecasts / investor inputs"))
        with a:
            C.show(C.histogram_with_markers(res.paths["pool_loss"], title="Pool loss distribution", height=330,
                subtitle="% of original pool", bin_width=0.5,
                markers=[C.Marker(deal.attach, "Attach"), C.Marker(deal.detach, "Detach", "alert")], source="SRT Monte Carlo"))
        with b:
            C.show(C.histogram_with_markers(res.paths["irr"], title="Investor IRR", height=330, color="blue",
                subtitle="Annual return · %", bin_width=2.0,
                markers=[C.Marker(res.irr["p5"], "p5"), C.Marker(res.params["required_yield"], "Required", "accent")],
                source="SRT Monte Carlo"))
    elif view == "Cash flows":
        frame = res.el_by_year.copy()
        for f in [*res.families.family, "pool"]:
            frame[f] *= 100
        left, right = st.columns([1, 1.25])
        with left:
            C.show(C.line_chart(frame, "year", [C.Series(f, theme.FAMILY_LABELS[f], theme.FAMILY_COLOR_KEY[f])
                for f in res.families.family] + [C.Series("pool", "Pool", emphasis=True)],
                title="Expected loss rates by year",
                subtitle="Annual % of each type's balance; pool = allocation-weighted rate", end_labels=False,
                height=330, source="Forecast → long-run segment average"))
            st.caption("Rates before amortization. Dollar losses on the right also reflect remaining pool balances.")
        cash = res.cashflows[["year", "pool_loss_usd", "notional_begin_usd", "tranche_loss_usd", "coupon_usd",
                              "redemption_usd", "cash_flow_usd", "present_value_usd"]].copy()
        for col in cash.columns[1:]:
            cash[col] /= 1e6
        cash.columns = ["Year", "Pool loss", "Opening tranche", "Tranche loss", "Coupon", "Principal", "Cash flow", "PV"]
        with right:
            UI.section("Expected cash flows",
                       f"$ million · initial investment ${res.params['tranche_notional_usd'] / 1e6:,.2f}m")
            UI.html_table(cash, {c: "{:,.3f}" for c in cash.columns[1:]})
    else:
        with st.spinner("Calculating sensitivities and crisis replays…"):
            analysis = pricing.analysis(deal)
        if view == "Sensitivities":
            for col, (field, label, unit) in zip(st.columns(3), [
                    ("attach", "Attachment", "% of pool · tranche thickness unchanged"),
                    ("rho_multiplier", "ρ multiplier", "× estimated / Basel correlation"),
                    ("el_multiplier", "Expected-loss multiplier", "× year-one and long-run losses")]):
                frame = analysis["sensitivities"][field].copy()
                frame["fair_coupon"] *= 100
                if field == "attach":
                    frame["value"] *= 100
                fig = C.line_chart(frame, "value", [C.Series("fair_coupon", "Fair coupon", emphasis=True)],
                    title=f"Fair coupon vs {label.lower()}", subtitle=unit, end_labels=False, height=310,
                    source="Same simulation seed at every point")
                fig.update_xaxes(title=label, hoverformat=".2f")
                with col:
                    C.show(fig)
            st.caption("For first loss, higher correlation can lower the fair coupon while increasing wipeout risk.")
        else:
            copulas = analysis["copulas"]
            left, right = st.columns([1, 1.7])
            with left:
                C.show(C.bar_chart(["Gaussian", f"Student · ν = {deal.student_df:g}"],
                    {"Fair coupon": (copulas.fair_coupon * 100).tolist(),
                     "Wipeout probability": (copulas.prob_wipeout * 100).tolist()},
                    colors={"Fair coupon": "amber", "Wipeout probability": "red"}, title="Gaussian vs Student",
                    subtitle="Annual coupon and full-term wipeout probability · %", height=370,
                    source="Same deal and simulation count"))
            with right:
                a, b = st.columns(2)
                lead = a.checkbox("Replay from one year before the crisis peak", key="replay_lead",
                                  help=HELP["replay_lead"])
                segment = b.checkbox("Average bank (ignore this bank's risk against its peers)", key="replay_segment",
                                     help=HELP["replay_segment"])
                replays = analysis["replays_segment" if segment else "replays"]
                C.show(C.crisis_replay(res.tranche_by_year, replays, lead=lead, height=340))
                if segment:
                    base = "× pool long-run loss of the segment, the same for every bank"
                else:
                    risk = float(replays["relative_risk"].iloc[0]) if len(replays) and "relative_risk" in replays else 1.0
                    base = (f"× pool long-run loss × the bank's risk against its peers today ({risk:.2g}× in year 1, "
                            "bounded to 0.25–3 per loan type, fading with the half-life)")
                st.caption(f"Historical segment losses / long-run average {base}. Top 100 uses national history; "
                           "smaller banks use selected regions. Deterministic scenarios, not forecasts or probabilities.")


GUARD_SHORT = {"maturity": "maturity outside 4–6 years", "stale_bank": "stale call report",
               "bank_out_of_domain": "bank outside model domain", "top_decile": "riskiest decile",
               "weak_families": "consumer + other above 50%", "pd_cap": "default probability capped",
               "small_pool": "small pool"}
GUARD_PREFIX = {"family_out_of_domain_": "outside domain", "override_gap_": "override far from forecast",
                "negative_el_": "negative forecast floored", "basel_lower_": "Basel ρ lower"}


def guard_label(code: str) -> str:
    """Few-word label of a guard code; the full sentence stays one click away."""
    if code in GUARD_SHORT:
        return GUARD_SHORT[code]
    for prefix, text in GUARD_PREFIX.items():
        if code.startswith(prefix):
            family = code[len(prefix):]
            return f"{theme.FAMILY_LABELS.get(family, family)}: {text}"
    return code.replace("_", " ")


GUARD_ANCHOR = "srt-guardrails"       # id of the guardrail line under the charts (target of the Decision flag)


def guard_flag(res, warnings: list[str]) -> str:
    """Small red marker of the Decision tile when guardrails fire ('' otherwise): their number and a link
    down to them (plain anchor: the browser scrolls, no script). Hover lists them in a few words."""
    if not warnings:
        return ""
    n = len(warnings)
    word = "guardrail" if n == 1 else "guardrails"
    labels = ", ".join(guard_label(code) for code in res.warning_codes)
    tip = html.escape(f"{n} {word} to review before using this price: {labels}. Details under the charts.",
                      quote=True)
    return (f"<a href='#{GUARD_ANCHOR}' title='{tip}'><span class='srt-flag-sign'>\u26a0\ufe0e</span>"
            f"{n} {word} \u2193</a>")


def render_guardrails(res, warnings: list[str] | None = None) -> None:
    """Guardrails change a decision: one short red line under the result charts (the Decision tile's flag
    points to it), the full sentences in an expander. Nothing at all when none fires."""
    warnings = pricing.warning_messages(res) if warnings is None else warnings
    if not warnings:
        return
    labels = " · ".join(html.escape(guard_label(code)) for code in res.warning_codes)
    st.html(f"<div id='{GUARD_ANCHOR}' class='srt-note alert srt-guard-line'><b>Guardrails ({len(warnings)}) · "
            f"review before using this price</b> · {labels}</div>")
    with st.expander(f"Guardrail details ({len(warnings)})"):
        st.html("<div class='srt-guard-list'>" + "<br>".join(map(html.escape, warnings)) + "</div>")


def render_results(res, elapsed):
    """Headline tiles, tranche risk, charts; then guardrails, the priced-deal line and the save row.
    Layout of 10/12 evening: the guardrails and the deal line moved under the charts (charts higher on screen),
    a flag in the Decision tile announces the guardrails."""
    deal = res.deal
    warnings = pricing.warning_messages(res)
    tone = "" if res.go is None else "go" if res.go else "alert"
    margin = "No coupon proposed" if res.margin_bp is None else f"{res.margin_bp:+,.0f} bp vs fair coupon"
    status = "active criterion" if res.tail_enabled else "info only"
    C.kpi_tiles([C.Tile("Fair coupon", pct(res.fair_coupon), "%", "xl", f"Monte Carlo SE {res.fair_coupon_se * 10000:.1f} bp", "accent"),
        C.Tile("Proposed coupon", pct(deal.coupon), "%" if deal.coupon is not None else "", "l", "Annual · on remaining nominal"),
        C.Tile("Decision", res.verdict, "", "l", margin, tone, flag=guard_flag(res, warnings)),
        C.Tile("Tail-floor coupon", pct(res.tail_coupon), "%", "m", f"p5 IRR floor {pct(res.irr_floor)}% · {status}"),
        C.Tile("Minimum coupon for GO", pct(res.min_coupon), "%", "m",
               "max(fair, tail floor)" if res.tail_enabled else "= fair coupon")], stacked=True)
    with st.container(key="pricer_risk"):
        UI.section("Tranche risk", "full-term loss · % of original tranche · VaR = loss quantile; ES = mean loss in "
                   f"that tail · IRR at the {'proposed' if deal.coupon is not None else 'fair'} coupon "
                   f"({pct(res.coupon_used)}%)")
        C.kpi_tiles([C.Tile(label, pct(res.tranche[key]), "%", "s") for label, key in
                     [("Expected loss", "mean"), ("VaR 95", "var95"), ("ES 95", "es95"), ("VaR 99", "var99"),
                      ("ES 99", "es99")]]
                    + [C.Tile("Wipeout probability", pct(res.tranche["prob_wipeout"]), "%", "l", tone="alert"),
                       C.Tile("Mean IRR", pct(res.irr["mean"]), "%", "s"), C.Tile("p5 IRR", pct(res.irr["p5"]), "%", "s"),
                       C.Tile("p1 IRR", pct(res.irr["p1"]), "%", "s")])
    render_charts(res)
    with st.container(key="pricer_guardrails"):
        render_guardrails(res, warnings)
        UI.info_line([f"<b>{html.escape(deal.name)}</b>", f"{deal.maturity} years", f"{res.params['n_sims']:,} paths",
                      f"pool ${deal.pool_notional / 1e6:,.0f}m",
                      f"tranche {100 * deal.attach:g}–{100 * deal.detach:g}% (${res.params['tranche_notional_usd'] / 1e6:,.1f}m)",
                      f"required yield {pct(res.params['required_yield'])}%",
                      f"response {elapsed:.2f}s · identical inputs cached"])
    files = pricing.export_files(deal, res)
    cols = st.columns([1.2, 1.1, 1, 1, 1], vertical_alignment="center")
    with cols[0]:
        UI.section("Save this deal", "session comparison & downloads")
    if cols[1].button("Add to comparison", key="add_comparison", help=HELP["add_comparison"], width="stretch"):
        saved = st.session_state.setdefault("compared_deals", [])
        row = pricing.comparison_row(deal, res)
        if row not in saved:
            saved.append(row)
        st.success("Deal added to this session's comparison.")
    for col, (filename, body) in zip(cols[2:], files.items()):
        col.download_button("Download " + filename.replace("_", " "), body, file_name=filename,
            mime="text/csv" if filename.endswith("csv") else "text/plain", key=f"export_{filename}",
            help=HELP["export"][filename], width="stretch")


# Deal setup panel shown or hidden (10/12). A plain session value, not a widget: it survives tab changes
# and the case study's "Show me" buttons. Hidden, the results take the full width under a compact bar.
COLLAPSED = "pricer_setup_collapsed"
DRAWN = "_pricer_setup_drawn"          # the previous pricer run drew the setup widgets (False after a hidden run)
FAMILY_SHORT = {"re": "RE", "ci": "C&I", "con": "Consumer", "other": "Other"}
TOGGLE_HELP = {"hide": "Hide the deal setup: the results take the full width. Every input is kept; reopen the "
                       "panel with Show deal setup.",
               "show": "Reopen the deal setup panel on the left, with every input as you left it."}


def set_collapsed(value: bool) -> None:
    st.session_state[COLLAPSED] = bool(value)


def saved_inputs() -> dict:
    """Deal inputs while the setup panel is hidden: page defaults, then the saved snapshot (pricer_inputs)."""
    v = default_inputs()
    v["bank_cert"] = 21074                          # the panel's default bank
    v.update(st.session_state.get("pricer_inputs", {}))
    return v


def deal_from_saved(v: dict) -> tuple[PX.Deal | None, dict | None, str | None]:
    """(deal, bank, problem) of the saved inputs, with no input widget drawn: the same deal and the same
    checks as the setup panel (loss rates not saved yet = the bank's forecasts, as the panel would set them)."""
    bank = None
    if v["loss_source"] == "FDIC bank":
        try:
            bank = pricing.bank_prediction(v["bank_cert"])
        except pricing.LocalDataRequired as exc:
            return None, None, str(exc)
        except (KeyError, ValueError, ImportError, OSError):
            bank = None
    v = dict(v)
    for f, fallback in zip(FAMILIES, (0.4, 0.8, 1.5, 0.5)):
        if f"loss_{f}" not in v:
            value = bank["loss_by_family"].get(f) if bank else None
            v[f"loss_{f}"] = float(value if value is not None else fallback)
    problem = input_problem(v, bank)
    return (None if problem else deal_from_inputs(v, bank)), bank, problem


def deal_recap(v: dict, bank: dict | None) -> str:
    """The hidden setup in one line (HTML): bank, pool, mix, states, tranche, maturity, yield, coupon."""
    if v["loss_source"] == "FDIC bank":
        who = [f"<b>{html.escape(UI.bank_name(bank['name']) if bank else 'Bank unavailable')}</b>",
               f"CERT {int(v['bank_cert'])}"]
        if v.get("override_losses"):
            who.append("losses overridden")
    else:
        who = ["<b>Manual losses</b>", theme.GROUP_LABELS[v["manual_group"]].lower()]
    mix = " / ".join(f"{FAMILY_SHORT[f]} {v[f'mix_{f}']}%" for f in FAMILIES if v[f"mix_{f}"])
    states = ", ".join(v.get("pool_states") or []) or "default region"
    coupon = f"coupon {v['coupon']:.2f}%" if v["has_coupon"] else "no coupon proposed"
    return " · ".join([*who, f"pool <b>${v['pool_amount']:,.0f}m</b>", mix, html.escape(states),
                       f"tranche <b>{v['attach']:g}–{v['detach']:g}%</b>", f"<b>{v['maturity']} years</b>",
                       f"required yield {v['required_yield']:g}%", coupon])


def run_pricing(deal: PX.Deal) -> None:
    with st.spinner("Pricing the deal…"):
        t0 = time.perf_counter()
        try:
            result = pricing.price(deal)
        except (ValueError, KeyError, OSError, ImportError):
            st.error("Pricing could not complete. Check loss inputs and local model / calibration data.")
        else:
            st.session_state["priced_result"] = result
            st.session_state["pricing_elapsed"] = time.perf_counter() - t0
            st.session_state["pricing_fingerprint"] = pricing.fingerprint()


def render_collapsed_bar() -> PX.Deal | None:
    """Hidden setup: one bar on top of the full-width results (reopen, deal recap, Price deal)."""
    # Values typed just before "Hide" are still in the widget state of this run: save them first.
    st.session_state["pricer_inputs"] = {k: st.session_state[k] for k in INPUT_KEYS if k in st.session_state}
    v = saved_inputs()
    deal, bank, problem = deal_from_saved(v)
    with st.container(horizontal=True, key="pricer_bar", vertical_alignment="center", gap="small"):
        st.button("Show deal setup", key="pricer_expand", icon=":material/keyboard_double_arrow_right:",
                  on_click=set_collapsed, args=(False,), help=TOGGLE_HELP["show"])
        st.html(f"<div class='srt-bar-recap'><span class='srt-bar-tag'>Deal</span>{deal_recap(v, bank)}</div>",
                width="stretch")
        price = st.button("Price deal", type="primary", disabled=deal is None, key="price_deal",
                          icon=":material/play_arrow:", help=HELP["price_deal"])
    if problem:
        UI.note(f"<b>Cannot price these inputs</b> · {html.escape(problem)} Open the deal setup to change them.",
                "alert")
    if price and deal is not None:
        run_pricing(deal)
    return deal


def render():
    if not UI.require_data():
        return
    ss = st.session_state
    # Streamlit deletes widget keys when another page is visited (or when the setup panel is hidden). This
    # plain snapshot retains the user's inputs and avoids replacing bank forecasts with widget minima.
    snapshot = ss.get("pricer_inputs", {})
    for key, value in snapshot.items():
        if key not in ss:
            ss[key] = value
    if ss.get(COLLAPSED, False):
        ss[DRAWN] = False
        with st.container(key="pricer_full"):
            deal = render_collapsed_bar()
            render_result_area(deal)
        return
    if not ss.get(DRAWN, True):
        # The panel reopens. Values written while it was hidden (the case study's "Show me" buttons) are no
        # longer "new" for Streamlit, which would then send the widgets' defaults to the browser (backend and
        # screen would disagree, and the next click would send the defaults back). Writing them again before
        # the widgets are drawn makes the browser show them.
        for key, value in snapshot.items():
            ss[key] = value
    ss[DRAWN] = True
    left, right = st.columns([1, 2.7], gap="medium")
    with left:
        with st.container(horizontal=True, key="pricer_setup_head", vertical_alignment="center", gap="small"):
            UI.section("Deal setup", "USD · annual rates")
            st.button("Hide setup", key="pricer_collapse", icon=":material/keyboard_double_arrow_left:",
                      on_click=set_collapsed, args=(True,), help=TOGGLE_HELP["hide"])
        with st.container(height=730, border=False, key="pricer_inputs_box"):
            deal = render_inputs()
        st.session_state["pricer_inputs"] = {k: st.session_state[k] for k in INPUT_KEYS if k in st.session_state}
        if st.button("Price deal", type="primary", width="stretch", disabled=deal is None, key="price_deal",
                     help=HELP["price_deal"]):
            run_pricing(deal)
    with right:
        render_result_area(deal)


def render_result_area(deal: PX.Deal | None) -> None:
    """Last priced result (kept until the next Price deal), then the session's deal comparison."""
    res = st.session_state.get("priced_result")
    if res is None:
        UI.section("Ready to price")
        UI.note("Select a bank or enter annual losses, set the pool and tranche, then click <b>Price deal</b>. "
                "The default pool is illustrative; it is not an observed securitization.")
        C.kpi_tiles([C.Tile("Fair coupon", "—", "", "xl", "Expected discounted cash flows", "accent"),
                     C.Tile("Decision", "Awaiting inputs", "", "s", "Proposed coupon is optional")])
    elif st.session_state.get("pricing_fingerprint") != pricing.fingerprint():
        st.warning("Data or model assumptions changed. Click Price deal to refresh the result before viewing analyses or exports.")
    else:
        if deal != res.deal:
            st.warning("Inputs changed. Results and exports show the last priced deal; click Price deal to refresh.")
        render_results(res, st.session_state["pricing_elapsed"])
        with UI.about():
            UI.about_section("How to read this pricing")
            st.markdown(HOW_TO_READ)
    saved = st.session_state.get("compared_deals", [])
    if saved:
        UI.section("Deal comparison", f"{len(saved)} deals · current session")
        names = [row.get("Deal") or f"Deal {i + 1}" for i, row in enumerate(saved)]
        frame = pd.DataFrame([{k: v for k, v in row.items() if k != "Deal"} for row in saved])
        frame = frame.T.reset_index(names="Metric")
        frame.columns = ["Metric", *names]
        UI.html_table(frame)
        if st.button("Clear comparison", key="clear_comparison", help=HELP["clear_comparison"]):
            st.session_state["compared_deals"] = []
            st.rerun()
