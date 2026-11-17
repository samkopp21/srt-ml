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


def rebalance(changed):
    mix = {f: st.session_state[f"mix_{f}"] for f in FAMILIES}
    for f, value in pricing.rebalance_mix(mix, changed, mix[changed]).items():
        st.session_state[f"mix_{f}"] = value


def pct(value):
    return "—" if value is None else f"{100 * value:,.2f}"


def render_inputs():
    for f, value in zip(FAMILIES, (60, 30, 10, 0)):
        st.session_state.setdefault(f"mix_{f}", value)
    UI.section("Deal setup", "USD · annual rates")
    source = st.radio("Loss forecast source", ["FDIC bank", "Manual losses"], horizontal=True, key="loss_source")
    bank, cert, group = None, None, "hors_top100"
    if source == "FDIC bank":
        index = data.bank_index()
        labels = dict(zip(index.CERT.astype(int), index.label))
        certs = list(labels)
        cert = st.selectbox("Bank · search name or CERT", certs, key="bank_cert",
                            index=certs.index(21074) if 21074 in certs else 0, format_func=labels.get)
        try:
            with st.spinner("Loading bank forecast…"):
                bank = pricing.bank_prediction(cert)
        except (KeyError, ValueError, ImportError, OSError):
            st.error("Bank forecast unavailable. Select another bank or use manual losses.")
        if bank:
            loss = "—" if bank['loss_total'] is None else f"{bank['loss_total']:.2f}%"
            UI.note(f"<b>{html.escape(UI.bank_name(bank['name']))}</b> · {data.fmt_quarter(bank['quarter'])}"
                    f"<br>Next-year loss <b>{loss}</b> · risk rank "
                    f"<b>{bank['risk_rank'] or '—'} / {bank['n_group'] or '—'}</b>"
                    f"<br>{theme.GROUP_LABELS[bank['group']]} · rank 1 is highest risk")
            if bank["top_decile"] or (bank["group"] != "top100" and bank["top_decile_all"]):
                UI.note("<b>Riskiest decile</b> · review the forecast and pool selection.", "alert")
            if not bank["is_latest_quarter"]:
                st.warning("This bank's call report is older than the current reporting date.")
            if not bank["in_domain"]:
                st.warning("This bank is outside the model's training domain.")
            group = bank["group"]
    else:
        group = st.selectbox("Reference segment", ["hors_top100", "top100"],
                             format_func=theme.GROUP_LABELS.get, key="manual_group")
    identity = (source, cert)
    if (st.session_state.get("forecast_identity") != identity
            or any(f"loss_{f}" not in st.session_state for f in FAMILIES)):
        for f, fallback in zip(FAMILIES, (0.4, 0.8, 1.5, 0.5)):
            value = bank["loss_by_family"].get(f) if bank else fallback
            st.session_state[f"loss_{f}"] = float(value if value is not None else fallback)
        st.session_state["forecast_identity"] = identity if bank or source == "Manual losses" else None
        st.session_state["override_losses"] = False
    override = source == "Manual losses" or st.checkbox("Override model losses", key="override_losses")
    with st.expander("Next-year losses by loan type", expanded=source == "Manual losses"):
        st.caption("Annual % of each loan type's balance. Negative forecasts mean net recoveries; pricing floors them at zero.")
        losses = {f: st.number_input(theme.FAMILY_LABELS[f] + " loss (%)", -10.0, 100.0,
                                     step=0.05, format="%.3f", key=f"loss_{f}", disabled=not override)
                  for f in FAMILIES}
        if bank:
            missing = [theme.FAMILY_LABELS[f] for f in FAMILIES if not bank["family_in_domain"][f]]
            if missing:
                st.caption("Outside this bank model's domain: " + ", ".join(missing) + ". Review the pool allocation.")
    UI.section("Reference pool", "Separate from the bank balance sheet")
    amount = st.number_input("Pool amount ($ million)", 1.0, 100000.0, 150.0, step=50.0, key="pool_amount")
    for f in FAMILIES:
        st.slider(theme.FAMILY_LABELS[f] + " allocation (%)", 0, 100, key=f"mix_{f}", on_change=rebalance, args=(f,))
    shares = {f: st.session_state[f"mix_{f}"] / 100 for f in FAMILIES}
    st.caption("Allocation total: 100% · other sliders rebalance proportionally.")
    states = st.multiselect("Pool states", list(C.STATE_NAMES), key="pool_states",
        format_func=lambda code: f"{C.STATE_NAMES[code]} ({code})",
        help="Selected states receive equal weights. Empty: headquarters region for smaller banks; national for top 100 or manual deals.")
    UI.section("Tranche & return")
    c1, c2 = st.columns(2)
    attach = c1.number_input("Attachment (%)", 0.0, 99.0, 0.0, step=0.5, key="attach")
    detach = c2.number_input("Detachment (%)", 0.1, 100.0, 10.0, step=0.5, key="detach")
    maturity = st.slider("Maturity (years)", 4, 6, 4, key="maturity")
    required = st.number_input("Required annual yield (%)", 0.0, 100.0, 10.0, step=0.5, key="required_yield")
    has_coupon = st.checkbox("Enter a proposed coupon", key="has_coupon")
    coupon = st.number_input("Proposed annual coupon (%)", 0.0, 200.0, 15.0, step=0.25,
                             disabled=not has_coupon, key="coupon")
    with st.expander("Advanced assumptions"):
        st.caption("Pool quality and amortization are investor assumptions, not model estimates.")
        quality = st.slider("Pool quality multiplier", 0.2, 2.0, 1.0, step=0.05, key="quality",
            help="1 = bank quality; 0.5 = half its losses. Applies to model and long-run losses, not manual overrides.")
        amort = st.slider("Annual amortization (%)", 0, 50, 0, key="amortization",
            help="Sequential repayments reduce the bank's retained portion; the investor tranche does not amortize.")
        finite = st.checkbox("Specify number of loans", key="finite_pool")
        loans = st.number_input("Number of equal-sized loans", 1, 50_000_000, 3000, step=100,
                                 disabled=not finite, key="n_loans")
        lgd = {f: st.slider(theme.FAMILY_LABELS[f] + " LGD (%)", 1, 100,
                            round(PP.lgd_for(f) * 100), key=f"lgd_{f}") / 100 for f in FAMILIES}
        rho = st.slider("ρ multiplier", 0.25, 3.0, 1.0, step=0.05, key="rho_multiplier")
        rho_mode = st.selectbox("Correlation estimate", ["estimated", "basel"], key="rho_mode",
            format_func=lambda v: "Estimated regional ρ" if v == "estimated" else "Basel ρ (comparison)")
        copula = st.selectbox("Copula", ["gaussian", "student"], format_func=str.title, key="copula")
        nu = st.slider("Student degrees of freedom (ν)", 2, 30, 5, key="student_df")
        phi = st.slider("Factor persistence (φ)", 0.0, 0.95, round(PP.phi(), 2), step=0.01, key="phi")
        half = st.slider("Mean-reversion half-life (years)", 0.0, 10.0, 2.0, step=0.5, key="half_life")
        longrun = st.selectbox("Long-run loss average", ["full", "recent"], key="longrun",
                               format_func=lambda v: "1985–2025" if v == "full" else "2000–2025")
        sims = st.select_slider("Simulations", [10_000, 25_000, 50_000, 100_000, 200_000, 500_000],
                                value=50_000, format_func=lambda v: f"{v:,}", key="n_sims")
        enabled = st.checkbox("Require p5 IRR to meet the floor", value=False, key="tail_enabled")
        floor = st.number_input("p5 IRR floor (%)", -99.0, 100.0, 0.0, step=1.0, key="irr_floor",
            help="The tail-floor coupon is always shown; it affects the verdict only when enabled.")
    if attach >= detach:
        st.error("Detachment must be above attachment.")
        return None
    if source == "FDIC bank" and not bank:
        return None
    if bank and not override and any(shares[f] > 0 and bank["loss_by_family"][f] is None for f in FAMILIES):
        st.error("A loan type has no forecast. Enable overrides and enter its expected loss.")
        return None
    return PX.Deal(cert=cert, name=UI.bank_name(bank["name"]) if bank else "Manual pool",
        pool_notional=amount * 1e6, shares=shares, regions={s: 1 / len(states) for s in states} or None,
        el_year1={f: losses[f] / 100 for f in FAMILIES} if override else None, group=group,
        attach=attach / 100, detach=detach / 100, maturity=maturity, required_yield=required / 100,
        coupon=coupon / 100 if has_coupon else None, pool_quality=quality, amortization=amort / 100,
        n_loans=int(loans) if finite else None, lgd=lgd, rho_multiplier=rho, rho_mode=rho_mode,
        copula=copula, student_df=nu, phi=phi, half_life=half, longrun_mode=longrun, n_sims=sims,
        tail_enabled=enabled, irr_floor=floor / 100)


def render_charts(res):
    deal = res.deal
    view = st.radio("Result view", ["Distributions", "Cash flows", "Sensitivities", "Copulas & crises"],
                     horizontal=True, key="result_view", label_visibility="collapsed")
    if view == "Distributions":
        C.show(C.histogram_with_markers(res.paths["tranche_loss"], title="Tranche loss distribution",
            subtitle="% of original tranche · frequency in % of paths", height=350,
            markers=[C.Marker(res.tranche["mean"], "EL", "accent"), C.Marker(res.tranche["var95"], "VaR 95"),
                     C.Marker(res.tranche["es95"], "ES 95", "reference"), C.Marker(res.tranche["var99"], "VaR 99"),
                     C.Marker(res.tranche["es99"], "ES 99", "reference")], wipeout_at=1,
            source="SRT Monte Carlo · retained forecasts / investor inputs"))
        a, b = st.columns(2)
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
        C.show(C.line_chart(frame, "year", [C.Series(f, theme.FAMILY_LABELS[f], theme.FAMILY_COLOR_KEY[f])
            for f in res.families.family] + [C.Series("pool", "Pool", emphasis=True)], title="Expected loss rates by year",
            subtitle="Annual % of each type's balance; pool = allocation-weighted rate", end_labels=False,
            height=360, source="Forecast → long-run segment average"))
        st.caption("Rates before amortization. Dollar losses below also reflect remaining pool balances.")
        cash = res.cashflows[["year", "pool_loss_usd", "notional_begin_usd", "tranche_loss_usd", "coupon_usd",
                              "redemption_usd", "cash_flow_usd", "present_value_usd"]].copy()
        for col in cash.columns[1:]:
            cash[col] /= 1e6
        cash.columns = ["Year", "Pool loss", "Opening tranche", "Tranche loss", "Coupon", "Principal", "Cash flow", "PV"]
        UI.section("Expected cash flows", f"$ million · initial investment ${res.params['tranche_notional_usd'] / 1e6:,.2f}m")
        UI.html_table(cash, {c: "{:,.3f}" for c in cash.columns[1:]})
    else:
        with st.spinner("Calculating sensitivities and crisis replays…"):
            analysis = pricing.analysis(deal)
        if view == "Sensitivities":
            for field, label, unit in [("attach", "Attachment", "% of pool · tranche thickness unchanged"),
                ("rho_multiplier", "ρ multiplier", "× estimated / Basel correlation"),
                ("el_multiplier", "Expected-loss multiplier", "× year-one and long-run losses")]:
                frame = analysis["sensitivities"][field].copy()
                frame["fair_coupon"] *= 100
                if field == "attach":
                    frame["value"] *= 100
                fig = C.line_chart(frame, "value", [C.Series("fair_coupon", "Fair coupon", emphasis=True)],
                    title=f"Fair coupon vs {label.lower()}", subtitle=unit, end_labels=False, height=290,
                    source="Same simulation seed at every point")
                fig.update_xaxes(title=label, hoverformat=".2f")
                C.show(fig)
            st.caption("For first loss, higher correlation can lower the fair coupon while increasing wipeout risk.")
        else:
            copulas = analysis["copulas"]
            C.show(C.bar_chart(["Gaussian", f"Student · ν = {deal.student_df:g}"],
                {"Fair coupon": (copulas.fair_coupon * 100).tolist(),
                 "Wipeout probability": (copulas.prob_wipeout * 100).tolist()},
                colors={"Fair coupon": "amber", "Wipeout probability": "red"}, title="Gaussian vs Student",
                subtitle="Annual coupon and full-term wipeout probability · %", height=300, source="Same deal and simulation count"))
            lead = st.checkbox("Replay from one year before the crisis peak", key="replay_lead")
            C.show(C.crisis_replay(res.tranche_by_year, analysis["replays"], lead=lead))
            st.caption("Historical segment losses / long-run average × pool long-run loss. Top 100 uses national history; "
                       "smaller banks use selected regions. Deterministic scenarios, not forecasts or probabilities.")


def render_results(res, elapsed):
    deal = res.deal
    UI.section("Pricing result", f"{deal.name} · {deal.maturity} years · {res.params['n_sims']:,} paths")
    tone = "" if res.go is None else "go" if res.go else "alert"
    margin = "No coupon proposed" if res.margin_bp is None else f"{res.margin_bp:+,.0f} bp vs fair coupon"
    C.kpi_tiles([C.Tile("Fair coupon", pct(res.fair_coupon), "%", "xl", f"Monte Carlo SE {res.fair_coupon_se * 10000:.1f} bp", "accent"),
        C.Tile("Proposed coupon", pct(deal.coupon), "%" if deal.coupon is not None else "", "l", "Annual · on remaining nominal"),
        C.Tile("Decision", res.verdict, "", "s", margin, tone)])
    st.caption(f"Pool ${deal.pool_notional / 1e6:,.0f}m · tranche {100 * deal.attach:g}–{100 * deal.detach:g}% "
        f"(${res.params['tranche_notional_usd'] / 1e6:,.1f}m) · required yield {pct(res.params['required_yield'])}% "
        f"· response {elapsed:.2f}s · identical inputs cached")
    status = "Active criterion" if res.tail_enabled else "Information only · criterion off"
    UI.note(f"<b>Tail-floor coupon {pct(res.tail_coupon)}%</b> · p5 IRR floor {pct(res.irr_floor)}% · {status}. "
            f"Minimum coupon for GO: {pct(res.min_coupon)}%.")
    warnings = pricing.warning_messages(res)
    if warnings:
        UI.note("<b>Guardrails · review before using this price</b><br>" + "<br>".join(map(html.escape, warnings)), "alert")
    UI.section("Tranche risk", "Full-term loss · % of original tranche")
    C.kpi_tiles([C.Tile(label, pct(res.tranche[key]), "%", "m") for label, key in
        [("Expected loss", "mean"), ("VaR 95", "var95"), ("ES 95", "es95"), ("VaR 99", "var99"), ("ES 99", "es99")]])
    C.kpi_tiles([C.Tile("Wipeout probability", pct(res.tranche["prob_wipeout"]), "%", "m", tone="alert"),
        C.Tile("Mean IRR", pct(res.irr["mean"]), "%", "m"), C.Tile("p5 IRR", pct(res.irr["p5"]), "%", "m"),
        C.Tile("p1 IRR", pct(res.irr["p1"]), "%", "m")])
    st.caption(f"IRR and cash flows at the {'proposed' if deal.coupon is not None else 'fair'} coupon ({pct(res.coupon_used)}%). "
               "VaR = loss quantile; ES = mean loss in that tail.")
    render_charts(res)
    UI.section("Save this deal", "Session comparison & downloads")
    if st.button("Add to comparison", key="add_comparison"):
        saved = st.session_state.setdefault("compared_deals", [])
        row = pricing.comparison_row(deal, res)
        if row not in saved:
            saved.append(row)
        st.success("Deal added to this session's comparison.")
    files = pricing.export_files(deal, res)
    for col, (filename, body) in zip(st.columns(len(files)), files.items()):
        col.download_button("Download " + filename.replace("_", " "), body, file_name=filename,
            mime="text/csv" if filename.endswith("csv") else "text/plain", key=f"export_{filename}")


def render():
    UI.page_head("SRT pricer", "Funded credit protection · price the pool, inspect the tails, compare the terms")
    if not UI.require_data():
        return
    # Streamlit deletes widget keys when another page is visited. This plain snapshot
    # retains the user's inputs and avoids replacing bank forecasts with widget minima.
    for key, value in st.session_state.get("pricer_inputs", {}).items():
        if key not in st.session_state:
            st.session_state[key] = value
    left, right = st.columns([1, 2.7], gap="large")
    with left:
        with st.container(height=670, border=False):
            deal = render_inputs()
        st.session_state["pricer_inputs"] = {k: st.session_state[k] for k in INPUT_KEYS if k in st.session_state}
        if st.button("Price deal", type="primary", width="stretch", disabled=deal is None, key="price_deal"):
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
    with right:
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
        saved = st.session_state.get("compared_deals", [])
        if saved:
            UI.section("Deal comparison", f"{len(saved)} deals · current session")
            frame = pd.DataFrame(saved).T.reset_index(names="Metric")
            frame.columns = ["Metric", *[f"Deal {i + 1}" for i in range(len(saved))]]
            UI.html_table(frame)
            if st.button("Clear comparison", key="clear_comparison"):
                st.session_state["compared_deals"] = []
                st.rerun()
