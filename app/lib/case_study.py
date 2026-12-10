"""Guided case study (brick 8e): "Which deal would you do?", on the Welcome tab under the video (lib/welcome.py).

Two smaller US banks offer the same first-loss SRT tranche; a visitor (the professor) follows six
numbered steps. Each "Show me" button opens another tab with every setting already filled in
(st.session_state, then st.switch_page): nothing to type. A discreet banner on the opened tab
("Case study · step N of 6") leads back here (Welcome tab, scrolled down to the case study).
Layout (10/12/2026): airy, like the rest of the Welcome page (CSS block "Welcome" of lib/theme.py);
the content and the buttons are those of 8e.

Every figure is computed live with the functions of the other tabs (bank forecasts read by
pricing.bank_prediction, pricing.price, crisis replays, local SHAP of lib.explorer), so the numbers
of this page always match the tab that a button opens, including after Update data. The two banks
and the deal terms come from app/case_study.yaml, written by scripts/case_study_select.py (criteria
and candidate pairs: docs/case_study.md). A pair is a "story" only if bank A is NO-GO and bank B GO
at the default settings, and bank A's SHAP explanation rests on trailing-year variables (ANNUAL_VARS),
not on one quarter: story_holds() checks it (tests, and the selection script after an update).
Crisis replays are scaled to each bank's risk against its peers today (pricer default replay_base="bank").
"""

from __future__ import annotations

import html
import math
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from lib import charts as C
from lib import components as UI
from lib import data, pricing
from lib import pricer_page as PG
from lib.feature_labels import LABELS as FEATURE_DETAILS

CONFIG_FILE = Path(__file__).resolve().parents[1] / "case_study.yaml"
FAMILIES = pricing.FAMILIES
STATE = "case_study"                  # session key: {"step", "page", "label"} of the tab opened from here
RETURN = "case_study_return"          # session flag: back from a step, the Welcome tab scrolls to the case study
N_STEPS = 6
CONCLUSION = ("The model does not predict when the next crisis comes; "
              "it tells you which bank you should not insure.")
DISCLAIMER = ("Illustration built on public FDIC call reports and the production model of this project. "
              "Pool, tranche and coupons are hypothetical; this is not an assessment of either bank "
              "nor an investment recommendation.")
# Pages opened by the buttons: file (for st.switch_page) and title (shown in the header strip).
PAGES = {"case": ("app_pages/0_Welcome.py", "Welcome"),
         "overview": ("app_pages/1_Overview.py", "Overview"),
         "explorer": ("app_pages/2_Bank_explorer.py", "Bank explorer"),
         "pricer": ("app_pages/5_SRT_pricer.py", "SRT pricer"),
         "performance": ("app_pages/3_Model_performance.py", "Model performance")}
# Settings the "Go further" section suggests (on deal A): pricer widget values in display units.
GO_FURTHER = {
    "student": {"copula": "student"},
    "yield": {"required_yield": 12.0},
    "quality": {"quality": 0.5},
}
# Bank A must be risky over the YEAR, not only in the last quarter (decision 10/12/2026): its SHAP
# explanation must rest on these trailing-year variables rather than on the quarterly ones.
ANNUAL_VARS = ("provision_rate_4q", "nco_rate_4q", "npl_ratio")
QUARTER_VARS = ("provision_rate", "nco_rate_q")


class CaseStudyUnavailable(RuntimeError):
    """The configured banks are missing from the current data (e.g. after an update)."""


# --------------------------------------------------------------------------------------------
# Configuration and deals
# --------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=4)
def _config(mtime: int) -> dict:
    return yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))


def config() -> dict:
    return _config(CONFIG_FILE.stat().st_mtime_ns)


def pair(cfg: dict | None = None) -> dict:
    """The selected pair: bank_a, bank_b (FDIC CERT), coupon_a, coupon_b (% a year) and the common
    deal terms in pricer units (pool_amount $ million, mix %, attach / detach %, maturity years,
    required_yield %)."""
    cfg = cfg or config()
    chosen = [p for p in cfg["pairs"] if p["id"] == cfg["selected"]]
    if len(chosen) != 1:
        raise ValueError(f"app/case_study.yaml: no single pair with id {cfg['selected']}.")
    return chosen[0]


def negotiated_coupon(fair_coupon: float) -> float:
    """Coupon (%) bank A should offer: its fair coupon rounded UP to the next quarter point."""
    return math.ceil(round(fair_coupon * 100 * 4, 6)) / 4


def pricer_values(p: dict, side: str, coupon: float | None = None, **overrides) -> dict:
    """Every pricer widget value (display units) for deal A or B; default settings elsewhere.
    coupon: proposed coupon in % (default: the bank's offer)."""
    v = PG.default_inputs()
    v.update(loss_source="FDIC bank", bank_cert=int(p[f"bank_{side}"]), override_losses=False,
             pool_amount=float(p["pool_amount"]), attach=float(p["attach"]), detach=float(p["detach"]),
             maturity=int(p["maturity"]), required_yield=float(p["required_yield"]), has_coupon=True,
             coupon=float(p[f"coupon_{side}"] if coupon is None else coupon))
    for f in FAMILIES:
        v[f"mix_{f}"] = int(p["mix"].get(f, 0))
    v.update(overrides)
    return v


def deal(p: dict, side: str, coupon: float | None = None, **overrides):
    """The PX.Deal that the pricer tab prices with pricer_values (same function as the tab)."""
    v = pricer_values(p, side, coupon, **overrides)
    return PG.deal_from_inputs(v, pricing.bank_prediction(v["bank_cert"]))


# --------------------------------------------------------------------------------------------
# Live figures
# --------------------------------------------------------------------------------------------
def _fmt_value(feature: str, raw: str) -> str:
    unit = FEATURE_DETAILS[feature][2]
    try:
        x = float(raw)
    except (TypeError, ValueError):
        return str(raw)
    if abs(x) < 0.005:
        x = 0.0                                            # no "-0.00%"
    if unit.startswith("%"):
        return f"{x:,.2f}%"
    if unit == "percentage points":
        return f"{x:+.2f} pp"
    return f"{x:,.3g}"


def drivers(cert: int, quarter: str, sign: int, n: int = 3) -> list[dict]:
    """The n largest local SHAP contributions of the total-loss model pushing the forecast up
    (sign=+1) or down (sign=-1): label, input value and contribution (pp)."""
    from lib import explorer
    c = explorer.local_explanation(int(cert), quarter, "total")["contributions"]
    c = c[c["contribution"] * sign > 0].sort_values("contribution", ascending=sign < 0).head(n)
    return [{"feature": r.feature, "label": FEATURE_DETAILS[r.feature][0], "value": _fmt_value(r.feature, r.value),
             "contribution": float(r.contribution)} for r in c.itertuples()]


def _side_facts(p: dict, side: str) -> dict:
    cert = int(p[f"bank_{side}"])
    bank = pricing.bank_prediction(cert)
    if not bank["is_latest_quarter"]:
        raise CaseStudyUnavailable(f"CERT {cert} has no report in the latest quarter.")
    d = deal(p, side)
    res = pricing.price(d)
    replays = pricing.crisis_replays(d).set_index("scenario")
    gfc = replays.loc["gfc"]
    gfc_segment = pricing.crisis_replays(d, base="segment").set_index("scenario").loc["gfc"]
    regions = res.params["regions"]
    return {
        "side": side, "cert": cert, "name": UI.bank_name(bank["name"]), "state": bank["state"],
        "quarter": bank["quarter"], "loss_total": bank["loss_total"], "risk_rank": bank["risk_rank"],
        "n_group": bank["n_group"], "top_decile": bool(bank["top_decile"]),
        "risk_percentile": bank["risk_percentile"],
        "region": ", ".join(pricing.REGION_LABELS.get(k, k) for k in regions),
        "coupon": d.coupon, "fair_coupon": res.fair_coupon, "verdict": res.verdict, "margin_bp": res.margin_bp,
        "tranche_el": res.tranche["mean"], "var99": res.tranche["var99"], "wipeout": res.tranche["prob_wipeout"],
        "pool_el": res.pool["mean"], "warnings": list(res.warning_codes),
        "gfc_tranche_loss": float(gfc["tranche_loss"]), "gfc_irr": float(gfc["irr"]),
        "gfc_pool_loss": float(gfc["pool_loss"]), "gfc_percentile": float(gfc["mc_percentile"]),
        "relative_risk": float(gfc["relative_risk"]),
        "gfc_segment_tranche_loss": float(gfc_segment["tranche_loss"]),
        "drivers": drivers(cert, bank["quarter"], +1 if side == "a" else -1),
    }


@st.cache_data(show_spinner=False, max_entries=4)
def _facts(p_items: tuple, stamp: tuple) -> dict:
    p = {k: (dict(v) if isinstance(v, tuple) else v) for k, v in p_items}
    a, b = _side_facts(p, "a"), _side_facts(p, "b")
    groups = data.group_forecast()
    small = groups.loc["hors_top100"]
    history = data.losses_history()
    peak = history.loc[history["hors_top100"].idxmax()]
    alerts = data.table("performance_alerts.parquet").set_index("model")
    new_coupon = negotiated_coupon(a["fair_coupon"])
    renegotiated = pricing.price(deal(p, "a", coupon=new_coupon))
    further = {}
    for key, overrides in GO_FURTHER.items():
        r = pricing.price(deal(p, "a", **overrides))
        further[key] = {"fair_coupon": r.fair_coupon, "verdict": r.verdict, "var99": r.tranche["var99"],
                        "wipeout": r.tranche["prob_wipeout"]}
    return {
        "pair": p, "a": a, "b": b,
        "overview": {"forecast": float(small["forecast"]), "observed": float(small["realized_q"]),
                     "quarter": str(small["quarter"]), "n_banks": int(small["n_banks"]),
                     "forecast_all": float(groups.loc["toutes", "forecast"]),
                     "peak": float(peak["hors_top100"]), "peak_year": int(pd.Timestamp(peak["date"]).year)},
        "negotiation": {"coupon": new_coupon / 100, "coupon_pct": new_coupon, "fair_coupon": renegotiated.fair_coupon,
                        "verdict": renegotiated.verdict, "margin_bp": renegotiated.margin_bp},
        "alerts": {"share": float(alerts.loc["lgbm", "top_decile_share"]),
                   "naive": float(alerts.loc["naive", "top_decile_share"]),
                   "auc": float(alerts.loc["lgbm", "auc"]), "n_banks": int(alerts.loc["lgbm", "n_failure_banks"])},
        "further": further,
    }


def facts(p: dict | None = None) -> dict:
    """All the figures of the page (small values only), cached per data / model version."""
    p = p or pair()
    items = tuple((k, tuple(sorted(v.items())) if isinstance(v, dict) else v) for k, v in sorted(p.items()))
    try:
        return _facts(items, pricing.fingerprint() + (data._mtime("banks_latest.parquet"),))
    except (KeyError, pricing.LocalDataRequired) as exc:
        raise CaseStudyUnavailable(f"bank A (CERT {p['bank_a']}) or bank B (CERT {p['bank_b']}) has no forecast "
                                   "in the latest call report.") from exc


def annual_drivers(drivers_a: list[dict]) -> bool:
    """Bank A's explanation rests on trailing-year variables: its largest upward SHAP contribution
    and at least two of its three largest are in ANNUAL_VARS."""
    names = [d["feature"] for d in drivers_a[:3]]
    return bool(names) and names[0] in ANNUAL_VARS and sum(n in ANNUAL_VARS for n in names) >= 2


def story_holds(f: dict) -> list[str]:
    """Empty list when the pair tells the intended story; otherwise the broken conditions."""
    a, b = f["a"], f["b"]
    checks = {
        "bank A in the riskiest decile of its group": a["top_decile"],
        "bank A's SHAP explanation rests on trailing-year variables": annual_drivers(a["drivers"]),
        "bank A NO-GO at its offered coupon": a["verdict"] == "NO-GO",
        "bank B GO at its offered coupon": b["verdict"] == "GO",
        "bank A offers more than bank B": a["coupon"] > b["coupon"],
        "offered coupons between 10% and 16%": all(0.10 <= s["coupon"] <= 0.16 for s in (a, b)),
        "GFC replay clearly worse for bank A": a["gfc_tranche_loss"] - b["gfc_tranche_loss"] >= 0.20,
        "bank A GO at the negotiated coupon": f["negotiation"]["verdict"] == "GO",
    }
    return [name for name, ok in checks.items() if not ok]


# --------------------------------------------------------------------------------------------
# Opening a tab with its settings filled in
# --------------------------------------------------------------------------------------------
def _pricer_rows(f: dict) -> list[dict]:
    """Comparison rows of deals A and B (labelled columns, with the 2007-2011 replay)."""
    rows = []
    for side in ("a", "b"):
        s = f[side]
        d = deal(f["pair"], side)
        row = {"Deal": f"Case study · {side.upper()}", **pricing.comparison_row(d, pricing.price(d)),
               "GFC 2007–11 replay · tranche loss": f"{s['gfc_tranche_loss']:.1%}",
               "GFC 2007–11 replay · IRR": f"{s['gfc_irr']:.1%}"}
        rows.append(row)
    return rows


def _open_pricer(f: dict, side: str, view: str, coupon: float | None = None, **overrides) -> None:
    """Pricer widgets, priced result and comparison rows of deal A or B (coupon in %, default: the offer)."""
    ss = st.session_state
    p = f["pair"]
    values = pricer_values(p, side, coupon, **overrides)
    for key, value in values.items():
        ss[key] = value
    ss["pricer_inputs"] = {k: v for k, v in values.items() if k in PG.INPUT_KEYS}
    ss.pop("forecast_identity", None)            # the pricer reloads the bank's own forecasts
    for f_ in FAMILIES:
        ss.pop(f"loss_{f_}", None)
    d = PG.deal_from_inputs(values, pricing.bank_prediction(values["bank_cert"]))
    t0 = time.perf_counter()
    ss["priced_result"] = pricing.price(d)
    ss["pricing_elapsed"] = time.perf_counter() - t0
    ss["pricing_fingerprint"] = pricing.fingerprint()
    ss["result_view"] = view
    ss["replay_lead"] = False
    ss["replay_segment"] = False
    rows = _pricer_rows(f)
    if coupon is not None:
        res = ss["priced_result"]
        rows.append({"Deal": "Case study · A renegotiated", **pricing.comparison_row(d, res)})
    own = [r for r in ss.get("compared_deals", []) if not str(r.get("Deal", "")).startswith("Case study")]
    ss["compared_deals"] = rows + own


def open_step(f: dict, step: int, side: str = "a", variant: str | None = None) -> str:
    """Fill the target tab's settings for this step and return its page file (for st.switch_page)."""
    ss = st.session_state
    s = f[side]
    letter = side.upper()
    if step == 1:
        ss["overview_group"], ss["overview_statistic"] = "hors_top100", "median"
        ss.pop("overview_years", None)
        page, label = "overview", "Where losses stand"
    elif step == 2:
        cert = s["cert"]
        ss.update(explorer_query=str(cert), explorer_current=True, explorer_cert=cert,
                  explorer_shap_target="total",
                  explorer_explanation_request=(cert, s["quarter"], "total", pricing.fingerprint()))
        page, label = "explorer", f"Bank {letter} · {s['name']}"
    elif step == 3:
        _open_pricer(f, side, "Distributions")
        page, label = "pricer", f"Deal {letter} · {s['name']} at {s['coupon']:.2%}"
    elif step == 4:
        _open_pricer(f, side, "Copulas & crises")
        page, label = "pricer", f"Stress test · deal {letter} · see the crisis chart below"
    elif step == 5:
        new = f["negotiation"]["coupon_pct"]
        _open_pricer(f, "a", "Distributions", coupon=new)
        page, label = "pricer", f"Deal A repriced at {new:.2f}%"
    elif step == 6:
        ss.update(performance_group="hors_top100", performance_period="crise 2007-10",
                  performance_warning_model="lgbm")
        page, label = "performance", "Why trust the model · early warning first"
    elif step == 7:                                      # Go further: deal A with one setting changed
        _open_pricer(f, "a", "Distributions", **GO_FURTHER[variant])
        page, label = "pricer", "Go further · " + {"student": "Student copula", "yield": "required yield 12%",
                                                    "quality": "pool quality 0.5"}[variant]
    else:
        raise ValueError(f"Unknown case-study step {step}.")
    ss[STATE] = {"step": min(step, N_STEPS), "page": PAGES[page][1], "label": label, "extra": step == 7}
    return PAGES[page][0]


def focus(page_title: str) -> bool:
    """True when the current tab was opened by a case-study button (banner and guided layout)."""
    state = st.session_state.get(STATE)
    return bool(state) and state.get("page") == page_title


def banner(page_title: str) -> None:
    """Discreet strip on a tab opened from the case study: step and a way back."""
    if not focus(page_title):
        return
    state = st.session_state[STATE]
    where = "Go further" if state.get("extra") else f"step {state['step']} of {N_STEPS}"
    with st.container(key="case_study_banner"):
        left, right = st.columns([5, 1.25], vertical_alignment="center")
        left.html(f"<div class='srt-guide-text'><b>Case study</b> · {where} · {html.escape(state['label'])}</div>")
        if right.button("Back to case study", key="case_study_back", icon=":material/arrow_back:",
                        type="tertiary", width="stretch",
                        help="Return to the six steps of the guided case study."):
            st.session_state[STATE] = None
            st.session_state[RETURN] = True          # the Welcome tab opens on the case study, not on the video
            st.switch_page(PAGES["case"][0])


# --------------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------------
def _pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:,.{digits}f}%"


def _bank(s: dict) -> str:
    return f"<b>{html.escape(s['name'])}</b> ({html.escape(s['state'] or '')})"


def _drivers_text(s: dict) -> str:
    return "; ".join(f"{html.escape(d['label'].lower())} {html.escape(d['value'])}" for d in s["drivers"])


def _rows(rows: list[tuple[str, str]]) -> str:
    """Label / text rows of a step (the text may contain b tags; labels are escaped)."""
    return "<div class='srt-step'>" + "".join(
        f"<div class='srt-step-row'><span class='srt-step-label'>{html.escape(label)}</span>"
        f"<div class='srt-step-text'>{text}</div></div>" for label, text in rows) + "</div>"


def _step(n: int, title: str, tab: str, look: str, shows: str, buttons: list[tuple[str, str, dict]], f: dict) -> None:
    """One step: title and tab it opens, the two text rows, its "Show me" button(s) on the right."""
    with st.container(key=f"case_step_{n}"):
        left, right = st.columns([4.4, 1.25], gap="large", vertical_alignment="center")
        left.html(f"<div class='srt-wstep-head'><span class='srt-wstep-title'>Step {n} · {html.escape(title)}</span>"
                  f"<span class='srt-wstep-tab'>{html.escape(tab)}</span></div>"
                  + _rows([("What to look at", look), ("What it shows", shows)]))
        with right:
            for label, key, kwargs in buttons:
                if st.button(label, key=key, icon=":material/arrow_forward:", width="stretch",
                             help=f"Opens the {tab} tab with the settings of this step already filled in."):
                    st.switch_page(open_step(f, n if n <= N_STEPS else 7, **kwargs))


def render() -> None:
    if not UI.require_data():
        return
    st.session_state[STATE] = None               # the banner belongs to tabs opened from this page
    try:
        with st.spinner("Preparing the case study…"):
            f = facts()
    except (CaseStudyUnavailable, FileNotFoundError, ValueError, pricing.LocalDataRequired) as exc:
        UI.note("The case study is unavailable with the current data: " + html.escape(str(exc)) +
                " The other tabs work as usual.", "warn")
        return
    p, a, b = f["pair"], f["a"], f["b"]
    mix = " / ".join(f"{p['mix'][k]}% {pricing.FAMILY_LABELS[k] if k != 're' else 'real estate'}"
                     for k in FAMILIES if p["mix"].get(k))
    tranche_usd = (p["detach"] - p["attach"]) / 100 * p["pool_amount"]
    # Welcome layout (10/12): the situation, then the three tiles under it, full width; the tiles show their
    # whole sub-label (no "…"), so the former one-line deal summary under them would only repeat the third tile.
    UI.note(
        "<b class='srt-case-title'>Which deal would you do?</b> "
        "You run a fund that buys <b>significant risk transfer</b> (SRT) tranches from banks. "
        f"Two smaller banks each offer you the <b>first-loss tranche</b> of a ${p['pool_amount']:,.0f}m loan pool "
        "with the same structure; you can take only one. "
        f"Bank A pays more: <b>{_pct(a['coupon'])}</b> a year against <b>{_pct(b['coupon'])}</b> for bank B.",
        "warn")
    C.kpi_tiles([
        C.Tile(f"Bank A · {a['name']}", f"{100 * a['coupon']:.2f}", "%", "l",
               f"Offered coupon · {a['state']} · {a['region']}", "accent"),
        C.Tile(f"Bank B · {b['name']}", f"{100 * b['coupon']:.2f}", "%", "l",
               f"Offered coupon · {b['state']} · {b['region']}"),
        C.Tile("Same deal for both", f"{p['attach']:g}–{p['detach']:g}", "%", "m",
               f"First-loss tranche (${tranche_usd:,.0f}m) of a ${p['pool_amount']:,.0f}m pool · {mix} · "
               f"{p['maturity']} years · required yield {p['required_yield']:g}%"),
    ])
    with UI.about():
        UI.about_section("How the case study works")
        st.caption("Six steps. Each “Show me” button opens a tab with the right settings; the strip at the top "
                   "of that tab brings you back here.")
        st.caption(f"Same deal for both banks: first-loss tranche {p['attach']:g}–{p['detach']:g}% "
                   f"(${tranche_usd:,.0f}m) of a ${p['pool_amount']:,.0f}m pool · {mix} · {p['maturity']} years · "
                   f"required yield {p['required_yield']:g}%.")

    o = f["overview"]
    gap = o["forecast"] - o["observed"]
    trend = (f"about the same ({o['forecast']:.2f}%)" if abs(gap) < 0.03 else
             f"{'a rise' if gap > 0 else 'a decline'} to {o['forecast']:.2f}%")
    _step(1, "Where losses stand", "Overview",
          "The three tiles at the top: loan losses today and the forecast for the next four quarters.",
          f"Smaller banks lose {o['observed']:.2f}% of their loans a year today; over the next year the model "
          f"expects {trend}, far below the {o['peak']:.1f}% peak of {o['peak_year']} "
          "on the loss-cycle chart. A calm market: the question is which bank, not when.",
          [("Show me", "case_show_1", {})], f)
    _step(2, "Meet the two banks", "Bank explorer",
          "The risk-rank tile, then the SHAP chart (opened for you): amber bars push the forecast up, "
          "blue bars pull it down.",
          f"{_bank(a)} ranks <b>{a['risk_rank']:,} of {a['n_group']:,}</b> smaller banks, in the riskiest decile "
          f"(forecast {a['loss_total']:.2f}% of loans), because of its past year: {_drivers_text(a)}. "
          f"{_bank(b)} ranks <b>{b['risk_rank']:,}</b> (forecast {b['loss_total']:.2f}%), held down by "
          f"{_drivers_text(b)}.",
          [("Show me · bank A", "case_show_2a", {"side": "a"}), ("Show me · bank B", "case_show_2b", {"side": "b"})], f)
    _step(3, "Price both deals", "SRT pricer",
          "The Decision tile, then the side-by-side comparison at the bottom of the page.",
          f"Fair coupon of A <b>{_pct(a['fair_coupon'])}</b> &gt; offered {_pct(a['coupon'])}: "
          f"<b>NO-GO</b> ({a['margin_bp']:+,.0f} bp). Fair coupon of B <b>{_pct(b['fair_coupon'])}</b> &lt; offered "
          f"{_pct(b['coupon'])}: <b>GO</b> ({b['margin_bp']:+,.0f} bp). A pays more, but not enough for its risk "
          f"(expected tranche loss {_pct(a['tranche_el'], 1)} against {_pct(b['tranche_el'], 1)}).",
          [("Show me · deal A", "case_show_3a", {"side": "a"}), ("Show me · deal B", "case_show_3b", {"side": "b"})], f)
    _step(4, "Stress test: replay 2007–2011", "SRT pricer · Copulas & crises",
          "The crisis-replay chart: the realised 2007–2011 losses of the pool's region, scaled to each "
          "bank's risk against its peers today and played on the tranche.",
          f"The 2008 crisis would wipe out <b>{_pct(a['gfc_tranche_loss'], 0)}</b> of tranche A against "
          f"<b>{_pct(b['gfc_tranche_loss'], 0)}</b> of tranche B (IRR {_pct(a['gfc_irr'], 1)} against "
          f"{_pct(b['gfc_irr'], 1)}). An average bank would replay the crisis as it happened "
          f"({_pct(a['gfc_segment_tranche_loss'], 0)} and {_pct(b['gfc_segment_tranche_loss'], 0)} with these pools); "
          f"here it is scaled by each bank's risk against its peers (bounded to 0.25–3 per loan type): "
          f"<b>{a['relative_risk']:.2g}</b> for bank A, <b>{b['relative_risk']:.2g}</b> for bank B.",
          [("Show me · deal A", "case_show_4a", {"side": "a"}), ("Show me · deal B", "case_show_4b", {"side": "b"})], f)
    n = f["negotiation"]
    _step(5, "Negotiate", "SRT pricer",
          "The Decision tile after repricing deal A at a higher coupon.",
          f"To be acceptable, bank A must pay at least its fair coupon, {_pct(a['fair_coupon'])}. "
          f"At <b>{_pct(n['coupon'])}</b> the same deal turns <b>{html.escape(n['verdict'])}</b> "
          f"({n['margin_bp']:+,.0f} bp): the model gives the price of the risk, not only a yes or no.",
          [(f"Show me · A at {_pct(n['coupon'])}", "case_show_5", {})], f)
    al = f["alerts"]
    _step(6, "Why trust the model", "Model performance",
          "The Early warning block, shown first: the share of future failures in the riskiest decile.",
          f"In out-of-sample tests on 2007–2011, <b>{al['share']:.0%}</b> of the reports of banks that failed within "
          f"the next year were already in the model's riskiest decile (naive forecast: {al['naive']:.0%}; "
          f"{al['n_banks']:,} failed banks).",
          [("Show me", "case_show_6", {})], f)

    UI.section("Conclusion")
    st.html(f"<div class='srt-conclusion'>{html.escape(CONCLUSION)}</div>")

    fu = f["further"]
    with st.expander("Go further (optional)"):
        st.caption("Three settings to try on deal A. Each button opens the pricer with that one setting changed.")
        items = [
            ("student", "Student copula", "Advanced assumptions › Copula",
             f"Defaults cluster in extreme years. For a first-loss tranche the fair coupon falls "
             f"({_pct(a['fair_coupon'])} → {_pct(fu['student']['fair_coupon'])}) while the wipeout probability "
             f"rises ({_pct(a['wipeout'], 1)} → {_pct(fu['student']['wipeout'], 1)}): the risk moves to the tail."),
            ("yield", "Required yield 12%", "Tranche & return",
             f"A more demanding investor: the fair coupon rises ({_pct(a['fair_coupon'])} → "
             f"{_pct(fu['yield']['fair_coupon'])}); the loss distribution does not change."),
            ("quality", "Pool quality 0.5", "Advanced assumptions",
             f"The bank selects loans with half its average losses: the fair coupon falls to "
             f"{_pct(fu['quality']['fair_coupon'])} and deal A becomes {fu['quality']['verdict']} at "
             f"{_pct(a['coupon'])}. Pool selection matters as much as the bank."),
        ]
        for key, title, where, text in items:
            left, right = st.columns([4.2, 1], gap="large", vertical_alignment="center")
            left.html(_rows([(title, f"{text} <em>Where: {html.escape(where)}.</em>")]))
            if right.button("Try it", key=f"case_try_{key}", icon=":material/arrow_forward:", width="stretch",
                            help="Opens the SRT pricer on deal A with this setting changed."):
                st.switch_page(open_step(f, 7, variant=key))
    st.caption(DISCLAIMER + f" Data: FDIC call reports of {data.fmt_quarter(a['quarter'])}.")
