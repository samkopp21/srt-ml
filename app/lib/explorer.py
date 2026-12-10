"""Bank explorer adapters: selected-bank reads and cached single-row TreeSHAP.

No fitting or bulk SHAP computation. The builder prepares the small peer series;
bank history and explanations are loaded only for the selected institution.
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import streamlit as st

from lib import charts as C
from lib import components, data, pricing, theme
from lib.feature_labels import label as feature_label
from lib.feature_labels import LABELS as FEATURE_DETAILS

FAMILIES = pricing.FAMILIES
LABELS = pricing.FAMILY_LABELS
GROUPS = pricing.GROUP_LABELS
PROFILE_FIELDS = ["CERT", "REPDTE", "NAME", "STALP", "ASSET", "LNLSGR", "DEP", "EQ", "NCLNLS",
                  "RBC1AAJ", "RBCT1CER", "NTLNLSQR"]


def build_peer_history() -> pd.DataFrame:
    """Observed quarterly losses; no future eligibility or survival filter."""
    from srt_ml import families, panel
    n = pd.read_parquet(panel.NCO_FILE, columns=["CERT", "REPDTE", "nco_total", "loans_total"])
    n = n.merge(families.bank_groups(), on=["CERT", "REPDTE"], validate="one_to_one")
    n = n[n["nco_total"].notna() & n["loans_total"].gt(0)]
    out = n.groupby(["REPDTE", "group"], observed=True).agg(
        losses=("nco_total", "sum"), loans=("loans_total", "sum"), n_banks=("CERT", "size")).reset_index()
    out["peer_rate"] = 400 * out["losses"] / out["loans"]
    return out


def build_bank_history(certs) -> pd.DataFrame:
    """Observed quarterly loss rate of every latest-report bank since 1985 (CERT, REPDTE, bank_rate in
    % annualised, float32). Lets the page and the online version draw a bank's history without the
    400 MB panel; gaps (no loans or no observed losses) are kept as missing values."""
    from srt_ml import panel
    n = pd.read_parquet(panel.NCO_FILE, columns=["CERT", "REPDTE", "nco_total", "loans_total"])
    n = n[n["CERT"].isin(pd.Series(certs).astype(n["CERT"].dtype))]
    n["bank_rate"] = (400 * n["nco_total"] / n["loans_total"].where(n["loans_total"].gt(0))).astype("float32")
    return n[["CERT", "REPDTE", "bank_rate"]].sort_values(["CERT", "REPDTE"]).reset_index(drop=True)


def build_latest_features(quarter) -> pd.DataFrame:
    """Model inputs of every bank of the latest call report (one row per bank, exact panel values):
    the local SHAP explanation reads its row here instead of the panel."""
    from srt_ml import panel
    return pd.read_parquet(panel.OUT_FILE, columns=["CERT", "REPDTE", *panel.feature_columns()],
                           filters=[("REPDTE", "==", pd.Timestamp(quarter))]).reset_index(drop=True)


def _use_snapshot() -> bool:
    return data.ONLINE or not data.snapshots_stale()


def search_banks(index: pd.DataFrame, query: str, current_only: bool) -> pd.DataFrame:
    """Literal FDIC-name search or exact CERT; no regex input."""
    d = index.loc[index["in_latest"]].copy() if current_only else index.copy()
    q = query.strip()
    if q:
        mask = d["NAME"].fillna("").str.contains(q, case=False, regex=False)
        if q.isdecimal():
            mask |= d["CERT"].eq(int(q))
        d = d.loc[mask]
    return d


@st.cache_data(show_spinner=False, max_entries=128)
def _profile(cert: int, quarter: str, stamp: tuple) -> dict:
    q = pd.Timestamp(quarter)
    path = data.ROOT / "data" / "raw" / "fdic" / "financials" / f"{q.year}Q{q.quarter}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"The FDIC call-report file for {q.year} Q{q.quarter} is unavailable.")
    rows = pd.read_parquet(path, columns=PROFILE_FIELDS, filters=[("CERT", "==", int(cert))])
    if rows.empty:
        raise ValueError("The selected bank has no record in this FDIC call-report file.")
    r = rows.iloc[0].to_dict()
    r["equity_ratio"] = 100 * r["EQ"] / r["ASSET"] if r["ASSET"] > 0 else np.nan
    r["npl_ratio"] = 100 * r["NCLNLS"] / r["LNLSGR"] if r["LNLSGR"] > 0 else np.nan
    return r


def bank_profile(cert: int, quarter: str) -> dict:
    latest = data.banks_latest()
    match = latest[latest["CERT"].eq(cert) & latest["REPDTE"].eq(pd.Timestamp(quarter))]
    if not match.empty:
        return match.iloc[0].to_dict()
    return _profile(int(cert), quarter, pricing.fingerprint())


@st.cache_data(show_spinner=False, max_entries=128)
def _history(cert: int, stamp: tuple) -> pd.DataFrame:
    snap = data.DASH / "explorer_bank_history.parquet"
    if snap.exists() and _use_snapshot():
        h = pd.read_parquet(snap, filters=[("CERT", "==", int(cert))])
        if not h.empty:
            return h.astype({"bank_rate": "float64"})
    path = data.ROOT / "data" / "processed" / "nco_quarterly.parquet"
    if not path.exists():
        raise FileNotFoundError("Observed loss history is prepared for latest-report banks only; former banks "
                                "need the local file nco_quarterly.parquet (run the app locally).")
    n = pd.read_parquet(path, columns=["CERT", "REPDTE", "nco_total", "loans_total"],
                        filters=[("CERT", "==", int(cert))]).sort_values("REPDTE")
    n["bank_rate"] = 400 * n["nco_total"] / n["loans_total"].where(n["loans_total"].gt(0))
    return n


def bank_history(cert: int, group: str) -> pd.DataFrame:
    if not (data.DASH / "explorer_peers.parquet").exists():
        raise FileNotFoundError("The prepared size-group history explorer_peers.parquet is unavailable. "
                                "Rebuild the dashboard files.")
    h = _history(int(cert), pricing.fingerprint())
    peer = data.table("explorer_peers.parquet")
    peer = peer.loc[peer["group"].eq(group), ["REPDTE", "peer_rate", "n_banks"]]
    return h.merge(peer, on="REPDTE", how="left", validate="one_to_one")


def forecast_warnings(prediction: dict, active=None) -> list[str]:
    p = prediction
    warnings = []
    if not p["is_latest_quarter"]:
        warnings.append("Historical bank: its last call report is " + data.fmt_date(p["quarter"]) +
                        ". The current production model is evaluated on that old report; this is not a "
                        "contemporaneous or out-of-sample forecast. No current hybrid calibration is applied.")
    if active is not None and pd.notna(active) and str(active) in ("0", "0.0", "False"):
        warnings.append("The FDIC directory marks this bank as inactive. Its CERT may refer "
                        "to a failed, merged or otherwise closed institution.")
    if not p["in_domain"]:
        warnings.append("Outside model domain: gross loans are below $10 million in 2026 dollars. "
                        "The numerical forecasts are extrapolations; a risk rank is not reported here.")
    weak = [LABELS[f] for f in FAMILIES if not p["family_in_domain"].get(f, False)]
    if weak:
        warnings.append("Insufficiently represented loan families: " + ", ".join(weak) +
                        ". Training requires at least $1 million in 2026 dollars and 2% of the loan "
                        "portfolio in each family. Their estimates are outside the training domain.")
    if p["in_domain"] and p.get("top_decile"):
        warnings.append("Riskiest decile in the " + GROUPS.get(p["group"], p["group"]).lower() +
                        " comparison group. This is a ranking of loan-loss forecasts, not a probability "
                        "of bank failure. The top-100 decile was not separately validated for failures.")
    return warnings


@st.cache_resource(show_spinner=False, max_entries=10)
def _explanation_model(target: str, stamp: tuple):
    from srt_ml import production
    return production.load(production.MODEL_NAMES[target])


@st.cache_data(show_spinner=False, max_entries=128)
def _local_explanation(cert: int, quarter: str, target: str, stamp: tuple) -> dict:
    """Exact TreeSHAP from saved trees, for one bank/report/target only."""
    from srt_ml import panel
    model, meta = _explanation_model(target, stamp)
    keys = [("CERT", "==", int(cert)), ("REPDTE", "==", pd.Timestamp(quarter))]
    snap = data.DASH / "explorer_features.parquet"
    rows = pd.DataFrame()
    if snap.exists() and _use_snapshot():
        rows = pd.read_parquet(snap, columns=panel.feature_columns(), filters=keys)
    if rows.empty:
        path = data.ROOT / "data" / "processed" / "panel.parquet"
        if not path.exists():
            raise FileNotFoundError("Model inputs are prepared for latest-report banks only; explaining an older "
                                    "report needs the local feature panel (run the app locally).")
        rows = pd.read_parquet(path, columns=panel.feature_columns(), filters=keys)
    if len(rows) != 1:
        raise ValueError("A unique feature row for this bank and report date is unavailable.")
    matrix, names, _ = model._matrix(rows, model.use_stalp)
    values = np.asarray(model.booster_.predict(matrix, pred_contrib=True, num_threads=1))[0]
    raw = float(np.asarray(model.booster_.predict(matrix, num_threads=1))[0])
    contributions = pd.DataFrame({"feature": names, "contribution": values[:-1],
                                  "value": [rows.iloc[0][name] for name in names]})
    contributions["value"] = contributions["value"].map(lambda x: "Missing" if pd.isna(x) else str(x))
    if not np.isclose(values.sum(), raw, rtol=1e-7, atol=1e-8):
        raise ValueError("The local contributions do not reconcile with the raw LightGBM prediction.")
    return {"contributions": contributions, "base": float(values[-1]), "raw": raw,
            "model": meta["name"], "train_limit": meta["train_limit"], "trained_at": meta["trained_at"]}


def local_explanation(cert: int, quarter: str, target: str = "total") -> dict:
    if target not in ("total", *FAMILIES):
        raise ValueError("Unknown forecast target.")
    return _local_explanation(int(cert), quarter, target, pricing.fingerprint())


def explanation_bridge(explanation: dict, prediction: dict, target: str) -> pd.DataFrame:
    """SHAP ends at raw LightGBM. The retained forecast has a separate adjustment."""
    raw = prediction["loss_total_lgbm"] if target == "total" else prediction["loss_by_family_lgbm"][target]
    retained = prediction["loss_total"] if target == "total" else prediction["loss_by_family"][target]
    if raw is None or retained is None or not np.isclose(raw, explanation["raw"], rtol=1e-7, atol=1e-7):
        raise ValueError("This explanation does not match the production forecast; rebuild the data.")
    return pd.DataFrame({"Step": ["TreeSHAP base value", "Sum of feature contributions", "Raw LightGBM forecast",
                                  "Hybrid adjustment (separate from SHAP)", "Retained production forecast"],
                         "Loss rate / change (pp)": [explanation["base"],
                                                    explanation["contributions"]["contribution"].sum(),
                                                    raw, retained - raw, retained]})


def hybrid_caption(hybrid: dict | None) -> str:
    """Production choice of brick 5e (models/hybrid.json, copied to meta.json by the builder)."""
    applied = (hybrid or {}).get("apply")
    if not applied:
        return "Production hybrid choice unavailable in the prepared data."
    names = {"total": "total", **{f: LABELS[f] for f in FAMILIES}}
    groups = {"top100": "top 100", "hors_top100": "smaller banks"}
    parts = []
    for target, label in names.items():
        chosen = [groups[g] for g in ("top100", "hors_top100") if g in applied.get(target, [])]
        parts.append(f"{label}: " + (" and ".join(chosen) if chosen else "none"))
    return ("Hybrid level adjustment in current production (chosen on the latest validation window, brick 5e) · "
            + "; ".join(parts) + ". Elsewhere the retained forecast is raw LightGBM.")


def _fmt(value, digits=2, suffix=""):
    return "Unavailable" if value is None or pd.isna(value) else f"{value:,.{digits}f}{suffix}"


SHAP_NOTE = ("Computed only on request, from the saved production trees and this bank's report. "
             "SHAP explains raw LightGBM. The hybrid adjustment is a separate step.")


def _input_label(value):
    if str(value) in ("True", "False"):
        return "Yes" if str(value) == "True" else "No"
    try:
        return f"{float(value):,.4g}"
    except (TypeError, ValueError):
        return str(value).replace("_", " ").title() if str(value) != "Missing" else "Missing"


def _render_shap_panel(cert: int, p: dict):
    """Local SHAP panel (dense layout: next to the loss history, right under the bank band). Returns
    (explanation, bridge, ranked contributions) once loaded for the current target, else None."""
    a, b, c = st.columns([1.2, 1.1, 1], vertical_alignment="bottom")
    with a:
        components.section("Local SHAP", "why this forecast")
    target = b.selectbox("Forecast to explain", ["total", *FAMILIES], key="explorer_shap_target",
                         format_func=lambda k: "Total loans" if k == "total" else LABELS[k],
                         label_visibility="collapsed",
                         help="Which production model to explain: the total-loan forecast or one of the "
                              "four loan-family forecasts.")
    token = (cert, p["quarter"], target, pricing.fingerprint())
    # on_click (not the button's return value): the request is known before the page runs, so the history
    # chart on the left can already take the height of the SHAP chart (shap_requested).
    c.button("Load local SHAP", key="explorer_explain", width="stretch", icon=":material/insights:",
             on_click=st.session_state.__setitem__, args=("explorer_explanation_request", token),
             help="Computes, for this bank only, how much each input pushed the raw LightGBM forecast "
                  "up or down from the model's average. Takes a few seconds the first time. " + SHAP_NOTE)
    if st.session_state.get("explorer_explanation_request") != token:
        components.note("Click <b>Load local SHAP</b> to see which inputs push this bank's forecast up (amber) or "
                        "down (steel blue). " + html.escape(SHAP_NOTE))
        return None
    try:
        explanation = local_explanation(cert, p["quarter"], target)
        bridge = explanation_bridge(explanation, p, target)
    except (FileNotFoundError, ValueError) as exc:
        st.warning(str(exc))
        return None
    contributions = explanation["contributions"].copy()
    contributions["label"] = contributions["feature"].map(feature_label)
    ranked = contributions.loc[contributions["contribution"].abs().sort_values(ascending=False).index]
    plotted = pd.concat([ranked.head(10), pd.DataFrame({"label": ["All remaining features"],
                        "contribution": [ranked.iloc[10:]["contribution"].sum()]})], ignore_index=True)
    fig = C.bar_chart(plotted["label"].tolist(), plotted["contribution"].tolist(),
                      title="Contributions to raw LightGBM",
                      subtitle="Change from the TreeSHAP base · pp · amber raises the forecast loss, steel blue lowers it",
                      unit="pp", decimals=3, orientation="h", colors=C.shap_colors(plotted["contribution"]),
                      source=f"{explanation['model']} · one report · exact TreeSHAP", height=330)
    fig.update_layout(margin={"l": 190})
    low, high = min(0, plotted.contribution.min()), max(0, plotted.contribution.max())
    pad = max(high - low, 0.01) * 0.15
    fig.update_xaxes(title_text="Contribution to raw loss forecast (pp)", range=[low - pad, high + pad])
    C.show(fig, key="explorer_shap")
    return explanation, bridge, ranked


def _render_shap_details(loaded, expanded: bool) -> None:
    """Bridge base -> raw -> retained and the full list of inputs, one click away."""
    with st.expander("Explain this production forecast · SHAP details (bridge to the retained forecast, all inputs)",
                     expanded=expanded and loaded is not None):
        if loaded is None:
            st.caption("Load the local SHAP explanation above to see the bridge from the TreeSHAP base value to the "
                       "retained forecast and the contribution of every input.")
            return
        explanation, bridge, ranked = loaded
        left, right = st.columns([1, 1.6])
        with left:
            components.html_table(bridge, {"Loss rate / change (pp)": "{:+.4f}"})
            st.caption(f"Model {explanation['model']}; trained {data.fmt_date(explanation['trained_at'])}; "
                       f"training report origins through {data.fmt_date(explanation['train_limit'])}. "
                       "Contributions add to the raw forecast only. They are model associations, not causal effects.")
        with right:
            ranked = ranked.copy()
            ranked["value"] = ranked["value"].map(_input_label)
            ranked["Unit"] = ranked["feature"].map(lambda feature: FEATURE_DETAILS[feature][2])
            components.html_table(ranked.rename(columns={"label": "Feature", "value": "Input value",
                                                         "contribution": "SHAP (pp)"})[
                ["Feature", "Input value", "Unit", "SHAP (pp)"]], {"Input value": "{}", "SHAP (pp)": "{:+.4f}"},
                max_rows=60)


# Peer position (10/12): ratios read from the prepared latest-report files only, never recomputed from
# data/processed. (column, label, unit, decimals, definition); the first available column of each line is used.
PEER_RATIOS = [
    [("nco_rate_4q", "Net charge-offs, last 4Q", "%", 2,
      "Net charge-offs of the last four quarters / mean gross loans (FDIC call reports)."),
     ("NTLNLSQR", "Net charge-offs, last quarter", "%", 2,
      "Net charge-offs of the latest quarter, annualised, / gross loans (FDIC NTLNLSQR).")],
    [("npl_ratio", "NPL / loans", "%", 2, "Nonaccrual loans + loans 90+ days past due / gross loans (NCLNLS / LNLSGR).")],
    [("equity_ratio", "Equity / assets", "%", 2, "Total equity / total assets (FDIC EQ / ASSET). Higher = more capital.")],
    [("loan_growth_yoy", "Loan growth, 1 year", "%", 1,
      "Gross loans against four quarters earlier, % (missing after a merger).")],
    [("share_re_cre", "CRE share of loans", "%", 1,
      "Nonresidential commercial real estate / sum of the four loan-family balances."),
     ("share_re", "Real-estate share of loans", "%", 1, "Real estate loans / sum of the four loan-family balances.")],
    [("loss_total", "Forecast loss, next 4Q", "%", 2,
      "Retained production forecast of net charge-offs over the next four quarters (% of loans).")],
]
PEER_FEATURES = ["nco_rate_4q", "loan_growth_yoy", "share_re_cre"]     # from explorer_features.parquet
PEER_MIN = 10                                                          # fewer peers: no band drawn
HISTORY_HEIGHT = 330          # loss-history chart, as high as the SHAP header + note + peer panel on its right
PEER_PANEL_HEIGHT = 288       # added to it while the SHAP chart sits above the peer panel (1920 x 1080)


def shap_requested(cert: int, p: dict) -> bool:
    """The local SHAP chart will be drawn in this run (same test as _render_shap_panel)."""
    target = st.session_state.get("explorer_shap_target", "total")
    return st.session_state.get("explorer_explanation_request") == (cert, p["quarter"], target, pricing.fingerprint())


def _peer_frame() -> pd.DataFrame:
    """banks_latest with the few model inputs of explorer_features (same banks, same report date)."""
    b = data.banks_latest()
    path = data.DASH / "explorer_features.parquet"
    if path.exists():
        f = data.table("explorer_features.parquet")
        cols = [c for c in PEER_FEATURES if c in f.columns and c not in b.columns]
        if cols:
            b = b.merge(f[["CERT", "REPDTE", *cols]], on=["CERT", "REPDTE"], how="left", validate="one_to_one")
    return b


def peer_rows(cert: int, quarter, group: str) -> dict | None:
    """The bank against the banks of its size group in the model domain, same call report.
    Returns None when the bank is not in the latest-report file; else {rows: [C.PeerRow], n_peers,
    missing: labels of ratios unavailable for this bank, in_domain}."""
    b = _peer_frame()
    q = pd.Timestamp(quarter)
    me = b[b["CERT"].eq(int(cert)) & b["REPDTE"].eq(q)]
    if me.empty:
        return None
    me = me.iloc[0]
    peers = b[b["group"].eq(group) & b["REPDTE"].eq(q) & b["in_total"].fillna(False).astype(bool)
              & b["CERT"].ne(int(cert))]
    rows, missing = [], []
    for options in PEER_RATIOS:
        spec = next((o for o in options if o[0] in b.columns and peers[o[0]].notna().sum() >= PEER_MIN), None)
        if spec is None:
            continue                                      # ratio absent from the prepared files: row removed
        col, label, unit, decimals, hint = spec
        value = pd.to_numeric(pd.Series([me[col]]), errors="coerce").iloc[0]
        if pd.isna(value):
            missing.append(label)
            continue
        v = pd.to_numeric(peers[col], errors="coerce").dropna().to_numpy(dtype=float)
        pct = 100 * ((v < value).sum() + 0.5 * (v == value).sum()) / len(v)
        p10, med, p90 = np.quantile(v, [0.1, 0.5, 0.9])
        rows.append(C.PeerRow(label, float(value), float(pct), float(p10), float(med), float(p90), unit,
                              decimals, hint))
    return {"rows": rows, "n_peers": len(peers), "missing": missing,
            "in_domain": bool(me.get("in_total")) if pd.notna(me.get("in_total")) else False}


def _render_peer_panel(cert: int, p: dict) -> None:
    group = GROUPS.get(p["group"], "size group")
    components.section("Peer position", f"vs {group.lower()} in the model domain · same call report")
    peer = peer_rows(cert, p["quarter"], p["group"])
    if peer is None or not peer["rows"]:
        components.note("Peer position is prepared for banks of the latest call report only.")
        return
    C.peer_position(peer["rows"])
    foot = [f"{peer['n_peers']:,} peers · {data.fmt_quarter(str(pd.Timestamp(p['quarter']).date()))}",
            "pctl = share of peers below the bank", "amber dot = this bank"]
    if peer["missing"]:
        foot.append("not reported for this bank: " + ", ".join(peer["missing"]).lower())
    if not peer["in_domain"]:
        foot.append("bank outside the model domain")
    st.html(f"<div class='srt-peer-foot'>{html.escape(' · '.join(foot))}</div>")


def _short(text: str) -> str:
    """First sentence of a warning (the full text is in About this view)."""
    head = text.split(". ")[0]
    return head if head.endswith(".") else head + "."


def render() -> None:
    from lib import case_study
    if not components.require_data():
        return
    # ---------- one line: search, latest-report filter, bank ----------
    s1, s2, s3 = st.columns([1.6, 0.95, 2.6], vertical_alignment="bottom")
    with s1:
        query = st.text_input("Search by bank name or CERT", key="explorer_query", placeholder="e.g. JPMorgan or 628",
                              help="Part of the FDIC legal name (case does not matter) or the exact FDIC "
                                   "certificate number (CERT), e.g. 628 for JPMorgan Chase Bank.")
    with s2:
        current = st.checkbox("Latest-report banks only", value=True, key="explorer_current", disabled=data.ONLINE,
                              help=("Online version: only banks of the latest call report are available. Former "
                                    "banks need the full local data.") if data.ONLINE else
                                   "Turn off to include former institutions and older call reports. Their "
                                   "forecasts are computed on demand from the local panel (slower).")
        current = current or data.ONLINE
    index = data.bank_index()
    matches = search_banks(index, query, current)
    if matches.empty:
        st.info("No FDIC bank in the available panel matches this search. Try another name or CERT, "
                "or include banks with older reports.")
        return
    many = len(matches) > 200
    options = matches.head(200)["CERT"].astype(int).tolist()
    labels = matches.set_index("CERT")["label"].to_dict()
    cert = s3.selectbox(f"FDIC bank · {len(matches):,} matches" + (" · first 200 shown" if many else ""), options,
                        index=options.index(628) if 628 in options else 0,
                        key="explorer_cert", format_func=lambda x: labels[x],
                        help="Matching banks, latest-report and largest first. The profile, forecast and "
                             "history below refer to the selected bank." +
                             (f" {len(matches):,} matches: showing the first 200 by latest-report status and asset "
                              "size; enter a name or CERT to search the full directory." if many else ""))
    try:
        with st.spinner("Loading bank forecast…"):
            p = pricing.bank_prediction(cert)
    except pricing.LocalDataRequired as exc:
        st.warning(str(exc))
        return
    except (FileNotFoundError, KeyError, ValueError):
        st.error(f"The production forecast for CERT {cert} is unavailable. Check the bank report and saved model files.")
        return
    group = GROUPS.get(p["group"], "Unknown size group")
    try:
        profile = bank_profile(cert, p["quarter"])
    except (FileNotFoundError, ValueError) as exc:
        st.warning(str(exc))
        profile = {}

    # ---------- compact band of the bank ----------
    components.section(components.bank_name(p["name"]),
                       f"CERT {cert} · {p['state'] or 'State unavailable'} · report {data.fmt_date(p['quarter'])}")
    warnings = forecast_warnings(p, index.set_index("CERT").loc[cert].get("ACTIVE"))
    for warning in warnings:      # decision-relevant: visible, short; full text in About this view
        components.note(html.escape(_short(warning)) + " <span style='opacity:.7'>· details in About this view</span>",
                        "alert" if "Riskiest decile" in warning else "warn")
    rank = f"{p['risk_rank']} / {p['n_group']}" if p["in_domain"] and p.get("risk_rank") else "Unavailable"
    C.kpi_tiles([
        C.Tile("Retained one-year loss", _fmt(p["loss_total"]), "%", "l", "Next four quarters · production", "accent"),
        C.Tile("Risk rank", rank, "", "m", f"{group} · 1 = highest risk"),
        C.Tile("Gross loans", _fmt(profile.get("LNLSGR", np.nan) / 1e6), "$bn", "m", "FDIC LNLSGR · end of quarter"),
        C.Tile("Total assets", _fmt(profile.get("ASSET", np.nan) / 1e6), "$bn", "m", "FDIC ASSET · end of quarter"),
        C.Tile("Equity / assets", _fmt(profile.get("equity_ratio")), "%", "s", "FDIC EQ / ASSET"),
        C.Tile("NPL / loans", _fmt(profile.get("npl_ratio")), "%", "s", "nonaccrual + 90 days"),
    ])

    # ---------- charts right under the band: loss history and local SHAP ----------
    left, right = st.columns([1.15, 1])
    history_note = None
    with left:
        try:
            history = bank_history(cert, p["group"])
            if history.empty or history["bank_rate"].notna().sum() == 0:
                components.section("Observed loan losses", "quarterly annualized rates")
                st.info("No observed bank loan-loss history is available for this CERT.")
            else:
                a, b = st.columns([2.2, 1], vertical_alignment="bottom")
                with a:
                    components.section("Observed loan losses", "quarterly annualized rates · no future outcomes")
                years = sorted(history["REPDTE"].dt.year.unique().tolist())
                start = b.selectbox("History starts in", years, index=0, key=f"explorer_history_start_{cert}",
                                    label_visibility="collapsed",
                                    help="First year shown on the chart. The bank and its size group use the same dates.")
                plotted = history[history["REPDTE"].dt.year.ge(start)]
                C.show(C.line_chart(plotted, "REPDTE", [C.Series("bank_rate", "Selected bank", emphasis=True),
                                                           C.Series("peer_rate", group, "gray", dash="dash")],
                                    title="Bank and size-group loss history",
                                    subtitle="Quarterly net charge-offs × 4 / quarter-end gross loans · %",
                                    y_title="Annualized loss rate (%)",
                                    source="FDIC observed quarterly losses; size-group aggregates",
                                    crises=True, end_labels=False,
                                    height=HISTORY_HEIGHT + (PEER_PANEL_HEIGHT if shap_requested(cert, p) else 0)),
                       key="explorer_history")
                if plotted["peer_rate"].isna().any():
                    st.warning("Size-group losses are unavailable for some report dates; gaps are left empty.")
                history_note = (f"Comparison uses the bank's latest size group ({group.lower()}) for the whole chart. "
                                "Peer membership is recomputed each quarter, including thrifts; positive-loan reports "
                                "with observed losses enter the loan-weighted aggregate. Both lines are "
                                "non-seasonally-adjusted and use identical report dates. This bank's historical size "
                                "group may differ. The history-start selector sets the first year shown.")
        except (FileNotFoundError, ValueError) as exc:
            st.warning(str(exc))
    with right:
        loaded = _render_shap_panel(cert, p)          # SHAP on request, on top
        _render_peer_panel(cert, p)                   # peer position always shown, under it

    # ---------- tables and loan mix ----------
    t1, t2, t3 = st.columns([1.35, 1, 0.95])
    with t1:
        components.section("One-year losses by loan family", "retained forecasts · % of each family's loans")
        forecasts = pd.DataFrame({"Loan family": [LABELS[f] for f in FAMILIES],
                                  "Share (%)": [p["family_share"][f] for f in FAMILIES],
                                  "Raw LightGBM (%)": [p["loss_by_family_lgbm"][f] for f in FAMILIES],
                                  "Retained (%)": [p["loss_by_family"][f] for f in FAMILIES],
                                  "Model domain": ["Within" if p["family_in_domain"][f] else "Outside"
                                                   for f in FAMILIES]})
        components.html_table(forecasts, {"Share (%)": "{:.1f}", "Raw LightGBM (%)": "{:.2f}",
                                         "Retained (%)": "{:.2f}"})
    with t2:
        components.section("Balance sheet", "observed FDIC call report")
        metrics = pd.DataFrame({"Measure": ["Equity / assets", "Tier 1 leverage ratio", "Common equity Tier 1 ratio",
                                            "Non-performing loans / gross loans", "Deposits ($bn)"],
                                "Value": [_fmt(profile.get("equity_ratio"), suffix="%"),
                                          _fmt(profile.get("RBC1AAJ") or None, suffix="%"),
                                          _fmt(profile.get("RBCT1CER") or None, suffix="%"),
                                          _fmt(profile.get("npl_ratio"), suffix="%"),
                                          _fmt(profile.get("DEP", np.nan) / 1e6)]})
        components.html_table(metrics, {"Value": "{}"})       # formatted text, right-aligned like numbers
    with t3:
        shares = [p["family_share"][f] for f in FAMILIES]
        if any(v is None for v in shares):
            st.info("The complete four-family portfolio composition is unavailable in this call report.")
        else:
            C.show(C.bar_chart([LABELS[f] for f in FAMILIES], shares, title="Loan portfolio",
                               subtitle="Share of the sum of four loan families · %", decimals=1,
                               colors=[theme.family_color(f) for f in FAMILIES], height=215,
                               source="FDIC call report; other loans floored at zero"), key="explorer_mix")
    _render_shap_details(loaded, expanded=case_study.focus("Bank explorer"))

    # ---------- About this view ----------
    first = pd.Timestamp(p["quarter"]).to_period("Q") + 1
    with components.about():
        components.about_section("Forecast")
        st.caption(f"Forecast window: {first}–{first + 3}. Rates are percentages of loans, not failure probabilities. "
                   "A negative forecast means net recoveries. Latest-report production forecasts have no realized "
                   "outcome yet.")
        if warnings:
            components.about_section("Warnings on this bank")
            for warning in warnings:
                st.caption(warning)
        components.about_section("Loan families")
        st.caption(hybrid_caption(data.meta().get("hybrid")) + " The separately trained family forecasts need not "
                   "sum to the total. Consumer and other-loan estimates are less reliable at bank level.")
        components.about_section("Balance sheet")
        st.caption("NPL: nonaccrual plus loans 90+ days past due (NCLNLS). Capital fields may be unavailable "
                   "for older reports. Top 100 includes thrifts above the 100th commercial bank's asset threshold.")
        if history_note:
            components.about_section("Loss history")
            st.caption(history_note)
        components.about_section("Peer position")
        st.caption("Each ratio of the bank against the banks of its size group in the model domain, on the same call "
                   "report: grey band = 10th to 90th percentile of the peers, tick = median, amber dot = this bank "
                   "(a diamond at the edge when the bank lies far outside the band). Pctl = share of peers with a "
                   "lower value; a higher equity ratio means more capital, higher values of the other ratios mean "
                   "more risk. Values come from the prepared latest-report files; a ratio missing for the bank is "
                   "left out. Older reports have no peer view.")
        components.about_section("Local SHAP")
        st.caption(SHAP_NOTE + " Amber bars raise the forecast loss, steel blue bars lower it; the details expander "
               "gives the bridge to the retained forecast and every input.")
