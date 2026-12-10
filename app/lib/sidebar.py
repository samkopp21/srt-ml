"""Permanent sidebar (brique 8a): data timestamps, model version, model choice, Update data, light mode."""

from __future__ import annotations

import html

import streamlit as st

from lib import data, theme, update

MODEL_KEY = "backtest_model"
MODEL_CHOICES = {"lgbm": "LightGBM", "rf": "Random forest"}

# Local update pipeline (lib/update.py): each step only downloads what is missing, then rebuilds what
# depends on it. Kept under this name for the tests and older imports.
UPDATE_STEPS = update.STEPS
ONLINE_UPDATE_HELP = ("Disabled in the online version: it ships a light, pre-computed copy of the data and "
                      "cannot download or retrain. The author refreshes it locally, then publishes the new copy.")


def selected_model() -> str:
    """Model chosen for the back-test views (production forecasts and the pricer use LightGBM)."""
    return st.session_state.get(MODEL_KEY) or "lgbm"


def _kv(rows: list[tuple[str, str]]) -> str:
    return "".join(f"<div class='srt-kv'><span>{html.escape(k)}</span><span>{html.escape(v)}</span></div>"
                   for k, v in rows)


LIGHT_COPY_NOTE = (
    "This copy runs on the light data shipped in `deploy/`. The first update downloads the full history "
    "(FDIC call reports since 1985 and FRED series, **about 30 to 45 minutes**), then rebuilds everything. "
    "The back-test results (Model performance and Features tabs) are kept from the shipped copy: "
    "re-running them takes several hours (see docs/protocol_5.md)."
)


@st.dialog("Update data")
def _update_dialog() -> None:
    if not update.fred_key_ok():
        st.markdown(update.FRED_KEY_HELP)
        return
    st.markdown("Runs the local pipeline: download the missing FRED / FDIC / market data, rebuild the panel, "
                "retrain the production models, rebuild the dashboard files and the online copy (deploy/). "
                "Expect **about 10 minutes** when one FDIC quarter is new (more if several are missing). "
                "Requires an internet connection.")
    if data.ONLINE:
        st.info(LIGHT_COPY_NOTE)
    for i, (label, _) in enumerate(UPDATE_STEPS, 1):
        st.caption(f"{i}. {label}")
    if st.button("Run update", type="primary", width="stretch",
                 help="Starts the steps above in order and stops at the first error, showing its message."):
        ok, total = True, 0.0
        with st.status("Updating…", expanded=True) as status:
            for label, args in UPDATE_STEPS:
                st.write(f"{label}…")
                result = update.run_step(label, args)
                total += result.seconds
                if not result.ok:
                    ok = False
                    status.update(label=f"Failed at: {label}", state="error", expanded=True)
                    st.code(result.output)
                    break
                st.write(f"done in {result.seconds:.0f} s")
            if ok:   # stays open so the time of each step remains visible
                status.update(label=f"Update complete in {total / 60:.1f} min", state="complete", expanded=True)
        if ok:
            data.clear_caches()
            st.button("Reload the app", on_click=lambda: None,
                      help="Reloads every page with the new data and models.")


def render() -> None:
    m = data.meta()
    fdic, fred, model = m.get("fdic", {}), m.get("fred", {}), m.get("model", {})
    with st.sidebar:
        st.html("<div class='srt-side-title'>Data</div>" + _kv([
            ("FDIC call reports", data.fmt_quarter(fdic.get("latest_quarter"))),
            ("FDIC refreshed", data.fmt_date(fdic.get("updated_at"))),
            ("FRED refreshed", data.fmt_date(fred.get("updated_at"))),
            ("Dashboard build", data.fmt_date(m.get("built_at"), with_time=True)),
        ]))
        st.html("<div class='srt-side-block'><div class='srt-side-title'>Production model</div>" + _kv([
            ("Model", f"{model.get('family', '–')} · {model.get('name', '–')}"),
            ("Trained", data.fmt_date(model.get("trained_at"))),
            ("Targets known to", data.fmt_date(model.get("train_limit"))),
            ("Trees", str(model.get("n_trees", "–"))),
        ]) + "</div>")
        st.html("<div class='srt-side-block'><div class='srt-side-title'>Back-test model</div></div>")
        st.segmented_control("Back-test model", options=list(MODEL_CHOICES), format_func=MODEL_CHOICES.get,
                             key=MODEL_KEY, default="lgbm", label_visibility="collapsed", width="stretch",
                             help="Model shown as the comparison in the Model performance tab (historical "
                                  "back-test only).")
        st.caption("Drives the back-test views. Bank forecasts and the SRT pricer always use the production "
                   "LightGBM model.")
        st.html("<div class='srt-side-block'><div class='srt-side-title'>Session</div></div>")
        hosted = data.HOSTED
        if st.button("Update data", icon=":material/sync:", width="stretch", disabled=hosted,
                     help=ONLINE_UPDATE_HELP if hosted else
                     "Download the missing quarters, rebuild the panel, retrain and rebuild the dashboard files "
                     "(about 10 minutes). Needs a free FRED API key in `.env`; the dialog explains how."):
            _update_dialog()
        if hosted:
            st.caption("Online version: a light copy of the data, refreshed by the author. Update data runs only "
                       "in the local version of the app.")
        elif data.ONLINE:
            st.caption("Light data copy (no download needed). Update data needs a free FRED API key.")
        st.toggle("Light mode", key=theme.MODE_KEY, on_change=theme.remember_mode,
                  help="Light theme for projection. Switches the whole "
                  "interface and every chart.")
