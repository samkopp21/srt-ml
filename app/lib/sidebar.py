"""Permanent sidebar (brique 8a): data timestamps, model version, model choice, Update data, light mode."""

from __future__ import annotations

import html
import subprocess
import sys
import time

import streamlit as st

from lib import data, theme

MODEL_KEY = "backtest_model"
MODEL_CHOICES = {"lgbm": "LightGBM", "rf": "Random forest"}

# Local update pipeline: each step only downloads what is missing, then rebuilds what depends on it.
UPDATE_STEPS = [
    ("FRED series", ["-m", "srt_ml.data_fred", "update"]),
    ("FDIC call reports (missing quarters)", ["-m", "srt_ml.data_fdic", "update"]),
    ("Market prices", ["-m", "srt_ml.data_market", "update"]),
    ("Rebuild panel (cleaning, target, features)", ["-m", "srt_ml.panel", "build", "--all"]),
    ("Retrain production models", ["-m", "srt_ml.production", "train"]),
    ("Pricer parameters", ["-m", "srt_ml.pricer_params", "build"]),
    ("Dashboard files", [str(data.ROOT / "scripts" / "build_dashboard_data.py")]),
]


def selected_model() -> str:
    """Model chosen for the back-test views (production forecasts and the pricer use LightGBM)."""
    return st.session_state.get(MODEL_KEY) or "lgbm"


def _kv(rows: list[tuple[str, str]]) -> str:
    return "".join(f"<div class='srt-kv'><span>{html.escape(k)}</span><span>{html.escape(v)}</span></div>"
                   for k, v in rows)


@st.dialog("Update data")
def _update_dialog() -> None:
    st.markdown("Runs the local pipeline: download the missing FRED / FDIC / market data, rebuild the panel, "
                "retrain the production models and rebuild the dashboard files. Expect **5 to 10 minutes** "
                "(more if several FDIC quarters are missing). Requires an internet connection and the FRED key "
                "in `.env`.")
    for i, (label, _) in enumerate(UPDATE_STEPS, 1):
        st.caption(f"{i}. {label}")
    if st.button("Run update", type="primary", width="stretch"):
        ok = True
        with st.status("Updating…", expanded=True) as status:
            for label, args in UPDATE_STEPS:
                t0 = time.time()
                st.write(f"{label}…")
                proc = subprocess.run([sys.executable, *args], cwd=data.ROOT, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace")
                if proc.returncode != 0:
                    ok = False
                    status.update(label=f"Failed at: {label}", state="error")
                    st.code((proc.stdout[-1500:] + "\n" + proc.stderr[-2500:]).strip() or "no output")
                    break
                st.write(f"done in {time.time() - t0:.0f} s")
            if ok:
                status.update(label="Update complete", state="complete")
        if ok:
            data.clear_caches()
            st.button("Reload the app", on_click=lambda: None)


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
                             key=MODEL_KEY, default="lgbm", label_visibility="collapsed", width="stretch")
        st.caption("Drives the back-test views. Bank forecasts and the SRT pricer always use the production "
                   "LightGBM model.")
        st.html("<div class='srt-side-block'><div class='srt-side-title'>Session</div></div>")
        online = data.is_online()
        if st.button("Update data", icon=":material/sync:", width="stretch", disabled=online,
                     help=("Disabled online: the hosted app ships pre-computed data only. Run the app locally "
                           "to download new quarters and retrain.") if online else
                     "Download the missing quarters, rebuild the panel, retrain and rebuild the dashboard files."):
            _update_dialog()
        if online:
            st.caption("Online version: data refreshed by the author, update disabled.")
        st.toggle("Light mode", key=theme.MODE_KEY, help="Light theme for projection. Switches the whole "
                  "interface and every chart.")
