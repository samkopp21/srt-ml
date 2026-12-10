"""Theme of the dashboard (brique 8a), single source of truth for colours and fonts.

Rules come from docs/dashboard_style.md (to be followed to the letter):
- dark terminal-like theme by default, LIGHT MODE switch (projection);
- IBM Plex Sans Condensed for text, IBM Plex Mono for every number;
- square corners, hairlines, no shadow, no gradient, no emoji;
- fixed meaning of colours (amber = highlighted series / retained model, green = GO only,
  red = alert / tranche wipe-out / crisis only, one fixed colour per loan type).

Streamlit cannot switch its theme from Python, so .streamlit/config.toml sets the DARK theme and
this module injects CSS whose variables take the light values when light mode is on. Plotly
charts read the same tokens through app/lib/charts.py.
"""

from __future__ import annotations

import streamlit as st

MODE_KEY = "light_mode"           # st.session_state key of the light-mode toggle
SAVED_KEY = "light_mode_saved"    # plain copy of the choice: st.switch_page resets the toggle's widget state

FONT_SANS = "'IBM Plex Sans Condensed', 'Arial Narrow', 'Roboto Condensed', sans-serif"
FONT_MONO = "'IBM Plex Mono', 'Consolas', 'Menlo', monospace"

# --------------------------------------------------------------------------------------------
# Tokens. Dark values are exactly those of docs/dashboard_style.md. Light values: same hues,
# slightly darkened so that every series keeps >= 3:1 contrast on white (checked in 8a).
# --------------------------------------------------------------------------------------------
TOKENS = {
    "dark": {
        "bg": "#0b0d10", "panel": "#12151a", "panel_2": "#171b21", "sidebar": "#0e1014",
        "line": "#262a30", "line_soft": "#1c2026", "grid": "rgba(255,255,255,0.055)",
        "text": "#c4c8ce", "head": "#e8eaed", "muted": "#6f7680",
        "amber": "#f2a541", "blue": "#5b9bd5", "teal": "#3fb6a8", "violet": "#a78bfa", "gray": "#8a9099",
        "terracotta": "#c68b73", "green": "#4cc38a", "red": "#e05252",
        "crisis_fill": "rgba(138,144,153,0.10)", "on_accent": "#0b0d10",
        "seq": ["#2a2a27", "#4a3d29", "#73562b", "#a8742e", "#e0993c", "#f6c27a"],
    },
    "light": {
        "bg": "#f4f5f7", "panel": "#ffffff", "panel_2": "#f9fafb", "sidebar": "#eceef1",
        "line": "#d5d9de", "line_soft": "#e6e8ec", "grid": "rgba(15,18,22,0.075)",
        "text": "#2a2f36", "head": "#0f1216", "muted": "#5c636d",
        "amber": "#c97d12", "blue": "#2f72b8", "teal": "#14897d", "violet": "#7457d9", "gray": "#6f7680",
        "terracotta": "#a65f42", "green": "#1f8f5a", "red": "#c83a3a",
        "crisis_fill": "rgba(111,118,128,0.11)", "on_accent": "#ffffff",
        "seq": ["#f3efe8", "#efd9b4", "#e6b56d", "#d08f2c", "#a8680f", "#6e4306"],
    },
}

# Fixed colour per loan family (same everywhere in the app) and per role
FAMILY_COLOR_KEY = {"re": "blue", "ci": "terracotta", "con": "teal", "other": "violet"}
FAMILY_LABELS = {"re": "Real estate", "ci": "Commercial & industrial", "con": "Consumer", "other": "Other"}
GROUP_LABELS = {"top100": "Top 100 banks", "hors_top100": "Smaller banks", "toutes": "All banks"}
MODEL_LABELS = {"lgbm": "LightGBM", "rf": "Random forest", "lasso": "LASSO", "naive": "Naive",
                "ens": "Ensemble", "lgbm_huber": "LightGBM (Huber)", "lgbm_resid": "LightGBM (residual)",
                "ar_panel": "AR panel (benchmark)"}
CATEGORICAL_ORDER = ["amber", "blue", "teal", "violet", "gray"]


def mode() -> str:
    """'light' or 'dark' (light when the sidebar switch is on, or ?theme=light in the URL).

    The choice lives in SAVED_KEY, a plain session value: a page change made by a button
    (st.switch_page, used by the case study) resets the toggle's own widget state, so the toggle is
    put back from SAVED_KEY before it is drawn. Only the toggle itself (remember_mode) changes it."""
    ss = st.session_state
    if SAVED_KEY not in ss:
        ss[SAVED_KEY] = bool(ss[MODE_KEY]) if MODE_KEY in ss else st.query_params.get("theme", "dark") == "light"
    if ss.get(MODE_KEY) != ss[SAVED_KEY]:
        ss[MODE_KEY] = ss[SAVED_KEY]
    return "light" if ss[SAVED_KEY] else "dark"


def remember_mode() -> None:
    """on_change of the sidebar toggle: the user's choice becomes the saved one."""
    st.session_state[SAVED_KEY] = bool(st.session_state[MODE_KEY])


def tokens(m: str | None = None) -> dict:
    return TOKENS[m or mode()]


def color(name: str, m: str | None = None) -> str:
    return tokens(m)[name]


def family_color(family: str, m: str | None = None) -> str:
    return tokens(m)[FAMILY_COLOR_KEY[family]]


def categorical(m: str | None = None) -> list[str]:
    t = tokens(m)
    return [t[k] for k in CATEGORICAL_ORDER]


# --------------------------------------------------------------------------------------------
# CSS
# --------------------------------------------------------------------------------------------
def _vars(t: dict) -> str:
    return ";".join(f"--srt-{k.replace('_', '-')}:{v}" for k, v in t.items() if isinstance(v, str))


_CSS = """
:root { %(vars)s; --srt-sans: %(sans)s; --srt-mono: %(mono)s; }

/* ---------- surfaces and text ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--srt-bg) !important; color: var(--srt-text);
}
/* text font comes from config.toml (never force it on span/div: Material icons are spans too) */
.stApp code, .stApp pre, .srt-mono, .srt-num { font-family: var(--srt-mono) !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: var(--srt-text); line-height: 1.5; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--srt-head) !important; letter-spacing: 0.005em; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--srt-muted) !important; }
[data-testid="stWidgetLabel"] p { color: var(--srt-muted) !important; font-size: 0.78rem !important;
  text-transform: uppercase; letter-spacing: 0.06em; font-weight: 500; }
hr { border-color: var(--srt-line) !important; }
a { color: var(--srt-amber); }

/* ---------- hide what gives away the default tool ---------- */
#MainMenu, footer, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stToolbarActions"], [data-testid="stStatusWidget"],
[data-testid="stElementToolbar"], .viewerBadge_container__1QSob { display: none !important; }

/* ---------- header bar (Streamlit header = top navigation) ---------- */
[data-testid="stHeader"] { background: var(--srt-panel) !important; border-bottom: 1px solid var(--srt-line);
  height: 3rem; min-height: 3rem; }
[data-testid="stTopNav"] { gap: 0 !important; }
[data-testid="stTopNavLink"], [data-testid="stTopNavLinkContainer"] a { border-radius: 0 !important; }
[data-testid="stTopNavLink"] span, [data-testid="stTopNavLink"] p { color: var(--srt-muted) !important;
  font-size: 0.86rem; font-weight: 500; letter-spacing: 0.02em; }
[data-testid="stTopNavLink"]:hover { background: var(--srt-panel-2) !important; }
[data-testid="stTopNavLink"]:hover span, [data-testid="stTopNavLink"]:hover p { color: var(--srt-head) !important; }
[data-testid="stTopNavLink"][aria-current="page"], [data-testid="stTopNavLink"][aria-selected="true"] {
  background: transparent !important; box-shadow: inset 0 -2px 0 var(--srt-amber); }
[data-testid="stTopNavLink"][aria-current="page"] span, [data-testid="stTopNavLink"][aria-current="page"] p {
  color: var(--srt-head) !important; }
[data-testid="stTopNavPopover"], [data-testid="stTopNavPopoverBody"] { background: var(--srt-panel) !important; }

/* ---------- density (dashboard dense, 10/12/2026): about half the default spacing ---------- */
[data-testid="stMainBlockContainer"] { padding: calc(3rem + 4px) 1.2rem 1.5rem 1.2rem !important; max-width: none !important; }
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 7px !important; }
[data-testid="stMain"] [data-testid="stHorizontalBlock"] { gap: 14px !important; }
[data-testid="stWidgetLabel"] { min-height: 15px !important; margin-bottom: 1px !important; }
[data-testid="stWidgetLabel"] p { font-size: 0.68rem !important; line-height: 1.25 !important; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"], [data-baseweb="select"] > div {
  min-height: 30px !important; height: auto; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInputContainer"],
[data-testid="stTextInputRootElement"] { height: 30px !important; }
.stApp input { font-size: 0.86rem !important; }
[data-testid="stSelectbox"] [role="group"] span, [data-testid="stMultiSelect"] [role="group"] span { font-size: 0.86rem; }
[data-testid^="stBaseButton"] { min-height: 30px !important; padding: 2px 10px !important; font-size: 0.86rem; }
[data-testid^="stBaseButton"] p { font-size: 0.86rem !important; }
[data-testid="stExpander"] summary { min-height: 28px !important; padding: 2px 10px !important; font-size: 0.86rem; }
[data-testid="stExpander"] summary p { font-size: 0.86rem !important; }
[data-testid="stExpanderDetails"] { padding: 4px 10px 8px 10px !important; }
[data-testid="stCaptionContainer"] { margin-bottom: -3px !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: 0.76rem !important; line-height: 1.35 !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0.3rem; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { margin-top: -14px !important; height: 14px; }
[data-testid="stSliderThumbValue"] { font-size: 0.74rem !important; }
[data-testid="stAlertContainer"] { padding: 6px 10px !important; }
[data-testid="stAlertContainer"] p { font-size: 0.84rem !important; margin: 0 !important; }

/* ---------- status strip: Streamlit row sticking under the navigation bar ---------- */
.st-key-srt_strip { position: sticky; top: 3rem; z-index: 50; background: var(--srt-bg);
  border-bottom: 1px solid var(--srt-line); padding: 3px 0 3px 0; margin-bottom: 1px; gap: 12px !important;
  flex-wrap: nowrap !important; }
.st-key-srt_strip [data-testid="stElementContainer"] { margin: 0 !important; }
.srt-strip-left { display: flex; align-items: center; gap: 14px; white-space: nowrap; }
.srt-strip-right { display: flex; justify-content: flex-end; }
.srt-help { display: inline-flex; align-items: center; justify-content: center; width: 15px; height: 15px;
  border: 1px solid var(--srt-line); color: var(--srt-muted); font-size: 0.68rem; font-weight: 600;
  cursor: help; position: relative; margin-left: 6px; font-family: var(--srt-mono); }
.srt-help:hover { color: var(--srt-amber); border-color: var(--srt-amber); }
.srt-help:hover::after { content: attr(data-tip); position: absolute; left: 0; top: 21px; z-index: 100;
  width: 360px; white-space: normal; background: var(--srt-panel); color: var(--srt-text); border: 1px solid var(--srt-line);
  padding: 7px 10px; font-family: var(--srt-sans); font-weight: 400; font-size: 0.8rem; line-height: 1.4; }
.st-key-srt_strip [data-testid="stPopover"] button, [data-testid="stPopover"] [data-testid^="stBaseButton"] {
  min-height: 24px !important; padding: 0 8px !important; }
.st-key-srt_strip [data-testid="stPopover"] button p { font-size: 0.78rem !important; letter-spacing: 0.03em; }
[data-testid="stPopoverBody"] { max-width: 760px; max-height: 78vh; overflow-y: auto; border: 1px solid var(--srt-line) !important;
  border-radius: 0 !important; background: var(--srt-panel) !important; padding: 10px 14px !important; }
[data-testid="stPopoverBody"] p, [data-testid="stPopoverBody"] li { font-size: 0.84rem; line-height: 1.45; }
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"],
[data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p { color: var(--srt-text); opacity: 0.82; }
.srt-about-head { color: var(--srt-head); font-size: 0.72rem; font-weight: 600; letter-spacing: 0.09em;
  text-transform: uppercase; border-bottom: 1px solid var(--srt-line); padding-bottom: 3px; margin: 6px 0 4px 0; }
.st-key-srt_notices:empty { display: none; }
.srt-brand { display: flex; align-items: center; gap: 9px; white-space: nowrap; }
.srt-brand-mark { width: 14px; height: 14px; display: grid; grid-template-rows: 3px 4px 5px; gap: 1px; }
.srt-brand-mark i { display: block; background: var(--srt-muted); }
.srt-brand-mark i:last-child { background: var(--srt-amber); }
.srt-brand-name { color: var(--srt-head); font-weight: 700; font-size: 0.95rem; letter-spacing: 0.08em; }
.srt-brand-sub { color: var(--srt-muted); font-size: 0.82rem; letter-spacing: 0.03em; }
.srt-crumb { color: var(--srt-head); font-weight: 600; font-size: 0.95rem; white-space: nowrap;
  border-left: 1px solid var(--srt-line); padding-left: 18px; }
.srt-stamps { margin-left: auto; display: flex; gap: 0; flex-wrap: wrap; justify-content: flex-end; }
.srt-stamp { font-family: var(--srt-mono); font-size: 0.74rem; color: var(--srt-muted); padding: 0 12px;
  border-left: 1px solid var(--srt-line); white-space: nowrap; }
.srt-stamp b { color: var(--srt-text); font-weight: 500; }
.srt-stamp .srt-dot { display: inline-block; width: 6px; height: 6px; margin-right: 6px; vertical-align: 1px; background: var(--srt-green); }
.srt-stamp .srt-dot.stale { background: var(--srt-amber); }

/* ---------- section labels (small, glued to their content), notes ---------- */
.srt-section { display: flex; align-items: baseline; gap: 10px; margin: 6px 0 -3px 0;
  border-bottom: 1px solid var(--srt-line); padding-bottom: 2px; }
.srt-section span { color: var(--srt-head); font-size: 0.7rem; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase;
  white-space: nowrap; }
.srt-section em { color: var(--srt-muted); font-style: normal; font-size: 0.74rem; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.srt-note { border-left: 2px solid var(--srt-line); padding: 4px 10px; color: var(--srt-muted);
  background: var(--srt-panel); font-size: 0.8rem; line-height: 1.4; }
.srt-note b { color: var(--srt-text); }
.srt-info { color: var(--srt-muted); font-size: 0.74rem; font-family: var(--srt-mono); white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; padding: 0 2px; }
.srt-info b { color: var(--srt-text); font-weight: 500; }
.srt-note.warn { border-left-color: var(--srt-amber); }
.srt-note.alert { border-left-color: var(--srt-red); }
.srt-guard-list { color: var(--srt-text); font-size: 0.8rem; line-height: 1.5; }
.srt-case-title { color: var(--srt-head) !important; font-size: 0.95rem; margin-right: 6px; }
.srt-tag { font-family: var(--srt-mono); font-size: 0.7rem; padding: 1px 6px; border: 1px solid var(--srt-line);
  color: var(--srt-muted); letter-spacing: 0.04em; }

/* ---------- guided case study (8e) ---------- */
.srt-step-row { display: grid; grid-template-columns: 112px 1fr; column-gap: 10px; margin: 0 0 2px 0; }
.srt-step-label { color: var(--srt-muted); font-size: 0.64rem; text-transform: uppercase; letter-spacing: 0.08em;
  font-weight: 500; padding-top: 3px; }
.srt-step-text { color: var(--srt-text); font-size: 0.84rem; line-height: 1.4; }
.srt-step-text b { color: var(--srt-head); font-weight: 600; }
.srt-step-text em { color: var(--srt-muted); font-style: normal; }
.srt-conclusion { border-left: 3px solid var(--srt-amber); background: var(--srt-panel); padding: 6px 12px;
  color: var(--srt-head); font-size: 0.98rem; font-weight: 500; }
.st-key-case_study_banner { border: 1px solid var(--srt-line); border-left: 2px solid var(--srt-amber);
  background: var(--srt-panel); padding: 0 4px 0 10px; margin: 0; }
.st-key-case_study_banner [data-testid^="stBaseButton"] { min-height: 24px !important; }
.srt-guide-text { color: var(--srt-muted); font-size: 0.84rem; letter-spacing: 0.02em; }
.srt-guide-text b { color: var(--srt-amber); font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  font-size: 0.76rem; }

/* ---------- Welcome (landing tab, 10/12/2026): NOT dense. A readable page in one centred column of at most
   1100 px: larger text, more vertical space, same colours and fonts. Every rule is scoped to the container
   key "welcome" (lib/welcome.py), so the analysis tabs keep the dense layout. The style guide's "no shadow,
   square corners" gives way here to the video's slightly rounded corners and discreet amber halo (Sam). ---------- */
.st-key-welcome { max-width: 1100px; width: 100%%; margin: 0 auto; padding: 22px 0 48px 0; }
.stApp .st-key-welcome, .stApp .st-key-welcome [data-testid="stVerticalBlock"] { gap: 22px !important; }
.stApp .st-key-welcome [data-testid="stHorizontalBlock"] { gap: 32px !important; }
.srt-welcome-intro { display: flex; flex-direction: column; gap: 14px; }
.srt-welcome-invite { color: var(--srt-text); font-size: 1.22rem; line-height: 1.45; letter-spacing: 0.01em; }
.srt-welcome-invite b { color: var(--srt-amber); font-weight: 600; }
.srt-welcome-invite span { color: var(--srt-muted); }
.srt-welcome-video { width: 100%%; aspect-ratio: 16 / 9; border-radius: 6px; overflow: hidden; background: #000;
  box-shadow: 0 0 0 1px var(--srt-line), 0 22px 60px -22px color-mix(in srgb, var(--srt-amber) 55%%, transparent); }
.srt-welcome-video video { display: block; width: 100%%; height: 100%%; object-fit: contain; background: #000; cursor: pointer; }
.srt-welcome-case { margin-top: 34px; scroll-margin-top: calc(3rem + 64px); }
.srt-welcome-kicker { color: var(--srt-amber); font-size: 0.8rem; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; }
.srt-welcome-h { color: var(--srt-head); font-size: 2rem; font-weight: 600; line-height: 1.2; margin: 6px 0 8px 0; }
.srt-welcome-lead { color: var(--srt-muted); font-size: 1.08rem; line-height: 1.55; }
.st-key-welcome .srt-note { font-size: 1.1rem; line-height: 1.65; padding: 16px 22px; color: var(--srt-text); }
.st-key-welcome .srt-note .srt-case-title { display: block; font-size: 1.3rem; margin: 0 0 6px 0; }
.st-key-welcome .srt-tile { display: flex; flex-direction: column; padding: 14px 20px 16px 20px; }
.st-key-welcome .srt-tile-head { display: contents; }
.st-key-welcome .srt-tile-label { order: 0; font-size: 0.78rem; white-space: normal; }
.st-key-welcome .srt-tile-value { order: 1; margin: 6px 0 6px 0; }
.st-key-welcome .srt-tile.l .srt-tile-value { font-size: 2rem; }
.st-key-welcome .srt-tile.m .srt-tile-value { font-size: 1.6rem; }
.st-key-welcome .srt-tile-sub { order: 2; white-space: normal; overflow: visible; font-size: 0.92rem; line-height: 1.5; }
.st-key-welcome [class*="st-key-case_step_"] { border-top: 1px solid var(--srt-line); padding-top: 24px; }
.srt-wstep-head { display: flex; align-items: baseline; flex-wrap: wrap; gap: 6px 14px; margin: 0 0 12px 0; }
.srt-wstep-title { color: var(--srt-head); font-size: 1.3rem; font-weight: 600; line-height: 1.3; }
.srt-wstep-tab { font-family: var(--srt-mono); font-size: 0.76rem; color: var(--srt-muted); border: 1px solid var(--srt-line);
  padding: 1px 8px; letter-spacing: 0.03em; white-space: nowrap; }
.st-key-welcome .srt-step-row { grid-template-columns: 150px 1fr; column-gap: 20px; margin: 0 0 10px 0; }
.st-key-welcome .srt-step-label { font-size: 0.74rem; padding-top: 5px; }
.st-key-welcome .srt-step-text { font-size: 1.08rem; line-height: 1.62; }
.st-key-welcome [data-testid^="stBaseButton"] { min-height: 42px !important; padding: 6px 14px !important; }
.st-key-welcome [data-testid^="stBaseButton"] p { font-size: 0.98rem !important; }
.st-key-welcome .srt-section { margin-top: 30px; }
.st-key-welcome .srt-section span { font-size: 0.82rem; }
.st-key-welcome .srt-conclusion { font-size: 1.4rem; line-height: 1.45; padding: 18px 24px; }
.st-key-welcome [data-testid="stExpander"] summary { min-height: 46px !important; padding: 8px 16px !important; }
.st-key-welcome [data-testid="stExpander"] summary p { font-size: 1.05rem !important; }
.st-key-welcome [data-testid="stExpanderDetails"] { padding: 14px 20px 18px 20px !important; }
.st-key-welcome [data-testid="stCaptionContainer"], .st-key-welcome [data-testid="stCaptionContainer"] p {
  font-size: 0.92rem !important; line-height: 1.55 !important; }

[data-testid="stBaseButton-tertiary"] { color: var(--srt-amber) !important; }
[data-testid="stBaseButton-tertiary"]:hover { color: var(--srt-head) !important; }
[data-testid="stBaseButton-tertiary"] * { color: inherit !important; }

/* ---------- KPI tiles ---------- */
.srt-tiles { display: grid; gap: 0; border: 1px solid var(--srt-line); background: var(--srt-panel); }
.srt-tile { padding: 5px 12px 6px 12px; border-left: 1px solid var(--srt-line); min-width: 0; }
.srt-tile:first-child { border-left: none; }
.srt-tile-head { display: flex; align-items: baseline; gap: 8px; min-width: 0; white-space: nowrap; overflow: hidden; }
.srt-tile-label { color: var(--srt-muted); font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.08em;
  font-weight: 600; white-space: nowrap; flex: 0 0 auto; }
.srt-tile-value { font-family: var(--srt-mono); color: var(--srt-head); font-weight: 500; line-height: 1.12;
  margin-top: 1px; white-space: nowrap; font-variant-numeric: tabular-nums; }
.srt-tile-value small { font-size: 0.55em; color: var(--srt-muted); margin-left: 3px; font-weight: 400; }
.srt-tile.xl .srt-tile-value { font-size: 1.75rem; }
.srt-tile.l .srt-tile-value { font-size: 1.42rem; }
.srt-tile.m .srt-tile-value { font-size: 1.15rem; }
.srt-tile.s .srt-tile-value { font-size: 0.98rem; }
.srt-tile.accent { box-shadow: inset 3px 0 0 var(--srt-amber); }
.srt-tile.go { box-shadow: inset 3px 0 0 var(--srt-green); }
.srt-tile.alert { box-shadow: inset 3px 0 0 var(--srt-red); }
.srt-tile-sub { color: var(--srt-muted); font-size: 0.72rem; line-height: 1.3; font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; min-width: 0; }
.srt-tile-sub .up { color: var(--srt-red); } .srt-tile-sub .down { color: var(--srt-green); }
.srt-tile-sub .flat { color: var(--srt-text); }
/* stacked band (SRT pricer headline, 10/12 evening): label line with its flag at the right end, the value,
   then the sub-label on a line of its own (read in full instead of cut after the label) */
.srt-tiles.stacked .srt-tile { display: grid; grid-template-columns: minmax(0, 1fr) auto; column-gap: 8px;
  grid-template-areas: "label flag" "value value" "sub sub"; align-content: start; padding: 6px 14px 6px 14px; }
.srt-tiles.stacked .srt-tile-head { display: contents; }
.srt-tiles.stacked .srt-tile-label { grid-area: label; overflow: hidden; text-overflow: ellipsis; }
.srt-tiles.stacked .srt-tile-flag { grid-area: flag; }
.srt-tiles.stacked .srt-tile-value { grid-area: value; margin-top: 2px; }
.srt-tiles.stacked .srt-tile-sub { grid-area: sub; margin-top: 1px; font-size: 0.74rem; }
.srt-tile-flag { margin-left: auto; flex: 0 0 auto; white-space: nowrap; font-size: 0.7rem; font-weight: 600;
  letter-spacing: 0.02em; line-height: 1.3; }
.srt-tile-flag a, .srt-tile-flag a:visited { color: var(--srt-red) !important; text-decoration: none !important; }
.srt-tile-flag a:hover { color: var(--srt-head) !important; text-decoration: underline !important; }
.srt-flag-sign { margin-right: 4px; }

/* ---------- SRT pricer: hide / show the deal setup (10/12) ---------- */
.st-key-pricer_setup_head { gap: 8px !important; flex-wrap: nowrap !important; }
.st-key-pricer_setup_head .srt-section { margin: 0 !important; }
.st-key-pricer_collapse [data-testid^="stBaseButton"], .st-key-pricer_expand [data-testid^="stBaseButton"] {
  background: var(--srt-panel) !important; border: 1px solid var(--srt-amber) !important;
  color: var(--srt-amber) !important; min-height: 28px !important; padding: 2px 10px 2px 6px !important; white-space: nowrap; }
.st-key-pricer_collapse [data-testid^="stBaseButton"]:hover, .st-key-pricer_expand [data-testid^="stBaseButton"]:hover {
  background: var(--srt-panel-2) !important; color: var(--srt-head) !important; border-color: var(--srt-head) !important; }
.st-key-pricer_collapse [data-testid^="stBaseButton"] *, .st-key-pricer_expand [data-testid^="stBaseButton"] * {
  color: inherit !important; }
.stApp .st-key-pricer_collapse [data-testid="stIconMaterial"], .stApp .st-key-pricer_expand [data-testid="stIconMaterial"],
.stApp .st-key-price_deal [data-testid="stIconMaterial"] { font-size: 1.25rem !important; color: inherit !important; }
.st-key-pricer_bar { border: 1px solid var(--srt-line); border-left: 2px solid var(--srt-amber); background: var(--srt-panel);
  padding: 4px 6px 4px 6px; flex-wrap: nowrap !important; }
.st-key-pricer_bar [data-testid="stElementContainer"] { margin: 0 !important; }
.st-key-pricer_bar .st-key-price_deal [data-testid^="stBaseButton"] { min-width: 150px; font-weight: 600; }
.srt-bar-recap { color: var(--srt-muted); font-size: 0.8rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  font-family: var(--srt-mono); padding: 0 4px; }
.srt-bar-recap b { color: var(--srt-head); font-weight: 500; }
.srt-bar-tag { font-family: var(--srt-sans); color: var(--srt-head); font-size: 0.7rem; font-weight: 600; letter-spacing: 0.09em;
  text-transform: uppercase; margin-right: 10px; }
/* SRT pricer result (10/12 evening): a little air around the tranche-risk band; guardrails under the charts,
   reached from the Decision tile's flag (anchor link: lands below the fixed navigation bar with some context
   above, brief red flash on arrival) */
.st-key-pricer_risk { padding: 8px 0 6px 0; }
.st-key-pricer_guardrails { padding-top: 4px; }
.srt-guard-line { scroll-margin-top: calc(3rem + 90px); }
.srt-guard-line:target { animation: srt-guard-flash 1.6s ease-out 1; }
@keyframes srt-guard-flash { from { background: color-mix(in srgb, var(--srt-red) 24%%, var(--srt-panel)); }
  to { background: var(--srt-panel); } }

/* ---------- peer position (Bank explorer, 10/12): grey band p10-p90, median tick, amber dot ---------- */
table.srt-peer { width: 100%%; border-collapse: collapse; font-size: 0.8rem; table-layout: auto; }
table.srt-peer th { color: var(--srt-muted); font-weight: 500; font-size: 0.64rem; text-transform: uppercase;
  letter-spacing: 0.07em; text-align: left; padding: 3px 8px; border-bottom: 1px solid var(--srt-line); white-space: nowrap; }
table.srt-peer td { padding: 9px 8px; border-bottom: 1px solid var(--srt-line-soft); color: var(--srt-text);
  line-height: 1.25; white-space: nowrap; vertical-align: middle; }
table.srt-peer .num { text-align: right; font-family: var(--srt-mono); font-variant-numeric: tabular-nums; }
table.srt-peer td.val { color: var(--srt-head); font-weight: 500; }
table.srt-peer td.rng { color: var(--srt-muted); font-size: 0.74rem; }
table.srt-peer td.rng b { color: var(--srt-text); font-weight: 500; }
table.srt-peer td.bar { width: 34%%; min-width: 120px; }
table.srt-peer td.pct { color: var(--srt-muted); width: 44px; }
table.srt-peer td.pct.extreme { color: var(--srt-head); font-weight: 600; }
table.srt-peer tr:hover td { background: var(--srt-panel-2); }
.srt-peer-track { position: relative; height: 12px; margin: 0 6px; }
.srt-peer-track::before { content: ""; position: absolute; left: 0; right: 0; top: 50%%; height: 1px;
  background: var(--srt-line); }
.srt-peer-band { position: absolute; top: 2px; height: 8px; background: var(--srt-gray); opacity: 0.38; }
.srt-peer-med { position: absolute; top: 0; width: 2px; height: 12px; margin-left: -1px; background: var(--srt-text); }
.srt-peer-dot { position: absolute; top: 1px; width: 10px; height: 10px; margin-left: -5px; border-radius: 50%%;
  background: var(--srt-amber); box-shadow: 0 0 0 1.5px var(--srt-panel); }
.srt-peer-dot.pinned { border-radius: 0; transform: rotate(45deg) scale(0.85); }
.srt-peer-foot { color: var(--srt-muted); font-size: 0.72rem; font-family: var(--srt-mono); padding: 2px 2px 0 2px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---------- dense tables ---------- */
table.srt-table { width: 100%%; border-collapse: collapse; font-size: 0.8rem; }
table.srt-table th { color: var(--srt-muted); font-weight: 500; font-size: 0.66rem; text-transform: uppercase;
  letter-spacing: 0.07em; text-align: left; padding: 3px 8px; border-bottom: 1px solid var(--srt-line); }
table.srt-table td { padding: 3px 8px; border-bottom: 1px solid var(--srt-line-soft); color: var(--srt-text); line-height: 1.3; }
table.srt-table td.num, table.srt-table th.num { text-align: right; font-family: var(--srt-mono); font-variant-numeric: tabular-nums; }
table.srt-table tr:hover td { background: var(--srt-panel-2); }

/* ---------- charts ---------- */
[data-testid="stPlotlyChart"] { border: 1px solid var(--srt-line); background: var(--srt-panel); padding: 2px 4px 0 4px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: var(--srt-sidebar) !important; border-right: 1px solid var(--srt-line) !important; }
[data-testid="stSidebar"] * { color: var(--srt-text); }
.srt-side-block { border-top: 1px solid var(--srt-line); padding: 10px 0 4px 0; margin-top: 4px; }
.srt-side-title { color: var(--srt-muted) !important; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 600; }
.srt-kv { display: flex; justify-content: space-between; gap: 8px; font-size: 0.82rem; padding: 3px 0; }
.srt-kv span:first-child { color: var(--srt-muted); }
.srt-kv span:last-child { font-family: var(--srt-mono); color: var(--srt-head); font-size: 0.78rem; text-align: right; }

/* ---------- widgets (both modes, so that light mode is complete) ---------- */
.stButton button, .stDownloadButton button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] {
  border-radius: 0 !important; font-weight: 500; letter-spacing: 0.02em; box-shadow: none !important; }
[data-testid="stBaseButton-secondary"] { background: var(--srt-panel) !important; color: var(--srt-head) !important;
  border: 1px solid var(--srt-line) !important; }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--srt-amber) !important; color: var(--srt-amber) !important; }
[data-testid="stBaseButton-secondary"]:disabled { color: var(--srt-muted) !important; border-color: var(--srt-line) !important; opacity: 0.7; }
[data-testid="stBaseButton-primary"] { background: var(--srt-amber) !important; color: var(--srt-on-accent) !important;
  border: 1px solid var(--srt-amber) !important; }
/* 8d: help "?" icons inherit the dark theme's label colour; use the mode's secondary text, amber on hover.
   A button with help= is itself wrapped in stTooltipIcon: keep real buttons out of these two rules. */
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] button:not([data-testid^="stBaseButton"]) {
  color: var(--srt-muted) !important; }
[data-testid="stTooltipIcon"] button:not([data-testid^="stBaseButton"]):hover { color: var(--srt-amber) !important; }
/* 8d: the label is a markdown paragraph that otherwise takes the body text colour (light grey on amber).
   Never write an HTML tag inside this CSS, even in a comment: Streamlit's sanitizer then drops the whole style. */
[data-testid="stBaseButton-primary"] *, [data-testid="stBaseButton-secondary"] * { color: inherit !important; }
/* segmented control / pills: buttons carry data-variant and aria-checked (no test id) */
[data-testid="stButtonGroup"] button { background: var(--srt-panel) !important; color: var(--srt-text) !important;
  border-color: var(--srt-line) !important; border-radius: 0 !important; }
[data-testid="stButtonGroup"] button:hover { color: var(--srt-amber) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--srt-panel-2) !important;
  color: var(--srt-head) !important; box-shadow: inset 0 -2px 0 var(--srt-amber) !important; }
[data-testid="stButtonGroup"] button * { color: inherit !important; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
.stNumberInput input, .stTextInput input, .stDateInput input {
  background: var(--srt-panel) !important; border-color: var(--srt-line) !important; border-radius: 0 !important; }
.stApp input, .stApp textarea, [data-baseweb="select"] span, [data-baseweb="select"] div {
  color: var(--srt-head) !important; -webkit-text-fill-color: var(--srt-head); }
/* React Aria widgets (newer Streamlit releases), alongside the Base Web selectors above. */
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"] {
  background: var(--srt-panel) !important; border-color: var(--srt-line) !important; border-radius: 0 !important; }
[data-testid="stSelectbox"] [role="group"][data-focus-within],
[data-testid="stMultiSelect"] [role="group"][data-focus-within],
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextInputRootElement"]:focus-within { border-color: var(--srt-amber) !important; }
[data-testid="stSelectbox"] [role="group"] button, [data-testid="stMultiSelect"] [role="group"] button,
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {
  background: var(--srt-panel) !important; color: var(--srt-head) !important; border-radius: 0 !important; }
[data-testid="stNumberInputStepDown"]:hover:not(:disabled),
[data-testid="stNumberInputStepUp"]:hover:not(:disabled) { background: var(--srt-panel-2) !important; }
[data-testid="stNumberInputStepDown"]:disabled, [data-testid="stNumberInputStepUp"]:disabled,
[data-testid="stNumberInputField"]:disabled {
  color: var(--srt-muted) !important; -webkit-text-fill-color: var(--srt-muted); }
[data-testid="stSelectbox"] input::placeholder, [data-testid="stMultiSelect"] input::placeholder,
[data-testid="stTextInput"] input::placeholder {
  color: var(--srt-muted) !important; -webkit-text-fill-color: var(--srt-muted); opacity: 1; }
[data-testid="stCheckbox"] > label > div:first-of-type {
  background: var(--srt-panel) !important; border-color: var(--srt-muted) !important; }
[data-testid="stCheckbox"] > label[data-selected="true"] > div:first-of-type {
  background: var(--srt-amber) !important; border-color: var(--srt-amber) !important; }
[data-testid="stRadioOption"] > div > div:first-child {
  background: var(--srt-panel) !important; box-shadow: inset 0 0 0 1px var(--srt-muted); }
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
  background: var(--srt-amber) !important; box-shadow: none; }
[data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="popover"] ul, [role="listbox"] {
  background: var(--srt-panel) !important; border: 1px solid var(--srt-line) !important; border-radius: 0 !important; }
[data-baseweb="popover"] li, [role="option"] { color: var(--srt-text) !important; background: transparent; }
[data-baseweb="popover"] li:hover, [role="option"]:hover, [role="option"][aria-selected="true"] { background: var(--srt-panel-2) !important; }
[role="option"][data-focused="true"] { background: var(--srt-panel-2) !important; }
[role="option"] [data-item-hl] { color: var(--srt-text) !important; }
[data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"] { background: var(--srt-panel) !important; color: var(--srt-text) !important;
  border: 1px solid var(--srt-line); border-radius: 0 !important; }
[data-testid="stExpander"] details { border: 1px solid var(--srt-line) !important; border-radius: 0 !important; background: var(--srt-panel); }
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:hover { background: var(--srt-panel) !important; color: var(--srt-text) !important; }
[data-testid="stExpander"] summary:hover { color: var(--srt-amber) !important; }
[data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid var(--srt-line); }
[data-baseweb="tab"] { border-radius: 0 !important; color: var(--srt-muted) !important; }
[data-baseweb="tab"][aria-selected="true"] { color: var(--srt-head) !important; }
[data-baseweb="tab-highlight"] { background: var(--srt-amber) !important; }
[data-baseweb="checkbox"] > div:first-child { border-radius: 0 !important; }
[data-testid="stDialog"] [role="dialog"] { background: var(--srt-panel) !important; border: 1px solid var(--srt-line); border-radius: 0 !important; }
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] { color: var(--srt-muted) !important; }
[data-testid="stCode"], .stCode pre { background: var(--srt-panel) !important; border-radius: 0 !important; }
"""

_LIGHT_EXTRA = """
/* light mode: Streamlit widgets were themed dark by config.toml, re-skin the remaining parts */
[data-baseweb="checkbox"] [role="checkbox"], label[data-baseweb="checkbox"] > div:first-child { border-color: var(--srt-line) !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background: var(--srt-amber) !important; }
.stApp svg[data-testid="stIconMaterial"], .stApp span[data-testid="stIconMaterial"] { color: var(--srt-muted) !important; }
"""


def inject() -> None:
    """Inject the CSS of the current mode. Call once per run, before any content."""
    m = mode()
    css = _CSS % {"vars": _vars(TOKENS[m]), "sans": FONT_SANS, "mono": FONT_MONO}
    if m == "light":
        css += _LIGHT_EXTRA
    st.html(f"<style>{css}</style>")
