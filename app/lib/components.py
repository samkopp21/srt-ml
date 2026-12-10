"""Shared page components (brique 8a, dense layout 10/12/2026): header strip with the page's help bubble
and its "About this view" menu, page slot, section labels, notes, compact information lines, dense tables.

Dense layout rules (docs/dashboard_style.md): no page title or lead sentence in the page (the tab name is in
the fixed header strip, the lead sentence is its (?) bubble); notes, method caveats, coverage lines and
reading guides go into the page's "About this view" menu (about()) or into help bubbles; only the
warnings that change a decision stay visible, in a short form.
"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from lib import data

BRAND = "SRT·ML"
BRAND_SUB = "Credit Risk Desk"

# One-line description of each tab: the (?) bubble next to the tab name in the header strip
# (it replaces the page title and lead sentence of 8a-8e).
PAGE_HELP = {
    "Welcome": "Start here: a short video introduction (2 min 20), then a guided case study (about five minutes): "
               "two banks offer the same first-loss tranche; every setting is filled in for you.",
    "Overview": "Observed loan losses and next-year production forecasts across US banks.",
    "Bank explorer": "Observed balance sheets, retained one-year forecasts and the drivers of risk.",
    "Model performance": "Historical out-of-sample forecasts · total loan losses over the next four quarters.",
    "Features": "What the historical LightGBM models use to forecast next-year loan losses.",
    "SRT pricer": "Funded credit protection · price the pool, inspect the tails, compare the terms.",
    "Data and method": "From published bank accounts to next-year losses, with a clear boundary between "
                       "evidence and assumptions.",
}

# Session keys of the current run (set by main.py, removed at the end of the run)
ABOUT_SLOT = "_srt_about_slot"     # st.empty() in the header strip
ABOUT_BOX = "_srt_about_box"       # the "About this view" popover once a page writes into it
PAGE_KEY = "_srt_page_shown"       # url path of the tab drawn by the previous run
ABOUT_LABEL = "About this view"


def _stale(meta: dict) -> bool:
    """Dashboard files older than the model or the raw data -> amber dot (rebuild needed)."""
    built = meta.get("built_at")
    refs = [meta.get("model", {}).get("trained_at"), meta.get("fdic", {}).get("updated_at"),
            meta.get("fred", {}).get("updated_at")]
    if not built:
        return True
    b = pd.Timestamp(built).tz_localize(None)
    return any(r and pd.Timestamp(r).tz_localize(None) > b for r in refs)


def help_bubble(text: str) -> str:
    """Small (?) square whose tooltip is pure CSS (themed, no Streamlit widget): HTML string."""
    tip = html.escape(text, quote=True)
    return f"<span class='srt-help' data-tip='{tip}' aria-label='{tip}'>?</span>"


def header_strip(page_title: str) -> None:
    """Sticky strip under the navigation bar: tool name, current tab with its (?) description, the
    "About this view" menu of the page (filled by about()), data timestamps on the right."""
    m = data.meta()
    fdic, fred, model = m.get("fdic", {}), m.get("fred", {}), m.get("model", {})
    dot = "srt-dot stale" if _stale(m) else "srt-dot"
    stamps = [
        f"<span class='srt-stamp'><span class='{dot}'></span>FDIC <b>{data.fmt_quarter(fdic.get('latest_quarter'))}</b>"
        f" · {data.fmt_date(fdic.get('updated_at'))}</span>",
        f"<span class='srt-stamp'>FRED <b>{data.fmt_date(fred.get('updated_at'))}</b></span>",
        f"<span class='srt-stamp'>MODEL <b>{html.escape(model.get('family', '–'))}</b> · trained "
        f"{data.fmt_date(model.get('trained_at'))}</span>",
    ]
    lead = PAGE_HELP.get(page_title, "")
    with st.container(horizontal=True, key="srt_strip", vertical_alignment="center", gap=None):
        st.html("<div class='srt-strip-left'>"
                "<div class='srt-brand'><div class='srt-brand-mark'><i></i><i></i><i></i></div>"
                f"<span class='srt-brand-name'>{BRAND}</span><span class='srt-brand-sub'>{BRAND_SUB}</span></div>"
                f"<div class='srt-crumb'>{html.escape(page_title)}{help_bubble(lead) if lead else ''}</div></div>",
                width="content")
        st.session_state[ABOUT_SLOT] = st.empty()
        st.html(f"<div class='srt-strip-right'><div class='srt-stamps'>{''.join(stamps)}</div></div>", width="stretch")
    st.session_state.pop(ABOUT_BOX, None)


def end_of_run() -> None:
    """main.py, after the page: the About slot belongs to this run only."""
    st.session_state.pop(ABOUT_SLOT, None)
    st.session_state.pop(ABOUT_BOX, None)


def about():
    """The page's "About this view" menu (a popover in the header strip, top right of the tab name).
    Use `with components.about():` for notes, method caveats, coverage lines and reading guides; call
    it as often as needed, the content is appended. A page run on its own (tests) gets an inline popover."""
    ss = st.session_state
    slot = ss.get(ABOUT_SLOT)
    if slot is None:
        return st.popover(ABOUT_LABEL, icon=":material/info:", type="tertiary")
    if ss.get(ABOUT_BOX) is None:
        ss[ABOUT_BOX] = slot.popover(ABOUT_LABEL, icon=":material/info:", type="tertiary",
                                     help="Notes, definitions, coverage and limits of this view.")
    return ss[ABOUT_BOX]


def about_section(title: str) -> None:
    """Small heading inside the About menu (call within `with about():`)."""
    st.html(f"<div class='srt-about-head'>{html.escape(title)}</div>")


def page_slot(page_id: str):
    """Container of the page content (main.py: `with page_slot(page.url_path): page.run()`).

    Bug fix (dense layout, 10/12/2026): Streamlit keeps the previous tab's elements on screen until the
    new tab's script has finished (stale elements, and since 1.67 "retained" elements replaced by a
    different one). Elements beyond the length of the new tab stayed at its bottom: the Bank explorer
    tile "Next four quarters · production" under Features or the SRT pricer, for the whole run (long
    on a slow PC). On a tab change the slot is first emptied (st.empty), so the new tab starts from a
    clean block; a rerun of the same tab keeps the usual container (no flicker while a widget changes)."""
    ss = st.session_state
    changed = ss.get(PAGE_KEY) != page_id
    ss[PAGE_KEY] = page_id
    return _fresh_slot() if changed else st.container(key="srt_page")


def _fresh_slot():
    return st.empty().container(key="srt_page")


def info_line(parts: list[str]) -> None:
    """One small monospace line of secondary facts (pool, yield, timing...): ' · '-separated, HTML allowed."""
    st.html(f"<div class='srt-info'>{' · '.join(parts)}</div>")


_ACRONYMS = {"Na": "NA", "Usa": "USA", "Fsb": "FSB", "Ssb": "SSB", "Nb": "NB", "Us": "US", "U": "U",
             "S": "S", "Jpmorgan": "JPMorgan", "Of": "of", "And": "and", "The": "The", "Bmo": "BMO",
             "Hsbc": "HSBC", "Td": "TD", "Ubs": "UBS", "Pnc": "PNC", "Bnp": "BNP", "Mufg": "MUFG", "Assn": "Assn.",
             "Eaglebank": "EagleBank"}


def bank_name(raw: str | None) -> str:
    """FDIC names are upper case ('JPMORGAN CHASE BANK NA'): readable case with acronyms kept."""
    if not raw or not isinstance(raw, str):
        return "–"
    words = raw.title().split()
    return " ".join(_ACRONYMS.get(w, w) if i else _ACRONYMS.get(w, w).capitalize() if w == "Of" else
                    _ACRONYMS.get(w, w) for i, w in enumerate(words))


def section(label: str, hint: str = "") -> None:
    st.html(f"<div class='srt-section'><span>{html.escape(label)}</span><em>{html.escape(hint)}</em></div>")


def note(text: str, kind: str = "") -> None:
    """Muted note block. kind: '' | 'warn' (amber edge) | 'alert' (red edge). HTML allowed."""
    st.html(f"<div class='srt-note {kind}'>{text}</div>")


def coming_soon(step: str, items: list[str]) -> None:
    lis = "".join(f"<li>{html.escape(i)}</li>" for i in items)
    note(f"<b style='color:var(--srt-head)'>Coming in {html.escape(step)}.</b> Planned content:"
         f"<ul style='margin:6px 0 0 0;padding-left:18px'>{lis}</ul>")


def html_table(df: pd.DataFrame, formats: dict[str, str] | None = None, max_rows: int = 50) -> None:
    """Dense table, numbers right-aligned in Plex Mono. formats = {column: python format, e.g. '{:,.2f}%'}."""
    formats = formats or {}
    d = df.head(max_rows)
    num = {c for c in d.columns if c in formats or pd.api.types.is_numeric_dtype(d[c])}
    head = "".join(f"<th class='{'num' if c in num else ''}'>{html.escape(str(c))}</th>" for c in d.columns)
    rows = []
    for _, r in d.iterrows():
        cells = []
        for c in d.columns:
            v = r[c]
            if pd.isna(v):
                s = "–"
            elif c in formats:
                s = formats[c].format(v)
            elif isinstance(v, float):
                s = f"{v:,.2f}"
            else:
                s = html.escape(str(v))
            cells.append(f"<td class='{'num' if c in num else ''}'>{s}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    st.html(f"<table class='srt-table'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>")


def require_data() -> bool:
    """Show a clear message and stop the page if the dashboard files are missing."""
    miss = data.missing_files()
    if miss:
        note(f"Dashboard data files are missing ({', '.join(miss)}). Build them with "
             f"<code>{data.BUILD_COMMAND}</code>.", "alert")
        return False
    return True
