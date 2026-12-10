"""Shared page components (brique 8a): header strip, page head, section labels, notes, dense tables."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from lib import data

BRAND = "SRT·ML"
BRAND_SUB = "Credit Risk Desk"


def _stale(meta: dict) -> bool:
    """Dashboard files older than the model or the raw data -> amber dot (rebuild needed)."""
    built = meta.get("built_at")
    refs = [meta.get("model", {}).get("trained_at"), meta.get("fdic", {}).get("updated_at"),
            meta.get("fred", {}).get("updated_at")]
    if not built:
        return True
    b = pd.Timestamp(built).tz_localize(None)
    return any(r and pd.Timestamp(r).tz_localize(None) > b for r in refs)


def header_strip(page_title: str) -> None:
    """Fixed strip under the navigation bar: tool name, current tab, data timestamps."""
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
    st.html(
        "<div class='srt-strip'>"
        "<div class='srt-brand'><div class='srt-brand-mark'><i></i><i></i><i></i></div>"
        f"<span class='srt-brand-name'>{BRAND}</span><span class='srt-brand-sub'>{BRAND_SUB}</span></div>"
        f"<div class='srt-crumb'>{html.escape(page_title)}</div>"
        f"<div class='srt-stamps'>{''.join(stamps)}</div></div>")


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


def page_head(title: str, lead: str) -> None:
    st.html(f"<div class='srt-page-head'><h1>{html.escape(title)}</h1><p>{html.escape(lead)}</p></div>")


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
