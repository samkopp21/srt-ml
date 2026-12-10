"""Single Plotly template of the dashboard + ready-to-use chart functions (brique 8a).

Every chart of the app goes through this module, so that they all look the same (docs/dashboard_style.md):
transparent background, very light horizontal grid only, thin axes, theme fonts (numbers in Plex Mono),
short title top-left + subtitle with the unit, source in small print under the chart, formatted
tooltips, direct labels at the end of lines rather than a legend, discreet crisis bands.

Functions (all return a plotly Figure; display it with show(fig)):
    line_chart, bar_chart, shap_split_bars, histogram_with_markers, crisis_replay, heatmap, choropleth_us,
    sparkline_grid (small multiples with the last value above each curve)
    shap_colors (amber = raises the forecast loss, steel blue = lowers it, for any SHAP bar)
    kpi_tiles, peer_position  (HTML: tiles of key figures; a bank against its peers, rendered directly)
Colours always come from theme.tokens(): amber = highlighted series, grey = reference / benchmark,
fixed colour per loan family, green only for GO / favourable, red only for alert / wipe-out / crisis.
"""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from lib import theme

# Crisis bands (same windows as config/pricer.yaml, section crises)
CRISES = [("S&L", "1989-01-01", "1993-12-31"), ("GFC", "2007-01-01", "2011-12-31"),
          ("Covid", "2020-01-01", "2022-12-31")]

MARGIN = dict(l=50, r=18, t=54, b=50)    # dense layout (10/12): about 2/3 of 8a
PLOTLY_CONFIG = {"displaylogo": False, "displayModeBar": "hover", "responsive": True,
                 "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d",
                                            "autoScale2d", "resetScale2d", "toggleSpikelines",
                                            "hoverClosestCartesian", "hoverCompareCartesian"],
                 "toImageButtonOptions": {"format": "png", "scale": 2}}


# --------------------------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------------------------
def _template(m: str) -> go.layout.Template:
    t = theme.TOKENS[m]
    axis = dict(showgrid=False, zeroline=False, showline=True, linecolor=t["line"], linewidth=1,
                ticks="outside", ticklen=3, tickcolor=t["line"], tickfont=dict(family=theme.FONT_MONO, size=10.5,
                                                                              color=t["muted"]),
                title=dict(font=dict(family=theme.FONT_SANS, size=11.5, color=t["muted"]), standoff=6),
                automargin=True)
    yaxis = dict(axis, showgrid=True, gridcolor=t["grid"], gridwidth=1, showline=False, ticks="",
                 zeroline=True, zerolinecolor=t["line"], zerolinewidth=1)
    layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=theme.FONT_SANS, size=12, color=t["text"]),
        colorway=theme.categorical(m), separators=".,",
        title=dict(x=0, xref="container", xanchor="left", y=1, yref="container", yanchor="top",
                   pad=dict(l=4, t=7), font=dict(family=theme.FONT_SANS, size=14, color=t["head"]),
                   subtitle=dict(font=dict(family=theme.FONT_SANS, size=11.5, color=t["muted"]))),
        xaxis=axis, yaxis=yaxis, margin=MARGIN,
        hoverlabel=dict(bgcolor=t["panel"], bordercolor=t["line"],
                        font=dict(family=theme.FONT_MONO, size=12, color=t["head"]), align="left"),
        hovermode="x unified",
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11, color=t["text"]), itemwidth=30, title=dict(text="")),
        bargap=0.25, bargroupgap=0.06,
        geo=dict(bgcolor="rgba(0,0,0,0)", showlakes=False, showland=True, landcolor=t["panel_2"],
                 subunitcolor=t["bg"], countrycolor=t["line"], showframe=False, projection_type="albers usa"),
        coloraxis=dict(colorbar=dict(thickness=10, outlinewidth=0, len=0.75,
                                     tickfont=dict(family=theme.FONT_MONO, size=11, color=t["muted"]))),
    )
    return go.layout.Template(layout=layout)


def register_templates() -> None:
    for m in ("dark", "light"):
        pio.templates[f"srt_{m}"] = _template(m)


register_templates()


def template_name(m: str | None = None) -> str:
    return f"srt_{m or theme.mode()}"


# --------------------------------------------------------------------------------------------
# Common decoration
# --------------------------------------------------------------------------------------------
def _finish(fig: go.Figure, title: str | None, subtitle: str | None, source: str | None, height: int,
            m: str, source_shift: int = -32) -> go.Figure:
    t = theme.TOKENS[m]
    fig.update_layout(template=template_name(m), height=height,
                      title=dict(text=f"<b>{html.escape(title)}</b>" if title else None,
                                 subtitle=dict(text=html.escape(subtitle) if subtitle else None)))
    if title and fig.layout.showlegend:
        fig.update_layout(margin=dict(t=max(fig.layout.margin.t or 0, 80)))
    if not title:
        fig.update_layout(margin=dict(t=22 if fig.layout.showlegend is not True else 40))
    if source:
        fig.add_annotation(text=f"Source: {html.escape(source)}", xref="paper", yref="paper", x=0, y=0,
                           xanchor="left", yanchor="top", xshift=-MARGIN["l"] + 8, yshift=source_shift,
                           showarrow=False,
                           font=dict(size=10, color=t["muted"], family=theme.FONT_SANS), align="left")
    return fig


def add_crisis_bands(fig: go.Figure, m: str | None = None, x_range=None, label_y: float = 1.0) -> go.Figure:
    """Very discreet grey vertical bands with a short label (S&L, GFC, Covid)."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    for name, a, b in CRISES:
        if x_range is not None and (pd.Timestamp(b) < x_range[0] or pd.Timestamp(a) > x_range[1]):
            continue
        fig.add_vrect(x0=a, x1=b, fillcolor=t["crisis_fill"], line_width=0, layer="below")
        fig.add_annotation(x=a, xref="x", y=label_y, yref="paper", text=name.upper(), showarrow=False,
                           xanchor="left", yanchor="top", xshift=4, yshift=-2,
                           font=dict(family=theme.FONT_MONO, size=10, color=t["muted"]))
    return fig


def _resolve_color(c: str | None, m: str) -> str | None:
    if c is None:
        return None
    t = theme.TOKENS[m]
    return t.get(c, c)


def _spread_labels(ys: list[float], min_gap: float) -> list[float]:
    """Push end labels apart vertically (in data units) so that they never overlap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    pos = [out[i] for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    shift = (np.mean([out[i] for i in order]) - np.mean(pos)) if len(pos) else 0
    for k, i in enumerate(order):
        out[i] = pos[k] + shift
    return list(out)


def fmt_num(v: float, decimals: int = 2, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    s = f"{v:,.{decimals}f}"
    return f"{s}{unit}" if unit in ("%", " pp") else (f"{s} {unit}" if unit else s)


# --------------------------------------------------------------------------------------------
# Line chart
# --------------------------------------------------------------------------------------------
@dataclass
class Series:
    """One line. color: a token name ('amber', 'blue', 'gray', ...) or a hex code."""
    column: str
    label: str
    color: str | None = None
    emphasis: bool = False
    dash: str | None = None          # None, 'dash', 'dot'


def line_chart(df: pd.DataFrame, x: str, series: list[Series], title: str | None = None,
               subtitle: str | None = None, unit: str = "%", decimals: int = 2, source: str | None = None,
               crises: bool = False, end_labels: bool = True, height: int = 420, y_title: str | None = None,
               hover_date: str = "Q%q %Y", y_range=None, m: str | None = None) -> go.Figure:
    """Lines with direct labels at the end of each curve (value + name) instead of a legend.
    The emphasised series is amber and thicker; reference series should be 'gray' with dash."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    fig = go.Figure()
    fallback = iter([c for c in theme.CATEGORICAL_ORDER if c != "amber"])
    ends = []
    for s in series:
        col = _resolve_color(s.color, m) or (t["amber"] if s.emphasis else t[next(fallback)])
        d = df[[x, s.column]].dropna(subset=[x])
        fig.add_trace(go.Scatter(
            x=d[x], y=d[s.column], name=s.label, mode="lines", connectgaps=False,
            line=dict(color=col, width=2.6 if s.emphasis else 1.6, dash=s.dash),
            hovertemplate=f"{html.escape(s.label)}  <b>%{{y:,.{decimals}f}}{'%' if unit == '%' else ''}</b>"
                          f"{'' if unit == '%' else ' ' + unit}<extra></extra>"))
        finite = d.dropna(subset=[s.column])
        if len(finite):
            ends.append((finite[x].iloc[-1], float(finite[s.column].iloc[-1]), s, col))
    if end_labels and ends:
        lo = np.nanmin([np.nanmin(df[s.column]) for s in series])
        hi = np.nanmax([np.nanmax(df[s.column]) for s in series])
        if y_range is not None:
            lo, hi = y_range
        ys = _spread_labels([e[1] for e in ends], (hi - lo) * 0.075)
        for (xe, ye, s, col), yl in zip(ends, ys):
            fig.add_trace(go.Scatter(x=[xe], y=[ye], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=7, color=col, line=dict(width=2, color=t["panel"]))))
            fig.add_annotation(x=xe, y=yl, xref="x", yref="y", xanchor="left", yanchor="middle", xshift=10,
                               showarrow=False, align="left",
                               text=(f"<span style='font-family:IBM Plex Mono;color:{t['head']}'><b>"
                                     f"{ye:,.{decimals}f}{'%' if unit == '%' else ''}</b></span>"
                                     f"  <span style='color:{t['muted']}'>{html.escape(s.label)}</span>"),
                               font=dict(size=11))
        longest = max(len(e[2].label) for e in ends)
        fig.update_layout(margin=dict(r=max(MARGIN["r"], 56 + 6.0 * longest)))
    x_range = None
    if len(df) and pd.api.types.is_datetime64_any_dtype(df[x]):
        x0, x1 = pd.Timestamp(df[x].min()), pd.Timestamp(df[x].max())
        x_range = [x0 - (x1 - x0) * 0.01, x1 + (x1 - x0) * 0.01]
    fig.update_layout(showlegend=not end_labels,
                      xaxis=dict(hoverformat=hover_date, range=x_range),
                      yaxis=dict(ticksuffix="%" if unit == "%" else "", title=dict(text=y_title or ""),
                                 range=y_range, tickformat=f",.{max(decimals - 1, 0)}f"))
    if crises and len(df):
        add_crisis_bands(fig, m, x_range=(pd.Timestamp(df[x].min()), pd.Timestamp(df[x].max())))
    return _finish(fig, title, subtitle, source, height, m)


# --------------------------------------------------------------------------------------------
# Bar chart
# --------------------------------------------------------------------------------------------
def bar_chart(categories: list[str], values: dict[str, list[float]] | list[float], title: str | None = None,
              subtitle: str | None = None, unit: str = "%", decimals: int = 2, colors=None,
              orientation: str = "v", source: str | None = None, value_labels: bool = True,
              height: int = 380, highlight: str | None = None, m: str | None = None) -> go.Figure:
    """Bars. `values` = one list (single series, colours per category via `colors`, highlighted
    category in amber and the others grey) or {series name: list} (grouped bars, legend on top)."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    fig = go.Figure()
    single = not isinstance(values, dict)
    groups = {"": values} if single else values
    suffix = "%" if unit == "%" else ""
    for i, (name, vals) in enumerate(groups.items()):
        if single:
            if colors is not None:
                col = [_resolve_color(c, m) for c in colors]
            elif highlight is not None:
                col = [t["amber"] if c == highlight else t["gray"] for c in categories]
            else:
                col = t["amber"]
        else:
            col = _resolve_color((colors or {}).get(name), m) or theme.categorical(m)[i]
        kw = dict(x=categories, y=vals) if orientation == "v" else dict(y=categories, x=vals)
        fig.add_trace(go.Bar(
            **kw, name=name or None, orientation=orientation, marker=dict(color=col, line_width=0),
            text=[fmt_num(v, decimals, unit) for v in vals] if value_labels else None,
            textposition="outside", cliponaxis=False,
            textfont=dict(family=theme.FONT_MONO, size=11.5, color=t["text"]),
            hovertemplate=(f"%{{{'x' if orientation == 'v' else 'y'}}}  <b>%{{{'y' if orientation == 'v' else 'x'}"
                           f":,.{decimals}f}}{suffix}</b>{'' if suffix else ' ' + unit}<extra>{html.escape(name)}</extra>")))
    val_axis = dict(ticksuffix=suffix, tickformat=f",.{max(decimals - 1, 0)}f")
    cat_axis = dict(showgrid=False, ticks="", tickfont=dict(family=theme.FONT_SANS, size=12.5, color=t["text"]))
    if orientation == "v":
        fig.update_layout(yaxis=val_axis, xaxis=cat_axis, hovermode="closest")
    else:
        fig.update_layout(xaxis=dict(val_axis, showgrid=True, gridcolor=t["grid"], showline=False, ticks=""),
                          yaxis=dict(cat_axis, showgrid=False, autorange="reversed", zeroline=False),
                          hovermode="closest")
    fig.update_layout(barmode="group", showlegend=not single)
    return _finish(fig, title, subtitle, source, height, m)


# --------------------------------------------------------------------------------------------
# SHAP bars (8d): amber = raises the forecast loss, steel blue = lowers it (fixed meaning)
# --------------------------------------------------------------------------------------------
SHAP_UP, SHAP_DOWN = "amber", "blue"


def shap_colors(values) -> list[str]:
    """Colour key per SHAP contribution: amber when it raises the forecast, steel blue when it lowers it."""
    return [SHAP_UP if v >= 0 else SHAP_DOWN for v in values]


def shap_hex(values, m: str | None = None) -> list[str]:
    """Same as shap_colors, as colour codes of the current mode (for markers)."""
    t = theme.TOKENS[m or theme.mode()]
    return [t[k] for k in shap_colors(values)]


def shap_split_bars(categories: list[str], up: list[float], down: list[float], title: str | None = None,
                    subtitle: str | None = None, source: str | None = None, decimals: int = 3,
                    height: int = 480, m: str | None = None) -> go.Figure:
    """Horizontal diverging bars of mean SHAP pushes: the upward part (amber, to the right) and the
    downward part (steel blue, to the left, given as positive magnitudes). Their sum is mean |SHAP|,
    printed at the end of each bar."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    up, down = [float(v) for v in up], [float(v) for v in down]
    fig = go.Figure()
    for name, vals, sign, key in (("Raises forecast", up, 1, SHAP_UP), ("Lowers forecast", down, -1, SHAP_DOWN)):
        fig.add_trace(go.Bar(
            y=categories, x=[sign * v for v in vals], name=name, orientation="h",
            marker=dict(color=t[key], line_width=0), customdata=[[v, u + d] for v, u, d in zip(vals, up, down)],
            hovertemplate=(f"%{{y}}<br>{name}: <b>%{{customdata[0]:,.{decimals}f}} pp</b>"
                           f"<br>Mean |SHAP|: %{{customdata[1]:,.{decimals}f}} pp<extra></extra>")))
    totals = [u + d for u, d in zip(up, down)]
    fig.add_trace(go.Scatter(
        y=categories, x=up, mode="text", text=[f"  {v:,.{decimals}f}" for v in totals], textposition="middle right",
        textfont=dict(family=theme.FONT_MONO, size=11.5, color=t["text"]), showlegend=False, hoverinfo="skip",
        cliponaxis=False))
    span = max([*up, *down, 1e-9])
    fig.update_layout(
        barmode="relative", hovermode="closest", showlegend=True,
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"),
        xaxis=dict(showgrid=True, gridcolor=t["grid"], showline=False, ticks="", zeroline=True,
                   zerolinecolor=t["line"], tickformat=f",.{max(decimals - 1, 0)}f",
                   range=[-max(down + [0]) * 1.15 - span * 0.05, max(up + [0]) * 1.15 + span * 0.35]),
        yaxis=dict(showgrid=False, autorange="reversed", ticks="",
                   tickfont=dict(family=theme.FONT_SANS, size=12.5, color=t["text"])))
    return _finish(fig, title, subtitle, source, height, m)


# --------------------------------------------------------------------------------------------
# Histogram with markers (tranche loss distribution: EL, VaR, ES, thresholds)
# --------------------------------------------------------------------------------------------
@dataclass
class Marker:
    x: float
    label: str
    role: str = "neutral"     # 'accent' (amber), 'alert' (red), 'neutral' (text), 'reference' (grey)
    dash: str = "dash"


def histogram_with_markers(values, title: str | None = None, subtitle: str | None = None,
                           markers: list[Marker] | None = None, bin_width: float = 2.0, scale: float = 100.0,
                           unit: str = "%", x_title: str | None = None, wipeout_at: float | None = None,
                           wipeout_label: str = "Wiped out", source: str | None = None, height: int = 420,
                           color: str = "amber", m: str | None = None) -> go.Figure:
    """Distribution as % of simulated paths. `values` in fractions (x `scale` for display).
    `wipeout_at` (e.g. 1.0) : paths at or above it are drawn as a separate RED bar (total loss of
    the tranche), the only red bar of the chart."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    v = np.asarray(values, dtype=float) * scale
    v = v[np.isfinite(v)]
    n = len(v)
    fig = go.Figure()
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be positive and finite")
    if not n:
        fig.add_annotation(x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                           text="No finite simulated paths", font=dict(color=t["muted"]))
        fig.update_layout(showlegend=False, xaxis=dict(ticksuffix=unit),
                          yaxis=dict(ticksuffix="%", title=dict(text="Share of paths")))
        return _finish(fig, title, subtitle, source, height, m)
    body = v
    if wipeout_at is not None:
        cut = wipeout_at * scale - 1e-9
        wiped = v >= cut
        body = v[~wiped]
    lo = np.floor(body.min() / bin_width) * bin_width if len(body) else 0
    hi = (wipeout_at * scale) if wipeout_at is not None else np.ceil(v.max() / bin_width) * bin_width
    hi = max(hi, lo + bin_width)  # A constant sample still needs one non-empty bin.
    edges = np.arange(lo, hi + bin_width, bin_width)
    counts, edges = np.histogram(body, bins=edges)
    mids = (edges[:-1] + edges[1:]) / 2
    fig.add_trace(go.Bar(x=mids, y=100 * counts / n, width=bin_width * 0.86, name="Paths",
                         marker=dict(color=_resolve_color(color, m), line_width=0),
                         customdata=np.c_[edges[:-1], edges[1:]],
                         hovertemplate=(f"%{{customdata[0]:.0f}}–%{{customdata[1]:.0f}}{unit}  "
                                        "<b>%{y:.2f}%</b> of paths<extra></extra>")))
    if wipeout_at is not None and wiped.any():
        share = 100 * wiped.mean()
        fig.add_trace(go.Bar(x=[wipeout_at * scale + bin_width * 0.75], y=[share], width=bin_width * 0.86,
                             name=wipeout_label, marker=dict(color=t["red"], line_width=0),
                             hovertemplate=f"{wipeout_label}  <b>%{{y:.2f}}%</b> of paths<extra></extra>"))
        fig.add_annotation(x=wipeout_at * scale + bin_width * 0.75, y=share, text=f"{wipeout_label} "
                           f"<span style='font-family:IBM Plex Mono'><b>{share:.1f}%</b></span>", showarrow=False,
                           xanchor="right", yanchor="bottom", xshift=-8, yshift=2, bgcolor=t["panel"],
                           font=dict(size=11, color=t["red"]))
    role_color = {"accent": t["amber"], "alert": t["red"], "neutral": t["head"], "reference": t["gray"]}
    groups = []
    for mk in sorted((mk for mk in markers or [] if np.isfinite(mk.x)), key=lambda z: z.x):
        if groups and np.isclose(groups[-1][0].x, mk.x, rtol=1e-7, atol=1e-10):
            groups[-1].append(mk)
        else:
            groups.append([mk])
    for i, group in enumerate(groups):
        # Tail quantiles often coincide at 100%. One marker lists every matching statistic.
        mk = next((x for x in group if x.role == "alert"), group[0])
        c = role_color.get(mk.role, t["text"])
        xm = mk.x * scale
        fig.add_vline(x=xm, line=dict(color=c, width=1.4, dash=mk.dash))
        right = xm >= hi - (hi - lo) * 0.12
        labels = " / ".join(dict.fromkeys(x.label for x in group))
        fig.add_annotation(x=xm, y=1, yref="paper", xanchor="right" if right else "left", yanchor="top",
                           xshift=-5 if right else 5, yshift=-4 - 40 * (i % 2),
                           showarrow=False, align="left", bgcolor=t["panel"],
                           text=(f"<span style='color:{t['muted']}'>{html.escape(labels)}</span><br>"
                                 f"<span style='font-family:IBM Plex Mono;color:{c}'><b>{xm:,.1f}{unit}</b></span>"),
                           font=dict(size=11.5))
    fig.update_layout(showlegend=False, hovermode="closest", bargap=0,
                      xaxis=dict(ticksuffix=unit, title=dict(text=x_title or "")),
                      yaxis=dict(ticksuffix="%", title=dict(text="Share of paths")),
                      margin=dict(b=MARGIN["b"] + (22 if x_title else 0), r=34))
    return _finish(fig, title, subtitle, source, height, m, source_shift=-32 - (22 if x_title else 0))


# --------------------------------------------------------------------------------------------
# Crisis replay against the Monte Carlo distribution
# --------------------------------------------------------------------------------------------
def crisis_replay(by_year: pd.DataFrame, replays: pd.DataFrame, lead: bool = False,
                  m: str | None = None, height: int = 360) -> go.Figure:
    """Cumulative tranche losses: historical scenarios over the Monte Carlo p50-p95 band.

    Both inputs are returned by the pricer, in fractions of initial tranche notional.
    `lead=True` selects the replay beginning one year before the historical loss peak.
    Historical labels in the engine are deliberately replaced with the English scenario names.
    """
    m = m or theme.mode()
    t = theme.TOKENS[m]
    years = by_year["year"].to_numpy()
    gray = t["gray"].lstrip("#")
    rgb = ",".join(str(int(gray[i:i + 2], 16)) for i in (0, 2, 4))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=100 * by_year["p50"], mode="lines", name="Monte Carlo p50",
        line=dict(width=0), showlegend=False, hoverinfo="skip", legendgroup="mc_band"))
    fig.add_trace(go.Scatter(
        x=years, y=100 * by_year["p95"], mode="lines", name="Monte Carlo p50–p95",
        line=dict(width=0), fill="tonexty", fillcolor=f"rgba({rgb},0.18)", legendgroup="mc_band",
        customdata=100 * by_year[["p50", "p95"]].to_numpy(),
        hovertemplate="Monte Carlo p50–p95  <b>%{customdata[0]:.1f}%–%{customdata[1]:.1f}%</b><extra></extra>"))
    fig.add_trace(go.Scatter(
        x=years, y=100 * by_year["mean"], mode="lines+markers", name="Monte Carlo mean",
        line=dict(color=t["gray"], width=1.8, dash="dot"), marker=dict(size=4),
        hovertemplate="Monte Carlo mean  <b>%{y:.1f}%</b><extra></extra>"))
    scenarios = (("snl", "S&L", "solid"), ("gfc", "GFC", "dash"), ("covid", "Covid", "dashdot"))
    chosen = replays[replays["lead"].astype(bool) == bool(lead)] if len(replays) else replays
    for key, label, dash in scenarios:
        rows = chosen[chosen["scenario"] == key] if len(chosen) else chosen
        if rows.empty:
            continue
        losses = np.asarray(rows.iloc[0]["tranche_cum_by_year"], dtype=float)
        fig.add_trace(go.Scatter(
            x=years[:len(losses)], y=100 * losses[:len(years)], name=label, mode="lines+markers",
            line=dict(color=t["red"], width=2.2, dash=dash), marker=dict(size=5),
            hovertemplate=f"{label}  <b>%{{y:.1f}}%</b> of tranche notional<extra></extra>"))
    fig.update_layout(
        showlegend=True, hovermode="x unified", margin=dict(t=80),
        xaxis=dict(title=dict(text="Deal year"), tickmode="array", tickvals=years,
                   hoverformat=".0f", range=[years[0] - 0.1, years[-1] + 0.1] if len(years) else None),
        yaxis=dict(title=dict(text="Cumulative tranche loss"), ticksuffix="%", tickformat=".0f", range=[0, 105]))
    start = "One year before the loss peak" if lead else "Historical crisis onset"
    return _finish(fig, "Crisis replay", f"{start} · % of initial tranche notional",
                   "Historical segment losses; pricer Monte Carlo paths", height, m)


# --------------------------------------------------------------------------------------------
# Sparklines (small multiples, dense layout 10/12)
# --------------------------------------------------------------------------------------------
@dataclass
class Spark:
    """One small multiple. frame: columns date, value (sorted by date). unit: '%' or a short word
    ('index', 'pp'). note: short text printed after the last value (e.g. '+0.30 pp · 1y')."""
    label: str
    frame: pd.DataFrame
    unit: str = "%"
    decimals: int = 2
    note: str = ""


def sparkline_grid(panels: list[Spark], cols: int = 3, height: int = 200, source: str | None = None,
                   m: str | None = None) -> go.Figure:
    """Grid of small line charts sharing the date axis: short label, last value and note above each
    curve, amber line with a dot on the last point, very discreet axes (3 small y ticks, years on the
    bottom row only). No title: the page section above names the grid."""
    from plotly.subplots import make_subplots
    m = m or theme.mode()
    t = theme.TOKENS[m]
    rows = max(1, -(-len(panels) // cols))
    top, bottom = 28, 30 if source else 17                         # two-line labels above each curve
    gap = 34 / max(height - top - bottom, 1)                      # room for the next row's labels
    fig = make_subplots(rows=rows, cols=cols, shared_xaxes=True, horizontal_spacing=0.085,
                        vertical_spacing=min(gap, 0.5))
    tick = dict(family=theme.FONT_MONO, size=9, color=t["muted"])
    for i, p in enumerate(panels):
        r, c = i // cols + 1, i % cols + 1
        d = p.frame.dropna(subset=["value"])
        suffix = "%" if p.unit == "%" else ""
        unit_txt = "" if p.unit in ("%", "index") else f" {p.unit}"
        fig.add_trace(go.Scatter(
            x=d["date"], y=d["value"], mode="lines", line=dict(color=t["amber"], width=1.5), showlegend=False,
            hovertemplate=f"{html.escape(p.label)}  <b>%{{y:,.{p.decimals}f}}{suffix}</b>{unit_txt}<extra></extra>"),
            row=r, col=c)
        if len(d):
            last = d.iloc[-1]
            fig.add_trace(go.Scatter(x=[last["date"]], y=[last["value"]], mode="markers", showlegend=False,
                                     hoverinfo="skip", marker=dict(size=5, color=t["amber"],
                                                                   line=dict(width=1, color=t["panel"]))),
                          row=r, col=c)
            value = f"{last['value']:,.{p.decimals}f}{suffix}{unit_txt}"
        else:
            value = "–"
        n = "" if i == 0 else str(i + 1)
        fig.add_annotation(
            xref=f"x{n} domain", yref=f"y{n} domain", x=0, y=1, xanchor="left", yanchor="bottom", yshift=3,
            showarrow=False, align="left",
            text=(f"<span style='color:{t['muted']};font-size:9.5px'>{html.escape(p.label.upper())}</span><br>"
                  f"<span style='font-family:IBM Plex Mono;color:{t['head']};font-size:11.5px'><b>{html.escape(value)}</b>"
                  "</span>"
                  + (f"  <span style='font-family:IBM Plex Mono;color:{t['muted']}'>{html.escape(p.note)}</span>"
                     if p.note else "")),
            font=dict(family=theme.FONT_SANS, size=10))
        fig.update_yaxes(nticks=3, tickfont=tick, ticksuffix=suffix, tickformat=f",.{min(p.decimals, 1)}f",
                         zeroline=False, row=r, col=c)
    fig.update_xaxes(tickfont=tick, ticks="", showline=True, linecolor=t["line"], nticks=4, tickformat="%Y",
                     hoverformat="%b %Y")
    fig.update_layout(hovermode="x unified", showlegend=False)
    fig = _finish(fig, None, None, None, height, m)
    fig.update_layout(margin=dict(l=8, r=8, t=top, b=bottom))
    if source:
        fig.add_annotation(text=f"Source: {html.escape(source)}", xref="paper", yref="paper", x=0, y=0,
                           xanchor="left", yanchor="top", yshift=-16, showarrow=False,
                           font=dict(size=10, color=t["muted"], family=theme.FONT_SANS))
    return fig


# --------------------------------------------------------------------------------------------
# Peer position (HTML, like the KPI tiles): the bank against its size group, ratio by ratio
# --------------------------------------------------------------------------------------------
@dataclass
class PeerRow:
    """One ratio: the bank's value, its percentile among peers (0-100), the peers' p10 / median / p90."""
    label: str
    value: float
    percentile: float
    p10: float
    median: float
    p90: float
    unit: str = "%"
    decimals: int = 2
    hint: str = ""                    # tooltip of the label (definition, source)


def _peer_scale(r: PeerRow) -> tuple[float, float]:
    """Axis of one row: the peer band p10-p90 with margins, widened to the bank's value unless that would
    squeeze the band under a third of the width (the dot is then pinned at the edge)."""
    w = max(r.p90 - r.p10, 1e-9)
    lo, hi = r.p10 - 0.35 * w, r.p90 + 0.35 * w
    if np.isfinite(r.value):
        lo, hi = max(min(lo, r.value - 0.08 * w), r.p10 - 1.1 * w), min(max(hi, r.value + 0.08 * w), r.p90 + 1.1 * w)
    return lo, hi


def peer_position(rows: list[PeerRow], render: bool = True) -> str:
    """Dense table: ratio, bank value, peer p10 · median · p90, a thin bar (grey band = p10-p90, tick =
    median, amber dot = the bank) and the bank's percentile among its peers."""
    def num(v, r):
        return "–" if v is None or not np.isfinite(v) else f"{v:,.{r.decimals}f}{'%' if r.unit == '%' else ''}"

    body = []
    for r in rows:
        lo, hi = _peer_scale(r)
        pos = lambda v: float(np.clip(100 * (v - lo) / (hi - lo), 0, 100))       # noqa: E731
        inside = np.isfinite(r.value) and lo <= r.value <= hi
        dot = (f"<i class='srt-peer-dot{'' if inside else ' pinned'}' style='left:{pos(r.value):.1f}%'></i>"
               if np.isfinite(r.value) else "")
        tip = _plain(f"{r.label}: bank {num(r.value, r)} · peers p10 {num(r.p10, r)}, median {num(r.median, r)}, "
                     f"p90 {num(r.p90, r)}" + ("" if inside else " · bank outside the drawn range"))
        pct = "–" if not np.isfinite(r.percentile) else f"{r.percentile:.0f}"
        extreme = " extreme" if np.isfinite(r.percentile) and (r.percentile >= 90 or r.percentile <= 10) else ""
        body.append(
            f"<tr title='{tip}'><td class='lab'><span title='{_plain(r.hint)}'>{html.escape(r.label)}</span></td>"
            f"<td class='num val'>{num(r.value, r)}</td>"
            f"<td class='num rng'>{num(r.p10, r)} · <b>{num(r.median, r)}</b> · {num(r.p90, r)}</td>"
            f"<td class='bar'><div class='srt-peer-track'><i class='srt-peer-band' style='left:{pos(r.p10):.1f}%;"
            f"width:{max(pos(r.p90) - pos(r.p10), 0.8):.1f}%'></i><i class='srt-peer-med' style='left:{pos(r.median):.1f}%'>"
            f"</i>{dot}</div></td><td class='num pct{extreme}'>{pct}</td></tr>")
    out = ("<table class='srt-peer'><thead><tr><th>Ratio</th><th class='num'>Bank</th>"
           "<th class='num'>Peers p10 · median · p90</th><th>Position · band p10–p90 · tick median</th>"
           f"<th class='num'>Pctl</th></tr></thead><tbody>{''.join(body)}</tbody></table>")
    if render:
        st.html(out)
    return out


# --------------------------------------------------------------------------------------------
# Heatmap
# --------------------------------------------------------------------------------------------
def heatmap(z: pd.DataFrame, title: str | None = None, subtitle: str | None = None, unit: str = "%",
            decimals: int = 2, diverging: bool = False, mid: float = 0.0, source: str | None = None,
            annotate: bool = True, height: int = 420, m: str | None = None) -> go.Figure:
    """Matrix (rows x columns). Sequential: one amber hue, dark -> bright on the dark theme.
    Diverging: steel blue <- grey midpoint -> amber (red / green are reserved for meaning)."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    if diverging:
        scale = [[0, t["blue"]], [0.5, t["line"] if m == "dark" else "#e9ebee"], [1, t["amber"]]]
        span = np.nanmax(np.abs(z.to_numpy() - mid))
        zmin, zmax = mid - span, mid + span
    else:
        scale = [[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])]
        zmin, zmax = np.nanmin(z.to_numpy()), np.nanmax(z.to_numpy())
    suffix = "%" if unit == "%" else ""
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=[str(c) for c in z.columns], y=[str(i) for i in z.index], colorscale=scale,
        zmin=zmin, zmax=zmax, xgap=1, ygap=1,
        text=[[fmt_num(v, decimals, unit) for v in row] for row in z.to_numpy()] if annotate else None,
        texttemplate="%{text}" if annotate else None,
        textfont=dict(family=theme.FONT_MONO, size=11),
        colorbar=dict(thickness=10, outlinewidth=0, ticksuffix=suffix,
                      tickfont=dict(family=theme.FONT_MONO, size=11, color=t["muted"])),
        hovertemplate=f"%{{y}} · %{{x}}  <b>%{{z:,.{decimals}f}}{suffix}</b><extra></extra>"))
    fig.update_layout(hovermode="closest", plot_bgcolor=t["bg"],
                      xaxis=dict(showline=False, ticks="", tickfont=dict(family=theme.FONT_SANS, size=12)),
                      yaxis=dict(showgrid=False, zeroline=False, autorange="reversed",
                                 tickfont=dict(family=theme.FONT_SANS, size=12)))
    return _finish(fig, title, subtitle, source, height, m)


# --------------------------------------------------------------------------------------------
# US choropleth
# --------------------------------------------------------------------------------------------
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}


@lru_cache(maxsize=1)
def _map_config() -> dict:
    """Bundle the standard Plotly outlines in the chart, with no network request.

    Plotly appends '/usa_110m.json' to topojsonURL. A URL fragment keeps that suffix
    outside the base64 payload; browsers omit the fragment when loading the data URL.
    """
    payload = (Path(__file__).resolve().parents[1] / "assets" / "usa_110m.json").read_bytes()
    return dict(PLOTLY_CONFIG, topojsonURL="data:application/json;base64," +
                base64.b64encode(payload).decode("ascii") + "#")


def choropleth_us(df: pd.DataFrame, state: str, value: str, title: str | None = None,
                  subtitle: str | None = None, unit: str = "%", decimals: int = 2, hover_cols: dict | None = None,
                  source: str | None = None, height: int = 460, clip_quantile: float | None = 0.95,
                  m: str | None = None) -> go.Figure:
    """US map by state (two-letter codes), sequential amber scale. `clip_quantile` caps the colour
    scale so that one outlier state does not wash out all the others (value still exact in tooltip).
    `hover_cols` = {column: (label, format)} added to the tooltip."""
    m = m or theme.mode()
    t = theme.TOKENS[m]
    d = df[df[state].isin(STATE_NAMES)].copy()
    vals = d[value].to_numpy(dtype=float)
    zmax = float(np.nanquantile(vals, clip_quantile)) if clip_quantile else float(np.nanmax(vals))
    scale = [[i / (len(t["seq"]) - 1), c] for i, c in enumerate(t["seq"])]
    suffix = "%" if unit == "%" else ""
    extra, cols = "", []
    for k, (label, fmt) in (hover_cols or {}).items():
        extra += f"<br>{label}  %{{customdata[{len(cols) + 1}]:{fmt}}}"
        cols.append(k)
    custom = np.c_[d[state].map(STATE_NAMES).to_numpy(), *(d[c].to_numpy() for c in cols)] if cols else \
        d[state].map(STATE_NAMES).to_numpy()[:, None]
    fig = go.Figure(go.Choropleth(
        locations=d[state], z=vals, locationmode="USA-states", colorscale=scale, zmin=float(np.nanmin(vals)),
        zmax=zmax, marker=dict(line=dict(color=t["bg"], width=0.8)), customdata=custom,
        colorbar=dict(thickness=10, outlinewidth=0, len=0.7, x=1.0, ticksuffix=suffix,
                      tickfont=dict(family=theme.FONT_MONO, size=11, color=t["muted"])),
        hovertemplate=f"<b>%{{customdata[0]}}</b><br>%{{z:,.{decimals}f}}{suffix}{extra}<extra></extra>"))
    fig.update_layout(geo=dict(scope="usa"),
                      hovermode="closest", margin=dict(l=6, r=6, t=54, b=30))
    return _finish(fig, title, subtitle, source, height, m)


# --------------------------------------------------------------------------------------------
# KPI tiles
# --------------------------------------------------------------------------------------------
@dataclass
class Tile:
    """A key figure. size: 'xl' | 'l' | 'm' | 's' (importance). tone: '', 'accent', 'go', 'alert'.
    sub: small line under the value (HTML allowed: wrap a change in <span class='up'> (red: worse)
    or <span class='down'> (green: better)).
    flag: small marker at the right end of the label line (HTML, e.g. a link to the pricer's guardrails)."""
    label: str
    value: str
    unit: str = ""
    size: str = "m"
    sub: str = ""
    tone: str = ""
    flag: str = ""


_WIDTH = {"xl": 1.6, "l": 1.25, "m": 1.0, "s": 0.8}


def _plain(text: str) -> str:
    """Tooltip text of an HTML snippet (tags removed)."""
    import re
    return html.escape(re.sub(r"<[^>]+>", "", text), quote=True)


def kpi_tiles(tiles: list[Tile], render: bool = True, stacked: bool = False) -> str:
    """Compact band of tiles (dense layout): label and sub-label on one line, the value under them.
    Width and font follow importance; numbers in Plex Mono; a cut sub-label shows in full on hover.
    stacked=True (SRT pricer headline, 10/12): label line, value, then the sub-label on a line of its own,
    so it is read in full; a tile's flag stays at the right end of the label line."""
    cols = " ".join(f"{_WIDTH.get(x.size, 1.0)}fr" for x in tiles)
    cells = []
    for x in tiles:
        unit = f"<small>{html.escape(x.unit)}</small>" if x.unit else ""
        sub = f"<span class='srt-tile-sub' title='{_plain(x.sub)}'>{x.sub}</span>" if x.sub else ""
        flag = f"<span class='srt-tile-flag'>{x.flag}</span>" if x.flag else ""
        cells.append(f"<div class='srt-tile {x.size} {x.tone}'><div class='srt-tile-head'>"
                     f"<span class='srt-tile-label'>{html.escape(x.label)}</span>{sub}{flag}</div>"
                     f"<div class='srt-tile-value'>{html.escape(x.value)}{unit}</div></div>")
    band = "srt-tiles stacked" if stacked else "srt-tiles"
    out = f"<div class='{band}' style='grid-template-columns:{cols}'>{''.join(cells)}</div>"
    if render:
        st.html(out)
    return out


# --------------------------------------------------------------------------------------------
def show(fig: go.Figure, key: str | None = None) -> None:
    """Display with OUR template (theme=None stops Streamlit from restyling the figure)."""
    config = _map_config() if any(trace.type == "choropleth" for trace in fig.data) else PLOTLY_CONFIG
    st.plotly_chart(fig, theme=None, config=config, key=key)
