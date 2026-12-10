"""Historical model explanations and the English input catalogue (dense layout: selectors on one line,
the two SHAP charts side by side right under them, disclaimers in About this view)."""

import streamlit as st

from lib import charts as C, components, data, feature_views as F
from lib.feature_labels import LABELS, label

missing = [name for name in F.FILES if not (data.DASH / name).exists()]
if missing:
    st.warning("Feature summaries are unavailable: " + ", ".join(missing) +
               ". Rebuild the dashboard files from the saved 5c SHAP results.")
    st.stop()

# ---------- one line: size group, test fold, variable of the association chart ----------
c1, c2, c3, c4 = st.columns([1, 1, 1.5, 1.2], vertical_alignment="bottom")
scope = c1.selectbox("Bank size group", list(F.SCOPES), format_func=F.SCOPES.get, key="features_scope",
                     help="Which banks the explanations are averaged over: all banks, the 100 largest, "
                          "or the smaller banks.")
fold = c2.selectbox("Historical test fold", list(F.FOLDS), format_func=F.FOLDS.get, key="features_fold",
                    help="Test year whose saved out-of-sample explanations are shown (2008 crisis, "
                         "2015 calm year, 2025 recent), or the three together.")

samples = F.select(data.table("feature_samples.parquet"), scope, fold)
importance = F.select(data.table("feature_importance.parquet"), scope, fold).sort_values("mean_abs_shap", ascending=False)
effects = F.select(data.table("feature_effects.parquet"), scope, fold)
about_lines = []
if samples.empty or importance.empty:
    st.warning("No stored SHAP observations are available for this group and test fold.")
else:
    sample = samples.iloc[0]
    with c4:
        components.info_line([f"<b>{int(sample.n_rows):,}</b> rows", f"<b>{int(sample.n_banks):,}</b> banks",
                              f"{int(sample.n_quarters)} quarters"])
    about_lines.append(f"Raw LightGBM · total four-quarter loss target · {int(sample.n_rows):,} eligible bank-quarter "
                       f"rows from {int(sample.n_banks):,} banks · {data.fmt_date(str(sample.start))}–"
                       f"{data.fmt_date(str(sample.end))} · {int(sample.n_quarters)} observed quarters. Training starts "
                       "in 1985 and precedes each annual test fold.")
    if fold == "all":
        about_lines.append("Only the 2008, 2015 and 2025 test folds are included; intervening years are not represented.")
    available = [f for f in importance.feature if f in set(effects.feature)]
    feature = c3.selectbox("Variable (association chart)", available, format_func=label, key="features_effect",
                           help="Input whose effect is drawn on the right: banks are sorted by this input into ten "
                                "equal groups, and the chart shows the average SHAP push in each group.") \
        if available else None
    left, right = st.columns([1.05, 1])
    with left:
        top = importance.head(12)
        if {"mean_up_shap", "mean_down_shap"} <= set(top.columns):
            fig = C.shap_split_bars([label(f) for f in top.feature], top.mean_up_shap.tolist(),
                                    top.mean_down_shap.tolist(), title="What drives the model",
                                    subtitle=F.SCOPES[scope] + " · " + F.FOLDS[fold] + " · 12 largest mean |SHAP| · "
                                    "amber raises the forecast loss, steel blue lowers it · pp", height=440,
                                    source="Saved 5c LightGBM SHAP; eligible test observations")
            fig.update_layout(margin=dict(l=210, r=50, b=78),
                              xaxis_title="Mean push down (left) and up (right), percentage points")
        else:   # dashboard files built before 8d: unsigned importance only
            fig = C.bar_chart([label(f) for f in top.feature], top.mean_abs_shap.tolist(),
                              title="What drives the model", subtitle=F.SCOPES[scope] + " · " + F.FOLDS[fold],
                              orientation="h", unit="pp", decimals=3, height=440,
                              source="Saved 5c LightGBM SHAP; eligible test observations")
            fig.update_layout(margin=dict(l=210, r=50, b=78), xaxis_title="Mean |SHAP| (percentage points)")
        fig.layout.annotations[-1].yshift = -58
        C.show(fig, key="features_importance")
    with right:
        if feature is not None:
            profile = effects[effects.feature.eq(feature)].sort_values("decile")
            unit = LABELS[feature][2]
            fig = C.line_chart(profile, "value", [C.Series("contribution", "Mean SHAP", emphasis=True)],
                               title=label(feature), subtitle="Feature association · observed input value and mean "
                               "SHAP by decile", unit="pp", decimals=3, end_labels=False, height=440,
                               y_title="SHAP contribution (percentage points)",
                               source="Same saved 5c test rows; equal bank-quarter weights")
            fig.update_layout(xaxis=dict(title=f"Mean input value ({unit})", hoverformat=".3f"), margin=dict(b=78))
            fig.layout.annotations[-1].yshift = -58
            fig.update_traces(mode="lines+markers", marker=dict(size=8, color=C.shap_hex(profile["contribution"])),
                              customdata=profile[["decile", "n_rows", "minimum", "maximum"]],
                              hovertemplate="Decile %{customdata[0]:.0f} · %{customdata[1]:,.0f} rows<br>"
                                            "Mean input %{x:,.3f}<br>Input range %{customdata[2]:,.3f}–%{customdata[3]:,.3f}"
                                            "<br>Mean SHAP %{y:+.3f} pp<extra></extra>")
            C.show(fig, key="features_effect_chart")
        else:
            st.info("No numeric feature profiles are available for this selection.")

# ---------- input catalogue ----------
catalog = data.table("feature_catalog_en.parquet")
a, b, c, d = st.columns([1.3, 1.6, 1, 0.9], vertical_alignment="bottom")
with a:
    components.section("Input catalogue", "52 variables · English definitions")
query = b.text_input("Search variables", placeholder="Name, definition or source", key="features_search",
                     label_visibility="collapsed",
                     help="Plain-text search in the variable name, code, definition and source.")
group = c.selectbox("Variable group", ["All groups", *sorted(catalog.group.unique())], key="features_catalog_group",
                    label_visibility="collapsed",
                    help="Restrict the catalogue to one family of inputs (bank balance sheet, losses, "
                         "national or state macro, ...).")
filtered = F.search_catalog(catalog, query, group)
d.download_button("Download catalogue (CSV)", filtered.to_csv(index=False).encode("utf-8"),
                  file_name="srt_ml_feature_catalogue.csv", mime="text/csv", key="features_download",
                  width="stretch", icon=":material/download:",
                  help="The variables currently listed, with definitions, sources and lags, as a CSV file.")
st.caption(f"{len(filtered)} of {len(catalog)} inputs. Decision date: call-report quarter-end + 60 days. "
           "Model lag is measured in quarters; it differs from the publication delay. Source data are revised, not a "
           "vintage archive.")
if filtered.empty:
    st.info("No variables match this search and group.")
else:
    display = filtered.rename(columns={"name": "Variable", "feature": "Code", "group": "Group", "definition": "Definition",
                                       "unit": "Unit", "source": "Source", "lag_quarters": "Model lag (q)",
                                       "publication_lag": "Publication timing", "first_year": "Available from"})
    components.html_table(display[["Variable", "Code", "Definition", "Source", "Unit", "Model lag (q)"]], max_rows=52)
    with st.expander("Publication timing and availability"):
        components.html_table(display[["Variable", "Publication timing", "Available from"]],
                              formats={"Available from": "{:.0f}"}, max_rows=52)

# ---------- About this view: disclaimers and reading guide ----------
with components.about():
    components.about_section("What these explanations are")
    st.caption("These are associations inside the raw LightGBM total-loss model, not causal effects. "
               "SHAP does not explain the subsequent hybrid level adjustment. The saved explanations use "
               "historical out-of-sample folds; they are not explanations of today's production forecasts.")
    if about_lines:
        components.about_section("Sample")
        for line in about_lines:
            st.caption(line)
    components.about_section("How to read these explanations")
    st.markdown("**Importance** is the weighted mean absolute SHAP contribution, in percentage points of "
                "the forecast loss rate. Weights are the stored `weight_quarter` values. For all banks and "
                "all folds, each fold receives equal weight, as in report 5c; size-group summaries pool "
                "the selected rows with their original weights.")
    st.markdown("**Feature associations** show the mean contribution in ten equal-count bins ranked by "
                "the input value, using equal bank-quarter weights. Ties can span multiple deciles. "
                "The horizontal axis shows the actual mean input value, not the decile number. "
                "Missing values are excluded only from that feature's profile; they remain in importance.")
    st.markdown("Positive SHAP (amber) raises the raw model forecast relative to its baseline; negative SHAP "
                "(steel blue) lowers it. In the importance chart, each bar splits mean |SHAP| into its upward "
                "and downward parts; the printed number is their sum. "
                "Correlated inputs can share credit in unstable ways. Only three historical folds are represented, "
                "and the top-100 sample is small. Neither a large contribution nor a smooth curve establishes causality.")
