"""Compact dashboard summaries of stored 5c SHAP values. Never fits a model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from lib import data
from lib.feature_labels import GROUPS, LABELS, publication_lag

FILES = ("feature_importance.parquet", "feature_effects.parquet", "feature_samples.parquet",
         "feature_catalog_en.parquet")
SCOPES = {"all": "All banks", "top100": "Top 100", "hors_top100": "Smaller banks"}
FOLDS = {"all": "All three folds", "2008": "2008", "2015": "2015", "2025": "2025"}


def build_catalog() -> pd.DataFrame:
    cfg = yaml.safe_load((data.ROOT / "config" / "features.yaml").read_text(encoding="utf-8"))["features"]
    if set(cfg) != set(LABELS):
        raise ValueError("English feature catalogue does not match the model inputs.")
    rows = []
    for feature, entry in cfg.items():
        name, definition, unit = LABELS[feature]
        source = entry["source"]
        for old, new in {"(mensuel)": "(monthly)", "(trimestriel)": "(quarterly)",
                         "(plancher 0)": "(floored at zero)", "table regions ci-dessous": "Census division mapping"}.items():
            source = source.replace(old, new)
        rows.append(dict(feature=feature, name=name, definition=definition, unit=unit,
                         group=GROUPS[entry["group"]], source=source, lag_quarters=entry["lag"],
                         publication_lag=publication_lag(feature, entry["group"]),
                         first_year=entry["first_year"]))
    return pd.DataFrame(rows)


def summarize_shap(joined: pd.DataFrame, features: list[str]) -> dict[str, pd.DataFrame]:
    """Summaries reproduce 5c importance weighting; effects use equal bank-quarter weights."""
    importance, effects, samples = [], [], []
    years = sorted(joined.test_year.unique())
    numeric = [f for f in features if pd.api.types.is_numeric_dtype(joined[f])]
    for scope in SCOPES:
        group = joined if scope == "all" else joined[joined.top100.eq(scope == "top100")]
        for fold in ["all", *map(str, years)]:
            selected = group if fold == "all" else group[group.test_year.eq(int(fold))]
            if selected.empty:
                continue
            samples.append(dict(scope=scope, fold=fold, n_rows=len(selected), n_banks=selected.CERT.nunique(),
                                start=selected.REPDTE.min(), end=selected.REPDTE.max(),
                                n_quarters=selected.REPDTE.nunique()))
            signed = selected[[f"shap_{f}" for f in features]].to_numpy(dtype=float)
            weights = selected.weight_quarter.to_numpy(dtype=float)
            # |SHAP| = upward part + downward part, so mean |SHAP| = mean up + mean down (same weights).
            parts = {"mean_abs_shap": np.abs(signed), "mean_up_shap": np.clip(signed, 0, None),
                     "mean_down_shap": np.clip(-signed, 0, None)}
            averages = {}
            for name, values in parts.items():
                if scope == "all" and fold == "all":
                    # Exactly robustness.shap_importance: each of the three folds has equal weight.
                    means = [np.average(values[selected.test_year.eq(y)], axis=0,
                                        weights=weights[selected.test_year.eq(y)]) for y in years]
                    averages[name] = np.mean(means, axis=0)
                else:
                    averages[name] = np.average(values, axis=0, weights=weights)
            for i, feature in enumerate(features):
                importance.append(dict(scope=scope, fold=fold, feature=feature,
                                       **{name: averages[name][i] for name in parts}))
            for feature in numeric:
                valid = selected[[feature, f"shap_{feature}"]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(valid) < 10:
                    continue
                # Ranked deciles match report 5c; tied values can appear in several deciles.
                decile = pd.qcut(valid[feature].rank(method="first"), 10, labels=False) + 1
                prof = valid.assign(decile=decile).groupby("decile").agg(
                    value=(feature, "mean"), minimum=(feature, "min"), maximum=(feature, "max"),
                    contribution=(f"shap_{feature}", "mean"), n_rows=(feature, "size"))
                for d, row in prof.iterrows():
                    effects.append(dict(scope=scope, fold=fold, feature=feature, decile=int(d), **row.to_dict()))
    return {"feature_importance.parquet": pd.DataFrame(importance),
            "feature_effects.parquet": pd.DataFrame(effects),
            "feature_samples.parquet": pd.DataFrame(samples)}


def build_snapshots() -> dict[str, pd.DataFrame]:
    """Read saved SHAP and the matching feature rows once during dashboard preparation."""
    from srt_ml import panel
    shap = pd.read_parquet(data.ROOT / "data" / "processed" / "shap_values_5c.parquet")
    features = panel.feature_columns()
    cols = ["CERT", "REPDTE", *features, "weight_quarter"]
    dates = shap.REPDTE.unique().tolist()
    inputs = pd.read_parquet(panel.OUT_FILE, columns=cols, filters=[("REPDTE", "in", dates)])
    joined = shap.merge(inputs, on=["CERT", "REPDTE"], validate="one_to_one", how="left")
    if joined.weight_quarter.isna().any():
        raise ValueError("Stored SHAP observations are missing from the current panel.")
    result = summarize_shap(joined, features)
    result["feature_catalog_en.parquet"] = build_catalog()
    return result


def select(frame: pd.DataFrame, scope: str, fold: str) -> pd.DataFrame:
    return frame[frame.scope.eq(scope) & frame.fold.eq(fold)].copy()


def search_catalog(frame: pd.DataFrame, query: str = "", group: str = "All groups") -> pd.DataFrame:
    selected = frame if group == "All groups" else frame[frame.group.eq(group)]
    query = query.strip().casefold()
    if query:
        text = selected[["feature", "name", "definition", "source"]].astype(str).agg(" ".join, axis=1)
        selected = selected[text.str.casefold().str.contains(query, regex=False)]
    return selected.copy()
