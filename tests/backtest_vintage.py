"""8d : back-test files against a panel that moves with each data update.

The out-of-sample files of bricks 5a-5e (bank_forecasts*.parquet, ar_panel_forecasts*.parquet) are frozen
results: the Update data button refreshes the panel and the production models, not the back-tests (hours of
computation, validated results). The LAST test year (E.LAST_YEAR = 2025) keeps settling after a back-test:
its four-quarter targets were only partly known (at least 2 future quarters out of 4) and the FDIC revises
recent call reports. Adding 2026 Q3 on 08/12/2026 changed the realised value of 7,481 rows of 2025 (98 % in
2025 Q3-Q4) and made one more 2025 row eligible; 2000-2024 did not move.

So the consistency checks stay exact on the settled years (test year < E.LAST_YEAR) and, for the last year,
require that saved rows and eligible panel rows differ by less than 1 % (the tail is refreshed only when
brick 5 is rerun).
"""

from __future__ import annotations

import pandas as pd

from srt_ml import evaluation as E

KEYS = ["CERT", "REPDTE"]
LAST_YEAR_TOLERANCE = 0.01


def settled(dates):
    """True for report dates of the settled test years (targets final at back-test time).
    A Series gives a Series on the same index, an Index or array gives a numpy array."""
    d = pd.to_datetime(dates)
    return (d.dt.year if isinstance(d, pd.Series) else d.year) < E.LAST_YEAR


def check_last_year(saved: pd.DataFrame, panel_rows: pd.DataFrame) -> None:
    """Last test year: saved back-test rows and current eligible rows may differ by under 1 %."""
    def keys(frame: pd.DataFrame) -> pd.MultiIndex:
        frame = frame[pd.to_datetime(frame["REPDTE"]).dt.year == E.LAST_YEAR]
        return pd.MultiIndex.from_frame(frame[KEYS].drop_duplicates())
    a, b = keys(saved), keys(panel_rows)
    assert len(a) and len(b)
    differ = len(a.symmetric_difference(b))
    assert differ <= LAST_YEAR_TOLERANCE * len(b), f"{differ} rows of {E.LAST_YEAR} differ (of {len(b)})"
