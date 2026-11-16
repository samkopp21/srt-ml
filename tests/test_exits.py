"""Tests de la table des sorties de banques (brique 3b).

Necessitent data/processed/bank_exits.parquet (`uv run python -m srt_ml.exits build`)."""

import pandas as pd
import pytest

from srt_ml import data_fdic, exits

pytestmark = pytest.mark.skipif(not exits.OUT_FILE.exists(),
                                reason="bank_exits.parquet absent : lancer srt_ml.exits build")


@pytest.fixture(scope="module")
def ex() -> pd.DataFrame:
    return exits.load()


def test_columns_and_one_row_per_cert(ex):
    assert list(ex.columns) == exits.COLUMNS
    assert ex["CERT"].is_unique
    assert set(ex["status"].astype(str)) <= set(exits.STATUSES)


def test_active_banks_have_no_exit(ex):
    act = ex[ex["status"] == "active"]
    assert (act["last_q"] == ex["last_q"].max()).all()
    assert act["exit_date"].isna().all()
    assert (act["exit_source"] == "none").all()
    assert act["changecode"].isna().all() and act["acq_cert"].isna().all()


def test_exited_banks_have_a_status(ex):
    gone = ex[ex["last_q"] < ex["last_q"].max()]
    assert (gone["status"] != "active").all()
    classified = gone[gone["status"] != "other"]
    assert classified["exit_date"].notna().all()
    assert classified["exit_source"].isin(["failures", "history"]).all()
    other = gone[gone["status"] == "other"]
    assert (other["exit_source"] == "none").all() and other["exit_date"].isna().all()


def test_gaps_consistent(ex):
    span = (ex["last_q"].dt.to_period("Q") - ex["first_q"].dt.to_period("Q")).apply(lambda x: x.n) + 1
    assert ((ex["n_quarters"] + ex["n_gaps"]) == span).all()
    assert (ex["n_gaps"] >= 0).all()


def test_most_failures_since_1985_found(ex):
    f = exits.load_failures()
    f = f[f["fail_date"] >= "1985-01-01"]
    certs = f["CERT"].unique()
    status = ex.set_index("CERT")["status"].reindex(certs)
    share = (status == "failure").mean()
    assert share >= 0.95, f"seulement {share:.1%} des faillites retrouvees"


def _case(ex, pattern: str, year: int) -> pd.Series:
    rows = ex[ex["NAME"].str.contains(pattern, case=False, na=False, regex=False)
              & (ex["status"] == "failure") & (ex["exit_date"].dt.year == year)]
    assert len(rows) == 1, f"{pattern} : {len(rows)} faillite(s) en {year}"
    return rows.iloc[0]


def test_known_cases(ex):
    _case(ex, "Silicon Valley Bank", 2023)
    frb = _case(ex, "First Republic Bank", 2023)
    assert frb["acq_cert"] == 628  # repris par JPMorgan Chase
    _case(ex, "Washington Mutual Bank", 2008)
    _case(ex, "IndyMac", 2008)


def test_panel_cert_count_matches(ex):
    last = data_fdic.load(["CERT"], start=str(ex["last_q"].max().date()))
    assert (ex["status"] == "active").sum() == last["CERT"].nunique()
