"""Tests de la table des pertes trimestrielles par type (brique 3c).

Necessitent data/processed/nco_quarterly.parquet (`uv run python -m srt_ml.nco build`)."""

import pandas as pd
import pytest

from srt_ml import nco

pytestmark = pytest.mark.skipif(not nco.OUT_FILE.exists(),
                                reason="nco_quarterly.parquet absent : lancer srt_ml.nco build")


@pytest.fixture(scope="module")
def t() -> pd.DataFrame:
    return nco.load()


def test_columns_and_one_row_per_bank_quarter(t):
    assert list(t.columns) == nco.COLUMNS
    assert not t.duplicated(["CERT", "REPDTE"]).any()


def test_families_add_up_to_total(t):
    cols = ["nco_re", "nco_ci", "nco_con", "nco_other", "nco_total"]
    full = t.dropna(subset=cols)
    assert len(full) > 1_000_000
    gap = (full["nco_re"] + full["nco_ci"] + full["nco_con"] + full["nco_other"] - full["nco_total"]).abs()
    assert (gap <= 1).all()


def test_loans_add_up_to_total(t):
    cols = ["loans_re", "loans_ci", "loans_con", "loans_other", "loans_total"]
    full = t.dropna(subset=cols)
    gap = (full["loans_re"] + full["loans_ci"] + full["loans_con"] + full["loans_other"]
           - full["loans_total"]).abs()
    assert (gap <= 1).all()


def test_agreement_with_fdic_quarterly_fields():
    # Hors 1985 T2-T3 (cumuls faux cote FDIC, voir YTD_UNRELIABLE_QUARTERS)
    agree = nco.agreement()
    for col, v in agree.items():
        assert v["n_compared"] > 1_000_000, col
        assert v["agreement"] > 0.99, f"{col} ({v['fdic_field']}) : accord {v['agreement']:.2%}"


def test_jpmorgan_2023q1(t):
    row = t[(t["CERT"] == 628) & (t["REPDTE"] == pd.Timestamp("2023-03-31"))]
    assert len(row) == 1
    assert row["nco_total"].iloc[0] == 1_102_000


def test_thrifts_before_1990_missing_not_zero(t):
    cls = nco.load_panel()[["CERT", "REPDTE", "BKCLASS"]]
    m = t.merge(cls, on=["CERT", "REPDTE"])
    sel = m["BKCLASS"].isin(["SB", "SL"]) & (m["REPDTE"].dt.year < 1990)
    assert sel.sum() > 10_000
    loss_cols = [c for c in nco.COLUMNS if c.startswith("nco_")]
    assert m.loc[sel, loss_cols].isna().all().all()


def test_negative_losses_kept(t):
    assert (t["nco_total"] < 0).mean() > 0.05  # recuperations nettes conservees


def test_flags_are_boolean_and_plausible(t):
    for c in ["derived", "prev_missing", "merger_quarter"]:
        assert t[c].dtype == bool
    assert t["merger_quarter"].sum() > 10_000
    assert t["prev_missing"].mean() < 0.01
    # un T1 n'a jamais besoin du trimestre precedent
    assert not t.loc[t["REPDTE"].dt.month == 3, "prev_missing"].any()
