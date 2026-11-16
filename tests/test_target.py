"""Tests de la table des cibles (brique 3d).

Necessitent data/processed/targets.parquet (`uv run python -m srt_ml.target build`)."""

import numpy as np
import pandas as pd
import pytest

from srt_ml import data_fdic, target

pytestmark = pytest.mark.skipif(not target.OUT_FILE.exists(),
                                reason="targets.parquet absent : lancer srt_ml.target build")


@pytest.fixture(scope="module")
def t() -> pd.DataFrame:
    return target.load()


@pytest.fixture(scope="module")
def nco() -> pd.DataFrame:
    return pd.read_parquet(target.NCO_FILE, columns=["CERT", "REPDTE", "nco_total", "loans_total"])


@pytest.fixture(scope="module")
def svb_cert() -> int:
    ex = pd.read_parquet(target.EXITS_FILE, columns=["CERT", "NAME", "status"])
    hit = ex[ex["NAME"].str.upper() == "SILICON VALLEY BANK"]
    assert len(hit) == 1
    return int(hit["CERT"].iloc[0])


def row(t: pd.DataFrame, cert: int, date: str) -> pd.Series:
    r = t[(t["CERT"] == cert) & (t["REPDTE"] == pd.Timestamp(date))]
    assert len(r) == 1
    return r.iloc[0]


def test_one_row_per_bank_quarter(t):
    assert not t.duplicated(["CERT", "REPDTE"]).any()
    assert len(t) > 1_500_000


def test_eligible_rows_have_target(t):
    el = t[t["eligible"]]
    assert len(el) > 1_000_000
    assert el["target_total"].notna().all()
    assert (el["eval_n_future"] >= target.MIN_FUTURE_QUARTERS).all()
    assert el["exclusion_reason"].isna().all()
    assert t.loc[~t["eligible"], "exclusion_reason"].isin(target.EXCLUSION_ORDER).all()


def test_jpmorgan_2022q4_recomputed(t, nco):
    j = nco[nco["CERT"] == 628].set_index("REPDTE")
    losses = j.loc[pd.Timestamp("2023-03-31"):pd.Timestamp("2023-12-31"), "nco_total"]
    loans = j.loc[pd.Timestamp("2022-12-31"):pd.Timestamp("2023-12-31"), "loans_total"]
    assert len(losses) == 4 and len(loans) == 5
    expected = losses.sum() / loans.mean() * 100
    r = row(t, 628, "2022-12-31")
    assert r["eval_n_future"] == 4
    assert abs(r["target_total"] - expected) < 1e-9
    assert abs(r["target_avg_loans"] - loans.mean()) < 1e-6


def test_annualisation_with_two_future_quarters(t, nco):
    cand = t[(t["eval_n_future"] == 2) & t["eligible"]].iloc[0]
    b = nco[nco["CERT"] == cand["CERT"]].set_index("REPDTE").sort_index()
    pos = b.index.get_loc(cand["REPDTE"])
    losses = b["nco_total"].iloc[pos + 1:pos + 3]
    loans = b["loans_total"].iloc[pos:pos + 3]
    expected = losses.sum() / loans.mean() * 4 / 2 * 100
    assert abs(cand["target_total"] - expected) < 1e-9


def test_silicon_valley_bank(t, svb_cert):
    q3 = row(t, svb_cert, "2022-09-30")
    assert bool(q3["eval_failure_within_4q"])
    assert q3["eval_exit_within_4q"] == "failure"
    q2 = row(t, svb_cert, "2022-06-30")
    assert q2["eval_n_future"] == 2
    assert pd.notna(q2["target_total"])


def test_no_eligible_thrift_with_pre1990_loss_quarter(t):
    # Regle : seuls les trimestres de pertes (t+1..t+n) comptent, pas t. Le premier trimestre de
    # pertes (t+1) doit donc etre >= 1990T1, c'est-a-dire t >= 1989T4.
    el = t[t["eligible"]]
    bad = el["BKCLASS"].isin(["SB", "SL"]) & (el["REPDTE"] < pd.Timestamp("1989-12-31"))
    assert not bad.any()
    # et les SB / SL du 1989T4 sont eligibles (au moins une)
    q4 = el[(el["REPDTE"] == pd.Timestamp("1989-12-31")) & el["BKCLASS"].isin(["SB", "SL"])]
    assert len(q4) > 100


def test_no_eligible_micro_bank(t, nco):
    m = t[["CERT", "REPDTE", "eligible"]].merge(nco, on=["CERT", "REPDTE"])
    factor, _ = target.cpi_factor(m["REPDTE"])
    loans_2026 = m["loans_total"] * factor
    assert (loans_2026[m["eligible"]] >= target.MICRO_BANK_MIN_LOANS_2026).all()


def test_weights_sum_to_one_per_quarter(t):
    el = t[t["eligible"]]
    s = el.groupby("REPDTE")["weight_quarter"].sum()
    assert np.allclose(s.to_numpy(), 1.0)
    assert t.loc[~t["eligible"], "weight_quarter"].isna().all()


def test_non_target_non_eval_columns(t):
    cols = [c for c in t.columns if not c.startswith(("eval_", "target_"))]
    assert cols == ["CERT", "REPDTE", "STALP", "BKCLASS", "ASSET", "size_rank", "top100", "thrift",
                    "loans_other_neg", "eligible", "exclusion_reason", "weight_quarter"]


def test_size_rank_and_top100(t):
    last = t[t["REPDTE"] == t["REPDTE"].max()]
    assert last["size_rank"].min() == 1
    assert last["top100"].sum() == 100
    assert row(t, 628, "2023-03-31")["size_rank"] == 1  # JPMorgan, plus grande banque
