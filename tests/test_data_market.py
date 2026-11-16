"""Tests du module de prix de marche."""

import pandas as pd
import pytest

from srt_ml import data_market

# --- 1. Logique --------------------------------------------------------------


def test_tidy_removes_timezone_and_missing_prices():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], tz="America/New_York", name="Date")
    hist = pd.DataFrame({"Close": [50.0, None, 51.5], "Volume": [100, 200, 300]}, index=idx)
    df = data_market.tidy(hist, "KRE")
    assert list(df.columns) == ["date", "ticker", "close", "volume"]
    assert len(df) == 2                      # la ligne sans prix est retiree
    assert df["date"].dt.tz is None          # plus de fuseau horaire
    assert df["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_tidy_rejects_empty_download():
    with pytest.raises(ValueError):
        data_market.tidy(pd.DataFrame(), "KRE")


# --- 2. Cache ----------------------------------------------------------------

needs_cache = pytest.mark.skipif(not data_market.OUT_FILE.exists(),
                                 reason="cache marche absent : lancer data_market update")


@needs_cache
def test_all_tickers_and_start_dates():
    w = data_market.load(wide=True)
    assert set(data_market.TICKERS) <= set(w.columns)
    assert w["KRE"].first_valid_index() <= pd.Timestamp("2006-07-01")  # KRE lance le 19/06/2006
    assert w["SPY"].first_valid_index() <= pd.Timestamp("1993-02-28")
    assert w["HYG"].first_valid_index() <= pd.Timestamp("2007-05-31")


@needs_cache
def test_prices_positive_and_daily_moves_plausible():
    df = data_market.load()
    assert (df["close"] > 0).all()
    assert not df.duplicated(["date", "ticker"]).any()
    rets = df.sort_values("date").groupby("ticker")["close"].pct_change().dropna()
    # aucune variation journaliere au-dela de +/- 40 % (le pire jour de KRE est vers -15 % / +20 %)
    assert rets.abs().max() < 0.40


@needs_cache
def test_regional_banks_crashed_in_march_2023():
    # crise SVB : KRE a perdu environ 30 % entre fin fevrier et mi-mars 2023
    w = data_market.load(["KRE"], wide=True)["KRE"]
    drop = w.asof(pd.Timestamp("2023-03-24")) / w.asof(pd.Timestamp("2023-02-28")) - 1
    assert drop < -0.20
