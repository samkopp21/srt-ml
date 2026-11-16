"""Tests du module FDIC.

1. Tests de logique (toujours lances) : trimestres, noms de fichiers, nettoyage des types.
2. Tests du cache (seulement si `data_fdic update` a tourne) : contenu du panel.
"""

import pandas as pd
import pytest

from srt_ml import data_fdic

# --- 1. Logique --------------------------------------------------------------


def test_quarter_ends_and_labels():
    qs = data_fdic.quarter_ends("1985-03-31", "1985-12-31")
    assert [data_fdic.quarter_label(q) for q in qs] == ["1985Q1", "1985Q2", "1985Q3", "1985Q4"]
    assert qs[-1] == pd.Timestamp("1985-12-31")
    # l'aller-retour label <-> date est exact
    for q in data_fdic.quarter_ends("1985-03-31", "2026-06-30"):
        assert data_fdic.label_to_date(data_fdic.quarter_label(q)) == q


def test_clean_financials_types():
    raw = pd.DataFrame([
        {"ID": "628_20230331", "CERT": 628, "REPDTE": "20230331", "NAME": "JPMORGAN", "STALP": "OH",
         "BKCLASS": "N", "ASSET": "3000000", "NTLNLSQ": 1102000, "NTLNLSQR": 0.39},
    ])
    df = data_fdic.clean_financials(raw)
    assert "ID" not in df.columns
    assert df.loc[0, "REPDTE"] == pd.Timestamp("2023-03-31")
    assert df.loc[0, "ASSET"] == 3_000_000
    assert df.loc[0, "STALP"] == "OH"


# --- 2. Cache ----------------------------------------------------------------

needs_cache = pytest.mark.skipif(not data_fdic.MANIFEST_FILE.exists(),
                                 reason="cache FDIC absent : lancer data_fdic update")


@needs_cache
def test_all_quarters_present_since_1985():
    s = data_fdic.banks_per_quarter()
    expected = data_fdic.quarter_ends("1985-03-31", f"{s.index.max():%Y-%m-%d}")
    assert list(s.index) == expected


@needs_cache
def test_bank_counts_are_plausible():
    s = data_fdic.banks_per_quarter()
    assert s.iloc[0] > 15_000          # ~18 000 banques en 1985
    assert 3_500 < s.iloc[-1] < 5_500  # ~4 500 aujourd'hui
    assert s.pct_change().dropna().min() > -0.10  # jamais -10 % d'un trimestre a l'autre


@needs_cache
def test_no_duplicate_bank_quarter():
    df = data_fdic.load(["CERT", "REPDTE"])
    assert not df.duplicated(["CERT", "REPDTE"]).any()


@needs_cache
def test_jpmorgan_q1_2023_reference_value():
    df = data_fdic.load(["NTLNLSQ", "NTLNLS"], start="2023-03-31", end="2023-03-31")
    jpm = df[df["CERT"] == 628].iloc[0]
    assert jpm["NTLNLSQ"] == 1_102_000  # valeur vue au test de faisabilite du 12/11
    assert jpm["NTLNLS"] == jpm["NTLNLSQ"]  # au T1, cumul annuel = trimestre


@needs_cache
def test_quarterly_equals_ytd_difference():
    # NTLNLSQ (trimestre) = NTLNLS (cumul) - NTLNLS du trimestre precedent, hors T1
    df = data_fdic.load(["NTLNLS", "NTLNLSQ"], start="2019-03-31", end="2019-12-31")
    df = df.sort_values(["CERT", "REPDTE"])
    df["ytd_diff"] = df.groupby("CERT")["NTLNLS"].diff()
    sub = df[(df["REPDTE"].dt.month != 3) & df["ytd_diff"].notna()]
    share_ok = ((sub["NTLNLSQ"] - sub["ytd_diff"]).abs() <= 1).mean()
    assert share_ok > 0.99


@needs_cache
def test_annex_tables_downloaded():
    for name in ["institutions", "failures", "history"]:
        assert len(data_fdic.load_annex(name)) > 0
