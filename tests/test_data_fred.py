"""Tests du module FRED.

Deux familles de tests :
1. Tests de logique (toujours lances) : lecture de la config, transformation de la reponse FRED.
2. Tests du cache (lances seulement si `data_fred update` a deja tourne) : les donnees
   telechargees ont le contenu attendu.
"""

import pandas as pd
import pytest

from srt_ml import data_fred

# --- 1. Logique --------------------------------------------------------------


def test_config_lists_all_expected_series():
    series = data_fred.load_series_list()
    ids = {s["id"] for s in series}
    # series centrales du projet
    for sid in ["CORALOBS", "CORALT100S", "CORALACBS", "UNRATE", "CPIAUCSL", "TXUR", "TXSTHPI"]:
        assert sid in ids
    # 51 codes (50 Etats + DC) x 2 motifs
    assert sum(s["group"] == "state_ur" for s in series) == 51
    assert sum(s["group"] == "state_sthpi" for s in series) == 51


def test_parse_observations_handles_missing_values():
    payload = {"observations": [
        {"date": "1985-01-01", "value": "0.95"},
        {"date": "1985-04-01", "value": "."},  # valeur manquante codee "." par FRED
        {"date": "1985-07-01", "value": "1.10"},
    ]}
    df = data_fred.parse_observations(payload)
    assert list(df.columns) == ["date", "value"]
    assert len(df) == 2
    assert df["value"].tolist() == [0.95, 1.10]
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


# --- 2. Cache ----------------------------------------------------------------

needs_cache = pytest.mark.skipif(not data_fred.OUT_FILE.exists(),
                                 reason="cache FRED absent : lancer data_fred update")


@needs_cache
def test_cache_has_no_duplicates():
    df = data_fred.load()
    assert not df.duplicated(["series_id", "date"]).any()


@needs_cache
def test_loss_series_start_in_1985_and_are_quarterly():
    w = data_fred.load(["CORALOBS", "CORALT100S"], wide=True)
    for sid in ["CORALOBS", "CORALT100S"]:
        s = w[sid].dropna()
        assert s.index.min() == pd.Timestamp("1985-01-01")
        assert len(s) >= 160  # 4 trimestres x 40 ans
        # trimestriel : environ 3 mois entre deux dates
        assert s.index.to_series().diff().dropna().dt.days.between(89, 92).all()


@needs_cache
def test_loss_rates_are_plausible():
    # taux de pertes en %, entre -1 % et 10 % sur 40 ans (le pic 2009-2010 est autour de 3 %)
    w = data_fred.load(["CORALOBS", "CORALT100S", "CORALACBS"], wide=True)
    assert w.min().min() > -1
    assert w.max().max() < 10


@needs_cache
def test_all_states_downloaded():
    df = data_fred.load()
    assert df.loc[df["group"] == "state_ur", "series_id"].nunique() >= 50
    assert df.loc[df["group"] == "state_sthpi", "series_id"].nunique() >= 50
