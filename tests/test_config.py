"""Test minimal : l'environnement est en place."""

import os

import pytest

from srt_ml import config


def test_paths_exist():
    assert config.DATA_RAW.exists()
    assert config.DATA_PROCESSED.exists()


def test_fred_key_loaded():
    key = os.environ.get("FRED_API_KEY", "")
    if not (config.ROOT / ".env").exists():
        pytest.skip("no .env file: the FRED key is only needed to update the data (see .env.example)")
    assert len(key) == 32, "FRED_API_KEY manquante ou invalide dans .env"
