"""Tests sans donnees completes (copie vierge du depot : git clone, sans data/raw ni data/processed).

Les tests qui lisent les donnees completes (telechargements FDIC / FRED, panel, back-tests) portent la
marque `full_data` (ou une condition skipif sur un fichier de donnees) : dans une copie vierge, ils sont
SAUTES avec un message unique au lieu d'echouer. Les tests du code, de deploy/ et de models/ tournent
toujours. Dans le vrai dossier du projet (donnees presentes), rien ne change.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = ((ROOT / "data" / "raw" / "fdic" / "manifest.json").exists()
             and (ROOT / "data" / "processed" / "panel.parquet").exists())
SKIP_REASON = ("full data not available, run the update first "
               "(Update data button or `uv run python scripts/update_all.py`, needs a free FRED key)")


def pytest_configure(config):
    config.addinivalue_line("markers", "full_data: reads the full local data (data/raw, data/processed)")


def _skipped_for_missing_files(item) -> bool:
    """An existing skipif marker whose condition is already True (all of them test that a data file exists)."""
    return any(m.args and isinstance(m.args[0], bool) and m.args[0] for m in item.iter_markers("skipif"))


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if not FULL_DATA and (item.get_closest_marker("full_data") or _skipped_for_missing_files(item)):
        pytest.skip(SKIP_REASON)
