"""Chemins et parametres communs a tous les modules."""

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
load_dotenv(ROOT / ".env")

# Premier trimestre du panel (FRED et FDIC remontent tous deux a 1985 T1)
START_DATE = "1985-01-01"
