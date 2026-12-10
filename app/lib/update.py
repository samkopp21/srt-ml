"""Local data update pipeline (Update data button, brique 8; also scripts/update_all.py).

Each step is a separate Python process run from the project folder, in this order:
FRED and FDIC download only what is missing, then everything that depends on them is rebuilt
(cleaning / target / features, production models, pricer parameters, dashboard files) and the
light copy for the online app (deploy/) is refreshed. No Streamlit import here, so the same
steps can be timed from the command line.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STEPS = [
    ("FRED series", ["-m", "srt_ml.data_fred", "update"]),
    ("FDIC call reports (missing quarters)", ["-m", "srt_ml.data_fdic", "update"]),
    ("Market prices", ["-m", "srt_ml.data_market", "update"]),
    ("Rebuild panel (cleaning, target, features)", ["-m", "srt_ml.panel", "build", "--all"]),
    ("Retrain production models", ["-m", "srt_ml.production", "train"]),
    ("Pricer parameters", ["-m", "srt_ml.pricer_params", "build"]),
    ("Dashboard files", [str(ROOT / "scripts" / "build_dashboard_data.py")]),
    ("Online copy (deploy/)", [str(ROOT / "scripts" / "build_deploy.py")]),
]


FRED_KEY_URL = "https://fredaccount.stlouisfed.org/apikeys"
FRED_KEY_HELP = (
    "Updating the data needs a **free FRED API key** (St. Louis Fed). Everything else in the app works "
    "without it.\n\n"
    f"1. Create a free account and a key at {FRED_KEY_URL} (32 characters, issued at once).\n"
    "2. In the project folder, copy `.env.example` to a new file named `.env`.\n"
    "3. In `.env`, replace the placeholder so that the line reads `FRED_API_KEY=<your key>`.\n"
    "4. Restart the app (`uv run python -m streamlit run app/main.py`) and click **Update data** again.\n\n"
    "The key stays on your computer: `.env` is excluded from Git."
)


def fred_key_ok() -> bool:
    """A 32-character FRED_API_KEY in .env or in the environment (same rule as srt_ml.data_fred)."""
    from dotenv import dotenv_values
    import os
    key = os.environ.get("FRED_API_KEY") or dotenv_values(ROOT / ".env").get("FRED_API_KEY") or ""
    return len(key.strip()) == 32


@dataclass
class StepResult:
    label: str
    ok: bool
    seconds: float
    output: str


def run_step(label: str, args: list[str]) -> StepResult:
    """Run one step with the current interpreter (the project's .venv); keep the end of its output."""
    t0 = time.time()
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    out = (proc.stdout[-1500:] + "\n" + proc.stderr[-2500:]).strip() or "no output"
    return StepResult(label, proc.returncode == 0, time.time() - t0, out)
