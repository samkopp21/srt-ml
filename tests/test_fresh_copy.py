"""Rendu (10/12) : une copie vierge du depot (git clone, sans .env ni data/) doit marcher sans cle.

- les modeles et la copie deploy/ ne sont jamais convertis en CRLF par Git pour Windows (LightGBM ne
  lit plus un modele converti : « Model format error ») ;
- sans cle FRED, le bouton Update data / scripts/update_all.py expliquent comment en obtenir une ;
- une copie locale allegee n'est pas « hebergee » : le bouton reste disponible ;
- sans back-tests locaux, le constructeur du dashboard reprend les fichiers figes de deploy/.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data, update  # noqa: E402

GIT = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]


def _builder():
    spec = importlib.util.spec_from_file_location("build_dashboard_data", ROOT / "scripts" / "build_dashboard_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_and_deploy_files_are_never_converted_by_git():
    files = ["models/lgbm_total.txt", "models/hybrid.json", "deploy/manifest.json"]
    try:
        out = subprocess.run([*GIT, "check-attr", "text", "--", *files], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git indisponible")
    assert all(line.endswith("text: unset") for line in out.stdout.strip().splitlines()), out.stdout


def test_fred_key_help_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(update, "ROOT", tmp_path)              # pas de .env
    assert not update.fred_key_ok()
    (tmp_path / ".env").write_text("FRED_API_KEY=your_32_character_key_here\n", encoding="utf-8")
    assert not update.fred_key_ok()                            # .env.example recopie tel quel
    (tmp_path / ".env").write_text("FRED_API_KEY=" + "a" * 32 + "\n", encoding="utf-8")
    assert update.fred_key_ok()
    for word in (update.FRED_KEY_URL, ".env.example", "FRED_API_KEY=", "free"):
        assert word in update.FRED_KEY_HELP


def test_local_light_copy_is_not_hosted(monkeypatch):
    monkeypatch.delenv(data.ONLINE_ENV, raising=False)
    assert not data.is_hosted()
    monkeypatch.setenv(data.ONLINE_ENV, "1")
    assert data.is_hosted() and data.is_online()


def test_builder_takes_frozen_backtests_from_deploy(monkeypatch, tmp_path):
    b = _builder()
    monkeypatch.setattr(b, "OUT", tmp_path)
    names = ("performance_roc.parquet", "performance_alerts.parquet")

    def missing():
        raise FileNotFoundError("bank_forecasts.parquet absent")

    b._backtest(missing, names)
    for n in names:
        assert pd.read_parquet(tmp_path / n).equals(pd.read_parquet(ROOT / "deploy" / "data" / "dashboard" / n))
    b._backtest(lambda: {"x.parquet": pd.DataFrame({"a": [1]})}, ("x.parquet",))    # cas normal : ecrit
    assert (tmp_path / "x.parquet").exists()
    with pytest.raises(FileNotFoundError, match="deploy"):
        b._backtest(missing, ("absent_partout.parquet",))
