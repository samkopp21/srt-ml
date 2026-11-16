"""Telechargement des series FRED (brique 2, etape 1).

Usage, depuis le dossier du projet :
    uv run python -m srt_ml.data_fred update      # telecharge / met a jour toutes les series
    uv run python -m srt_ml.data_fred summary     # resume du cache sans rien telecharger

Ce que fait le module :
1. Lit la liste des series dans config/fred_series.yaml (groupes + series par Etat).
2. Telecharge chaque serie via l'API officielle FRED (cle dans .env : FRED_API_KEY).
3. Ecrit tout dans une seule table "longue" : data/raw/fred/fred_long.parquet
   colonnes : series_id, group, date, value.
4. Ecrit un journal data/raw/fred/manifest.json : date du telechargement, series OK,
   series absentes (optionnelles), series en erreur.

Pourquoi tout retelecharger a chaque update : les series FRED sont petites (quelques
centaines de points) et la Fed les revise. Retelecharger tout prend 1 a 2 minutes et
garantit d'avoir la derniere version.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml

from srt_ml.config import DATA_RAW, ROOT

CONFIG_FILE = ROOT / "config" / "fred_series.yaml"
OUT_DIR = DATA_RAW / "fred"
OUT_FILE = OUT_DIR / "fred_long.parquet"
MANIFEST_FILE = OUT_DIR / "manifest.json"

API_URL = "https://api.stlouisfed.org/fred/series/observations"
PAUSE_SECONDS = 0.6  # FRED autorise 120 requetes par minute : on reste a ~100
TIMEOUT = 30
MAX_TRIES = 3


# ---------------------------------------------------------------------------
# Lecture de la configuration
# ---------------------------------------------------------------------------
def load_series_list(config_file: Path = CONFIG_FILE) -> list[dict]:
    """Retourne la liste des series a telecharger : [{id, group, label, optional}, ...]."""
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    series = []
    for group, content in cfg.get("groups", {}).items():
        optional = bool(content.get("optional", False))
        for sid, label in content.items():
            if sid == "optional":
                continue
            series.append({"id": sid, "group": group, "label": label, "optional": optional})
    states = cfg.get("states", {})
    for pattern, label in states.get("patterns", {}).items():
        group = "state_" + pattern.replace("{ST}", "").lower()  # state_ur, state_sthpi
        for st in states.get("codes", []):
            series.append({"id": pattern.replace("{ST}", st), "group": group,
                           "label": f"{label} ({st})", "optional": False})
    # pas de doublons d'identifiants
    ids = [s["id"] for s in series]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"Series en double dans {config_file.name} : {sorted(dup)}")
    return series


# ---------------------------------------------------------------------------
# Telechargement
# ---------------------------------------------------------------------------
class SeriesNotFound(Exception):
    """La serie n'existe pas sur FRED (erreur 400 'series does not exist')."""


def parse_observations(payload: dict) -> pd.DataFrame:
    """Transforme la reponse JSON de FRED en table (date, value).

    FRED code les valeurs manquantes par '.', on les convertit en NaN puis on les retire.
    """
    obs = payload.get("observations", [])
    df = pd.DataFrame(obs, columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"]).reset_index(drop=True)


def fetch_series(series_id: str, api_key: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Telecharge une serie FRED complete. Reessaie 3 fois en cas d'erreur reseau."""
    http = session or requests
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    last_error: Exception | None = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = http.get(API_URL, params=params, timeout=TIMEOUT)
            if r.status_code == 400 and "does not exist" in r.text:
                raise SeriesNotFound(series_id)
            if r.status_code == 429:  # trop de requetes : on attend plus longtemps
                time.sleep(20)
                raise requests.HTTPError("429 Too Many Requests")
            r.raise_for_status()
            return parse_observations(r.json())
        except SeriesNotFound:
            raise
        except Exception as e:  # noqa: BLE001
            last_error = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"{series_id}: echec apres {MAX_TRIES} essais ({last_error})")


def update(verbose: bool = True) -> dict:
    """Telecharge toutes les series de la configuration et ecrit le cache.

    Retourne le manifest (resume de ce qui a ete fait).
    """
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    if len(api_key) != 32:
        raise SystemExit("FRED_API_KEY manquante ou invalide : verifier le fichier .env")

    series = load_series_list()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, ok, absent, errors = [], [], [], {}
    session = requests.Session()
    t0 = time.time()

    for i, s in enumerate(series, start=1):
        try:
            df = fetch_series(s["id"], api_key, session)
            df.insert(0, "group", s["group"])
            df.insert(0, "series_id", s["id"])
            frames.append(df)
            ok.append(s["id"])
            status = f"OK  {len(df):5d} obs  {df['date'].min():%Y-%m} -> {df['date'].max():%Y-%m}"
        except SeriesNotFound:
            if s["optional"]:
                absent.append(s["id"])
                status = "absente (optionnelle)"
            else:
                errors[s["id"]] = "serie inexistante sur FRED"
                status = "ERREUR serie inexistante"
        except Exception as e:  # noqa: BLE001
            errors[s["id"]] = str(e)[:200]
            status = f"ERREUR {str(e)[:80]}"
        if verbose:
            print(f"[{i:3d}/{len(series)}] {s['id']:12s} {status}")
        time.sleep(PAUSE_SECONDS)

    if not frames:
        raise SystemExit("Aucune serie telechargee : verifier la connexion et la cle FRED.")

    long = pd.concat(frames, ignore_index=True).sort_values(["series_id", "date"])
    long.to_parquet(OUT_FILE, index=False)

    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_series_requested": len(series),
        "n_series_ok": len(ok),
        "n_rows": int(len(long)),
        "absent_optional": absent,
        "errors": errors,
        "duration_seconds": round(time.time() - t0, 1),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if verbose:
        print_summary(long, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Lecture du cache (utilise par les briques suivantes)
# ---------------------------------------------------------------------------
def load(series_ids: list[str] | None = None, wide: bool = False) -> pd.DataFrame:
    """Lit le cache FRED.

    - load() : table longue complete (series_id, group, date, value)
    - load(["CORALOBS", "CORALT100S"], wide=True) : une colonne par serie, index = date
    """
    if not OUT_FILE.exists():
        raise FileNotFoundError("Cache FRED absent : lancer `uv run python -m srt_ml.data_fred update`")
    df = pd.read_parquet(OUT_FILE)
    if series_ids is not None:
        df = df[df["series_id"].isin(series_ids)]
    if wide:
        return df.pivot(index="date", columns="series_id", values="value").sort_index()
    return df


def print_summary(long: pd.DataFrame | None = None, manifest: dict | None = None) -> None:
    """Affiche un resume lisible du cache."""
    if long is None:
        long = load()
    if manifest is None and MANIFEST_FILE.exists():
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    print("\n" + "=" * 70)
    print("RESUME FRED")
    print("=" * 70)
    by_group = long.groupby("group").agg(
        series=("series_id", "nunique"),
        debut=("date", "min"),
        fin=("date", "max"),
    )
    print(by_group.to_string())
    if manifest:
        print(f"\nMise a jour : {manifest['updated_at']} ({manifest['duration_seconds']} s)")
        print(f"Series OK : {manifest['n_series_ok']}/{manifest['n_series_requested']}, "
              f"lignes : {manifest['n_rows']}")
        if manifest["absent_optional"]:
            print(f"Optionnelles absentes : {manifest['absent_optional']}")
        if manifest["errors"]:
            print(f"ERREURS : {manifest['errors']}")
        else:
            print("Aucune erreur.")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "update"
    if cmd == "update":
        update()
    elif cmd == "summary":
        print_summary()
    else:
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser update ou summary)")


if __name__ == "__main__":
    main(sys.argv)
