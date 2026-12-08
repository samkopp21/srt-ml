"""Brique 8d : copie ALLEGEE des donnees pour la version en ligne (Streamlit Community Cloud).

Usage :
    uv run python scripts/build_dashboard_data.py   # d'abord : les petits fichiers du dashboard
    uv run python scripts/build_deploy.py           # puis : la copie versionnee dans deploy/

Ce que fait le script :
- recopie data/dashboard/ (tous les fichiers, une dizaine de Mo au plus) dans deploy/data/dashboard/ ;
- recopie les 5 tables de calibrage du pricer (brique 6a) de data/processed/ dans deploy/data/processed/ ;
- verifie que ces fichiers ont ete construits avec les modeles de models/ (eux aussi versionnes dans Git)
  et ecrit deploy/manifest.json (date, trimestre FDIC, modele, liste et taille des fichiers).
deploy/ est versionne dans Git : apres une mise a jour locale, `git add deploy models` puis commit et push
suffisent a mettre a jour l'appli en ligne. Rien de data/raw ni du reste de data/processed n'est copie.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib.data import PRICER_FILES, REQUIRED  # noqa: E402

SRC_DASH = ROOT / "data" / "dashboard"
SRC_PROC = ROOT / "data" / "processed"
DEPLOY = ROOT / "deploy"
MAX_MB = 20                       # garde-fou : la copie en ligne doit rester legere


def main() -> int:
    missing = [f for f in REQUIRED if not (SRC_DASH / f).exists()]
    missing += [f for f in PRICER_FILES.values() if not (SRC_PROC / f).exists()]
    if missing:
        print("Fichiers manquants : " + ", ".join(missing) + ". Lancer d'abord scripts/build_dashboard_data.py "
              "(et `uv run python -m srt_ml.pricer_params build` pour le pricer).")
        return 1
    meta = json.loads((SRC_DASH / "meta.json").read_text(encoding="utf-8"))
    model = json.loads((ROOT / "models" / "lgbm_total.json").read_text(encoding="utf-8"))
    if meta.get("model", {}).get("trained_at") != model["trained_at"]:
        print("Les fichiers du dashboard ne correspondent pas aux modeles de models/ (dates d'entrainement "
              f"{meta.get('model', {}).get('trained_at')} et {model['trained_at']}). Relancer "
              "scripts/build_dashboard_data.py.")
        return 1

    out_dash, out_proc = DEPLOY / "data" / "dashboard", DEPLOY / "data" / "processed"
    for d in (out_dash, out_proc):
        if d.exists():
            shutil.rmtree(d)                       # les fichiers retires disparaissent aussi
        d.mkdir(parents=True)
    files = []
    for src, dst_dir in [*[(p, out_dash) for p in sorted(SRC_DASH.iterdir()) if p.suffix in (".parquet", ".json")],
                         *[(SRC_PROC / f, out_proc) for f in PRICER_FILES.values()]]:
        shutil.copy2(src, dst_dir / src.name)
        files.append({"path": (dst_dir / src.name).relative_to(DEPLOY).as_posix(), "bytes": src.stat().st_size})
    total = sum(f["bytes"] for f in files)
    manifest = {"built_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                "dashboard_built_at": meta.get("built_at"),
                "fdic_latest_quarter": meta.get("fdic", {}).get("latest_quarter"),
                "model_trained_at": model["trained_at"], "n_files": len(files),
                "total_mb": round(total / 1024 ** 2, 2), "files": files}
    (DEPLOY / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"deploy/ : {len(files)} fichiers, {total / 1024 ** 2:.1f} Mo (FDIC {manifest['fdic_latest_quarter']}, "
          f"modele entraine le {model['trained_at']})")
    if total > MAX_MB * 1024 ** 2:
        print(f"ATTENTION : plus de {MAX_MB} Mo, verifier ce qui est copie.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
