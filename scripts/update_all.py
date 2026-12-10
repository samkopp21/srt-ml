"""Mise a jour complete des donnees, sans le dashboard (memes etapes que le bouton « Update data »).

Usage :
    uv run python scripts/update_all.py

Lance dans l'ordre les etapes de app/lib/update.py (FRED, FDIC trimestres manquants, prix de marche,
brique 3, reentrainement de production, parametres du pricer, fichiers du dashboard, copie en ligne
deploy/) et affiche le temps de chaque etape. S'arrete a la premiere erreur (code de sortie 1).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from lib import update  # noqa: E402


def main() -> int:
    if not update.fred_key_ok():
        print(update.FRED_KEY_HELP.replace("**", ""))
        return 1
    t0 = time.time()
    for i, (label, args) in enumerate(update.STEPS, 1):
        print(f"[{i}/{len(update.STEPS)}] {label} ...", flush=True)
        r = update.run_step(label, args)
        print(f"    {'OK' if r.ok else 'ERREUR'} en {r.seconds:.0f} s")
        if not r.ok:
            print(r.output)
            return 1
        print("    " + r.output.strip().splitlines()[-1][:160])
    print(f"Mise a jour terminee en {time.time() - t0:.0f} s ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
