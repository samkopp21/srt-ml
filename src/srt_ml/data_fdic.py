"""Telechargement du panel FDIC banque x trimestre (brique 2, etape 2).

Usage, depuis le dossier du projet :
    uv run python -m srt_ml.data_fdic update        # trimestres manquants + 2 derniers + tables annexes
    uv run python -m srt_ml.data_fdic update --full # tout retelecharger (rarement utile)
    uv run python -m srt_ml.data_fdic summary       # resume du cache + graphique, sans telecharger

Ce que fait le module :
1. Trouve le dernier trimestre publie par la FDIC.
2. Telecharge /financials trimestre par trimestre (1985 T1 -> dernier), un fichier Parquet
   par trimestre dans data/raw/fdic/financials/ (ex. 2008Q4.parquet). Pagination par
   paquets de 10 000 banques.
3. Mise a jour : ne telecharge que les trimestres absents, plus les 2 derniers presents
   (les banques corrigent leurs declarations dans le mois qui suit).
4. Telecharge trois tables annexes, utiles a la brique 3 : institutions (Etat, type),
   failures (faillites), history (fusions et autres evenements de structure).
5. Verifie que la FDIC a bien renvoye tous les champs demandes (elle ignore en silence les
   champs inconnus) et note tout dans data/raw/fdic/manifest.json.

Conventions FDIC (verifiees le 12/11/2026) : montants en milliers de dollars ; NTLNLS = pertes
nettes cumulees depuis le 1er janvier, NTLNLSQ = pertes du trimestre seul ; suffixe R / QR =
ratio annualise en %.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from srt_ml.config import DATA_RAW

API = "https://api.fdic.gov/banks"
OUT_DIR = DATA_RAW / "fdic"
FIN_DIR = OUT_DIR / "financials"
MANIFEST_FILE = OUT_DIR / "manifest.json"
FIRST_QUARTER = "1985-03-31"
PAGE_SIZE = 10_000
PAUSE_SECONDS = 0.5
TIMEOUT = 120
MAX_TRIES = 4
N_REFRESH_LAST = 2  # trimestres recents retelecharges a chaque update

# Champs valides par le test du 12/11/2026 (tous renvoyes par l'API).
FIN_FIELDS = [
    # identifiants
    "CERT", "REPDTE", "NAME", "STALP", "BKCLASS", "ACTIVE",
    # taille, bilan, resultat
    "ASSET", "DEP", "EQ", "EQV", "NETINC", "NETINCQ",
    # prets : total et composition (milliers de $)
    "LNLSNET", "LNLSGR", "LNLS", "LNRE", "LNRERES", "LNRENRES", "LNRECONS",
    "LNREMULT", "LNRELOC", "LNREAG", "LNCI", "LNCON", "LNCRCD", "LNAUTO", "LNAG",
    # pertes nettes : total (YTD, trimestre, ratios)
    "NTLNLS", "NTLNLSQ", "NTLNLSR", "NTLNLSQR",
    # pertes nettes par type de pret
    "NTRE", "NTREQ", "NTRERES", "NTRENRES", "NTRECONS", "NTREMULT", "NTREAG",
    "NTCI", "NTCIQ", "NTCON", "NTCONQ", "NTCRCD", "NTAUTO", "NTAG",
    # qualite des actifs, provisions
    "NCLNLS", "NCLNLSR", "NALNLS", "P9LNLS", "LNATRES", "ELNATR", "ELNATQ",
    # capital
    "RBC1AAJ", "RBC1RWAJ", "RBCRWAJ", "RBCT1CER", "RBCT1J", "RBCT2", "RWAJ",
]
TEXT_FIELDS = {"REPDTE", "NAME", "STALP", "BKCLASS"}


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def quarter_ends(start: str, end: str) -> list[pd.Timestamp]:
    """Liste des fins de trimestre entre deux dates incluses (31/03, 30/06, 30/09, 31/12)."""
    return list(pd.date_range(start, end, freq="QE"))


def quarter_label(d: pd.Timestamp) -> str:
    """2008-12-31 -> '2008Q4' (nom du fichier)."""
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def get_json(session: requests.Session, endpoint: str, params: dict) -> dict:
    """GET sur l'API FDIC avec 4 essais et attente croissante."""
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            r = session.get(f"{API}/{endpoint}", params=params, timeout=TIMEOUT)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * attempt)
    raise RuntimeError(f"/{endpoint} {params.get('filters', '')}: echec apres {MAX_TRIES} essais ({last})")


def rows_from(payload: dict) -> list[dict]:
    """La FDIC renvoie {'meta': {'total': n}, 'data': [{'data': {...}}, ...]}."""
    return [d["data"] for d in payload.get("data", [])]


def fetch_all(session: requests.Session, endpoint: str, params: dict) -> pd.DataFrame:
    """Recupere toutes les pages d'une requete (paquets de 10 000 lignes)."""
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        p = dict(params, limit=PAGE_SIZE, offset=offset)
        payload = get_json(session, endpoint, p)
        total = int(payload.get("meta", {}).get("total", 0))
        page = rows_from(payload)
        rows.extend(page)
        if not page:
            break
        offset += len(page)
        time.sleep(PAUSE_SECONDS)
    df = pd.DataFrame(rows)
    if total is not None and len(df) != total:
        raise RuntimeError(f"/{endpoint}: {len(df)} lignes recues pour {total} annoncees")
    return df


def clean_financials(df: pd.DataFrame) -> pd.DataFrame:
    """Types propres : date pour REPDTE, nombres pour tout le reste sauf le texte."""
    df = df.drop(columns=["ID"], errors="ignore").copy()
    df["REPDTE"] = pd.to_datetime(df["REPDTE"].astype(str), format="%Y%m%d")
    df["CERT"] = pd.to_numeric(df["CERT"], errors="coerce").astype("Int64")
    for c in df.columns:
        if c not in TEXT_FIELDS and c not in {"REPDTE", "CERT"}:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("CERT").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Telechargements
# ---------------------------------------------------------------------------
def latest_quarter(session: requests.Session) -> pd.Timestamp:
    """Dernier trimestre publie par la FDIC."""
    payload = get_json(session, "financials",
                       {"fields": "REPDTE", "sort_by": "REPDTE", "sort_order": "DESC", "limit": 1})
    return pd.to_datetime(str(rows_from(payload)[0]["REPDTE"]), format="%Y%m%d")


def download_quarter(session: requests.Session, q: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Telecharge un trimestre complet. Retourne la table et la liste des champs jamais recus."""
    df = fetch_all(session, "financials", {
        "filters": f"REPDTE:{q:%Y%m%d}",
        "fields": ",".join(FIN_FIELDS),
        "sort_by": "CERT",
        "sort_order": "ASC",
    })
    missing = [f for f in FIN_FIELDS if f not in df.columns]
    return clean_financials(df), missing


def download_annex(session: requests.Session, verbose: bool = True) -> dict:
    """Tables annexes : institutions, faillites, historique des evenements (fusions...)."""
    out = {}
    specs = {
        "institutions": {},                                  # toutes les banques, actives ou non
        "failures": {},                                      # toutes les faillites depuis 1934
        "history": {"filters": "EFFDATE:[1984-01-01 TO *]"},  # evenements depuis 1984
    }
    for name, params in specs.items():
        try:
            df = fetch_all(session, name, params)
            df.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
            out[name] = {"rows": int(len(df)), "columns": int(df.shape[1])}
            msg = f"OK  {len(df):7d} lignes, {df.shape[1]} colonnes"
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": str(e)[:200]}
            msg = f"ERREUR {str(e)[:100]}"
        if verbose:
            print(f"   {name:13s} {msg}")
    return out


def update(full: bool = False, verbose: bool = True) -> dict:
    FIN_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    t0 = time.time()

    last = latest_quarter(session)
    wanted = quarter_ends(FIRST_QUARTER, f"{last:%Y-%m-%d}")
    present = sorted(label_to_date(p.stem) for p in FIN_DIR.glob("*.parquet"))
    if full:
        todo = wanted
    else:
        todo = [q for q in wanted if q not in present] + present[-N_REFRESH_LAST:]
        todo = sorted(set(todo))
    if verbose:
        print(f"Dernier trimestre FDIC : {quarter_label(last)} ; deja en cache : {len(present)} ; "
              f"a telecharger : {len(todo)}")

    done, missing_fields, errors = {}, {}, {}
    for i, q in enumerate(todo, start=1):
        label = quarter_label(q)
        try:
            df, missing = download_quarter(session, q)
            tmp = FIN_DIR / f"{label}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            tmp.replace(FIN_DIR / f"{label}.parquet")  # ecriture atomique : jamais de fichier a moitie ecrit
            done[label] = int(len(df))
            if missing:
                missing_fields[label] = missing
            status = f"OK  {len(df):6d} banques" + (f"  champs absents: {missing}" if missing else "")
        except Exception as e:  # noqa: BLE001
            errors[label] = str(e)[:200]
            status = f"ERREUR {str(e)[:100]}"
        if verbose:
            print(f"[{i:3d}/{len(todo)}] {label}  {status}")

    if verbose:
        print("Tables annexes :")
    annex = download_annex(session, verbose)

    old = json.loads(MANIFEST_FILE.read_text(encoding="utf-8")) if MANIFEST_FILE.exists() else {}
    rows_by_quarter = dict(old.get("rows_by_quarter", {}))
    rows_by_quarter.update(done)
    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "latest_quarter": quarter_label(last),
        "n_quarters_cached": len(list(FIN_DIR.glob("*.parquet"))),
        "downloaded_this_run": done,
        "rows_by_quarter": dict(sorted(rows_by_quarter.items())),
        "missing_fields": missing_fields,
        "errors": errors,
        "annex": annex,
        "duration_seconds": round(time.time() - t0, 1),
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if verbose:
        print_summary(manifest)
    return manifest


# ---------------------------------------------------------------------------
# Lecture du cache
# ---------------------------------------------------------------------------
def load(columns: list[str] | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Lit le panel en cache (une ligne par banque et par trimestre).

    load(["CERT", "REPDTE", "ASSET", "NTLNLSQ"], start="2000-01-01") pour ne lire qu'une partie.
    """
    files = sorted(FIN_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError("Cache FDIC absent : lancer `uv run python -m srt_ml.data_fdic update`")
    if start or end:
        lo = pd.Timestamp(start) if start else pd.Timestamp.min
        hi = pd.Timestamp(end) if end else pd.Timestamp.max
        files = [f for f in files if lo <= label_to_date(f.stem) <= hi]
    cols = None if columns is None else sorted(set(columns) | {"CERT", "REPDTE"})
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def load_annex(name: str) -> pd.DataFrame:
    """'institutions', 'failures' ou 'history'."""
    return pd.read_parquet(OUT_DIR / f"{name}.parquet")


def label_to_date(label: str) -> pd.Timestamp:
    """'2008Q4' -> 2008-12-31 (inverse de quarter_label)."""
    year, q = int(label[:4]), int(label[-1])
    return pd.Timestamp(year=year, month=3 * q, day=1) + pd.offsets.MonthEnd(0)


def banks_per_quarter() -> pd.Series:
    """Nombre de banques par trimestre, lu depuis le manifest (rapide)."""
    m = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    s = pd.Series(m["rows_by_quarter"])
    s.index = [label_to_date(k) for k in s.index]
    return s.sort_index()


def print_summary(manifest: dict | None = None) -> None:
    if manifest is None:
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    s = banks_per_quarter()
    print("\n" + "=" * 70)
    print("RESUME FDIC")
    print("=" * 70)
    print(f"Mise a jour : {manifest['updated_at']} ({manifest['duration_seconds']} s)")
    print(f"Trimestres en cache : {manifest['n_quarters_cached']} "
          f"({quarter_label(s.index.min())} -> {quarter_label(s.index.max())})")
    print(f"Lignes au total : {int(s.sum()):,}".replace(",", " "))
    print("Banques par trimestre (extraits) :")
    for d in [s.index.min(), pd.Timestamp("1992-12-31"), pd.Timestamp("2001-12-31"),
              pd.Timestamp("2008-12-31"), pd.Timestamp("2019-12-31"), s.index.max()]:
        if d in s.index:
            print(f"   {quarter_label(d)} : {int(s[d]):6d}")
    drops = s.pct_change()
    worst = drops.nsmallest(3)
    print("Plus fortes baisses d'un trimestre a l'autre (doivent rester faibles, < 5 %) :")
    for d, v in worst.items():
        print(f"   {quarter_label(d)} : {v:+.1%}")
    print(f"Champs absents : {manifest['missing_fields'] or 'aucun'}")
    print(f"Erreurs : {manifest['errors'] or 'aucune'}")
    print(f"Tables annexes : {manifest['annex']}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        s.plot(ax=ax)
        ax.set_title("Nombre de banques declarant a la FDIC, par trimestre")
        ax.set_ylabel("banques")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        png = OUT_DIR / "banks_per_quarter.png"
        fig.savefig(png, dpi=120)
        print(f"Graphique : {png}")
    except Exception as e:  # noqa: BLE001
        print(f"(graphique non produit : {e})")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "update"
    if cmd == "update":
        update(full="--full" in argv)
    elif cmd == "summary":
        print_summary()
    else:
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser update ou summary)")


if __name__ == "__main__":
    main(sys.argv)
