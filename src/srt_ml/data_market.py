"""Telechargement des prix de marche (brique 2, etape 3).

Usage, depuis le dossier du projet :
    uv run python -m srt_ml.data_market update     # retelecharge tout l'historique (petit)
    uv run python -m srt_ml.data_market summary    # resume du cache

Ce que fait le module :
1. Telecharge via yfinance l'historique quotidien complet de :
   - KRE : ETF des banques regionales americaines (SPDR S&P Regional Banking), depuis juin 2006
   - SPY : ETF du S&P 500, depuis 1993 (la jambe "marche" du signal KRE contre SPY)
   - HYG : ETF des obligations high yield, depuis 2007 (indicateur de stress de credit)
2. Prix ajustes (auto_adjust=True) : dividendes et divisions d'actions integres, donc la
   variation du prix = rendement total. C'est ce qu'il faut pour un backtest.
3. Ecrit une table longue data/raw/market/prices.parquet : date, ticker, close, volume,
   et un journal manifest.json.

yfinance passe par des adresses non officielles de Yahoo : ca peut casser du jour au
lendemain. Le cache protege le projet : si Yahoo ne repond plus, on garde les derniers prix.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd

from srt_ml.config import DATA_RAW

TICKERS = {
    "KRE": "SPDR S&P Regional Banking ETF (banques regionales US)",
    "SPY": "SPDR S&P 500 ETF (marche actions US)",
    "HYG": "iShares iBoxx High Yield Corporate Bond ETF (credit high yield)",
}
OUT_DIR = DATA_RAW / "market"
OUT_FILE = OUT_DIR / "prices.parquet"
MANIFEST_FILE = OUT_DIR / "manifest.json"
MAX_TRIES = 3


def tidy(history: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Transforme la sortie de yfinance (index = date avec fuseau horaire) en table propre."""
    if history is None or history.empty:
        raise ValueError(f"{ticker}: aucune donnee recue")
    df = history.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    dates = pd.to_datetime(df[date_col])
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    out = pd.DataFrame({
        "date": dates.dt.normalize(),
        "ticker": ticker,
        "close": pd.to_numeric(df["Close"], errors="coerce"),
        "volume": pd.to_numeric(df.get("Volume"), errors="coerce"),
    })
    return out.dropna(subset=["close"]).drop_duplicates(["date", "ticker"]).reset_index(drop=True)


def fetch(ticker: str) -> pd.DataFrame:
    """Historique quotidien complet d'un ticker, 3 essais."""
    import yfinance as yf

    last = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            hist = yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=True)
            return tidy(hist, ticker)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * attempt)
    raise RuntimeError(f"{ticker}: echec apres {MAX_TRIES} essais ({last})")


def update(verbose: bool = True) -> dict:
    import yfinance as yf

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, errors = [], {}
    for t in TICKERS:
        try:
            df = fetch(t)
            frames.append(df)
            if verbose:
                print(f"{t:4s} OK  {len(df):5d} jours  {df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}"
                      f"  dernier cours {df['close'].iloc[-1]:.2f}")
        except Exception as e:  # noqa: BLE001
            errors[t] = str(e)[:200]
            if verbose:
                print(f"{t:4s} ERREUR {str(e)[:100]}")
        time.sleep(1)

    if not frames:
        raise SystemExit("Aucun prix telecharge. Le cache existant (s'il y en a un) est conserve.")
    if errors and OUT_FILE.exists():
        # on ne remplace pas un ticker en cache par rien : on garde l'ancien pour ceux en erreur
        old = pd.read_parquet(OUT_FILE)
        frames.append(old[old["ticker"].isin(errors)])
    prices = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
    prices.to_parquet(OUT_FILE, index=False)

    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "tickers": {t: {"rows": int((prices["ticker"] == t).sum()),
                        "first": str(prices.loc[prices["ticker"] == t, "date"].min().date()),
                        "last": str(prices.loc[prices["ticker"] == t, "date"].max().date())}
                    for t in prices["ticker"].unique()},
        "errors": errors,
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if verbose:
        print_summary(manifest)
    return manifest


def load(tickers: list[str] | None = None, wide: bool = False) -> pd.DataFrame:
    """Lit le cache. load(["KRE", "SPY"], wide=True) : une colonne de prix par ticker."""
    if not OUT_FILE.exists():
        raise FileNotFoundError("Cache marche absent : lancer `uv run python -m srt_ml.data_market update`")
    df = pd.read_parquet(OUT_FILE)
    if tickers is not None:
        df = df[df["ticker"].isin(tickers)]
    if wide:
        return df.pivot(index="date", columns="ticker", values="close").sort_index()
    return df


def print_summary(manifest: dict | None = None) -> None:
    if manifest is None:
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    print("\n" + "=" * 70)
    print("RESUME MARCHE")
    print("=" * 70)
    print(f"Mise a jour : {manifest['updated_at']} (yfinance {manifest['yfinance_version']})")
    for t, info in manifest["tickers"].items():
        print(f"   {t:4s} {info['rows']:5d} jours  {info['first']} -> {info['last']}")
    w = load(wide=True)
    if {"KRE", "SPY"} <= set(w.columns):
        both = w[["KRE", "SPY"]].dropna()
        rel = both["KRE"] / both["SPY"]
        print("Performance relative KRE / SPY (base 100 en juin 2006) aux dates cles :")
        rel = 100 * rel / rel.iloc[0]
        for d in ["2007-02-01", "2009-03-09", "2019-12-31", "2023-03-01", "2023-05-04"]:
            v = rel.asof(pd.Timestamp(d))
            print(f"   {d} : {v:6.1f}")
    print(f"Erreurs : {manifest['errors'] or 'aucune'}")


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
