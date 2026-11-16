"""
Test de faisabilite des sources de donnees du projet SRT-ML.
A lancer sur le PC de Sam (FRED et FDIC ne passent pas depuis le cloud).

    pip install requests pandas pyyaml yfinance
    python test_data_sources.py            # test rapide (~2 min)
    python test_data_sources.py --states   # en plus : les 50 Etats (chomage + prix immo)

Le script ne fait que lire des echantillons et les afficher. Il ecrit les
echantillons dans data_test/ pour inspection.
Si FRED_API_KEY est defini dans l'environnement, l'API FRED est utilisee (plus fiable que le CSV).
"""

import os
import re
import sys
import time
from io import StringIO
from pathlib import Path

import requests
import pandas as pd

OUT = Path("data_test")
OUT.mkdir(exist_ok=True)
TIMEOUT = 30
# FRED coupe les connexions des clients non navigateur : on se presente comme un navigateur.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/130.0.0.0 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
}
FRED_API_KEY = os.environ.get("FRED_API_KEY", "").strip()  # optionnel, mais plus fiable que le CSV
RESULTS = []  # (source, test, statut, detail)


def get(url, tries=3, **kw):
    """requests.get avec 3 essais (FRED reinitialise parfois la connexion)."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, **kw)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise last


def log(source, test, status, detail=""):
    RESULTS.append((source, test, status, detail))
    print(f"[{status:7s}] {source} | {test} | {detail}")


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 1. FRED
# ---------------------------------------------------------------------------
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"

FRED_SERIES = {
    # pertes par taille de banque (Fed, trimestriel, annualise, SA)
    "CORALOBS": "Charge-off rate, all loans, banks outside top 100",
    "CORALT100S": "Charge-off rate, all loans, top 100 banks",
    "CORALACBS": "Charge-off rate, all loans, all commercial banks",
    "CORSREOBS": "Charge-off rate, real estate loans, outside top 100",
    "CORCREXFOBS": "Charge-off rate, CRE loans (ex farmland), outside top 100",
    "CORSFRMOBS": "Charge-off rate, single-family mortgages, outside top 100",
    "CORBLOBS": "Charge-off rate, business (C&I) loans, outside top 100",
    "CORCOBS": "Charge-off rate, consumer loans, outside top 100",
    "CORCCOBS": "Charge-off rate, credit cards, outside top 100",
    "DRALOBS": "Delinquency rate, all loans, outside top 100",
    # macro nationale
    "UNRATE": "US unemployment rate (monthly)",
    "FEDFUNDS": "Fed funds effective rate (monthly)",
    "GS10": "10y Treasury yield (monthly)",
    "GS2": "2y Treasury yield (monthly)",
    "WTISPLC": "WTI crude oil spot price (monthly)",
    "BAA10Y": "Baa corporate spread vs 10y Treasury (daily)",
    "USSTHPI": "FHFA all-transactions house price index, US (quarterly)",
    # macro par Etat : exemples (le flag --states teste les 50)
    "TXUR": "Unemployment rate, Texas (monthly, BLS LAUS)",
    "TXSTHPI": "FHFA all-transactions HPI, Texas (quarterly)",
    "NVUR": "Unemployment rate, Nevada (monthly)",
    "NVSTHPI": "FHFA all-transactions HPI, Nevada (quarterly)",
}

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT",
    "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
]


def fred_api(sid):
    r = get("https://api.stlouisfed.org/fred/series/observations",
            params={"series_id": sid, "api_key": FRED_API_KEY, "file_type": "json"})
    obs = r.json()["observations"]
    df = pd.DataFrame(obs)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def fred_csv(sid):
    if FRED_API_KEY:
        return fred_api(sid)
    r = get(FRED_CSV.format(sid=sid))
    df = pd.read_csv(StringIO(r.text))
    # FRED a renomme la colonne DATE en observation_date en 2024 : on gere les deux
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "date", df.columns[1]: "value"})
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # "." = valeur manquante
    return df


def test_fred(states=False):
    section("1. FRED (" + ("API avec cle" if FRED_API_KEY else "CSV sans cle") + ")")
    series = dict(FRED_SERIES)
    if states:
        for st in STATES:
            series[f"{st}UR"] = f"Unemployment rate, {st}"
            if st != "DC":
                series[f"{st}STHPI"] = f"FHFA HPI, {st}"
    rows = []
    for sid, label in series.items():
        try:
            df = fred_csv(sid)
            ok = df.dropna()
            first, last = ok["date"].min().date(), ok["date"].max().date()
            rows.append((sid, label, first, last, len(ok), ok["value"].iloc[-1]))
            log("FRED", sid, "OK", f"{first} -> {last}, {len(ok)} obs, dernier={ok['value'].iloc[-1]}")
            df.to_csv(OUT / f"fred_{sid}.csv", index=False)
            time.sleep(0.3)  # politesse
        except Exception as e:  # noqa: BLE001
            log("FRED", sid, "ERREUR", repr(e)[:120])
    pd.DataFrame(rows, columns=["series", "label", "first", "last", "n", "last_value"]).to_csv(
        OUT / "fred_summary.csv", index=False
    )

    if FRED_API_KEY:
        try:
            r = get("https://api.stlouisfed.org/fred/series",
                    params={"series_id": "CORALOBS", "api_key": FRED_API_KEY, "file_type": "json"})
            s = r.json()["seriess"][0]
            log("FRED", "API key", "OK",
                f"CORALOBS: start={s['observation_start']} freq={s['frequency_short']} "
                f"last_updated={s['last_updated']}")
        except Exception as e:  # noqa: BLE001
            log("FRED", "API key", "ERREUR", repr(e)[:120])
    else:
        log("FRED", "API key", "SKIP", "FRED_API_KEY non defini : CSV utilise. Si le CSV echoue, definir la cle.")


# ---------------------------------------------------------------------------
# 2. FDIC BankFind Suite API (sans cle)
# ---------------------------------------------------------------------------
FDIC = "https://api.fdic.gov/banks"
FDIC_FIELDS_YAML = f"{FDIC}/risview_properties.yaml"

# Champs que l'on veut utiliser (noms SDI). Le script verifie lesquels existent.
FDIC_WANTED = [
    # identifiants
    "CERT", "REPDTE", "NAME", "STALP", "BKCLASS", "FED_RSSD", "ACTIVE",
    # taille, bilan
    "ASSET", "DEP", "EQ", "EQV", "NETINC", "NETINCQ",
    # prets : total et composition
    "LNLSNET", "LNLSGR", "LNLS", "LNRE", "LNRERES", "LNRENRES", "LNRECONS",
    "LNREMULT", "LNRELOC", "LNREAG", "LNCI", "LNCON", "LNCRCD", "LNAUTO", "LNAG",
    # charge-offs : total YTD, trimestriel, ratios
    "NTLNLS", "NTLNLSQ", "NTLNLSR", "NTLNLSQR",
    # charge-offs par type (noms a confirmer : le script liste tous les NT*)
    "NTRE", "NTREQ", "NTRERES", "NTRENRES", "NTRECONS", "NTREMULT", "NTREAG",
    "NTCI", "NTCIQ", "NTCON", "NTCONQ", "NTCRCD", "NTAUTO", "NTAG",
    # qualite des actifs, provisions
    "NCLNLS", "NCLNLSR", "NALNLS", "P9LNLS", "LNATRES", "ELNATR", "ELNATQ",
    # capital
    "RBC1AAJ", "RBC1RWAJ", "RBCRWAJ", "RBCT1CER", "RBCT1J", "RBCT2", "RWAJ",
]


def fdic_get(endpoint, **params):
    return get(f"{FDIC}/{endpoint}", params=params).json()


def fdic_rows(js):
    return [d["data"] for d in js.get("data", [])]


def test_fdic():
    section("2. FDIC BankFind Suite API (sans cle)")

    # 2a. Liste officielle des champs du endpoint /financials
    available = {}
    try:
        r = get(FDIC_FIELDS_YAML)
        try:
            import yaml  # type: ignore
            doc = yaml.safe_load(r.text)
            props = doc.get("properties", doc)
            for k, v in props.items():
                title = v.get("title", "") if isinstance(v, dict) else ""
                available[k.upper()] = title
        except ImportError:
            # sans pyyaml : extraction grossiere des cles de premier niveau
            for m in re.finditer(r"^\s{2}([A-Za-z0-9_]+):\s*$", r.text, re.M):
                available[m.group(1).upper()] = ""
        (OUT / "fdic_financials_fields.txt").write_text(
            "\n".join(f"{k}\t{v}" for k, v in sorted(available.items())), encoding="utf-8"
        )
        log("FDIC", "liste des champs", "OK", f"{len(available)} champs, voir data_test/fdic_financials_fields.txt")
        nt = sorted(k for k in available if k.startswith("NT"))
        print("   Champs NT* (charge-offs nets) disponibles :")
        for k in nt:
            print(f"     {k:12s} {available[k]}")
        missing = [f for f in FDIC_WANTED if f not in available]
        present = [f for f in FDIC_WANTED if f in available]
        log("FDIC", "champs voulus presents", "OK" if not missing else "A VOIR",
            f"{len(present)}/{len(FDIC_WANTED)} ; absents : {missing}")
    except Exception as e:  # noqa: BLE001
        log("FDIC", "liste des champs", "ERREUR", repr(e)[:120])

    # 2b. /institutions : echantillon
    try:
        js = fdic_get("institutions", filters="ACTIVE:1 AND STALP:TX", fields="CERT,NAME,STALP,ASSET,BKCLASS",
                      sort_by="ASSET", sort_order="DESC", limit=3)
        rows = fdic_rows(js)
        log("FDIC", "/institutions", "OK", f"total actives TX={js['meta']['total']} ; ex: {rows[0]['NAME']} (CERT {rows[0]['CERT']})")
    except Exception as e:  # noqa: BLE001
        log("FDIC", "/institutions", "ERREUR", repr(e)[:120])

    # 2c. /financials : un trimestre recent, champs voulus (ceux qui existent)
    fields = [f for f in FDIC_WANTED if not available or f in available]
    try:
        js = fdic_get("financials", filters="REPDTE:20241231", fields=",".join(fields),
                      sort_by="ASSET", sort_order="DESC", limit=5)
        rows = fdic_rows(js)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "fdic_financials_sample_2024Q4.csv", index=False)
        null_cols = [c for c in df.columns if df[c].isna().all()]
        log("FDIC", "/financials 2024Q4", "OK",
            f"total banques={js['meta']['total']} ; {len(df.columns)} champs renvoyes ; "
            f"tout-nul: {null_cols}")
        returned = set(df.columns)
        dropped = [f for f in fields if f not in returned]
        if dropped:
            log("FDIC", "champs ignores par l'API", "A VOIR", f"{dropped} (l'API ignore en silence les champs inconnus)")
    except Exception as e:  # noqa: BLE001
        log("FDIC", "/financials 2024Q4", "ERREUR", repr(e)[:120])

    # 2d. Profondeur de l'historique : combien de banques par date ancienne ?
    for repdte in ["19850331", "19921231", "20011231", "20081231"]:
        try:
            js = fdic_get("financials", filters=f"REPDTE:{repdte}", fields="CERT,REPDTE,ASSET,NTLNLS,LNLSGR", limit=1)
            total = js["meta"]["total"]
            row = fdic_rows(js)[0] if total else {}
            log("FDIC", f"historique {repdte}", "OK" if total else "VIDE",
                f"{total} banques ; exemple: {row}")
            time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            log("FDIC", f"historique {repdte}", "ERREUR", repr(e)[:120])

    # 2e. Semantique YTD vs trimestriel sur une banque, 8 trimestres
    try:
        f = [x for x in ["CERT", "REPDTE", "NTLNLS", "NTLNLSQ", "NTLNLSR", "NTLNLSQR", "LNLSGR", "ELNATR", "ELNATQ"]
             if not available or x in available]
        js = fdic_get("financials", filters="CERT:628 AND REPDTE:[20230101 TO 20241231]",
                      fields=",".join(f), sort_by="REPDTE", sort_order="ASC", limit=20)
        df = pd.DataFrame(fdic_rows(js))
        df.to_csv(OUT / "fdic_cert628_ytd_vs_q.csv", index=False)
        print(df.to_string(index=False))
        log("FDIC", "YTD vs trimestriel (CERT 628)", "OK",
            "verifier : NTLNLS (YTD) remonte a zero chaque T1, NTLNLSQ = NTLNLS(t) - NTLNLS(t-1)")
    except Exception as e:  # noqa: BLE001
        log("FDIC", "YTD vs trimestriel", "ERREUR", repr(e)[:120])

    # 2f. Pagination : taille d'une page complete pour un trimestre
    try:
        js = fdic_get("financials", filters="REPDTE:20241231", fields="CERT,ASSET", limit=10000, offset=0)
        n = len(fdic_rows(js))
        log("FDIC", "pagination limit=10000", "OK", f"{n} lignes recues sur {js['meta']['total']} (offset pour la suite)")
    except Exception as e:  # noqa: BLE001
        log("FDIC", "pagination", "ERREUR", repr(e)[:120])


# ---------------------------------------------------------------------------
# 3. Prix de marche : yfinance, puis Stooq en secours
# ---------------------------------------------------------------------------
TICKERS = ["KRE", "SPY", "HYG"]


def test_market():
    section("3. Prix de marche (yfinance, secours Stooq)")
    try:
        import yfinance as yf  # type: ignore
        for t in TICKERS:
            try:
                h = yf.Ticker(t).history(period="max", auto_adjust=True)
                if h.empty:
                    raise RuntimeError("DataFrame vide")
                h.to_csv(OUT / f"yf_{t}.csv")
                log("Yahoo", t, "OK", f"{h.index.min().date()} -> {h.index.max().date()}, {len(h)} jours, "
                                      f"close={h['Close'].iloc[-1]:.2f} (yfinance {yf.__version__})")
                time.sleep(1)
            except Exception as e:  # noqa: BLE001
                log("Yahoo", t, "ERREUR", repr(e)[:120])
    except ImportError:
        log("Yahoo", "yfinance", "SKIP", "pip install yfinance")

    # Secours : Stooq (CSV sans cle, prix de cloture quotidiens)
    for t in TICKERS:
        try:
            url = f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d"
            r = get(url)
            df = pd.read_csv(StringIO(r.text))
            if "Close" not in df.columns or df.empty:
                raise RuntimeError(f"reponse inattendue: {r.text[:80]!r}")
            df.to_csv(OUT / f"stooq_{t}.csv", index=False)
            log("Stooq", t, "OK", f"{df['Date'].iloc[0]} -> {df['Date'].iloc[-1]}, {len(df)} jours")
        except Exception as e:  # noqa: BLE001
            log("Stooq", t, "ERREUR", repr(e)[:120])


# ---------------------------------------------------------------------------
def main():
    states = "--states" in sys.argv
    test_fred(states=states)
    test_fdic()
    test_market()

    section("RESUME")
    df = pd.DataFrame(RESULTS, columns=["source", "test", "statut", "detail"])
    df.to_csv(OUT / "resume.csv", index=False)
    print(df[["source", "test", "statut"]].to_string(index=False))
    n_err = (df["statut"] == "ERREUR").sum()
    print(f"\n{len(df)} tests, {n_err} erreurs. Fichiers dans {OUT.resolve()}")
    print("Envoie a Claude : data_test/resume.csv, data_test/fdic_financials_fields.txt et la sortie console.")


if __name__ == "__main__":
    main()