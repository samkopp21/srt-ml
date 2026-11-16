"""Brique 3, sous-etape 3b : table des sorties de banques (une ligne par CERT).

Commande :
    uv run python -m srt_ml.exits build

Lit (sans les modifier) le panel FDIC data/raw/fdic/financials/*.parquet et les tables
annexes failures.parquet et history.parquet. Ecrit data/processed/bank_exits.parquet.

Pour chaque banque (CERT) ayant depose au moins un call report depuis 1985 :
- identite au dernier trimestre connu (NAME, STALP, BKCLASS) ;
- first_q / last_q : premier et dernier trimestre present dans le panel ;
- n_quarters : nombre de trimestres presents ; n_gaps : trimestres manquants entre les deux
  (une banque qui disparait puis reapparait n'est PAS une sortie : seule la derniere compte) ;
- status : active, failure, merger, voluntary, other ; exit_date, exit_source
  (failures, history, none), changecode, acq_cert (banque reprenante), failure_cost (milliers $).

Regles de classement (dans cet ordre) :
 a. active si last_q = dernier trimestre du panel ;
 b. failure si la banque est dans failures (RESTYPE = FAILURE) avec une date de faillite dans
    la fenetre [debut du trimestre precedant last_q ; fin du 3e trimestre apres last_q] ;
 c. sinon, evenement de history avec OUT_CERT = CERT et EFFDATE dans la meme fenetre :
    codes faillite > codes fusion / fermeture volontaire ; a priorite egale, le plus proche de last_q ;
 d. sinon : other.
Pour une faillite trouvee via failures, changecode et acq_cert viennent de l'evenement history
correspondant (failures ne donne que le nom de l'acheteur, pas son CERT).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from srt_ml import data_fdic
from srt_ml.config import DATA_PROCESSED, ROOT

# ---------------------------------------------------------------------------
# Parametres (a modifier ici seulement)
# ---------------------------------------------------------------------------
WINDOW_QUARTERS_BEFORE = 1  # la fenetre commence au debut du trimestre precedant last_q
WINDOW_QUARTERS_AFTER = 3   # ... et finit a la fin du 3e trimestre apres last_q

FAILURE_CODES = [211, 213, 215, 216, 217, 230, 235, 260]
MERGER_CODES = [221, 222, 223, 224, 225]
VOLUNTARY_CODES = [240]

OUT_FILE = DATA_PROCESSED / "bank_exits.parquet"
FIGURE_FILE = ROOT / "docs" / "figures" / "3b_sorties_par_an.png"

STATUSES = ["active", "failure", "merger", "voluntary", "other"]
COLUMNS = ["CERT", "NAME", "STALP", "BKCLASS", "first_q", "last_q", "n_quarters", "n_gaps",
           "status", "exit_date", "exit_source", "changecode", "acq_cert", "failure_cost"]


def code_to_status(code: int) -> str | None:
    if code in FAILURE_CODES:
        return "failure"
    if code in MERGER_CODES:
        return "merger"
    if code in VOLUNTARY_CODES:
        return "voluntary"
    return None


# ---------------------------------------------------------------------------
# Etapes
# ---------------------------------------------------------------------------
def bank_spans() -> pd.DataFrame:
    """Une ligne par CERT : identite au dernier trimestre, premier / dernier trimestre, trous."""
    panel = data_fdic.load(["CERT", "REPDTE", "NAME", "STALP", "BKCLASS"])
    panel = panel.sort_values(["CERT", "REPDTE"])
    g = panel.groupby("CERT", sort=True)
    banks = g[["NAME", "STALP", "BKCLASS"]].last()
    banks["first_q"] = g["REPDTE"].min()
    banks["last_q"] = g["REPDTE"].max()
    banks["n_quarters"] = g["REPDTE"].nunique()
    span = (banks["last_q"].dt.to_period("Q") - banks["first_q"].dt.to_period("Q")).apply(lambda x: x.n) + 1
    banks["n_gaps"] = (span - banks["n_quarters"]).astype(int)
    return banks.reset_index()


def add_windows(banks: pd.DataFrame) -> pd.DataFrame:
    p = banks["last_q"].dt.to_period("Q")
    banks["win_lo"] = (p - WINDOW_QUARTERS_BEFORE).dt.start_time
    banks["win_hi"] = (p + WINDOW_QUARTERS_AFTER).dt.end_time.dt.normalize()
    return banks


def load_failures() -> pd.DataFrame:
    f = data_fdic.load_annex("failures")
    f = f[f["RESTYPE"].str.upper() == "FAILURE"].copy()  # ASSISTANCE = banque restee ouverte
    f["CERT"] = pd.to_numeric(f["CERT"], errors="coerce").astype("Int64")
    f["fail_date"] = pd.to_datetime(f["FAILDATE"], format="%m/%d/%Y", errors="coerce")
    return f.dropna(subset=["CERT", "fail_date"])[["CERT", "fail_date", "COST"]]


def load_history_exits() -> pd.DataFrame:
    h = data_fdic.load_annex("history")
    codes = FAILURE_CODES + MERGER_CODES + VOLUNTARY_CODES
    h = h[h["CHANGECODE"].isin(codes)].copy()
    # Banque sortante = OUT_CERT. Pour les codes 240 et 260, la FDIC laisse OUT_CERT vide et met
    # la banque sortante dans CERT : on prend alors CERT (verifie : pour ces codes, CERT = sortante).
    out_cert = pd.to_numeric(h["OUT_CERT"], errors="coerce")
    h["CERT"] = out_cert.fillna(pd.to_numeric(h["CERT"], errors="coerce")).astype("Int64")
    h["ACQ_CERT"] = pd.to_numeric(h["ACQ_CERT"], errors="coerce").astype("Int64")
    h["eff_date"] = pd.to_datetime(h["EFFDATE"].str[:10], errors="coerce")
    h["h_status"] = h["CHANGECODE"].map(code_to_status)
    h = h.dropna(subset=["CERT", "eff_date"])
    return h[["CERT", "eff_date", "CHANGECODE", "ACQ_CERT", "h_status"]].drop_duplicates()


def in_window(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    return df[(df[date_col] >= df["win_lo"]) & (df[date_col] <= df["win_hi"])].copy()


def best_failure(exited: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Faillite (table failures) dans la fenetre ; la plus proche de last_q si plusieurs."""
    m = in_window(exited[["CERT", "last_q", "win_lo", "win_hi"]].merge(failures, on="CERT"), "fail_date")
    m["dist"] = (m["fail_date"] - m["last_q"]).abs()
    return m.sort_values(["CERT", "dist"]).drop_duplicates("CERT").set_index("CERT")


def best_history(exited: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Evenement history dans la fenetre : faillite d'abord, puis le plus proche de last_q."""
    m = in_window(exited[["CERT", "last_q", "win_lo", "win_hi"]].merge(history, on="CERT"), "eff_date")
    m["prio"] = np.where(m["h_status"] == "failure", 0, 1)
    m["dist"] = (m["eff_date"] - m["last_q"]).abs()
    return m.sort_values(["CERT", "prio", "dist"]).drop_duplicates("CERT").set_index("CERT")


def classify(banks: pd.DataFrame, failures: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    panel_end = banks["last_q"].max()
    banks = add_windows(banks.copy())
    banks["status"] = "other"
    banks["exit_source"] = "none"
    banks["exit_date"] = pd.NaT
    banks["changecode"] = pd.array([pd.NA] * len(banks), dtype="Int64")
    banks["acq_cert"] = pd.array([pd.NA] * len(banks), dtype="Int64")
    banks["failure_cost"] = np.nan
    banks = banks.set_index("CERT")

    # a. actives
    active = banks["last_q"] == panel_end
    banks.loc[active, "status"] = "active"
    exited = banks[~active].reset_index()

    fail = best_failure(exited, failures)
    hist = best_history(exited, history)

    # b. faillites trouvees dans failures (changecode / acq_cert pris dans history si present)
    idx = fail.index
    banks.loc[idx, "status"] = "failure"
    banks.loc[idx, "exit_source"] = "failures"
    banks.loc[idx, "exit_date"] = fail["fail_date"]
    banks.loc[idx, "failure_cost"] = fail["COST"]
    h_idx = idx.intersection(hist.index)
    banks.loc[h_idx, "changecode"] = hist.loc[h_idx, "CHANGECODE"].astype("Int64")
    banks.loc[h_idx, "acq_cert"] = hist.loc[h_idx, "ACQ_CERT"]

    # c. sinon, history
    rest = hist.index.difference(idx)
    banks.loc[rest, "status"] = hist.loc[rest, "h_status"]
    banks.loc[rest, "exit_source"] = "history"
    banks.loc[rest, "exit_date"] = hist.loc[rest, "eff_date"]
    banks.loc[rest, "changecode"] = hist.loc[rest, "CHANGECODE"].astype("Int64")
    banks.loc[rest, "acq_cert"] = hist.loc[rest, "ACQ_CERT"]

    # d. le reste reste "other"
    out = banks.reset_index()[COLUMNS]
    out["exit_date"] = pd.to_datetime(out["exit_date"])
    out["status"] = pd.Categorical(out["status"], categories=STATUSES)
    return out.sort_values("CERT").reset_index(drop=True)


def build(verbose: bool = True) -> pd.DataFrame:
    banks = bank_spans()
    exits = classify(banks, load_failures(), load_history_exits())
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_FILE.with_suffix(".parquet.tmp")
    exits.to_parquet(tmp, index=False)
    tmp.replace(OUT_FILE)
    if verbose:
        counts = exits["status"].value_counts().reindex(STATUSES)
        print(f"{len(exits)} banques -> {OUT_FILE}")
        print("  " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        plot_exits_per_year(exits)
        print(f"Graphique : {FIGURE_FILE}")
    return exits


def load() -> pd.DataFrame:
    if not OUT_FILE.exists():
        raise FileNotFoundError("Lancer d'abord `uv run python -m srt_ml.exits build`")
    return pd.read_parquet(OUT_FILE)


def plot_exits_per_year(exits: pd.DataFrame) -> None:
    """Sorties par annee du dernier call report, empilees par motif."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["merger", "failure", "voluntary", "other"]
    labels = {"merger": "Fusion", "failure": "Faillite", "voluntary": "Fermeture volontaire",
              "other": "Autre (inexpliquee)"}
    colors = {"merger": "#2a78d6", "failure": "#eb6834", "voluntary": "#1baf7a", "other": "#eda100"}
    ex = exits[exits["status"] != "active"].copy()
    ex["year"] = ex["last_q"].dt.year
    tab = (ex.groupby(["year", "status"], observed=False).size().unstack(fill_value=0)
           .reindex(columns=order, fill_value=0))

    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    bottom = np.zeros(len(tab))
    for s in order:
        ax.bar(tab.index, tab[s], bottom=bottom, color=colors[s], label=labels[s],
               width=0.8, edgecolor="#fcfcfb", linewidth=1)
        bottom += tab[s].to_numpy()
    ax.set_title("Sorties de banques par annee du dernier call report, par motif",
                 loc="left", color="#0b0b0b")
    ax.set_ylabel("banques sorties", color="#52514e")
    ax.tick_params(colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=130)
    plt.close(fig)


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "build"
    if cmd == "build":
        build()
    else:
        raise SystemExit(f"Commande inconnue : {cmd} (utiliser build)")


if __name__ == "__main__":
    main(sys.argv)
