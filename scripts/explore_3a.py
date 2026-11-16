"""Brique 3, sous-etape 3a : EXPLORATION des donnees FDIC brutes (lecture seule).

Usage : uv run python scripts/explore_3a.py

Ne modifie aucune donnee ni aucun module. Lit le cache data/raw/fdic/, ecrit :
  - docs/exploration_3a.md   (rapport court, 7 questions + decisions suggerees)
  - docs/figures/3a_*.png    (graphiques)
Le terminal n'affiche que la progression.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from srt_ml.data_fdic import FIN_DIR, FIN_FIELDS, label_to_date, load, load_annex, quarter_label

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Palette (reference dataviz, mode clair)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": "#c3c2b7",
    "axes.labelcolor": "#52514e", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
})

FILES = {label_to_date(p.stem): p for p in sorted(FIN_DIR.glob("*.parquet"))}
LAST = max(FILES)
LAST_LBL = quarter_label(LAST)
DATA_FIELDS = [f for f in FIN_FIELDS if f not in {"CERT", "REPDTE", "NAME", "STALP", "BKCLASS"}]


def q4(year: int) -> pd.Timestamp:
    return pd.Timestamp(f"{year}-12-31")


def read_q(d: pd.Timestamp, cols=None) -> pd.DataFrame:
    return pd.read_parquet(FILES[d], columns=cols)


def pct(x: float) -> str:
    return "" if pd.isna(x) else f"{100 * x:.0f}"


def md_table(df: pd.DataFrame, index_name: str = "") -> list[str]:
    cols = [index_name] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples():  # itertuples garde le type de chaque colonne (pas de 12.0)
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return out


def year_ranges(years: list[int]) -> str:
    """[1985, 1986, 1987, 2020, 2021] -> '1985-1987, 2020-2021'."""
    if not years:
        return ""
    out, start, prev = [], years[0], years[0]
    for y in years[1:] + [None]:
        if y is not None and y == prev + 1:
            prev = y
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        if y is not None:
            start = prev = y
    return ", ".join(out)


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


R: list[str] = []  # lignes du rapport

# Annees disponibles en T4 (+ dernier trimestre)
years_all = [y for y in range(1985, LAST.year + 1) if q4(y) in FILES]
snap_dates = {str(y): q4(y) for y in years_all}
snap_dates[LAST_LBL] = LAST

# ---------------------------------------------------------------------------
# Q1. Couverture des champs
# ---------------------------------------------------------------------------
print("Q1 couverture des champs...")
nonzero, notna = {}, {}
for lbl, d in snap_dates.items():
    df = read_q(d, DATA_FIELDS)
    nonzero[lbl] = ((df.notna()) & (df != 0)).mean()
    notna[lbl] = df.notna().mean()
nonzero = pd.DataFrame(nonzero)  # champs x annees
notna = pd.DataFrame(notna)

show_years = ["1985", "1990", "1992", "1995", "2001", "2002", "2008", "2011", "2012", "2015", "2020", LAST_LBL]
tab1 = nonzero[show_years].map(pct)
first50 = {}
for f in DATA_FIELDS:
    ok = [y for y in years_all if nonzero.loc[f, str(y)] > 0.5]
    first50[f] = ok[0] if ok else "jamais"
tab1["1re >50 %"] = pd.Series(first50)
always95 = [fld for fld in DATA_FIELDS if nonzero.loc[fld].min() >= 0.90]  # sortis du tableau, cites en une phrase
tab1 = tab1.drop(index=always95)
tab1.columns = [c[2:] if c.isdigit() else c for c in tab1.columns]  # '1985' -> '85'
# Champs aux lignes identiques regroupes sur une ligne (rapport court)
tab1 = tab1.groupby(list(tab1.columns), sort=False).apply(lambda x: ", ".join(x.index), include_groups=False)
tab1 = tab1.reset_index().set_index(0)
tab1.index.name = None

# Annees ou un champ est majoritairement NaN (le champ n'existe pas / n'est pas demande a ces banques)
nan_desc = []
for fld in DATA_FIELDS:
    ys = [y for y in years_all if notna.loc[fld, str(y)] < 0.5]
    if ys:
        nan_desc.append(f"{fld} ({year_ranges(ys)})")
cap_nan_last = 1 - notna.loc["RBC1RWAJ", LAST_LBL]

fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(nonzero.values, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(nonzero)), nonzero.index, fontsize=6.5)
xt = list(range(0, nonzero.shape[1], 5))
ax.set_xticks(xt, [nonzero.columns[i] for i in xt])
ax.grid(False)
ax.set_title("Part des banques avec une valeur non nulle (T4 de chaque annee)", loc="left", color=INK)
fig.colorbar(im, ax=ax, fraction=0.03, label="part des banques")
fig.tight_layout()
fig.savefig(FIG / "3a_couverture_champs.png", dpi=130)
plt.close(fig)

R += [f"# Exploration 3a des donnees FDIC brutes ({LAST_LBL})",
      "Genere par scripts/explore_3a.py, lecture seule (rien n'est nettoye ni modifie). Instantanes au T4 de chaque annee, dernier trimestre en derniere colonne.", "",
      "## 1. Couverture des 59 champs (% de banques avec valeur non nulle et non manquante)", "",
      "Identifiants (CERT, REPDTE, NAME, STALP, BKCLASS) remplis a 100 %. Remplis a 90 % ou plus chaque annee (donc des 1985) : "
      + ", ".join(always95) + ". Les autres champs ci-dessous ; figure complete : figures/3a_couverture_champs.png", ""]
R += md_table(tab1, "champ")
R += ["", "Annees ou le champ est NaN pour plus de la moitie des banques (champ inexistant) : " + " ; ".join(nan_desc) + ". "
      "Hors de ces annees, un champ absent vaut souvent 0 et non NaN : « 0 » peut vouloir dire « pas de perte » ou « non declare ». "
      f"Capital pondere (RBC1RWAJ, RBCRWAJ, RWAJ, RBCT2, RBCT1CER) : NaN pour {pct(cap_nan_last)} % des banques en {LAST_LBL}, "
      "depuis 2020 (probablement les banques ayant opte pour le ratio de levier simplifie CBLR) ; RBC1AAJ (levier) reste rempli. "
      "NTAG (pertes sur prets agricoles hors immobilier) est quasi vide (0-2 %) alors que LNAG est rempli a 60-70 %.", ""]

# ---------------------------------------------------------------------------
# Q2. BKCLASS
# ---------------------------------------------------------------------------
print("Q2 types de banques...")
y5 = [y for y in years_all if y % 5 == 0]
cls_counts = {}
for y in y5:
    cls_counts[str(y)] = read_q(q4(y), ["BKCLASS"])["BKCLASS"].value_counts()
cls_counts[LAST_LBL] = read_q(LAST, ["BKCLASS"])["BKCLASS"].value_counts()
cls = pd.DataFrame(cls_counts).fillna(0).astype(int)
cls.loc["Total"] = cls.sum()

THRIFT = ["SA", "SB", "SI", "SL"]  # SA n'existe pas dans les donnees : les caisses d'epargne sont SB, SI, SL
cov_fields = ["NTLNLS", "NTRE", "NTCI", "NTCON", "NCLNLS", "RBC1RWAJ"]
parts = []
for y in years_all:
    df = read_q(q4(y), ["BKCLASS"] + cov_fields)
    df["year"] = y
    parts.append(df)
p2 = pd.concat(parts, ignore_index=True)
p2["grp"] = np.where(p2["BKCLASS"].isin(THRIFT), "Epargne", "Autres")
p2["per"] = pd.cut(p2["year"], [1984, 1989, 2011, 2100], labels=["85-89", "90-11", "12+"])
nz = p2[cov_fields].notna() & (p2[cov_fields] != 0)
nz[["grp", "per"]] = p2[["grp", "per"]]
cov2 = nz.groupby(["grp", "per"], observed=True)[cov_fields].mean().T.map(pct)
cov2.columns = [f"{g} {p}" for g, p in cov2.columns]
cov2 = cov2[[c for c in ["Epargne 85-89", "Epargne 90-11", "Epargne 12+", "Autres 85-89", "Autres 90-11", "Autres 12+"] if c in cov2.columns]]
thrift_by_class = nz.assign(BK=p2["BKCLASS"]).query("per == '85-89'").groupby("BK")["NTLNLS"].mean()

R += ["## 2. Types de banques (BKCLASS, T4)", "",
      "N = nationale, SM = Etat membre Fed, NM = Etat non membre, NC = non assuree, OI = succursale etrangere ; caisses d'epargne : "
      "SB (savings bank), SI (savings institution d'Etat), SL (savings & loan). **Le code SA n'apparait jamais** : on prend SB + SI + SL.", ""]
R += md_table(cls, "classe")
R += ["", "Couverture (% non nul, moyenne des T4) des champs de pertes et de capital, caisses d'epargne (SB, SI, SL) vs autres. "
      "NTLNLS non nul en 1985-89 : " + ", ".join(f"{k} {pct(v)} %" for k, v in thrift_by_class.items() if k in THRIFT) + ".", ""]
R += md_table(cov2, "champ")
R += [""]

# ---------------------------------------------------------------------------
# Q3. History
# ---------------------------------------------------------------------------
print("Q3 history...")
h = load_annex("history")
h = h[["CHANGECODE", "CHANGECODE_DESC", "ORG_ROLE_CDE", "EFFDATE", "CERT", "OUT_CERT", "ACQ_CERT", "SUR_CERT"]].copy()
h["CHANGECODE"] = pd.to_numeric(h["CHANGECODE"], errors="coerce").astype("Int64")
h["EFFDATE"] = pd.to_datetime(h["EFFDATE"], errors="coerce")
codes = h.groupby(["CHANGECODE", "CHANGECODE_DESC"]).size().reset_index(name="n")

FAIL_CODES = {211, 213, 215, 216, 217, 230, 235, 260}
MERGER_CODES = {221, 222, 223, 224, 225}
CLOSE_CODES = {240}
OTHER_EXIT = {150, 820}
groups3 = {
    "Fermeture par faillite / resolution": FAIL_CODES,
    "Fusion ou absorption sans aide": MERGER_CODES,
    "Fermeture volontaire": CLOSE_CODES,
    "Changement de CERT / reorganisation": OTHER_EXIT,
    "Cote acheteur (pas une sortie)": {810, 811, 812},
}
used = set().union(*groups3.values())


def code_list(s: set[int]) -> str:
    sub = codes[codes["CHANGECODE"].isin(s)]
    return " ; ".join(f"{r.CHANGECODE} {r.CHANGECODE_DESC.strip()} ({fmt_int(r.n)})" for r in sub.itertuples())


rest = codes[~codes["CHANGECODE"].isin(used)]
rest_fi = rest[rest["CHANGECODE"] < 700]
rest_br = rest[rest["CHANGECODE"] >= 700]
R += ["## 3. Table history (evenements depuis 1984)", "",
      f"{fmt_int(len(h))} lignes. Code d'evenement : **CHANGECODE** (libelle CHANGECODE_DESC ; REPORT_TYPE en est une variante). "
      "ORG_ROLE_CDE = FI (etablissement) ou BR (agence). Banque absorbee / sortante : **OUT_CERT** ; banque acheteuse : **ACQ_CERT** "
      "(= SUR_CERT, survivante) ; CERT = etablissement concerne par la ligne (egal a OUT_CERT pour une fusion).", ""]
items3 = list(groups3.items())
for name, s in items3[:3]:
    R.append(f"- **{name}** : {code_list(s)}")
R.append(" ; ".join(f"- **{name}** : {code_list(s)}" if k == 0 else f"**{name}** : {code_list(s)}"
                    for k, (name, s) in enumerate(items3[3:])))
R.append("- Autres evenements d'etablissement (pas des sorties) : "
         + " ; ".join(f"{r.CHANGECODE} {r.CHANGECODE_DESC.strip()} ({fmt_int(r.n)})" for r in rest_fi.itertuples())
         + f". Evenements d'agences (codes 7xx, {fmt_int(rest_br['n'].sum())} lignes, sans interet ici) : "
         + " ; ".join(f"{r.CHANGECODE} ({fmt_int(r.n)})" for r in rest_br.itertuples()))
R.append("")

# ---------------------------------------------------------------------------
# Q4. Failures
# ---------------------------------------------------------------------------
print("Q4 failures...")
f = load_annex("failures")
f["FAILDATE"] = pd.to_datetime(f["FAILDATE"], format="%m/%d/%Y", errors="coerce")
f["CERT"] = pd.to_numeric(f["CERT"], errors="coerce")
f85 = f[f["FAILDATE"] >= "1985-01-01"].copy()
f85["year"] = f85["FAILDATE"].dt.year
fy = f85.groupby(["year", "RESTYPE"]).size().unstack(fill_value=0)
fy = fy.reindex(range(1985, LAST.year + 1), fill_value=0)

fig, ax = plt.subplots(figsize=(9, 3.6))
bottom = np.zeros(len(fy))
for i, col in enumerate(fy.columns):
    ax.bar(fy.index, fy[col], bottom=bottom, color=C[i], width=0.8, label=col.capitalize(),
           edgecolor="#fcfcfb", linewidth=1)
    bottom += fy[col].values
ax.set_title("Faillites de banques assurees FDIC par an (table failures)", loc="left", color=INK)
ax.set_ylabel("nombre")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "3a_faillites_par_an.png", dpi=130)
plt.close(fig)

tot = fy.sum(axis=1)
R += ["## 4. Faillites par an depuis 1985 (figure : figures/3a_faillites_par_an.png)", "",
      f"{fmt_int(len(f85))} evenements depuis 1985 : " + ", ".join(f"{k} = {fmt_int(v)}" for k, v in f85['RESTYPE'].value_counts().items())
      + " (ASSISTANCE = aide a une banque restee ouverte, pas une sortie). CERT renseigne pour "
      + f"{pct(f85['CERT'].notna().mean())} % des lignes. Par an (total) : " + ", ".join(f"{y} : {int(v)}" for y, v in tot.items() if v > 0), ""]

# ---------------------------------------------------------------------------
# Q5. Sorties du panel
# ---------------------------------------------------------------------------
print("Q5 sorties...")
pan = load(["CERT", "REPDTE", "BKCLASS"])
last_class = pan.sort_values("REPDTE").groupby("CERT")["BKCLASS"].last()
g = pan.groupby("CERT")["REPDTE"].agg(["min", "max", "count"])
expected = ((g["max"].dt.year - g["min"].dt.year) * 4 + (g["max"].dt.month - g["min"].dt.month) // 3 + 1)
n_gaps = int((g["count"] < expected).sum())
exits = g[g["max"] < LAST].copy()
exits["year"] = exits["max"].dt.year

fail_t = f85[f85["RESTYPE"] == "FAILURE"].dropna(subset=["CERT"])[["CERT", "FAILDATE"]]
hx = h[h["CHANGECODE"].isin(FAIL_CODES | MERGER_CODES | CLOSE_CODES | OTHER_EXIT) & (h["ORG_ROLE_CDE"] == "FI")].copy()
hx["KEY"] = hx["OUT_CERT"].fillna(hx["CERT"])
hx["kind"] = np.select([hx["CHANGECODE"].isin(FAIL_CODES), hx["CHANGECODE"].isin(MERGER_CODES),
                        hx["CHANGECODE"].isin(CLOSE_CODES)], ["faillite (history)", "fusion", "fermeture volontaire"],
                       default="changement CERT / reorg.")


def match(events: pd.DataFrame, key: str, date: str, window: bool) -> pd.Series:
    """Pour chaque CERT sorti : True si un evenement le concerne (dans la fenetre si demande)."""
    ev = pd.DataFrame({"CERT": pd.to_numeric(events[key], errors="coerce").astype("Int64"),
                       "D": pd.to_datetime(events[date], errors="coerce")})
    left = exits[["max"]].reset_index()
    left["CERT"] = left["CERT"].astype("Int64")
    m = left.merge(ev.dropna(), on="CERT")
    if window:  # evenement entre 1 trimestre avant et ~13 mois apres le dernier rapport
        m = m[(m["D"] > m["max"] - pd.Timedelta(days=92)) & (m["D"] <= m["max"] + pd.Timedelta(days=400))]
    return exits.index.isin(m["CERT"])


exits["in_failures"] = match(fail_t, "CERT", "FAILDATE", True)
for k in ["faillite (history)", "fusion", "fermeture volontaire", "changement CERT / reorg."]:
    exits[k] = match(hx[hx["kind"] == k], "KEY", "EFFDATE", True)
any_fail = match(fail_t, "CERT", "FAILDATE", False)
any_hist = match(hx, "KEY", "EFFDATE", False)
exits["motif"] = np.select(
    [exits["in_failures"], exits["faillite (history)"], exits["fusion"], exits["fermeture volontaire"],
     exits["changement CERT / reorg."]],
    ["faillite", "faillite", "fusion", "fermeture volontaire", "changement CERT / reorg."], default="inexpliquee")
motifs = ["fusion", "faillite", "fermeture volontaire", "changement CERT / reorg.", "inexpliquee"]
ey = exits.groupby(["year", "motif"]).size().unstack(fill_value=0).reindex(columns=motifs, fill_value=0)

fig, ax = plt.subplots(figsize=(9, 3.8))
bottom = np.zeros(len(ey))
for i, col in enumerate(motifs):
    color = MUTED if col == "inexpliquee" else C[i]
    ax.bar(ey.index, ey[col], bottom=bottom, color=color, width=0.8, label=col, edgecolor="#fcfcfb", linewidth=1)
    bottom += ey[col].values
ax.set_title("Banques sortant du panel FDIC par an, par motif (dernier REPDTE)", loc="left", color=INK)
ax.set_ylabel("banques")
ax.legend(frameon=False, ncol=3, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "3a_sorties_par_motif.png", dpi=130)
plt.close(fig)

exits["periode"] = pd.cut(exits["year"], [1984, 1989, 1994, 1999, 2004, 2009, 2014, 2019, 2100],
                          labels=["1985-89", "1990-94", "1995-99", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"])
t5 = exits.groupby(["periode", "motif"], observed=True).size().unstack(fill_value=0).reindex(columns=motifs, fill_value=0)
t5.insert(0, "sorties", t5.sum(axis=1))
t5.insert(1, "dans failures", exits.groupby("periode", observed=True)["in_failures"].sum())
t5.insert(2, "codes fusion history", exits.groupby("periode", observed=True)["fusion"].sum())
t5 = t5.drop(columns=["fusion", "changement CERT / reorg."]).rename(
    columns={"faillite": "faillite (failures ou history)", "fermeture volontaire": "ferm. volontaire"})
t5.loc["Total"] = t5.sum()
t5 = t5.astype(int)
t5["% inexpl."] = (100 * t5["inexpliquee"] / t5["sorties"]).map(lambda x: f"{x:.1f}")
unexp = exits[exits["motif"] == "inexpliquee"]
unexp_cls = last_class.reindex(unexp.index).value_counts(normalize=True)
n_fail_hist_only = int(((exits["motif"] == "faillite") & ~exits["in_failures"]).sum())
absent = exits[(exits["motif"] == "faillite") & ~any_fail]  # faillites jamais presentes dans failures
absent_thrift = last_class.reindex(absent.index).isin(THRIFT).mean()
absent_9094 = absent["year"].between(1990, 1994).mean()
fail_in_panel = f85.loc[f85["RESTYPE"] == "FAILURE", "CERT"].dropna().astype(int).isin(g.index.astype(int)).mean()

R += ["## 5. Sorties du panel (figure : figures/3a_sorties_par_motif.png)", "",
      f"{fmt_int(len(g))} CERT distincts ; {fmt_int(len(exits))} sortis avant {LAST_LBL}. {fmt_int(n_gaps)} banques ont des trous "
      "(trimestres manquants entre premiere et derniere apparition). Rapprochement par CERT, evenement entre 1 trimestre avant et "
      "13 mois apres le dernier REPDTE ; priorite faillite > fusion > fermeture > changement de CERT.", ""]
R += md_table(t5, "periode")
R += ["", f"Sans condition de date : {pct(any_fail.mean())} % des sorties sont dans failures, {pct(any_hist.mean())} % ont un code de sortie dans history. "
      f"{fmt_int(n_fail_hist_only)} faillites ne sont reperees que via history (codes 2xx), dont {fmt_int(len(absent))} totalement absentes de failures : "
      f"{pct(absent_thrift)} % de caisses d'epargne, {pct(absent_9094)} % fermees en 1990-94 (epoque RTC). "
      f"{pct(fail_in_panel)} % des faillites (FAILURE) depuis 1985 ont leur CERT dans le panel. "
      f"Les {fmt_int(len(unexp))} sorties inexpliquees sont a {pct((unexp['year'] <= 1989).mean())} % en 1985-89 ; classe : "
      + ", ".join(f"{k} {pct(v)} %" for k, v in unexp_cls.head(4).items()) + ".", ""]

# ---------------------------------------------------------------------------
# Q6. Pertes par type de pret
# ---------------------------------------------------------------------------
print("Q6 pertes par type...")
tcols = ["NTLNLS", "NTRE", "NTCI", "NTCON", "NTAG", "NTRERES", "NTRENRES", "NTRECONS", "NTREMULT", "NTREAG",
         "NTCRCD", "NTAUTO", "LNLSGR", "LNRE", "LNCI", "LNCON", "LNAG"]
rows6 = {}
for y in years_all + ([LAST.year] if LAST.month != 12 else []):
    d = q4(y) if q4(y) in FILES else LAST
    s = read_q(d, tcols).sum()
    rows6[y if d.month == 12 else LAST_LBL] = {
        "types / total": (s["NTRE"] + s["NTCI"] + s["NTCON"] + s["NTAG"]) / s["NTLNLS"],
        "sous-types RE / NTRE": (s["NTRERES"] + s["NTRENRES"] + s["NTRECONS"] + s["NTREMULT"] + s["NTREAG"]) / s["NTRE"],
        "cartes+auto / NTCON": (s["NTCRCD"] + s["NTAUTO"]) / s["NTCON"],
        "encours 4 types / LNLSGR": (s["LNRE"] + s["LNCI"] + s["LNCON"] + s["LNAG"]) / s["LNLSGR"],
    }
t6 = pd.DataFrame(rows6).T
bad = t6[(t6["types / total"] - 1).abs() > 0.05]
d89 = read_q(q4(1989), ["NTLNLS", "NTRE", "NTCI", "NTCON", "NTAG"])
gap89 = (d89["NTLNLS"] - d89[["NTRE", "NTCI", "NTCON", "NTAG"]].sum(axis=1)).sort_values(ascending=False)
top10_gap89 = gap89.head(10).sum() / gap89.sum()

fig, ax = plt.subplots(figsize=(9, 3.4))
xs = [int(str(i)[:4]) for i in t6.index]
ax.plot(xs, t6["types / total"], color=C[0], lw=2, label="pertes RE+CI+CON+AG / NTLNLS")
ax.plot(xs, t6["encours 4 types / LNLSGR"], color=C[1], lw=2, label="encours RE+CI+CON+AG / LNLSGR")
ax.axhspan(0.95, 1.05, color=GRID, alpha=0.6, lw=0)
ax.set_title("Part du total couverte par les 4 grands types de prets (agregat, T4)", loc="left", color=INK)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "3a_pertes_par_type.png", dpi=130)
plt.close(fig)

dec = t6.copy()
dec.index = [str(i) for i in dec.index]
pick = [i for i in dec.index if i in {"1985", "1989", "1992", "2008", LAST_LBL}]
R += ["## 6. Pertes par type de pret vs total (figure : figures/3a_pertes_par_type.png)", "",
      "Somme sur toutes les banques, cumul annuel au T4. Pas de champ « autres prets » dans notre liste : le complement = "
      "baux, prets aux institutions financieres, a l'etranger, etc.", ""]
R += md_table(dec.loc[pick].map(lambda v: f"{100 * v:.1f} %"), "annee")
R += ["", "Annees ou l'ecart pertes par type / total depasse 5 % : "
      + (", ".join(f"{i} ({100 * (v - 1):+.1f} %)" for i, v in bad["types / total"].items()) if len(bad) else "aucune") + ". "
      f"En 1989, les 10 banques au plus gros ecart en expliquent {pct(top10_gap89)} % (Bank of America, Morgan Guaranty, Citibank, Chase...) : "
      "pertes probablement sur prets a l'etranger (crise de la dette des pays emergents), hors des 4 types. "
      "Sous-types de l'immobilier inexistants avant 1991. La part des encours hors des 4 types monte depuis 2015 "
      "(prets aux institutions financieres non bancaires notamment).", ""]

# ---------------------------------------------------------------------------
# Q7. Distribution de NTLNLSQR
# ---------------------------------------------------------------------------
print("Q7 distribution NTLNLSQR...")
d7 = load(["CERT", "REPDTE", "NAME", "NTLNLSQR", "NTLNLSQ", "LNLSGR"])
v = d7["NTLNLSQR"]
qs = [0.01, 0.05, 0.5, 0.95, 0.99, 0.999]


def pct_row(s: pd.Series) -> dict:
    s = s.dropna()
    out = {f"p{q * 100:g}": f"{s.quantile(q):.2f}" for q in qs}
    out.update({"% < 0": f"{100 * (s < 0).mean():.1f}", "% = 0": f"{100 * (s == 0).mean():.1f}",
                "max": f"{s.max():,.0f}", "n": fmt_int(len(s))})
    return out


t7 = pd.DataFrame({
    "toutes": pct_row(v),
    "LNLSGR >= 10 M$": pct_row(v[d7["LNLSGR"] >= 10_000]),
    "LNLSGR < 1 M$": pct_row(v[d7["LNLSGR"] < 1_000]),
}).T
top = d7.nlargest(10, "NTLNLSQR")[["REPDTE", "CERT", "NAME", "NTLNLSQR", "NTLNLSQ", "LNLSGR"]].copy()
top["REPDTE"] = top["REPDTE"].dt.strftime("%Y-%m")
top["NAME"] = top["NAME"].str.slice(0, 28)
top["NTLNLSQR"] = top["NTLNLSQR"].map(lambda x: f"{x:,.0f}")
top = top.set_index("REPDTE")

top["NTLNLSQ"] = top["NTLNLSQ"].map(fmt_int)
top["LNLSGR"] = top["LNLSGR"].map(fmt_int)
R += ["## 7. Distribution de NTLNLSQR (taux trimestriel annualise, %, toutes lignes 1985-" + LAST_LBL + ")", "",
      f"NaN : {pct(v.isna().mean())} % des lignes (banques sans prets). Montants LNLSGR et NTLNLSQ en milliers de $.", ""]
R += md_table(t7, "")
R += ["", "Les 10 plus grosses valeurs (toutes des banques sans portefeuille de prets : ratio sur un denominateur quasi nul) :", ""]
R += md_table(top, "date")
R += [""]

# ---------------------------------------------------------------------------
# Decisions suggerees (non appliquees)
# ---------------------------------------------------------------------------
share_fail = (exits["motif"] == "faillite").mean()
R += ["## Decisions suggerees (A VALIDER avec Sam, rien n'est applique)", "",
      "**Piege 4 (faillites, biais du survivant)**",
      f"- Motif de sortie : failures (CERT, date proche) puis history (OUT_CERT ; {sorted(FAIL_CODES)} = faillite, "
      f"{sorted(MERGER_CODES)} = fusion, 240 = fermeture volontaire). Faillites = {pct(share_fail)} % des sorties, 98 % des sorties expliquees.",
      "- Garder les banques en faillite jusqu'a leur dernier rapport, cible sur les trimestres disponibles (minimum a fixer, 2 suggere) + indicateur « faillite dans les 4 trimestres ».",
      "- Compter les faillites vues seulement dans history (caisses d'epargne FSLIC/RTC) comme des faillites. Sorties inexpliquees (2 %, surtout 1985-89) : motif « autre », pas de cible inventee.",
      "**Piege 6 (categories de prets stables)**",
      "- 4 familles stables depuis 1985 : immobilier (NTRE/LNRE), entreprises (NTCI/LNCI), consommation (NTCON/LNCON), « autres » = total - somme des trois. "
      "NTAG etant quasi vide, les pertes agricoles hors immobilier restent dans « autres ».",
      "- Sous-types de l'immobilier (residentiel, CRE, construction) seulement depuis 1991-92 ; NTAUTO/LNAUTO depuis 2011 ; NTCRCD trop rare, a laisser dans la consommation.",
      "- Garder le poste « autres » (19-28 % des pertes en 1987-91, banques internationales) pour que la somme par type reconstruise le total.",
      "**Piege 7 (caisses d'epargne)**",
      "- 1985-89 : les classes SB et SL (90 % des caisses d'epargne) n'ont aucune perte declaree (0 partout ; SI oui) : pertes en NaN, pas 0, "
      "et pas de cible pour SB/SL avant 1990 (leur historique commence en 1990).",
      "- 1990-2011 vs 2012+ : couverture comparable (tableau 2), pas de rupture nette en 2012 : pas de traitement special apres 1990, mais un indicateur caisse d'epargne.",
      "- Plus generalement : un champ a 0 pour tout un groupe de banques un trimestre donne = non declare (NaN). Capital pondere manquant depuis 2020 (CBLR) : indicateur + levier RBC1AAJ.",
      ]

# Rapport court : pas de ligne vide juste apres un titre de section
lines = [ln for i, ln in enumerate(R) if not (ln == "" and i > 0 and R[i - 1].startswith("## "))]
(DOCS / "exploration_3a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Rapport : docs/exploration_3a.md ({len(lines)} lignes) ; figures dans docs/figures/")
