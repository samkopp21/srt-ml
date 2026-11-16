# 3f : controle final de la brique 3
Genere par `uv run python scripts/control_3f.py`. Perimetre Fed = banques commerciales (BKCLASS N, NM, SM), top 100 recalcule parmi elles par ASSET a chaque trimestre. Figures : docs/figures/3f_*.png.
Denominateur retenu : encours du trimestre t (somme des ecarts absolus 0.058 contre 0.061). Sensibilite avec OI : corr 0.999, ecart abs 0.018 (inchange).

## Statistiques (seuils : corr > 0.95, ecart moyen abs < 0.15 pt, sur toute la periode ET chaque decennie)
| controle | groupe | n trim. | corr | ecart abs | ecart signe | corr min decennie | pire decennie (ecart abs) | reussi |
|---|---|---|---|---|---|---|---|---|
| 1. taux trimestriel | top100 | 166 | 0.999 | 0.017 | +0.001 | 0.998 | 2000s (0.034) | OUI |
| 1. taux trimestriel | rest | 166 | 0.995 | 0.023 | -0.007 | 0.980 | 1980s (0.086) | OUI |
| 1. taux trimestriel | all | 166 | 0.999 | 0.018 | -0.005 | 0.990 | 1980s (0.052) | OUI |
| 2. cible t+1..t+4 | top100 | 162 | 0.999 | 0.022 | +0.014 | 0.999 | 2000s (0.046) | OUI |
| 2. cible t+1..t+4 | rest | 162 | 0.996 | 0.023 | +0.007 | 0.950 | 1980s (0.052) | OUI |
| 2. cible t+1..t+4 | all | 162 | 0.999 | 0.018 | +0.008 | 0.987 | 2000s (0.035) | OUI |

## 10 plus gros ecarts (controle 1, panel - Fed, points de %)
| trimestre | groupe | panel | Fed | ecart |
|---|---|---|---|---|
| 1985Q4 | rest | 1.47 | 1.77 | -0.30 |
| 1986Q4 | rest | 1.60 | 1.83 | -0.23 |
| 1985Q2 | rest | 0.76 | 0.94 | -0.18 |
| 1985Q4 | all | 1.22 | 1.38 | -0.16 |
| 1986Q2 | rest | 0.98 | 1.13 | -0.15 |
| 1986Q4 | all | 1.27 | 1.41 | -0.14 |
| 2008Q4 | top100 | 2.06 | 2.18 | -0.12 |
| 1985Q3 | rest | 0.86 | 0.98 | -0.12 |
| 1986Q3 | rest | 1.07 | 1.19 | -0.12 |
| 2008Q3 | top100 | 1.57 | 1.68 | -0.11 |
- 8 des 10 ecarts : hors top 100 en 1985-1986, panel SOUS la Fed (-0,12 a -0,30 pt), surtout aux T4. Pas de pertes manquantes (1 seule ligne commerciale sans perte en 1985-87). Ecart de niveau, pas de forme (corr 1980s 0,98). Hypotheses : la Fed range par holding (des filiales de grands groupes basculent dans le top 100 chez nous, pas chez elle) et a pu integrer des rapports amendes ; l'ecart disparait apres 1987.
- 2008T3-T4, top 100 (-0,11 a -0,12 pt) : notre denominateur est l'encours de FIN de trimestre, qui inclut deja les prets rachetes pendant le trimestre (JPMorgan + Washington Mutual en 2008T3, encours +46 % ; Wells Fargo + Wachovia fin 2008) ; la Fed utilise un encours MOYEN du trimestre.
- Aucun ecart ne depasse 0,3 pt, aucune divergence localisee recente : pas de bug detecte par ce controle.

## Entonnoir (targets.parquet, lignes par filtre et par decennie)
| filtre | lignes | banques touchees | 1980s | 1990s | 2000s | 2010s | 2020s |
|---|---|---|---|---|---|---|---|
| no_future | 46,867 | 23,568 | 8,289 | 15,117 | 7,285 | 5,731 | 10,445 |
| thrift_pre1990 | 58,082 | 3,596 | 58,082 | 0 | 0 | 0 | 0 |
| missing_nco | 13,402 | 288 | 1,041 | 3,946 | 3,743 | 3,035 | 1,637 |
| micro_bank | 49,571 | 4,562 | 15,169 | 17,207 | 10,418 | 4,662 | 2,115 |
| eligible | 1,442,934 | 21,446 | 265,073 | 475,610 | 343,820 | 249,167 | 109,264 |
| total | 1,610,856 | 23,568 | 347,654 | 511,880 | 365,266 | 262,595 | 123,461 |
- 2,122 banques n'ont aucune ligne eligible ; part eligible 89.6%.

## Banques temoins (docs/figures/3f_banque_<CERT>.png)
- JPMorgan : encours +15% au 2023T2 (reprise de First Republic, merger_quarter=True), +46% au 2008T3 (Washington Mutual) ; pic des pertes 3.25 % au 2009Q4 ; 164/166 lignes eligibles.
- Westheimer Memorial (Houston ; choisie parmi 189 petites banques commerciales texanes en faillite 1986-89 : serie la plus longue, sans trou, cout FDIC connu, Houston petrolier) : encours x8 de 1985 a 1989 (croissance tres rapide), pertes faibles puis 6.6 M$ au 1989Q3 (18% des prets en un trimestre), capturees par la cible du 1989T1 (29 %, sur 2 trimestres) : biais du survivant evite ; faillite 1989-12-07, cout FDIC 20.1 M$ ; 17/19 lignes eligibles.
- Colonial : pertes moyennes 0.11 % (2006), 0.33 % (2007), 3.81 % (2008), 4.06 % (2009) ; dernier rapport 2009Q2, faillite 2009-08-14 ; dernieres lignes : eligible, no_future, no_future.
- SVB : dernier rapport 2022Q4, faillite 2023-03-10 ; encours 33 -> 74 Md$ (2019-2022) ; pertes 2022 0.10 % ; 3 dernieres lignes : eligible, no_future, no_future.

## Verdict
- Controle 1 (panel vs Fed) : REUSSI.
- Controle 2 (cible vs Fed t+1..t+4) : REUSSI.
- Entonnoir : REUSSI apres correction du CPI (voir ci-dessous).
- Banques temoins : REUSSI (histoires coherentes avec la realite).
**Anomalie trouvee puis CORRIGEE (validee par Sam)** : CPI d'octobre 2025 jamais publie (shutdown americain) ; target.cpi_factor exigeait 3 mois sur 3, d'ou 2025T4 entier classe micro_bank (0 eligible) et log_assets_2026 vide. Regle desormais : trimestre accepte avec 2 mois sur 3 (moyenne des mois publies), dans target.cpi_factor, reutilise par features.py. Apres `panel build --all` : 4,160 eligibles sur 4,411 lignes au 2025T4.
Autres series FRED de features.yaml : seul octobre 2025 manque (UNRATE et chomage des 51 Etats) ; sans effet, car le chomage est pris au dernier mois du trimestre (decembre). Garde-fous ajoutes dans tests/test_panel.py (>= 80 % d'eligibles par trimestre depuis 1990 ; aucune variable vide a plus de 50 % sur un trimestre ou elle est disponible).
