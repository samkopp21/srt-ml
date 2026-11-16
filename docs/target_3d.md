# 3d : la cible (pertes nettes des 4 trimestres suivants, panel 1985Q1-2026Q2)
Genere par `uv run python -m srt_ml.target build` (src/srt_ml/target.py). Table : data/processed/targets.parquet, une ligne par CERT x REPDTE.
Cible = pertes t+1..t+n / encours moyen t..t+n x 4/n x 100, n >= 2 trimestres consecutifs. Dollars de 2026Q3 (dernier trimestre CPI complet).

## Entonnoir (premier motif rencontre ; aucune ligne supprimee de la table)
| etape | lignes retirees | lignes restantes | banques restantes |
|---|---|---|---|
| depart | | 1,610,856 | 23,568 |
| - no_future | 46,867 | 1,563,989 | 23,114 |
| - thrift_pre1990 | 58,082 | 1,505,907 | 22,079 |
| - missing_nco | 13,402 | 1,492,505 | 21,951 |
| - micro_bank | 49,571 | 1,442,934 | 21,446 |
Eligibles : 1,442,934 lignes (89.6%). « missing_nco » inclut 4 lignes ou c'est un encours futur (et non une perte) qui manque. Les banques sans prets (encours 0) a pertes completes sont comptees en micro_bank.

## Part de lignes eligibles par decennie
| 1980s | 1990s | 2000s | 2010s | 2020s |
|---|---|---|---|---|
| 76.2% | 92.9% | 94.1% | 94.9% | 88.5% |

## Distribution de target_total sur les eligibles (% annualise)
| p1 | p5 | p25 | p50 | p75 | p95 | p99 | p99.9 | % < 0 | % = 0 |
|---|---|---|---|---|---|---|---|---|---|
| -0.44 | -0.07 | 0.01 | 0.14 | 0.48 | 2.27 | 5.78 | 14.37 | 13.3% | 5.8% |
Plafond indicatif (p0.1 / p99.9, global) : [-1.75 ; 14.37]. A recalculer a la brique 5 sur la seule periode d'entrainement.

## Part des lignes eligibles avec une cible par famille
Famille retenue si encours au trimestre t >= 1 M$ de 2026 et >= 2% des encours des familles.
| decennie | re | ci | con | other |
|---|---|---|---|---|
| 1980s | 98.7% | 93.1% | 96.7% | 65.9% |
| 1990s | 99.2% | 82.7% | 89.8% | 53.2% |
| 2000s | 99.2% | 89.0% | 78.5% | 50.7% |
| 2010s | 99.3% | 90.3% | 62.0% | 55.7% |
| 2020s | 99.3% | 91.8% | 53.9% | 56.6% |

## Lignes eligibles avec faillite dans les 4 trimestres (eval_failure_within_4q)
| 1985-1992 | 1993-2007 | 2008-2012 | 2013-2026 |
|---|---|---|---|
| 3,194 | 283 | 933 | 114 |
Pour ces banques la cible est un MINIMUM : les pertes absorbees par la FDIC apres la saisie ne sont pas declarees. Beaucoup de lignes pre-faillite sont exclues (no_future : moins de 2 trimestres de futur) : la variante « minimum 1 trimestre pour toutes les banques » et le test avec le cout des faillites seront faits en robustesse a la brique 5.

Figure : figures/3d_cible_agregee.png (cible agregee en dollars vs moyenne simple, par trimestre t).
