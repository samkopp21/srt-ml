# 3b : table des sorties de banques (13/11/2026)
Module src/srt_ml/exits.py (`uv run python -m srt_ml.exits build`), table data/processed/bank_exits.parquet (une ligne par CERT), tests tests/test_exits.py (pytest 28/28 au total). Figure : figures/3b_sorties_par_an.png.

## Règles appliquées
Fenêtre de rapprochement : du début du trimestre précédant le dernier call report (last_q) à la fin du 3e trimestre suivant (constantes en tête du module). Ordre : active, puis failures (RESTYPE = FAILURE), puis history (faillite > fusion ou fermeture volontaire, puis événement le plus proche de last_q), sinon other.
Correction nécessaire : pour les codes 240 (fermeture volontaire) et 260, la FDIC laisse OUT_CERT vide et met la banque sortante dans CERT. Sans repli sur CERT, on trouvait 0 fermeture volontaire et 1 022 « other ».

## Résultats
| | banques | % des sorties |
|---|---|---|
| Total des CERT depuis 1985 | 23 568 | |
| Actives (2026Q2) | 4 313 | |
| Sorties | 19 255 | 100 % |
| fusion (merger) | 14 908 | 77,4 % |
| faillite (failure) | 3 447 | 17,9 % |
| fermeture volontaire | 495 | 2,6 % |
| autre (inexpliquée) | 405 | 2,1 % |

Faillites : 2 572 trouvées dans failures, 875 seulement dans history. Parmi ces 875, 704 sont totalement absentes de failures (même chiffre qu'en 3a) : 665 caisses d'épargne (94 %), dont 519 fermées en 1990-94 (époque RTC). Les 171 autres figurent dans failures mais sous le type ASSISTANCE ou avec une date hors fenêtre. La méthode cite « 589 faillites de caisses d'épargne seulement dans history » : je ne retrouve pas ce chiffre exact (665 caisses d'épargne en tout, 519 sur 1990-94), à confirmer. Coût FDIC (failure_cost) connu pour 74 % des faillites.

## Comparaison avec l'exploration 3a (19 255 sorties : 77 % fusions, 18 % faillites, 2 % inexpliquées)
Mêmes 19 255 sorties et mêmes 3 447 faillites. Écarts minimes : fusions 14 908 (vs 14 909), fermetures volontaires 495 (vs 509), autres 405 (vs 388). Explication : la 3a cherchait jusqu'à 13 mois après le dernier rapport, la 3b s'arrête à la fin du 3e trimestre suivant (environ 9 mois) ; une vingtaine d'événements tardifs (surtout des fermetures volontaires) passent donc en « autre ». La 3a appliquait aussi « faillite > fusion > fermeture » strictement, la 3b « faillite d'abord, puis le plus proche », ce qui ne change presque rien.
Les « autres » restent concentrés en 1985-89 (335 sur 405) et chez les caisses d'épargne SL (53 %) : probablement des fermetures de l'ère FSLIC mal tracées dans history. Pas de motif inventé.
Faillites de la table failures depuis 1985 : 2 743 sur 2 777 CERT retrouvées en failure (98,8 %) ; 28 CERT absents du panel, 5 en « other », 1 en « merger ».

## Trous et fenêtre élargie
- 30 banques ont des trous (90 trimestres manquants au total), dont 22 sorties ; seule leur disparition finale compte.
- Écart entre le trimestre de la sortie et last_q, pour les 18 850 sorties datées : 1 trimestre après pour 18 204 (cas normal), même trimestre 46, trimestre précédent 50, 2 trimestres après 506, 3 trimestres après 44.
- Sorties classées grâce à la fenêtre élargie (au-delà d'1 trimestre après last_q) : 550 (321 faillites, 119 fusions, 110 fermetures volontaires). Plus 50 classées grâce au trimestre précédent.

## Cas connus
| banque | CERT | dernier rapport | sortie | source | code | acq_cert | coût (k$) |
|---|---|---|---|---|---|---|---|
| Silicon Valley Bank | 24735 | 2022Q4 | failure 10/03/2023 | failures | 211 | 59331 (First-Citizens) | 18 744 250 |
| First Republic Bank | 59017 | 2023Q1 | failure 01/05/2023 | failures | 211 | 628 (JPMorgan) | 15 495 760 |
| Washington Mutual Bank | 32633 | 2008Q2 | failure 25/09/2008 | failures | vide | vide | 0 |
| IndyMac Bank FSB | 29730 | 2008Q2 | failure 11/07/2008 | failures | 211 | 58912 (OneWest) | 11 979 120 |

WaMu : la table history de la FDIC ne contient aucun événement de faillite pour le CERT 32633 (vérifié), d'où changecode et acq_cert vides ; coût 0 car la reprise par JPMorgan n'a rien coûté au fonds d'assurance.

## Points à garder en tête
- Cette table décrit l'avenir de chaque banque (status, exit_date) : elle sert à calculer la cible (3d) et l'indicateur « faillite dans les 4 trimestres » pour l'évaluation, JAMAIS comme variable d'entrée du modèle (décision 1 après 3a).
- failure_cost servira au test de robustesse prévu par la décision 1 (la cible des banques en faillite est un minimum).
- La barre 2026 ne couvre que les banques disparues après 2026Q1 (année incomplète).
- failure_cost n'existe que pour les faillites trouvées dans failures ; vide pour les 875 vues seulement dans history.
- Les sorties sont datées par l'année du dernier call report dans la figure (pas par la date de l'événement).
