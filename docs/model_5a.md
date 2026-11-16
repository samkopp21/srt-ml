# Brique 5a : protocole, naif et LASSO par banque
Genere par `uv run python -m srt_ml.evaluation report` apres `run --model naive` et `run --model lasso`. Protocole : docs/protocol_5.md. Previsions : data/processed/bank_forecasts.parquet (702,251 lignes par modele, annees de test 2000-2025). Temps de calcul : naive 29 s, lasso 271 s.

## Erreurs PAR BANQUE (ponderees par weight_quarter, cible non plafonnee, points de %)
| modele | RMSE | MAE | R2 vs naif | R2 2000-06 | R2 crise 2007-10 | R2 2011-19 | R2 Covid 2020-21 | R2 2022-25 |
|---|---|---|---|---|---|---|---|---|
| naif par banque | 0.917 | 0.311 | - | - | - | - | - | - |
| LASSO par banque | 0.871 | 0.324 | +0.10 | -0.03 | +0.26 | +0.37 | +0.12 | -0.63 |
RMSE par periode : naif par banque 2000-06 0.81, crise 2007-10 1.38, 2011-19 0.70, Covid 2020-21 1.14, 2022-25 0.81 ; LASSO par banque 2000-06 0.82, crise 2007-10 1.19, 2011-19 0.55, Covid 2020-21 1.07, 2022-25 1.04. MAE : naif par banque 2000-06 0.27, crise 2007-10 0.63, 2011-19 0.30, Covid 2020-21 0.17, 2022-25 0.16 ; LASSO par banque 2000-06 0.33, crise 2007-10 0.55, 2011-19 0.27, Covid 2020-21 0.33, 2022-25 0.20.
Replis du naif (lignes de test) : nco_rate_4q 99.4%, nco_rate_q 0.64%, mediane d'entrainement 0.000% (1 lignes).
Poids des valeurs extremes : les 0,1 % de lignes les plus mal prevues font 43% de l'erreur carree du naif et 54% de l'erreur carree du LASSO. Indicatif, cible ET previsions plafonnees au plafond du pli : RMSE naif 0.764, LASSO 0.670 ; R2 du LASSO vs naif +0.23.
LASSO : 66 variables gardees au moins une fois sur 67, de 8 a 64 par pli ; penalite au bord de la grille en 2004, 2005, 2006, 2010, 2011. Coefficients standardises moyens (points de pertes pour +1 ecart-type) : provision_rate_4q +0.26, npl_ratio +0.25, share_re -0.21, provision_rate +0.18, share_other -0.10, share_ci -0.08, allowance_ratio +0.06, npl_change_yoy +0.05.

## Erreurs EN DOLLARS (RMSE en points de %, memes trimestres pour tous : 2000T1-2025T2)
Perimetre du controle 3f (banques commerciales, top 100 recalcule chaque trimestre).
| groupe | modele | RMSE | MAE | RMSE 2000-06 | RMSE crise 2007-10 | RMSE 2011-19 | RMSE Covid 2020-21 | RMSE 2022-25 |
|---|---|---|---|---|---|---|---|---|
| top100 | naif par banque | 0.467 | 0.299 | 0.24 | 1.03 | 0.28 | 0.18 | 0.18 |
| top100 | LASSO par banque | 0.412 | 0.280 | 0.28 | 0.84 | 0.13 | 0.58 | 0.16 |
| top100 | AR brique 4 (vs realise FRED) | 0.444 | 0.303 | 0.22 | 0.97 | 0.29 | 0.29 | 0.10 |
| top100 | AR brique 4 (vs realise panel) | 0.443 | 0.299 | 0.21 | 0.97 | 0.28 | 0.29 | 0.11 |
| hors_top100 | naif par banque | 0.259 | 0.148 | 0.10 | 0.59 | 0.16 | 0.06 | 0.06 |
| hors_top100 | LASSO par banque | 0.279 | 0.189 | 0.27 | 0.55 | 0.07 | 0.34 | 0.05 |
| hors_top100 | AR brique 4 (vs realise FRED) | 0.212 | 0.145 | 0.13 | 0.46 | 0.12 | 0.14 | 0.02 |
| hors_top100 | AR brique 4 (vs realise panel) | 0.216 | 0.145 | 0.13 | 0.48 | 0.12 | 0.14 | 0.02 |
| toutes | naif par banque | 0.415 | 0.264 | 0.19 | 0.92 | 0.26 | 0.16 | 0.16 |
| toutes | LASSO par banque | 0.379 | 0.256 | 0.28 | 0.77 | 0.12 | 0.53 | 0.14 |
| toutes | AR brique 4 (vs realise FRED) | 0.337 | 0.233 | 0.18 | 0.74 | 0.19 | 0.24 | 0.09 |
| toutes | AR brique 4 (vs realise panel) | 0.336 | 0.228 | 0.18 | 0.74 | 0.19 | 0.24 | 0.09 |
Ecart de definition, realise panel moins realise FRED (points de %) : top100 biais +0.019, ecart absolu moyen 0.024, correlation 0.999 ; hors_top100 biais +0.012, ecart absolu moyen 0.016, correlation 0.999 ; toutes biais +0.013, ecart absolu moyen 0.018, correlation 0.999.
Prevision agregee du LASSO negative (trimestres) : top100 2, hors_top100 7, toutes 2 sur 102.

Figure : figures/5a_dollars_vs_realise.png. Detail par annee de test : tables/5a_metriques_par_annee.csv.

## Lecture (14/11/2026)
- **Par banque, le LASSO bat le naif de peu en RMSE (R2 +0,10) et perd en MAE.** La RMSE est dominee par une poignee de lignes : des preteurs specialises a pertes enormes et persistantes (ex. CERT 22653 : 60 a 85 % de pertes par an en 2022-23). Le naif les suit (il recopie leurs pertes passees) ; le LASSO, lineaire sur variables plafonnees, ne depasse jamais 8 %. D'ou le R2 de -0,63 en 2022-25 (20 lignes = 63 % de son erreur). Une fois cible et previsions plafonnees, le LASSO bat le naif (R2 +0,24). MAE : la moitie des banques ont des pertes quasi nulles, le naif prevoit zero, le LASSO une moyenne.
- **En dollars, le LASSO par banque agrege ne bat PAS l'AR de la brique 4 dans l'ensemble.** Top 100 : il gagne sur 2000-2025 (0,41 contre 0,44), en crise 2007-10 (0,84 / 0,97) et en 2011-19 (0,13 / 0,29) ; il perd en 2000-06, Covid et 2022-25. Hors top 100 : il perd (0,28 / 0,21), ne gagne qu'en 2011-19, et fait meme moins bien que le naif par banque agrege (0,26). Toutes : il perd (0,38 / 0,34), ne gagne qu'en 2011-19 ; quasi-egalite en crise (0,77 / 0,74).
- **Ou il se trompe** (figure) : 2000-06, biais de -0,25 point, avec une prevision agregee NEGATIVE hors top 100 de 2004T4 a 2005T4 (absurde : taux d'interet au plus bas, coefficients macro extrapoles, plis ou la penalite est presque nulle) ; 2007-09, meme retard que tous les modeles (biais -0,61) ; Covid, pic a 1,3-1,5 % en 2020 (chomage) alors que les pertes baissent, puis prevision negative fin 2021.
- **Ecart de definition panel / FRED : negligeable** (0,02 point, correlation 0,999 ; l'AR a la meme erreur contre les deux realises). En revanche les modeles par banque voient le call report du trimestre t, l'AR seulement les series Fed de t-1 : le naif par banque agrege (0,41) bat deja le naif de la brique 4 (0,50).
- **Variables** : provisions (trimestre et 4 trimestres), prets non performants, part d'immobilier (signe negatif) et de consommation gardees dans les 26 plis ; nco_rate_4q dans 62 % seulement (provisions et prets non performants portent la meme information, en avance) ; interaction chomage 69 %.

## Points douteux
- Penalite instable : 8 a 64 variables gardees selon le pli, au bord de la grille 5 fois (2004-06, 2010-11). Les courbes de validation sont plates ; choisir sur une validation plafonnee donne le meme alpha dans 20 plis sur 26 (les valeurs extremes ne sont donc pas la cause).
- Regle « publiee au plus tard a la date de decision » (<=) plutot que « strictement avant » : voir protocole.
- 2025T3 et 2025T4 : cibles sur 3 et 2 trimestres seulement (annualisees), comptees par banque, pas en dollars.
- Pistes 5b : arbres (non-linearites, pas d'extrapolation macro), modele sur l'ecart au naif, plancher a 0 de la prevision agregee comme en brique 4.
