# Brique 4 : modele agrege par taille (FRED)
Genere par `uv run python -m srt_ml.agg_model run` (src/srt_ml/agg_model.py). Cible : taux de pertes moyen du groupe sur t+1..t+4 (%, series Fed desaisonnalisees). Date de decision = fin de t + 60 j ; decalages de config/features.yaml (pertes, retards, HPI, PIB : t-1 ; reste : t). Previsions 2000Q1 -> 2026Q3, fenetre croissante depuis 1986Q2, trou de 4 trimestres, hyperparametres rechoisis chaque T1 par validation chronologique interne. Prevision = data/processed/agg_forecasts.parquet.

## Erreurs hors echantillon (realise connu : previsions 2000T1-2025Q2)
RMSE, MAE en points de %. R2 = 1 - SSE modele / SSE naif (> 0 : bat le naif). Periodes selon la date de prevision.
| groupe | modele | RMSE | MAE | R2 | R2 2000-06 | R2 crise 2007-10 | R2 2011-19 | R2 Covid 2020-21 | R2 2022-25 |
|---|---|---|---|---|---|---|---|---|---|
| top100 | naif | 0.552 | 0.363 | - | - | - | - | - | - |
| top100 | AR | 0.444 | 0.303 | **+0.36** | +0.35 | +0.26 | +0.61 | -0.68 | +0.78 |
| top100 | ridge | 0.509 | 0.317 | +0.15 | -0.83 | +0.49 | +0.88 | -26.95 | +0.45 |
| top100 | LASSO | 0.568 | 0.368 | -0.06 | -0.79 | +0.30 | +0.83 | -29.45 | -1.44 |
| top100 | random forest | 0.556 | 0.367 | -0.01 | +0.20 | -0.08 | +0.51 | -8.58 | +0.60 |
| hors_top100 | naif | 0.303 | 0.197 | - | - | - | - | - | - |
| hors_top100 | AR | 0.212 | 0.145 | **+0.51** | +0.22 | +0.46 | +0.77 | -2.11 | +0.94 |
| hors_top100 | ridge | 0.216 | 0.145 | +0.49 | +0.47 | +0.55 | +0.68 | -11.41 | -1.78 |
| hors_top100 | LASSO | 0.224 | 0.146 | +0.46 | +0.32 | +0.44 | +0.69 | -3.71 | -1.63 |
| hors_top100 | random forest | 0.293 | 0.209 | +0.07 | -0.39 | +0.08 | +0.28 | -4.60 | -1.12 |
| toutes | naif | 0.495 | 0.324 | - | - | - | - | - | - |
| toutes | AR | 0.337 | 0.233 | **+0.54** | +0.35 | +0.48 | +0.78 | -0.57 | +0.78 |
| toutes | ridge | 0.438 | 0.282 | +0.22 | -0.23 | +0.45 | +0.86 | -22.16 | -0.50 |
| toutes | LASSO | 0.468 | 0.300 | +0.11 | -0.09 | +0.35 | +0.79 | -23.67 | -1.48 |
| toutes | random forest | 0.515 | 0.354 | -0.08 | +0.01 | -0.12 | +0.37 | -7.30 | -0.29 |

RMSE du naif par periode : top100 2000-06 0.27, crise 2007-10 1.13, 2011-19 0.46, Covid 2020-21 0.22, 2022-25 0.22 ; hors_top100 2000-06 0.14, crise 2007-10 0.63, 2011-19 0.25, Covid 2020-21 0.08, 2022-25 0.07 ; toutes 2000-06 0.23, crise 2007-10 1.02, 2011-19 0.41, Covid 2020-21 0.19, 2022-25 0.19
Plancher a 0 (taux agrege jamais negatif) : 26 previsions sur 1605 concernees (AR 0, LASSO 13, random forest 0, ridge 13).

## Effet du retrait de USREC (R2 vs naif : avant -> apres ; avant = avec la recession NBER datee apres coup)
| groupe | modele | 2000-2025 | crise 2007-10 | Covid 2020-21 |
|---|---|---|---|---|
| top100 | AR | +0.36 -> +0.36 | +0.26 -> +0.26 | -0.68 -> -0.68 |
| top100 | ridge | +0.31 -> +0.15 | +0.47 -> +0.49 | -14.98 -> -26.95 |
| top100 | LASSO | +0.09 -> -0.06 | +0.27 -> +0.30 | -18.53 -> -29.45 |
| top100 | random forest | -0.03 -> -0.01 | -0.14 -> -0.08 | -5.49 -> -8.58 |
| hors_top100 | AR | +0.51 -> +0.51 | +0.46 -> +0.46 | -2.11 -> -2.11 |
| hors_top100 | ridge | +0.59 -> +0.49 | +0.64 -> +0.55 | -9.67 -> -11.41 |
| hors_top100 | LASSO | +0.45 -> +0.46 | +0.41 -> +0.44 | -3.78 -> -3.71 |
| hors_top100 | random forest | +0.05 -> +0.07 | +0.09 -> +0.08 | -4.82 -> -4.60 |
| toutes | AR | +0.54 -> +0.54 | +0.48 -> +0.48 | -0.57 -> -0.57 |
| toutes | ridge | +0.36 -> +0.22 | +0.45 -> +0.45 | -11.56 -> -22.16 |
| toutes | LASSO | +0.30 -> +0.11 | +0.35 -> +0.35 | -10.58 -> -23.67 |
| toutes | random forest | -0.06 -> -0.08 | -0.17 -> -0.12 | -3.64 -> -7.30 |

Figures : figures/4_prevision_vs_realise.png, figures/4_coefficients.png (derniere estimation), figures/4_lasso_frequence.png (part des reestimations ou le LASSO garde la variable).
LASSO, % des reestimations ou la variable est gardee : top100 : nco_lag1 92, delinq_lag1 82, unrate_change_yoy 75, fedfunds 66, nco_change_yoy 58, oil_growth_yoy 57, hpi_growth_yoy 56, baa_spread 56 ; hors_top100 : nco_change_yoy 100, delinq_lag1 100, fedfunds 100, mortgage30 82, nco_lag1 81, baa_spread 79, oil_growth_yoy 77, unrate_change_yoy 74, hpi_growth_yoy 68, gdp_growth_yoy 57 ; toutes : delinq_lag1 83, unrate_change_yoy 82, fedfunds 82, nco_lag1 76, hpi_growth_yoy 65, nco_change_yoy 63, oil_growth_yoy 63, baa_spread 61 (variables >= 50 %).

## Lecture (14/11/2026)
- **Qui bat le naif** : l'AR, partout (R2 +0,36 top 100, +0,51 hors top 100, +0,54 toutes), sans macro donc sans effet du retrait de USREC. Ridge proche sur les petites banques (+0,49) ; LASSO faible ; random forest jamais (un arbre ne prevoit pas au-dessus du maximum vu a l'entrainement). Gains surtout en sortie de crise (2011-19) ; AUCUN modele n'anticipe la hausse de 2007-08 (retard d'environ 4 trimestres, figure).
- **Effet de la fuite USREC** : sans elle, le R2 2000-2025 de ridge / LASSO baisse (toutes : +0,36 -> +0,22 et +0,30 -> +0,11) : la fuite flattait ces modeles. La crise 2007-10 bouge peu ; la baisse vient surtout du Covid, ou Sahm monte a 9,4 points (jamais vu a l'entrainement) et pousse les regressions encore plus haut.
- **Covid 2020-21 : la macro seule se trompe quand l'Etat intervient.** Chomage de 3,5 a pres de 15 % (avril 2020), mais pertes en BAISSE (aides aux menages, PPP, moratoires) ; les modeles macro prevoient une vague de pertes jamais venue, puis, quand le chomage rechute, des pertes negatives (plancher a 0 : 26 previsions ridge / LASSO). R2 tres negatifs aussi parce que le naif y est tres bon (RMSE 0,08-0,22).
- **Petites vs grandes banques** (figure de frequence, plus fiable que la derniere estimation) : retards de paiement, tendance des pertes et fed funds gardes dans 100 % des reestimations pour les petites banques, plus le taux hypothecaire (82 %, contre 11 % pour le top 100) : sensibilite immobiliere des petites banques. Top 100 : surtout la perte passee (92 %) et les retards (82 %).
- **Limite du LASSO top 100** : R2 negatif (-0,06) ; a la derniere estimation il ne garde que la perte passee (et rien du tout pour « toutes ») : la penalite est choisie sur les 6 dernieres annees, calmes, de la fenetre, d'ou une prevision presque constante. Ne pas surinterpreter.
- **Reference pour la brique 5** : l'AR (et le naif).

## Limites
- Peu d'observations (51 trimestres d'entrainement en 2000), peu de crises (1990-91, 2008-10 ; Covid atypique). FRED : valeurs revisees et desaisonnalisees d'aujourd'hui (leger avantage d'information). USREC retire (dates NBER annoncees apres coup), remplace par Sahm calcule en temps reel sur le chomage revise. Top 100 Fed defini par holding, composition changeante.
