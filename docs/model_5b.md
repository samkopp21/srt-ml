# Brique 5b : random forest et LightGBM par banque
Genere par `uv run python -m srt_ml.evaluation report` apres `run --model <nom>` pour chaque modele. Protocole : docs/protocol_5.md (inchange depuis 5a, plus le plancher agrege). Temps de calcul des 26 plis : naive 0.5 min, lasso 4.5 min, rf 16.4 min, lgbm 10.4 min, lgbm_huber 13.3 min, lgbm_resid 11.5 min.

## Erreurs PAR BANQUE (ponderees par weight_quarter, cible non plafonnee, points de %)
| modele | RMSE | MAE | R2 vs naif | R2 2000-06 | R2 crise 2007-10 | R2 2011-19 | R2 Covid 2020-21 | R2 2022-25 | RMSE plaf. | R2 plaf. |
|---|---|---|---|---|---|---|---|---|---|---|
| naif | 0.917 | 0.311 | - | - | - | - | - | - | 0.764 | - |
| LASSO | 0.871 | 0.324 | +0.10 | -0.03 | +0.26 | +0.37 | +0.12 | -0.63 | 0.670 | +0.23 |
| random forest | 0.820 | 0.260 | +0.20 | +0.11 | +0.32 | +0.44 | +0.23 | -0.41 | 0.614 | +0.35 |
| LightGBM | 0.798 | 0.264 | +0.24 | +0.19 | +0.33 | +0.44 | +0.26 | -0.24 | 0.607 | +0.37 |
| LightGBM Huber | 0.799 | 0.252 | +0.24 | +0.18 | +0.32 | +0.45 | +0.26 | -0.27 | 0.605 | +0.37 |
| LightGBM ecart au naif | 0.788 | 0.261 | +0.26 | +0.29 | +0.28 | +0.43 | +0.00 | +0.12 | 0.614 | +0.35 |
« plaf. » = indicatif, cible ET previsions ramenees au plafond du pli (retire l'effet des preteurs specialises a pertes extremes). Hyperparametres retenus : LightGBM : arbres 104 (de 19 a 373), feuilles 31, STALP garde dans 2 pli(s) ; LightGBM Huber : arbres 234 (de 46 a 725), feuilles 31, STALP garde dans 2 pli(s) ; LightGBM ecart au naif : arbres 182 (de 62 a 423), feuilles 31, STALP garde dans 1 pli(s) ; random forest : feuille min 25 dans 25 pli(s), feuille min 100 dans 1 pli(s), 150 arbres de 50,000 lignes.

## Erreurs EN DOLLARS (points de %, memes trimestres pour tous : 2000T1-2025T2, 102 trimestres)
Perimetre du controle 3f. Prevision agregee PLANCHEE A 0 pour tous les modeles (pas les previsions par banque) ; « sans pl. » = RMSE sans plancher ; « < 0 » = trimestres ou le plancher a joue. AR juge contre le realise FRED (contre le realise du panel : meme erreur a 0,01 pres, voir 5a).
| groupe | modele | RMSE | sans pl. | < 0 | MAE | RMSE 2000-06 | RMSE crise 2007-10 | RMSE 2011-19 | RMSE Covid 2020-21 | RMSE 2022-25 |
|---|---|---|---|---|---|---|---|---|---|---|
| top100 | naif | 0.467 | 0.467 | 0 | 0.299 | 0.24 | 1.03 | 0.28 | 0.18 | 0.18 |
| top100 | LASSO | 0.411 | 0.412 | 2 | 0.279 | 0.28 | 0.84 | 0.13 | 0.57 | 0.16 |
| top100 | random forest | 0.295 | 0.295 | 0 | 0.187 | 0.19 | 0.62 | 0.09 | 0.40 | 0.09 |
| top100 | LightGBM | 0.313 | 0.313 | 0 | 0.192 | 0.18 | 0.66 | 0.08 | 0.45 | 0.11 |
| top100 | LightGBM Huber | 0.329 | 0.329 | 0 | 0.205 | 0.19 | 0.69 | 0.09 | 0.48 | 0.13 |
| top100 | LightGBM ecart au naif | 0.364 | 0.364 | 0 | 0.227 | 0.17 | 0.79 | 0.14 | 0.46 | 0.15 |
| top100 | AR brique 4 | 0.444 | 0.444 | 0 | 0.303 | 0.22 | 0.97 | 0.29 | 0.29 | 0.10 |
| hors_top100 | naif | 0.259 | 0.259 | 0 | 0.148 | 0.10 | 0.59 | 0.16 | 0.06 | 0.06 |
| hors_top100 | LASSO | 0.273 | 0.279 | 7 | 0.182 | 0.25 | 0.55 | 0.07 | 0.33 | 0.05 |
| hors_top100 | random forest | 0.217 | 0.217 | 0 | 0.136 | 0.11 | 0.47 | 0.13 | 0.19 | 0.02 |
| hors_top100 | LightGBM | 0.211 | 0.211 | 0 | 0.133 | 0.11 | 0.46 | 0.12 | 0.20 | 0.03 |
| hors_top100 | LightGBM Huber | 0.215 | 0.215 | 0 | 0.129 | 0.11 | 0.47 | 0.11 | 0.21 | 0.04 |
| hors_top100 | LightGBM ecart au naif | 0.214 | 0.214 | 0 | 0.127 | 0.08 | 0.47 | 0.12 | 0.19 | 0.03 |
| hors_top100 | AR brique 4 | 0.212 | 0.212 | 0 | 0.145 | 0.13 | 0.46 | 0.12 | 0.14 | 0.02 |
| toutes | naif | 0.415 | 0.415 | 0 | 0.264 | 0.19 | 0.92 | 0.26 | 0.16 | 0.16 |
| toutes | LASSO | 0.378 | 0.379 | 2 | 0.255 | 0.28 | 0.77 | 0.12 | 0.52 | 0.14 |
| toutes | random forest | 0.274 | 0.274 | 0 | 0.173 | 0.16 | 0.58 | 0.10 | 0.36 | 0.07 |
| toutes | LightGBM | 0.286 | 0.286 | 0 | 0.176 | 0.16 | 0.61 | 0.09 | 0.40 | 0.09 |
| toutes | LightGBM Huber | 0.299 | 0.299 | 0 | 0.187 | 0.16 | 0.64 | 0.09 | 0.43 | 0.11 |
| toutes | LightGBM ecart au naif | 0.327 | 0.327 | 0 | 0.203 | 0.14 | 0.72 | 0.13 | 0.40 | 0.12 |
| toutes | AR brique 4 | 0.337 | 0.337 | 0 | 0.233 | 0.18 | 0.74 | 0.19 | 0.24 | 0.09 |
Battent l'AR, top100 : naif (2011-19, Covid 2020-21) ; LASSO (2000-2025, crise 2007-10, 2011-19) ; random forest (2000-2025, 2000-06, crise 2007-10, 2011-19, 2022-25) ; LightGBM (2000-2025, 2000-06, crise 2007-10, 2011-19) ; LightGBM Huber (2000-2025, 2000-06, crise 2007-10, 2011-19) ; LightGBM ecart au naif (2000-2025, 2000-06, crise 2007-10, 2011-19).
Battent l'AR, hors_top100 : naif (2000-06, Covid 2020-21) ; LASSO (2011-19) ; random forest (2000-06, 2022-25) ; LightGBM (2000-2025, 2000-06, crise 2007-10, 2011-19) ; LightGBM Huber (2000-06, 2011-19) ; LightGBM ecart au naif (2000-06).
Battent l'AR, toutes : naif (Covid 2020-21) ; LASSO (2011-19) ; random forest (2000-2025, 2000-06, crise 2007-10, 2011-19, 2022-25) ; LightGBM (2000-2025, 2000-06, crise 2007-10, 2011-19) ; LightGBM Huber (2000-2025, 2000-06, crise 2007-10, 2011-19) ; LightGBM ecart au naif (2000-2025, 2000-06, crise 2007-10, 2011-19).

Figure : figures/5b_dollars_vs_realise.png (meilleur LightGBM en dollars, toutes banques : LightGBM). Detail par annee : tables/5b_metriques_par_annee.csv.

## Lecture (14/11/2026)
- **Par banque, les arbres battent nettement le naif et le LASSO.** Meilleur : LightGBM sur l'ecart au naif (RMSE 0,788, R2 +0,26 contre +0,10 pour le LASSO) ; LightGBM et Huber +0,24 ; random forest +0,20. L'ecart au naif est le seul a battre le naif en 2022-25 (+0,12 : il suit les preteurs specialises a pertes extremes, les autres restent sous 14 %), mais n'apporte rien pendant le Covid (0,00). Huber : meilleure MAE (0,252), meme RMSE que LightGBM.
- **En dollars, les arbres battent l'AR sur 2000-2025 pour le top 100 et pour toutes les banques.** Toutes : random forest 0,274, LightGBM 0,286, AR 0,337 (R2 vs naif +0,56 / +0,52 / +0,34). Top 100 : 0,295 / 0,313 contre 0,444. Hors top 100 : egalite (LightGBM 0,211, AR 0,212, random forest 0,217). Gains en 2000-06, crise 2007-10 et 2011-19 ; defaite pendant le Covid ; egalite en 2022-25.
- **2007-08 : pas d'anticipation, seulement moins de retard.** Fin 2007, prevision toutes banques 0,81-0,87 % pour un realise de 1,40 % ; biais 2007-08 de -0,61 point (AR -0,76, naif -0,84). La prevision ressemble le plus au realise d'il y a 2 trimestres (4 pour le naif) : la hausse est vue une fois dans les comptes des banques (prets non performants, provisions), pas avant.
- **Covid : faux pic, plus petit que celui du LASSO.** 2020T2 : prevision 1,0-1,15 % (LASSO 1,32, AR 0,67) pour un realise de 0,36 % ; biais 2020 de +0,47 a +0,57 point (AR +0,26, naif +0,16). D'ou la defaite contre l'AR (RMSE 0,36-0,43 contre 0,24). 2021 : retour correct (biais +0,02 a +0,06).
- **Plancher agrege** : ne joue que pour le LASSO (2 trimestres pour le top 100 et toutes, 7 hors top 100 ; RMSE hors top 100 0,279 -> 0,273). Aucune prevision agregee negative avec les arbres.
- **STALP** n'ameliore la validation interne que dans 1 ou 2 plis sur 26 : la region suffit.

## Points douteux
- Random forest contre LightGBM en dollars (0,274 / 0,286) : ecart petit, joue sur une quinzaine de trimestres de crise et quelques tres grandes banques ; par banque LightGBM est devant. Ne pas conclure.
- Avantage d'information (deja vu en 5a) : les modeles par banque lisent le call report de t, l'AR les series Fed de t-1. Une partie du gain en crise vient de ce trimestre d'avance, pas du modele.
- Nombre d'arbres instable (LightGBM 19 a 373, Huber 46 a 725) : l'arret precoce se fait sur une validation interne dominee par quelques lignes extremes. Pour tenir le temps : hyperparametres cherches sur 25 % des lignes (tirage stratifie par trimestre) ; random forest = 150 arbres de 50 000 lignes chacun.
- Ecart au naif : le naif est ramene aux bornes de la cible plafonnee pour l'entrainement (sinon le plafond cree de faux ecarts de -66 points) ; la variante sans ce bornage n'a pas ete testee. Huber : seuil fixe a 2 points, non optimise.
- R2 par banque negatif en 2022-25 pour random forest, LightGBM et Huber (-0,24 a -0,41) : memes preteurs specialises qu'en 5a (ex. CERT 22653).
