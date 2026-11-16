# Brique 5c : robustesse, importance des variables, modele de production
Genere par `uv run python -m srt_ml.robustness report` (etapes : ar, ens, shap, periods, survivor ; code : src/srt_ml/robustness.py, report_5c.py, production.py). Protocole : docs/protocol_5.md, inchange.

## Tableau recapitulatif (hors echantillon, 2000-2025)
RMSE en points de %. « $ » = prevision agregee en dollars (perimetre 3f, plancher a 0, 102 trimestres 2000T1-2025T2), toutes banques par periode, puis top 100 et hors top 100 sur 2000-2025.
| modele | par banque RMSE | R2 vs naif | $ toutes | $ 2000-06 | $ crise 2007-10 | $ 2011-19 | $ Covid 2020-21 | $ 2022-25 | $ top 100 | $ hors top 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| naif | 0.917 | - | 0.415 | 0.19 | 0.92 | 0.26 | 0.16 | 0.16 | 0.467 | 0.259 |
| LASSO | 0.871 | +0.10 | 0.378 | 0.28 | 0.77 | 0.12 | 0.52 | 0.14 | 0.411 | 0.273 |
| random forest | 0.820 | +0.20 | 0.274 | 0.16 | 0.58 | 0.10 | 0.36 | 0.07 | 0.295 | 0.217 |
| LightGBM (lgbm) | 0.798 | +0.24 | 0.286 | 0.16 | 0.61 | 0.09 | 0.40 | 0.09 | 0.313 | 0.211 |
| LightGBM Huber | 0.799 | +0.24 | 0.299 | 0.16 | 0.64 | 0.09 | 0.43 | 0.11 | 0.329 | 0.215 |
| LightGBM ecart au naif | 0.788 | +0.26 | 0.327 | 0.14 | 0.72 | 0.13 | 0.40 | 0.12 | 0.364 | 0.214 |
| ens = lgbm + rf | 0.806 | +0.23 | 0.278 | 0.16 | 0.59 | 0.09 | 0.38 | 0.08 | 0.302 | 0.213 |
| AR brique 4 (Fed, t-1) | - | - | 0.337 | 0.18 | 0.74 | 0.19 | 0.24 | 0.09 | 0.444 | 0.212 |
| AR panel (t-1) | - | - | 0.355 | 0.19 | 0.77 | 0.20 | 0.29 | 0.09 | 0.435 | 0.221 |
| AR panel (t) | - | - | 0.279 | 0.15 | 0.63 | 0.14 | 0.19 | 0.08 | 0.356 | 0.148 |

## 1. Test equitable contre l'AR
- AR panel = l'AR de la brique 4 (1, 2 ou 4 retards) sur le taux de pertes agrege du panel, plis annuels du protocole, desaisonnalise en temps reel (facteurs estimes sur les taux connus a la date de decision du pli). (t) : taux du trimestre t connu, comme pour les modeles par banque ; (t-1) : comme les series Fed. Sans desaisonnalisation, AR panel (t) : toutes 0.314, top 100 0.350, hors top 100 0.228.
- top100, RMSE par periode (2000-06 / crise 2007-10 / 2011-19 / Covid 2020-21 / 2022-25) : AR panel (t) 0.19 / 0.78 / 0.22 / 0.22 / 0.09 ; LightGBM 0.18 / 0.66 / 0.08 / 0.45 / 0.11 ; random forest 0.19 / 0.62 / 0.09 / 0.40 / 0.09.
- hors_top100, RMSE par periode (2000-06 / crise 2007-10 / 2011-19 / Covid 2020-21 / 2022-25) : AR panel (t) 0.10 / 0.31 / 0.09 / 0.09 / 0.03 ; LightGBM 0.11 / 0.46 / 0.12 / 0.20 / 0.03 ; random forest 0.11 / 0.47 / 0.13 / 0.19 / 0.02.
- **Conclusion : en dollars, le gain de lgbm sur l'AR de la brique 4 vient du trimestre d'avance, pas du detail par banque.** Toutes banques : AR brique 4 0,337 ; le meme AR sur le panel avec la meme information (t-1) 0,355 ; avec le call report de t 0,279 ; lgbm 0,286, rf 0,274, ens 0,278. A information egale, un AR a 1-4 retards fait jeu egal avec les modeles par banque.
- **Par groupe : le detail par banque aide pour le top 100, pas hors top 100.** Top 100 : lgbm 0,313 contre 0,356 (crise et 2011-19 ; mais il perd pendant le Covid). Hors top 100 : l'AR panel (t) est nettement meilleur (0,148 contre 0,211, surtout en crise et pendant le Covid) : l'agregat de milliers de petites banques est tres regulier, sa propre dynamique suffit. Ce que lgbm apporte et que l'AR ne peut pas donner : une prevision PAR BANQUE (R2 +0,24 vs naif, point 3), necessaire au pricer.

## 2. Moyenne lgbm + rf (ens)
- ens est partout entre ses deux membres : par banque 0,806 (lgbm 0,798, rf 0,820) ; en dollars toutes 0,278 (rf 0,274, lgbm 0,286), top 100 0,302, hors top 100 0,213 ; alerte precoce AUC 0,940 (lgbm 0,935, rf 0,941). Pas de gain propre : les deux modeles font les memes erreurs (retard de 2007-08, faux pic Covid). Inutile en production ; rf reste un controle de robustesse.

## 3. Alerte precoce par banque (plis 2007-2011, eval_ pour l'evaluation seulement)
- 917 lignes suivies d'une faillite dans les 4 trimestres sur 154,686 (lignes eligibles : la faillite arrive 3 ou 4 trimestres apres). AUC faillites : lgbm 0.935, naif 0.881 ; AUC decile de pertes realisees le plus eleve : lgbm 0.898, naif 0.819. Rang median des futures faillites : lgbm 97%, naif 94% (autres banques : 50 %). Part des futures faillites dans le decile le plus risque : lgbm 84%, naif 68% ; dans les deux deciles les plus risques : 93% / 84%.
- **Environ un an avant, lgbm classait 84 % des futures faillites dans son decile le plus risque (naif : 68 %).** Il n'anticipe pas la date de la crise (5b), mais il sait QUELLES banques sont fragiles. Limites : une seule crise ; lignes eligibles seulement (les 2 derniers trimestres avant la faillite n'ont pas de cible).

## 4. Importance des variables (SHAP natif LightGBM, toutes les lignes de test des plis 2008, 2015, 2025 : 73,279 lignes)
- Part des familles dans la somme des |SHAP| moyens (plis 2008 / 2015 / 2025 ; hors top 100 / top 100) : banque 82 / 92 / 87 % ; 86 / 89 % ; macro de l'Etat 9 / 4 / 6 % ; 7 / 5 % ; macro nationale 8 / 3 / 7 % ; 7 / 6 % ; calendrier 1 / 0 / 0 % ; 0 / 0 %. Variables qui pesent plus pour le top 100 : provision_rate_4q (27 % contre 23 %), share_con (6 % contre 3 %), provision_rate (9 % contre 8 %) ; plus pour les petites : npl_ratio (14 % contre 9 %), npl_change_yoy (4 % contre 3 %), hpi_growth_yoy (4 % contre 3 %).
- Sens des effets, 8 premieres variables : contribution SHAP moyenne aux deciles 1 / 5 / 10 de la variable [entre crochets : cible moyenne brute par decile, methode 3e] : provision_rate_4q -0,17 / -0,16 / +0,51 [0,10 / 0,19 / 2,14] ; npl_ratio -0,14 / -0,09 / +0,35 [0,11 / 0,26 / 1,98] ; provision_rate -0,05 / -0,05 / +0,22 [0,23 / 0,20 / 1,99] ; nco_rate_4q -0,04 / -0,04 / +0,09 [0,11 / 0,21 / 2,01] ; npl_change_yoy -0,03 / -0,02 / +0,11 [0,57 / 0,21 / 1,53] ; share_re +0,05 / -0,03 / -0,05 [1,29 / 0,40 / 0,23] ; hpi_growth_yoy +0,10 / -0,00 / -0,02 [1,23 / 0,37 / 0,25] ; share_con -0,02 / -0,02 / +0,04 [0,36 / 0,39 / 1,04].
- Le modele lit surtout les comptes de la banque : provisions, prets non performants, pertes passees. La macro (Etat + nationale) pese 17 % en 2008, 7,5 % en 2015, 13 % en 2025 ; le calendrier presque rien. Sens des effets = ceux des relations brutes par decile de 3e (provisions, prets non performants, pertes passees, part de consommation : + ; part d'immobilier, hausse des prix immobiliers de l'Etat : -). Seule difference : npl_change_yoy, en U dans les donnees brutes, est croissant dans le modele (le niveau des prets non performants porte deja l'effet « banque qui sort de crise »).

## 5. Periode d'entrainement (lgbm, annees de test 2010-2025)
| variante | par banque RMSE | R2 vs naif | R2 2010 | R2 2011-19 | R2 Covid 2020-21 | R2 2022-25 | $ toutes | $ 2010 | $ 2011-19 | $ Covid 2020-21 | $ 2022-25 | $ top 100 | $ hors top 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) depuis 1985, trimestres egalises | 0.735 | +0.24 | +0.44 | +0.44 | +0.26 | -0.24 | 0.241 | 0.70 | 0.09 | 0.40 | 0.09 | 0.274 | 0.138 |
| (b) depuis 2000 | 0.752 | +0.20 | +0.35 | +0.41 | +0.27 | -0.30 | 0.367 | 1.26 | 0.12 | 0.42 | 0.08 | 0.417 | 0.206 |
| (c) depuis 1985, demi-vie 10 ans | 0.734 | +0.24 | +0.42 | +0.43 | +0.26 | -0.22 | 0.254 | 0.70 | 0.10 | 0.43 | 0.10 | 0.288 | 0.150 |
- **Recommandation : garder (a), depuis 1985 avec trimestres egalises.** (b) est moins bonne par banque et surtout en dollars (0,367 contre 0,241 ; 2010 : 1,26 contre 0,70) : sans 1985-92 le modele n'a vu qu'une crise et la prolonge trop. (c) fait jeu egal par banque (0,734 / 0,735) et un peu moins bien en dollars (0,254) : aucun gain a oublier le passe, et un reglage de plus a justifier. Les trois font le meme faux pic Covid et surestiment 2010T1 (3,3 a 4,0 % prevus pour 2,4 %).

## 6. Biais du survivant
- Cible « au moins 1 trimestre de futur » pour toutes les banques (targets_min1.parquet) : 21,262 lignes eligibles en plus (1,442,934 -> 1,464,196), lignes pre-faillite eligibles 4,524 -> 7,280. lgbm reentraine (26 plis), sur les 702,251 lignes de test communes : correlation des previsions 0.989, ecart absolu moyen 0.047 point, RMSE par banque 0.798 -> 0.796. Lignes pre-faillite communes (1,131) : prevision moyenne 3,20 % -> 3,38 % pour un realise de 5,71 % (RMSE 5,52 -> 5,45). Lignes ajoutees dans les annees de test (6,953, dont 574 a un trimestre de la faillite) : prevu 4,15 %, realise 6,23 % avant faillite ; prevu 0,42 %, realise 0,48 % sinon (surtout des fusions).
- Cout FDIC, 572 faillites a cout connu ayant une prevision hors echantillon environ un an avant : cout / encours de prets, mediane 26 % (en dollars : 12 %) ; pertes declarees sur l'annee, mediane 4,6 % (en dollars 3,0 %) ; prevision lgbm, mediane 2,7 % (en dollars 1,2 %).
- **La regle « 2 trimestres minimum » de 3d ne change presque rien : on la garde** (variante : en dollars toutes banques 0,286 -> 0,282, AUC faillites 0,935 -> 0,939). Mais dans les deux variantes le modele SOUS-ESTIME les banques proches de la faillite (3,2 a 3,4 % prevus pour 5,7 % declares), et les pertes declarees sont loin du cout final pour la FDIC (mediane 26 % des prets, environ 10 fois la prevision). Ordre de grandeur seulement : ce cout couvre la liquidation de toute la banque, pas les seules pertes de credit.

## Modele de production
- **Modele retenu : lgbm (LightGBM, erreur quadratique), fenetre depuis 1985, poids weight_quarter (variante a).** Meilleur compromis des modeles par banque (par banque et en dollars), tres bon classement des banques fragiles, rapide ; rf donne les memes conclusions partout.
- Commande : `uv run python -m srt_ml.production train` (33 s ; `info` pour le resume). Meme protocole que les plis (evaluation.fit_at) : date de decision = dernier call report + 60 jours (29/08/2026) ; entrainement jusqu'a la derniere cible entierement publiee (30/06/2025 : 1 434 573 lignes) ; hyperparametres choisis sur les 12 derniers trimestres (134 arbres, 31 feuilles). Fichiers : models/lgbm_total.txt (arbres, 0,5 Mo) et models/lgbm_total.json (variables, modalites, dates), hors data/ pour pouvoir etre versionnes ; relecture : `production.load()` puis `predict(X)`. A relancer apres chaque mise a jour des donnees.
- Prevision actuelle (call reports du 30/06/2026, pertes des 4 trimestres suivants) : toutes banques 0,57 %, top 100 0,63 %, hors top 100 0,32 %.
- Piste pour 5d / le pricer : recaler le NIVEAU de lgbm hors top 100 sur l'AR panel (t). Essai rapide 2000-2025 (non garde dans le code) : hors top 100 0,211 -> 0,148 en dollars, par banque 0,798 -> 0,788 ; a ne pas faire pour le top 100 (0,313 -> 0,356).

## Points douteux
- Point 1 : la conclusion depend de la desaisonnalisation « maison » de l'AR panel (rapport a la moyenne mobile, facteurs figes par pli) : sans elle, lgbm gagne dans les trois groupes. Deux controles vont dans le sens de la conclusion : l'AR panel (t-1) retrouve l'AR brique 4 (0,355 / 0,337), et le meme AR sur la serie Fed desaisonnalisee supposee connue en t donne 0,254 (essai ponctuel).
- Le decalage d'un trimestre des series Fed (choix de 3e) est peut-etre trop prudent : si la Fed publie ses taux moins de 60 jours apres la fin du trimestre, l'AR de la brique 4 avait droit a t. A verifier (calendrier de publication) avant de dire au prof que « lgbm bat l'AR ».
- Alerte precoce : le naif est deja bon (AUC 0,88) ; l'essentiel du signal est dans les pertes passees et les prets non performants, et tout repose sur les faillites de 2008-2011.
- SHAP : 3 plis ; l'importance dit ce que le modele utilise, pas une causalite (provisions et prets non performants sont correles, leur partage est en partie arbitraire). Macro faible ne veut pas dire macro inutile : elle est deja dans les comptes des banques quand on les lit. Top 100 = 1 131 lignes seulement.
- Periodes : 16 annees de test, une seule sortie de crise (2010), ou se joue presque tout l'ecart de (b). Aucune variante ne corrige le faux pic Covid (0,40 a 0,43), principal defaut du modele retenu.

Figures : figures/5c_importance.png, figures/5c_alerte_precoce.png, figures/5c_periodes.png.
