# Brique 5 : protocole d'evaluation des modeles par banque (5a, reutilise en 5b, 5c, 5d)
Code : src/srt_ml/evaluation.py (protocole, metriques, rapport) et src/srt_ml/models.py (modeles). Tests : tests/test_evaluation.py.

## Donnees
- Lignes eligibles du panel (`panel.load(eligible_only=True)`), variables = `panel.feature_columns()` (52).
- Cible : `target_total` (pertes t+1..t+4 / encours moyen, % annualise). Poids : `weight_quarter` (chaque trimestre pese 1 au total).

## Plis : fenetre croissante, un reentrainement par an
- Annee de test Y = 2000 a 2025 : on prevoit les 4 trimestres de Y avec UN modele, entraine une fois.
- Date de decision du pli = date de decision du 1er trimestre teste = 31 mars Y + 60 jours = 30 mai Y.
- Une ligne t entre dans l'entrainement seulement si TOUTE sa fenetre de cible etait publiee a cette date : fin du trimestre t+4 + 60 jours <= date de decision. On exige t+4 meme pour une banque sortie plus tot (sa sortie n'est connue qu'apres).
- Consequence : derniere ligne d'entrainement = 31 mars Y-1 (date limite, affichee a chaque pli et testee). Trou de 4 trimestres avant le T1 teste, jusqu'a 7 avant le T4.
- Choix a signaler : « publiee au plus tard a la date de decision » (<=). La cible de la ligne du 31 mars Y-1 utilise le call report du T1 Y, exactement l'information deja utilisee par les variables de la ligne testee. Passer a « strictement avant » = changer `STRICT_BEFORE` (une ligne d'entrainement en moins par banque).

## Plafonnement de la cible
- Cible d'entrainement plafonnee aux 0,1e et 99,9e centiles, calcules sur les SEULES lignes d'entrainement du pli (jamais le test).
- Les erreurs sont mesurees sur la cible NON plafonnee.

## Hyperparametres
- Choisis a l'interieur de la fenetre d'entrainement : validation = ses 12 derniers trimestres ; entrainement interne = lignes dont la cible etait publiee a la date de decision du 1er trimestre de validation (meme regle, meme trou) ; plafond recalcule sur l'entrainement interne.
- Critere : erreur quadratique ponderee sur la cible non plafonnee (le meme que l'evaluation). Le modele est ensuite reentraine sur toute la fenetre.

## Metriques (par annee de test et par periode : 2000-06, crise 2007-10, 2011-19, Covid 2020-21, 2022-25)
- PAR BANQUE : RMSE et MAE ponderes par `weight_quarter` ; R2 vs naif = 1 - somme des erreurs carrees du modele / celle du naif (> 0 : bat le naif).
- EN DOLLARS, par groupe (top 100, hors top 100, toutes) et par trimestre t :
  - prevision agregee = somme(prevision x encours de prets en t) / somme(encours en t) ;
  - realise agrege = somme(target_total x target_avg_loans) / somme(target_avg_loans) ;
  - puis RMSE, MAE, R2 vs naif sur la serie trimestrielle.
- Plancher (5b) : la prevision AGREGEE est ramenee a 0 si elle est negative (`floor_aggregate`, comme en brique 4), pour tous les modeles ; les previsions par banque ne sont jamais planchees. Le rapport 5b donne les erreurs avec et sans plancher et le nombre de trimestres concernes.
- Perimetre en dollars = celui du controle 3f : banques commerciales (BKCLASS N, NM, SM), top 100 recalcule chaque trimestre par actif parmi elles (`panel.commercial_frame`). Les caisses d'epargne comptent dans les metriques par banque, pas en dollars.
- Comparaison avec le naif agrege et avec l'AR de la brique 4 (`agg_forecasts.parquet`) sur les MEMES trimestres (2000T1-2025T2, la ou l'AR a un realise).
- Ecart de definition : l'AR est juge sur le realise FRED (moyenne des taux Fed desaisonnalises t+1..t+4, top 100 par holding, toutes les banques commerciales) ; les modeles par banque sur le realise du panel (banques eligibles presentes en t, composition figee en t). Le rapport donne l'ecart entre les deux realises et l'erreur de l'AR contre chacun.

## Interface (pour brancher un modele)
- Un modele = une classe avec `fit(X, y, poids)` et `predict(X)` ; X = tableau des 52 variables brutes (le modele fait sa propre preparation, apprise sur X d'entrainement seulement).
- Optionnel : `tune(X_tr, y_tr, w_tr, X_val, y_val, w_val)` (appele avant `fit` avec le decoupage interne) et `info()` (hyperparametres, coefficients, enregistres par pli).
- `evaluation.run(model, nom)` fait tourner les 26 plis et ecrit `data/processed/bank_forecasts.parquet` (CERT, REPDTE, model, test_year, forecast, realized) sans toucher aux autres modeles ; journal des plis dans `bank_folds.parquet`.
- Commandes : `uv run python -m srt_ml.evaluation run --model naive` (ou `lasso`, `rf`, `lgbm`, `lgbm_huber`, `lgbm_resid`), puis `uv run python -m srt_ml.evaluation report` (docs/model_5b.md, tous les modeles ; `report --5a` refait docs/model_5a.md).
- Modeles 5b (models.py) : LightGBM cherche ses hyperparametres sur 25 % des lignes de l'entrainement interne (tirage stratifie par trimestre), nombre d'arbres par arret precoce sur la validation interne, puis reentrainement sur toute la fenetre ; random forest : 150 arbres de 50 000 lignes tirees au hasard.
- Parametres prevus pour 5c et 5d : `target` (cible par famille), `train_start` (debut de la fenetre), `years`.

## Ajouts de 5c (src/srt_ml/robustness.py, report_5c.py, production.py ; rapport docs/model_5c.md)
- `age_half_life` (annees) : poids d'entrainement = weight_quarter x 0,5^(age / demi-vie), age compte jusqu'a la date de decision ; la validation interne reste ponderee par weight_quarter seul. `forecast_file` / `folds_file` : les variantes a plis partiels (lgbm_2000, lgbm_age, lgbm_min1) vont dans `bank_forecasts_5c.parquet`, jamais dans `bank_forecasts.parquet`.
- `evaluation.fit_at(panel, modele, date)` : un entrainement pour une date de decision quelconque (les plis et le modele de production passent par la meme fonction).
- AR panel (`ar_panel_forecasts.parquet`) : AR de la brique 4 sur le taux agrege du panel, memes plis annuels et meme regle de publication, desaisonnalise avec les seuls taux connus a la date de decision du pli ; `ar_panel` = information de t, `ar_panel_lag1` = t-1, `ar_panel_nsa` = t sans desaisonnalisation.
- `ens` = moyenne simple de lgbm et rf par banque (dans `bank_forecasts.parquet`, sans reentrainement).
- Cible de robustesse : `target.compute(df, min_future=1)` -> `targets_min1.parquet` (targets.parquet et panel.parquet inchanges).
- Commandes : `uv run python -m srt_ml.robustness ar | ens | shap | periods | survivor | report` (ou `all`, ~20 min) ; `uv run python -m srt_ml.production train` (modele de production -> models/).

## Ajouts de 5d (src/srt_ml/families.py, report_5d.py, production.py ; rapport docs/model_5d.md)
- Benchmark equitable en dollars = AR panel (t) de 5c (decision Sam), pour la cible totale et, par famille, le meme AR sur le taux agrege de la famille (`ar_panel_forecasts_5d.parquet` ; serie laissee brute pour un pli si un facteur saisonnier est < 0,2, cas des « autres » prets du top 100).
- Modeles par famille : parametre `target` du protocole (target_re, target_ci, target_con, target_other), lignes eligibles ou la cible de la famille existe, memes plis, meme plafond (centiles de l'entrainement du pli, par famille), memes reglages LightGBM. Seule adaptation : le poids est recalcule par famille (`families.family_panel` : 1 / nombre de lignes de la famille dans le trimestre, chaque trimestre pese 1). Naif de la famille = nco_<famille>_rate_4q (« autres » : nco_rate_4q, puis nco_rate_q), sinon mediane d'entrainement.
- Metriques par famille : par banque (poids de la famille) ; en dollars, prevision agregee = somme(prevision x encours de la famille en t) / somme(encours de la famille en t), realise = somme(cible x encours moyen de la famille sur la fenetre) / somme (`families.family_frame`, encours recalcules avec les fonctions de 3d). Memes 102 trimestres 2000T1-2025T2 (fenetres de cible entieres), meme plancher a 0 de l'agregat.
- Groupe de taille de chaque banque (`families.bank_groups`) : banques commerciales = groupes 3f ; caisses d'epargne = top 100 si leur actif atteint celui de la 100e banque commerciale du trimestre.
- Hybride « niveau descendant, dispersion montante » (`families.make_hybrid`) : prevision lgbm de la banque x facteur du groupe, facteur = niveau AR panel du groupe (plancher 0) / agregat en dollars des previsions lgbm des banques commerciales du groupe au meme trimestre. Niveau et previsions pris dans le MEME pli (jointure sur l'annee de test) : aucun reentrainement, aucune information de plus que les deux modeles. Facteur 1 si l'agregat lgbm est <= 0. Variantes evaluees : `hybrid` (deux groupes), `hybrid_small` (hors top 100 seulement), `retained` (reglage garde : `families.RETAINED`).
- Regle retenue (decision Sam, 14/11, version revisee) : pour les 4 familles, hybride dans les deux groupes (`retained` = `hybrid`), car l'AR panel de la famille donne un meilleur niveau en dollars que lgbm agrege dans les 8 cas sur 8 ; pour la cible totale, hybride hors top 100 et lgbm brut pour le top 100 (`retained` = `hybrid_small`). Choisie sur les annees de test : le gain mesure de l'hybride est legerement optimiste.
- Fichiers : `bank_forecasts_5d_total.parquet` (naive, lgbm, hybrides) et `bank_forecasts_5d_<famille>.parquet` (naive, lgbm, hybrides de la famille) ; journaux `bank_folds_5d_<famille>.parquet`. `bank_forecasts.parquet` n'est pas modifie.
- Coherence (`families.coherence_table`) : total reconstitue = somme(part de la famille en t x prevision de la famille) / somme des parts des familles ayant une prevision ; compare a la prevision totale, et le meme calcul sur le realise.
- Commandes : `uv run python -m srt_ml.families run [--family re|ci|con|other]` (naif + lgbm, 26 plis), puis `ar`, `hybrid`, `report` (ou `all`). Production : `uv run python -m srt_ml.production train` (5 modeles + models/hybrid.json), `predict --cert <numero>` ; interface `production.predict_bank(CERT)`.

## Ajouts de 5e (src/srt_ml/selection.py, report_5e.py, production.py ; rapport docs/model_5e.md)
- Le choix hybride / lgbm brut devient un HYPERPARAMETRE : dans chaque pli Y, pour chaque cible (total, re, ci, con, other) et chaque groupe (top 100, hors top 100), il est fait sur la validation interne du pli (`E.inner_split`, la meme que pour les autres hyperparametres : 12 derniers trimestres de la fenetre, entrainement interne avec le meme trou), puis applique a l'annee Y. Aucune donnee de Y ni d'apres.
- Sur la validation : lgbm avec les hyperparametres du pli (journal des plis), entraine sur l'entrainement interne (cible plafonnee a ses centiles) ; hybride = `families.make_hybrid` avec l'AR panel ajuste (`families.ar_fit`) a la date de decision du premier trimestre de validation. Critere : RMSE de la prevision agregee en dollars (planchee a 0), egalite = lgbm brut.
- Fichiers : `selection_5e_<cible>.parquet` (choix et dates par pli et groupe), `selection_5e_series_<cible>.parquet` (series de validation) ; modele « selected » ajoute a `bank_forecasts_5d_<cible>.parquet`. La regle fixe de 5d (« retained », `families.RETAINED`) reste pour comparaison.
- Production : meme choix sur la validation interne la plus recente, enregistre dans models/hybrid.json (`selection`, `applied`, `apply`) et lu par `predict_bank` (`production.hybrid_apply()`).
- Commandes : `uv run python -m srt_ml.selection run --target <cible>` (les 5 cibles peuvent tourner en parallele), puis `apply`, `report` (ou `all`) ; `uv run python -m srt_ml.production train`.
