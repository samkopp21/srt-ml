# Brique 5e : choix hybride / LightGBM brut fait dans chaque pli, sans regarder le futur
Genere par `uv run python -m srt_ml.selection report` (etapes : `run --target <cible>` x 5, `apply` ; code : src/srt_ml/selection.py, report_5e.py). Protocole : docs/protocol_5.md. Calcul des 130 validations : 76 min cumulees (5 cibles en parallele). Suite de docs/model_5d.md.

## Methode
- Dans chaque pli Y (2000-2025), pour chaque cible et chaque groupe, on compare lgbm brut et l'hybride de 5d (niveau AR panel x risque relatif lgbm) sur la VALIDATION INTERNE du pli, celle des autres hyperparametres : 12 derniers trimestres de la fenetre (jusqu'au 31 mars Y-1), modeles entraines sur les cibles publiees a la date de decision du premier trimestre de validation (meme trou). lgbm garde les hyperparametres du pli ; l'AR panel est ajuste a la meme date. Critere : RMSE en dollars (prevision agregee planchee a 0) ; egalite = lgbm brut.
- Le choix gagnant est applique a l'annee Y (« selection 5e »). Rien de Y ni d'apres n'entre dans le choix (test de troncature : tests/test_selection.py). Production : meme choix sur la validation la plus recente.

## Comparaison (RMSE en points de %, $ = en dollars, 102 trimestres 2000T1-2025T2 ; en gras : 5e au moins aussi bon en dollars que les 3 autres regles)
| cible | groupe | hybride choisi (plis) | $ lgbm brut | $ hybride partout | $ regle fixe 5d | $ selection 5e | $ AR panel | R2 par banque : fixe 5d -> 5e |
|---|---|---|---|---|---|---|---|---|
| total | top 100 | 8/26 | 0.313 | 0.356 | 0.313 | 0.318 | 0.356 | +0.28 -> +0.26 |
| total | hors top 100 | 15/26 | 0.211 | 0.148 | 0.148 | 0.199 | 0.148 | +0.26 -> +0.25 |
| total | toutes | - | 0.286 | 0.296 | 0.261 | 0.280 | 0.279 | +0.26 -> +0.25 |
| immobilier | top 100 | 6/26 | 0.368 | 0.296 | 0.296 | **0.295** | 0.296 | +0.19 -> +0.20 |
| immobilier | hors top 100 | 14/26 | 0.226 | 0.181 | 0.181 | 0.183 | 0.181 | +0.39 -> +0.39 |
| immobilier | toutes | - | 0.322 | 0.255 | 0.255 | 0.256 | 0.285 | +0.39 -> +0.39 |
| entreprises | top 100 | 17/26 | 0.857 | 0.317 | 0.317 | 0.560 | 0.317 | -0.00 -> +0.01 |
| entreprises | hors top 100 | 12/26 | 0.455 | 0.236 | 0.236 | 0.350 | 0.236 | +0.38 -> +0.37 |
| entreprises | toutes | - | 0.776 | 0.293 | 0.293 | 0.502 | 0.288 | +0.37 -> +0.37 |
| consommation | top 100 | 10/26 | 0.706 | 0.697 | 0.697 | **0.693** | 0.697 | +0.21 -> +0.20 |
| consommation | hors top 100 | 14/26 | 0.404 | 0.329 | 0.329 | 0.386 | 0.329 | +0.00 -> -0.00 |
| consommation | toutes | - | 0.672 | 0.638 | 0.638 | 0.652 | 0.654 | +0.00 -> +0.00 |
| autres | top 100 | 13/26 | 0.244 | 0.238 | 0.238 | 0.243 | 0.238 | +0.55 -> +0.55 |
| autres | hors top 100 | 13/26 | 0.144 | 0.129 | 0.129 | 0.141 | 0.129 | -0.10 -> -0.10 |
| autres | toutes | - | 0.228 | 0.219 | 0.219 | 0.226 | 0.209 | -0.10 -> -0.10 |
- Annees ou l'hybride est choisi (meme choix que la regle fixe de 5d dans 132 cas sur 260, pli x cible x groupe) : total hors top 100 : 2002-05, 2009-16, 2022-24; total top 100 : 2002-05, 2022-25; immobilier hors top 100 : 2000-01, 2003-05, 2007-12, 2016, 2024-25; immobilier top 100 : 2008-12, 2023; entreprises hors top 100 : 2000-02, 2005, 2012-16, 2022-24; entreprises top 100 : 2000-02, 2004-05, 2009, 2011-17, 2021-24; consommation hors top 100 : 2004-06, 2011-15, 2018, 2020-24; consommation top 100 : 2001-02, 2006, 2013-14, 2021-25; autres hors top 100 : 2002-06, 2012-15, 2022-25; autres top 100 : 2003-05, 2011-15, 2020, 2022-25.
- $ toutes par periode, regle fixe 5d > selection 5e (2000-06 / crise 2007-10 / 2011-19 / Covid 2020-21 / 2022-25) : total 0.14>0.19 / 0.56>0.58 / 0.08>0.07 / 0.37>0.40 / 0.09>0.07; immobilier 0.07>0.05 / 0.57>0.58 / 0.18>0.18 / 0.09>0.10 / 0.05>0.02; entreprises 0.35>0.34 / 0.50>1.08 / 0.17>0.18 / 0.22>0.57 / 0.04>0.05; consommation 0.41>0.38 / 1.41>1.33 / 0.19>0.20 / 0.60>1.07 / 0.20>0.20; autres 0.19>0.23 / 0.37>0.37 / 0.20>0.19 / 0.12>0.13 / 0.10>0.10.
- Alerte precoce (plis 2007-11, cible totale) : AUC faillites lgbm 0.935, regle fixe 0.935, selection 5e 0.935 ; futures faillites dans le decile le plus risque 84% / 84% / 84%.
- Variante indicative, NON retenue (choix sur tout l'historique hors echantillon deja publie, fenetre croissante) : $ toutes total 0.270, immobilier 0.296, entreprises 0.292, consommation 0.663, autres 0.257 ; total hors top 100 0.154.

## Production (models/hybrid.json, validation 2022-09-30 -> 2025-06-30)
- total top 100 hybride (0.111 / 0.090), hors top 100 hybride (0.043 / 0.028) ; immobilier top 100 lgbm brut (0.044 / 0.064), hors top 100 lgbm brut (0.014 / 0.016) ; entreprises top 100 hybride (0.089 / 0.040), hors top 100 lgbm brut (0.044 / 0.065) ; consommation top 100 hybride (0.584 / 0.195), hors top 100 lgbm brut (0.228 / 0.403) ; autres top 100 hybride (0.196 / 0.103), hors top 100 hybride (0.045 / 0.045) (RMSE de validation lgbm / hybride). predict_bank applique ce choix : JPMorgan (CERT 628) au 2026-06-30, total lgbm brut 0.71 % -> retenu 0.75 %.

## Conclusion (08/12/2026)
- **Le gain annonce en 5d ne tient qu'en partie sans regarder le futur.** Cible totale, toutes banques : 0,280 contre 0,261 annonce (lgbm brut 0,286, AR panel 0,279) ; hors top 100 : 0,199 contre 0,148 (lgbm 0,211). Il tient en immobilier (0,256 contre 0,255) ; il fond en entreprises (0,502 contre 0,293 ; lgbm 0,776) ; consommation et « autres » a mi-chemin. Par banque et pour l'alerte precoce rien ne change (R2 a 0,02 pres, AUC 0,935, 84 %).
- **L'hybride reste choisi souvent, pas toujours** (6 a 17 plis sur 26 selon la cible et le groupe). Le choix suit le cycle avec retard : sur 12 trimestres calmes lgbm gagne, puis la crise arrive (total hors top 100 : lgbm choisi en 2006-08 et 2017-21 ; entreprises 2007-10 : 1,08 contre 0,50). La RMSE 2000-2025 est dominee par les crises, ou l'AR panel gagne : c'est ce que la regle fixe « savait ».

## Points douteux
- Fenetre de 12 trimestres courte et souvent calme : choix bruite. Une fenetre plus longue (variante ci-dessus) retrouve le gain hors top 100 et en entreprises mais perd en immobilier et « autres » : aucune regle honnete ne reproduit 5d partout. Choix de la fenetre a decider par Sam (la changer apres ce resultat serait un nouveau regard sur le test).
- Leger avantage de lgbm sur la validation : son nombre d'arbres y a ete choisi (arret precoce, erreur par banque). Les exemples chiffres de 6b / 6c (docs/pricer_6b.md, pricer_6c.md) dataient de la regle fixe de 5d ; recalcules en 8d avec la regle 5e (voir docs/dashboard_8d.md).
