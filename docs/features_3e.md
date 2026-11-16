# 3e : variables d'entree (panel 1985Q1-2026Q2)
Genere par `uv run python -m srt_ml.features build` (src/srt_ml/features.py). Catalogue complet (definitions, sources) : config/features.yaml. Table : data/processed/features.parquet, 1,610,856 lignes (memes lignes que targets.parquet), 52 variables.
Date de decision = fin du trimestre + 60 jours ; decalage 0 = information du trimestre t (call report publie a 30-45 j, chomage a 3 semaines) ; decalage 1 = trimestre t-1. Valeurs brutes, non plafonnees. Regle « tout un BKCLASS a 0 = non declare » : 452,811 cellules FDIC mises a NaN. Test de troncature (asof 1995 et 2010) dans tests/test_features.py.

## Catalogue resume et part de valeurs manquantes par decennie (lignes eligibles)
| variable(s) | groupe | decal. | 1re annee | 1980s | 1990s | 2000s | 2010s | 2020s |
|---|---|---|---|---|---|---|---|---|
| log_assets_2026, size_rank, top100 | taille | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| share_re, share_ci, share_con, share_other | composition | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| share_re_res, share_re_cre, share_re_cons | composition | 0 | 1991 | 100% | 12% | 0% | 0% | 0% |
| loan_growth_yoy, asset_growth_yoy | croissance | 0 | 1986 | 24% | 4% | 4% | 4% | 3% |
| loan_growth_3y | croissance | 0 | 1988 | 66% | 11% | 12% | 9% | 9% |
| lev_ratio | capital | 0 | 1985 | 1% | 0% | 0% | 0% | 0% |
| eq_assets | capital | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| tier1_rwa, total_rwa | capital | 0 | 1990 | 100% | 0% | 0% | 0% | 37% |
| cblr_flag | capital | 0 | 2020 | 0% | 0% | 0% | 0% | 0% |
| npl_ratio, allowance_ratio, provision_rate | qualite | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| nonaccrual_ratio, pd90_ratio | qualite | 0 | 1985 | 1% | 0% | 0% | 0% | 0% |
| provision_rate_4q | qualite | 0 | 1986 | 22% | 1% | 1% | 0% | 0% |
| npl_change_yoy | qualite | 0 | 1986 | 23% | 1% | 1% | 0% | 0% |
| roa, dep_assets | rentabilite | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| roa_4q | rentabilite | 0 | 1986 | 22% | 1% | 1% | 0% | 0% |
| nco_rate_q | pertes_passees | 0 | 1985 | 1% | 0% | 0% | 0% | 0% |
| nco_rate_4q | pertes_passees | 0 | 1986 | 23% | 2% | 1% | 0% | 0% |
| nco_re_rate_4q | pertes_passees | 0 | 1986 | 23% | 3% | 2% | 0% | 0% |
| nco_ci_rate_4q | pertes_passees | 0 | 1986 | 24% | 9% | 5% | 3% | 3% |
| nco_con_rate_4q | pertes_passees | 0 | 1986 | 23% | 3% | 2% | 1% | 2% |
| quarter | calendrier | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| thrift, region, STALP | indicateurs | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| ur_level, ur_change_yoy | macro_etat | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| hpi_growth_yoy | macro_etat | 1 | 1985 | 0% | 0% | 0% | 0% | 0% |
| fedfunds, term_spread, mortgage30, oil_growth_yoy, unrate_nat, sahm, sahm_flag | macro_nationale | 0 | 1985 | 0% | 0% | 0% | 0% | 0% |
| baa_spread | macro_nationale | 0 | 1986 | 21% | 0% | 0% | 0% | 0% |
| gdp_growth_yoy | macro_nationale | 1 | 1985 | 0% | 0% | 0% | 0% | 0% |
| nat_nco_small, nat_nco_top100, nat_delinq | macro_nationale | 1 | 1985 | 5% | 0% | 0% | 0% | 0% |
Lecture : 1re annee = premiere annee ou la variable est renseignee pour la majorite des lignes.

## Relation avec la cible (figure figures/3e_relations.png)
Moyenne de target_total (%) par decile de la variable, lignes eligibles, toutes periodes melangees.
| variable | sens attendu | D1 | D5 | D10 | rho de Spearman (deciles) | conforme |
|---|---|---|---|---|---|---|
| npl_ratio | attendu : croissant | 0.11 | 0.26 | 1.98 | +1.00 | oui |
| provision_rate | attendu : croissant | 0.23 | 0.20 | 1.99 | +0.78 | oui |
| nco_rate_4q | attendu : croissant | 0.11 | 0.21 | 2.01 | +0.96 | oui |
| loan_growth_yoy | attendu : hausse au decile le plus haut | 1.17 | 0.34 | 0.44 | -0.66 | oui |
| lev_ratio | attendu : decroissant | 1.16 | 0.42 | 0.43 | -0.81 | oui |
| ur_change_yoy | attendu : croissant | 0.51 | 0.40 | 0.92 | +0.37 | **NON** |

loan_growth_3y : 21.0% de valeurs manquantes sur les lignes eligibles ; cible moyenne par decile : D1 0.70 %, D5 0.30 %, D10 0.52 %.

## Relations dans un sens inattendu, et explication (commentaire redige le 13/11/2026)
- **ur_change_yoy en U** : le decile « forte baisse du chomage » (mediane -1,3 point) a des pertes au-dessus de la moyenne. 41 % de ses lignes datent de 1985-89 (Etats petroliers : chomage qui redescend d'un niveau tres eleve, pertes encore hautes) et 2008-13. Les pertes sont EN RETARD sur le chomage : apres le pic, le chomage baisse mais les prets deja fragilises continuent d'etre passes en perte. A niveau de chomage comparable (terciles de ur_level), une hausse donne bien plus de pertes qu'une baisse (tercile haut : 1,03 % contre 0,78 %). Le modele doit donc combiner ur_level et ur_change_yoy (ce que font les arbres) ; une variable seule, lue toutes periodes melangees, trompe.
- **loan_growth_yoy** : conforme a la regle (le decile le plus haut remonte), mais l'effet dominant est a GAUCHE : les banques qui retrecissent (< -10 % sur un an, 7 % des lignes) ont 1,34 % de pertes contre 0,52 % pour une croissance > 40 %. Causalite inverse probable : une banque en difficulte reduit son bilan. L'effet « croissance excessive = pertes futures » joue plutot a 2-3 ans.
- **lev_ratio** et **provision_rate** : petites remontees aux extremes (capital tres eleve = banques nouvelles ou recapitalisees ; provisions nulles = petites banques qui ne provisionnent qu'en fin d'annee). Saisonnalite a noter : provisions et resultat du T4 nettement differents des autres trimestres (mediane provision_rate 1985 : 0,38-0,50 % en T1-T3, 1,12 % en T4).
- Limite generale : les series FRED sont les valeurs REVISEES d'aujourd'hui, pas celles publiees a l'epoque (PIB, chomage, taux de pertes Fed) ; leger avantage d'information a mentionner au prof.
