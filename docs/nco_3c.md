# 3c : pertes trimestrielles par type de pret (panel 1985Q1-2026Q2)
Genere par `uv run python -m srt_ml.nco build` (src/srt_ml/nco.py). Table : data/processed/nco_quarterly.parquet. Montants en milliers de $.

## Volume et nettoyage
- 1,610,856 lignes (CERT x REPDTE, sans doublon), 23,568 banques.
- Caisses d'epargne SB/SL avant 1990 : 62,618 lignes, pertes mises en manquant.
- Regle « 0 pour tout un BKCLASS sur un trimestre » (groupes >= 30 banques) : 143,656 cellules brutes mises en manquant (tous champs de pertes).
- nco_total renseigne : 95.3% des lignes ; 4 familles toutes renseignees : 95.2%.
- prev_missing : 0.27% des lignes ; merger_quarter : 0.87% (14,001 lignes) ; derived : 0.02%.
- loans_other < 0 : 16.2% des lignes (< -1 % de loans_total : 7.4%), surtout avant 1997 : LNLSGR est net des produits non encaisses, pas les sous-totaux. Laisse tel quel.

## Accord version trimestrielle FDIC vs difference des cumuls (ecart <= 1 millier de $)
Hors 1985 T2-T3 : la FDIC a recopie le cumul du T3 1985 dans celui du T2 pour ~65 % des banques (differences fausses, mises en manquant ; champs trimestriels FDIC justes et utilises).
| famille | champ FDIC | lignes comparees | accord | accord avec 1985 T2-T3 | desaccords en trimestre de fusion | lignes completees par les cumuls |
|---|---|---|---|---|---|---|
| nco_total | NTLNLSQ | 1,501,825 | 99.66% | 98.15% | 68% | 223 |
| nco_re | NTREQ | 1,501,542 | 99.80% | 99.26% | 70% | 178 |
| nco_ci | NTCIQ | 1,501,109 | 99.75% | 98.55% | 70% | 136 |
| nco_con | NTCONQ | 1,501,021 | 99.72% | 98.57% | 70% | 0 |

## Part des « autres » dans les pertes nationales (somme autres / somme total)
Mediane sur 1985-2026 : 3.9%. Annees au-dela de 5 % en valeur absolue : 1985 (8.2%), 1986 (7.4%), 1987 (12.4%), 1988 (23.2%), 1989 (28.1%), 1990 (21.7%), 1991 (13.0%), 1998 (7.0%), 1999 (5.3%), 2001 (5.1%), 2002 (5.9%), 2021 (5.5%), 2022 (6.7%).
Comparaison 3a (cumuls T4, banques non filtrees) : environ 5 %, jusqu'a 28 % en 1987-91.

## Sous-types : premiere annee renseignee pour plus de 50 % des lignes
« renseigne » = valeur non manquante ; « non nul » = valeur differente de 0. Derniere colonne : 2026.
| colonne | champ | 1re annee renseigne > 50 % | 1re annee non nul > 50 % | renseigne / non nul (dernier) |
|---|---|---|---|---|
| nco_re_res | NTRERES | 1991 | 2010 | 98% / 29% |
| nco_re_cre | NTRENRES | 1991 | jamais | 98% / 17% |
| nco_re_cons | NTRECONS | 1991 | jamais | 98% / 8% |
| nco_re_multi | NTREMULT | 1991 | jamais | 98% / 3% |
| nco_re_farm | NTREAG | 1991 | jamais | 97% / 3% |
| nco_cards | NTCRCD | 1986 | jamais | 98% / 10% |
| nco_auto | NTAUTO | 2011 | jamais | 98% / 29% |
NTCRCD existe des 1985, mais 1985 T2-T3 sont mis en manquant (cumuls faux), d'ou 1986.

Figure : figures/3c_pertes_par_famille.png (pertes nationales par famille, Md$, empilees).
