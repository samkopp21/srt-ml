# Exploration 3a des donnees FDIC brutes (2026Q2)
Genere par scripts/explore_3a.py, lecture seule (rien n'est nettoye ni modifie). Instantanes au T4 de chaque annee, dernier trimestre en derniere colonne.

## 1. Couverture des 59 champs (% de banques avec valeur non nulle et non manquante)
Identifiants (CERT, REPDTE, NAME, STALP, BKCLASS) remplis a 100 %. Remplis a 90 % ou plus chaque annee (donc des 1985) : ACTIVE, ASSET, DEP, EQ, EQV, NETINC, NETINCQ, LNLSNET, LNLSGR, LNLS, LNRE, LNRERES, LNRENRES, LNCON, LNATRES. Les autres champs ci-dessous ; figure complete : figures/3a_couverture_champs.png

| champ | 85 | 90 | 92 | 95 | 01 | 02 | 08 | 11 | 12 | 15 | 20 | 2026Q2 | 1re >50 % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LNRECONS | 70 | 75 | 77 | 81 | 84 | 85 | 90 | 88 | 88 | 90 | 90 | 90 | 1985 |
| LNREMULT | 54 | 59 | 62 | 65 | 66 | 67 | 73 | 76 | 77 | 78 | 79 | 81 | 1985 |
| LNRELOC | 0 | 42 | 45 | 51 | 61 | 62 | 71 | 71 | 71 | 72 | 73 | 76 | 1995 |
| LNREAG | 59 | 61 | 65 | 68 | 67 | 68 | 69 | 73 | 77 | 79 | 81 | 79 | 1985 |
| LNCI | 89 | 91 | 91 | 92 | 93 | 94 | 95 | 95 | 95 | 95 | 96 | 95 | 1985 |
| LNCRCD | 37 | 48 | 51 | 56 | 30 | 29 | 20 | 19 | 19 | 18 | 17 | 15 | 1992 |
| LNAUTO | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 89 | 89 | 88 | 87 | 85 | 2011 |
| LNAG | 59 | 58 | 61 | 63 | 62 | 62 | 60 | 62 | 65 | 68 | 70 | 69 | 1985 |
| NTLNLS, NTLNLSR | 78 | 91 | 92 | 91 | 89 | 90 | 90 | 94 | 94 | 93 | 89 | 82 | 1985 |
| NTLNLSQ | 75 | 85 | 86 | 84 | 82 | 83 | 84 | 88 | 87 | 85 | 80 | 76 | 1985 |
| NTLNLSQR | 75 | 85 | 85 | 83 | 81 | 81 | 83 | 87 | 85 | 81 | 72 | 63 | 1985 |
| NTRE | 45 | 59 | 65 | 57 | 54 | 56 | 69 | 81 | 81 | 76 | 66 | 46 | 1990 |
| NTREQ | 35 | 44 | 48 | 40 | 39 | 40 | 57 | 70 | 68 | 62 | 51 | 40 | 2008 |
| NTRERES | 0 | 8 | 52 | 45 | 44 | 46 | 56 | 71 | 71 | 66 | 55 | 35 | 1991 |
| NTRENRES | 0 | 3 | 32 | 25 | 21 | 23 | 34 | 54 | 53 | 45 | 35 | 22 | 2010 |
| NTRECONS | 0 | 4 | 14 | 10 | 11 | 12 | 36 | 45 | 42 | 31 | 18 | 11 | jamais |
| NTREMULT | 0 | 2 | 7 | 6 | 3 | 3 | 8 | 16 | 15 | 9 | 5 | 4 | jamais |
| NTREAG | 0 | 0 | 10 | 7 | 7 | 7 | 6 | 11 | 11 | 8 | 9 | 4 | jamais |
| NTCI | 70 | 74 | 76 | 72 | 61 | 64 | 65 | 71 | 70 | 66 | 63 | 52 | 1985 |
| NTCIQ | 65 | 65 | 65 | 60 | 49 | 50 | 52 | 56 | 55 | 52 | 49 | 45 | 1985 |
| NTCON | 70 | 82 | 83 | 81 | 81 | 83 | 78 | 79 | 77 | 75 | 73 | 65 | 1985 |
| NTCONQ | 65 | 72 | 72 | 72 | 73 | 73 | 69 | 66 | 64 | 63 | 59 | 57 | 1985 |
| NTCRCD | 18 | 27 | 31 | 34 | 24 | 24 | 17 | 16 | 15 | 15 | 14 | 11 | jamais |
| NTAUTO | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 51 | 49 | 46 | 43 | 35 | 2011 |
| NTAG | 1 | 1 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | jamais |
| NCLNLS, NCLNLSR | 92 | 94 | 93 | 92 | 89 | 89 | 90 | 92 | 92 | 89 | 87 | 87 | 1985 |
| NALNLS | 62 | 81 | 82 | 77 | 76 | 78 | 84 | 88 | 88 | 85 | 83 | 82 | 1985 |
| P9LNLS | 71 | 78 | 73 | 73 | 68 | 66 | 59 | 52 | 51 | 48 | 45 | 46 | 1985 |
| ELNATR | 78 | 88 | 87 | 79 | 87 | 88 | 89 | 89 | 86 | 79 | 87 | 78 | 1985 |
| ELNATQ | 74 | 80 | 77 | 68 | 79 | 80 | 84 | 79 | 73 | 67 | 73 | 74 | 1985 |
| RBC1AAJ, RBCT1J | 82 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 1985 |
| RBC1RWAJ, RBCRWAJ, RWAJ | 0 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 62 | 58 | 1990 |
| RBCT1CER | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 100 | 62 | 58 | 2015 |
| RBCT2 | 0 | 95 | 98 | 98 | 98 | 98 | 98 | 98 | 98 | 98 | 61 | 56 | 1990 |

Annees ou le champ est NaN pour plus de la moitie des banques (champ inexistant) : LNRELOC (1985-1986) ; LNAUTO (1985-2010) ; NTRERES (1985-1990) ; NTRENRES (1985-1990) ; NTRECONS (1985-1990) ; NTREMULT (1985-1990) ; NTREAG (1985-1990) ; NTAUTO (1985-2010) ; NTAG (1985-2025) ; RBC1RWAJ (1985-1989) ; RBCT1CER (1985-2013) ; RBCT2 (1985-1989) ; RWAJ (1985-1989). Hors de ces annees, un champ absent vaut souvent 0 et non NaN : « 0 » peut vouloir dire « pas de perte » ou « non declare ». Capital pondere (RBC1RWAJ, RBCRWAJ, RWAJ, RBCT2, RBCT1CER) : NaN pour 42 % des banques en 2026Q2, depuis 2020 (probablement les banques ayant opte pour le ratio de levier simplifie CBLR) ; RBC1AAJ (levier) reste rempli. NTAG (pertes sur prets agricoles hors immobilier) est quasi vide (0-2 %) alors que LNAG est rempli a 60-70 %.

## 2. Types de banques (BKCLASS, T4)
N = nationale, SM = Etat membre Fed, NM = Etat non membre, NC = non assuree, OI = succursale etrangere ; caisses d'epargne : SB (savings bank), SI (savings institution d'Etat), SL (savings & loan). **Le code SA n'apparait jamais** : on prend SB + SI + SL.

| classe | 1985 | 1990 | 1995 | 2000 | 2005 | 2010 | 2015 | 2020 | 2025 | 2026Q2 |
|---|---|---|---|---|---|---|---|---|---|---|
| N | 4959 | 3979 | 2859 | 2230 | 1818 | 1383 | 992 | 768 | 673 | 662 |
| NC | 18 | 52 | 73 | 100 | 93 | 80 | 64 | 56 | 64 | 66 |
| NM | 8378 | 7355 | 6040 | 5095 | 4802 | 4319 | 3544 | 2909 | 2474 | 2400 |
| OI | 31 | 37 | 31 | 16 | 12 | 9 | 9 | 9 | 9 | 9 |
| SB | 328 | 884 | 758 | 633 | 530 | 445 | 404 | 275 | 209 | 202 |
| SI | 364 | 458 | 594 | 522 | 443 | 396 | 355 | 277 | 233 | 231 |
| SL | 2934 | 1652 | 679 | 434 | 333 | 286 | 48 | 39 | 45 | 43 |
| SM | 1070 | 1009 | 1042 | 990 | 907 | 829 | 839 | 734 | 704 | 700 |
| Total | 18082 | 15426 | 12076 | 10020 | 8938 | 7747 | 6255 | 5067 | 4411 | 4313 |

Couverture (% non nul, moyenne des T4) des champs de pertes et de capital, caisses d'epargne (SB, SI, SL) vs autres. NTLNLS non nul en 1985-89 : SB 0 %, SI 86 %, SL 0 %.

| champ | Epargne 85-89 | Epargne 90-11 | Epargne 12+ | Autres 85-89 | Autres 90-11 | Autres 12+ |
|---|---|---|---|---|---|---|
| NTLNLS | 11 | 79 | 84 | 95 | 93 | 92 |
| NTRE | 5 | 63 | 72 | 59 | 59 | 69 |
| NTCI | 3 | 30 | 42 | 87 | 76 | 68 |
| NTCON | 8 | 64 | 59 | 87 | 84 | 76 |
| NCLNLS | 95 | 92 | 92 | 94 | 90 | 87 |
| RBC1RWAJ | 0 | 100 | 87 | 0 | 100 | 86 |

## 3. Table history (evenements depuis 1984)
508 589 lignes. Code d'evenement : **CHANGECODE** (libelle CHANGECODE_DESC ; REPORT_TYPE en est une variante). ORG_ROLE_CDE = FI (etablissement) ou BR (agence). Banque absorbee / sortante : **OUT_CERT** ; banque acheteuse : **ACQ_CERT** (= SUR_CERT, survivante) ; CERT = etablissement concerne par la ligne (egal a OUT_CERT pour une fusion).

- **Fermeture par faillite / resolution** : 211 Failure - Whole Institution (2 423) ; 213 Merger - Assisted (200) ; 215 Failure Multiple Acquirer (3) ; 216 Bridge Bank Resolution (26) ; 217 Passthrough Receivorship/Conservatorship Resolution (638) ; 230 Closing - Failure Payoff (196) ; 235 Rtc Supervised Payoffs, Liquidations, and Closings (110) ; 260 Bank Closed by Chartering Agency Pending Sale (1 275)
- **Fusion ou absorption sans aide** : 221 Absorbtion - Without Assistance (1 024) ; 222 Consolidated - Without Assistance (173) ; 223 Merger -Without Assistance (15 741) ; 224 Affiliated Institution Merger (Pooling) (i.e. Corporate Reorganization (199) ; 225 Partial Purchase & Assumption - Without Assistance (1)
- **Fermeture volontaire** : 240 Closing - Voluntary (819)
- **Changement de CERT / reorganisation** : 150 Cert Changed from Old Cert by Administrative Order (85) ; 820 Phantom (Interim) Corporate Reorganization (3 355) ; **Cote acheteur (pas une sortie)** : 810 Participated in Absorbtion/Consolidation/Merger (19 715) ; 811 Participated in FDIC Assisted Merger (636) ; 812 Rtc Assisted Merger (147)
- Autres evenements d'etablissement (pas des sorties) : 1 History Record Initiation (398) ; 110 New Institution (8 243) ; 310 Institution Becomes a Member of FRS (Federal Reserve System) (1 817) ; 320 Institution Withdraws from FRS (Federal Reserve System) (959) ; 340 Institution Withdraws from FHS (9) ; 350 Institution Enters Conservatorship (759) ; 360 Conservatorship Institution Resolved (708) ; 410 Change in Insurance Status - ONI Becomes Insured (446) ; 420 Change in Chartering Agency (3 542) ; 430 Change in Class (2 088) ; 440 Change in Organization Type (3 841) ; 470 Change in Primary Regulatory Agency (4 237) ; 510 Change in Legal Name (FO or BR) (20 166) ; 520 Change in Physical Location (FO or BR) (54 811) ; 610 Trust Powers Granted (2 405). Evenements d'agences (codes 7xx, 357 394 lignes, sans interet ici) : 711 (58 707) ; 712 (14 496) ; 713 (191 638) ; 721 (69 465) ; 722 (22 894) ; 724 (9) ; 830 (185)

## 4. Faillites par an depuis 1985 (figure : figures/3a_faillites_par_an.png)
3 169 evenements depuis 1985 : FAILURE = 2 780, ASSISTANCE = 389 (ASSISTANCE = aide a une banque restee ouverte, pas une sortie). CERT renseigne pour 100 % des lignes. Par an (total) : 1985 : 180, 1986 : 204, 1987 : 262, 1988 : 470, 1989 : 534, 1990 : 382, 1991 : 271, 1992 : 181, 1993 : 50, 1994 : 15, 1995 : 8, 1996 : 6, 1997 : 1, 1998 : 3, 1999 : 8, 2000 : 7, 2001 : 4, 2002 : 11, 2003 : 3, 2004 : 4, 2007 : 3, 2008 : 30, 2009 : 148, 2010 : 157, 2011 : 92, 2012 : 51, 2013 : 24, 2014 : 18, 2015 : 8, 2016 : 5, 2017 : 8, 2019 : 4, 2020 : 4, 2023 : 5, 2024 : 2, 2025 : 2, 2026 : 4

## 5. Sorties du panel (figure : figures/3a_sorties_par_motif.png)
23 568 CERT distincts ; 19 255 sortis avant 2026Q2. 30 banques ont des trous (trimestres manquants entre premiere et derniere apparition). Rapprochement par CERT, evenement entre 1 trimestre avant et 13 mois apres le dernier REPDTE ; priorite faillite > fusion > fermeture > changement de CERT.

| periode | sorties | dans failures | codes fusion history | faillite (failures ou history) | ferm. volontaire | inexpliquee | % inexpl. |
|---|---|---|---|---|---|---|---|
| 1985-89 | 4090 | 1154 | 2328 | 1394 | 38 | 330 | 8.1 |
| 1990-94 | 4413 | 764 | 2869 | 1446 | 81 | 17 | 0.4 |
| 1995-99 | 3272 | 25 | 3178 | 26 | 54 | 14 | 0.4 |
| 2000-04 | 1965 | 27 | 1862 | 27 | 66 | 9 | 0.5 |
| 2005-09 | 1686 | 209 | 1425 | 211 | 47 | 3 | 0.2 |
| 2010-14 | 1548 | 305 | 1165 | 305 | 71 | 6 | 0.4 |
| 2015-19 | 1344 | 22 | 1252 | 22 | 67 | 3 | 0.2 |
| 2020+ | 937 | 16 | 830 | 16 | 85 | 6 | 0.6 |
| Total | 19255 | 2522 | 14909 | 3447 | 509 | 388 | 2.0 |

Sans condition de date : 14 % des sorties sont dans failures, 98 % ont un code de sortie dans history. 925 faillites ne sont reperees que via history (codes 2xx), dont 704 totalement absentes de failures : 94 % de caisses d'epargne, 76 % fermees en 1990-94 (epoque RTC). 99 % des faillites (FAILURE) depuis 1985 ont leur CERT dans le panel. Les 388 sorties inexpliquees sont a 85 % en 1985-89 ; classe : SL 54 %, NM 20 %, N 10 %, SB 9 %.

## 6. Pertes par type de pret vs total (figure : figures/3a_pertes_par_type.png)
Somme sur toutes les banques, cumul annuel au T4. Pas de champ « autres prets » dans notre liste : le complement = baux, prets aux institutions financieres, a l'etranger, etc.

| annee | types / total | sous-types RE / NTRE | cartes+auto / NTCON | encours 4 types / LNLSGR |
|---|---|---|---|---|
| 1985 | 94.2 % | 0.0 % | 55.0 % | 90.6 % |
| 1989 | 71.6 % | 0.0 % | 61.2 % | 92.7 % |
| 1992 | 96.2 % | 95.3 % | 71.7 % | 92.6 % |
| 2008 | 97.1 % | 99.6 % | 60.9 % | 93.2 % |
| 2026Q2 | 95.5 % | 101.9 % | 90.7 % | 78.2 % |

Annees ou l'ecart pertes par type / total depasse 5 % : 1985 (-5.8 %), 1986 (-5.3 %), 1987 (-11.5 %), 1988 (-23.8 %), 1989 (-28.4 %), 1990 (-22.2 %), 1991 (-13.2 %), 1998 (-6.8 %), 2002 (-5.7 %), 2021 (-5.5 %), 2022 (-6.7 %). En 1989, les 10 banques au plus gros ecart en expliquent 69 % (Bank of America, Morgan Guaranty, Citibank, Chase...) : pertes probablement sur prets a l'etranger (crise de la dette des pays emergents), hors des 4 types. Sous-types de l'immobilier inexistants avant 1991. La part des encours hors des 4 types monte depuis 2015 (prets aux institutions financieres non bancaires notamment).

## 7. Distribution de NTLNLSQR (taux trimestriel annualise, %, toutes lignes 1985-2026Q2)
NaN : 5 % des lignes (banques sans prets). Montants LNLSGR et NTLNLSQ en milliers de $.

|  | p1 | p5 | p50 | p95 | p99 | p99.9 | % < 0 | % = 0 | max | n |
|---|---|---|---|---|---|---|---|---|---|---|
| toutes | -1.03 | -0.21 | 0.05 | 2.58 | 7.85 | 24.39 | 19.6 | 19.2 | 3,587 | 1 525 781 |
| LNLSGR >= 10 M$ | -0.80 | -0.16 | 0.06 | 2.35 | 6.94 | 20.65 | 19.2 | 17.3 | 201 | 1 355 748 |
| LNLSGR < 1 M$ | -13.32 | -1.07 | 0.00 | 5.36 | 37.81 | 475.41 | 8.6 | 78.9 | 3,587 | 5 426 |

Les 10 plus grosses valeurs (toutes des banques sans portefeuille de prets : ratio sur un denominateur quasi nul) :

| date | CERT | NAME | NTLNLSQR | NTLNLSQ | LNLSGR |
|---|---|---|---|---|---|
| 1986-06 | 21790 | FIDATA TRUST CO NEW YORK | 3,587 | 14 000 | 622 |
| 1985-09 | 24903 | WESTERN SIERRA NATIONAL BANK | 2,583 | 21 771 | 3 066 |
| 2001-06 | 34419 | COMPUBANK NATIONAL ASSN | 887 | 306 | 0 |
| 2023-09 | 33316 | ANZ GUAM INC | 762 | 2 513 | 0 |
| 2013-03 | 26621 | MITSUBISHI UFJ TRUST&BANKING | 753 | 191 | 0 |
| 1999-06 | 33914 | ADP SAVINGS ASSN | 673 | 149 | 8 |
| 2007-06 | 28390 | EDWARD JONES TRUST CO | 501 | 47 | 0 |
| 2001-03 | 34419 | COMPUBANK NATIONAL ASSN | 440 | 262 | 276 |
| 2011-06 | 34551 | CREDICARD NATIONAL BANK | 400 | 1 | 0 |
| 2000-09 | 34419 | COMPUBANK NATIONAL ASSN | 397 | 114 | 119 |

## Decisions suggerees (A VALIDER avec Sam, rien n'est applique)
**Piege 4 (faillites, biais du survivant)**
- Motif de sortie : failures (CERT, date proche) puis history (OUT_CERT ; [211, 213, 215, 216, 217, 230, 235, 260] = faillite, [221, 222, 223, 224, 225] = fusion, 240 = fermeture volontaire). Faillites = 18 % des sorties, 98 % des sorties expliquees.
- Garder les banques en faillite jusqu'a leur dernier rapport, cible sur les trimestres disponibles (minimum a fixer, 2 suggere) + indicateur « faillite dans les 4 trimestres ».
- Compter les faillites vues seulement dans history (caisses d'epargne FSLIC/RTC) comme des faillites. Sorties inexpliquees (2 %, surtout 1985-89) : motif « autre », pas de cible inventee.
**Piege 6 (categories de prets stables)**
- 4 familles stables depuis 1985 : immobilier (NTRE/LNRE), entreprises (NTCI/LNCI), consommation (NTCON/LNCON), « autres » = total - somme des trois. NTAG etant quasi vide, les pertes agricoles hors immobilier restent dans « autres ».
- Sous-types de l'immobilier (residentiel, CRE, construction) seulement depuis 1991-92 ; NTAUTO/LNAUTO depuis 2011 ; NTCRCD trop rare, a laisser dans la consommation.
- Garder le poste « autres » (19-28 % des pertes en 1987-91, banques internationales) pour que la somme par type reconstruise le total.
**Piege 7 (caisses d'epargne)**
- 1985-89 : les classes SB et SL (90 % des caisses d'epargne) n'ont aucune perte declaree (0 partout ; SI oui) : pertes en NaN, pas 0, et pas de cible pour SB/SL avant 1990 (leur historique commence en 1990).
- 1990-2011 vs 2012+ : couverture comparable (tableau 2), pas de rupture nette en 2012 : pas de traitement special apres 1990, mais un indicateur caisse d'epargne.
- Plus generalement : un champ a 0 pour tout un groupe de banques un trimestre donne = non declare (NaN). Capital pondere manquant depuis 2020 (CBLR) : indicateur + levier RBC1AAJ.
