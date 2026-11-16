# Brique 6a : formule fermee de Vasicek, LGD, pertes de long terme et correlation rho
Genere par `uv run python -m srt_ml.pricer_params report` (apres `build`, 15 s ; code : src/srt_ml/vasicek.py, pricer_params.py, report_6a.py ; reglages : config/pricer.yaml). Banques commerciales, groupes du controle 3f, 41 annees 1985-2025. Pertes en % par an. Figures : figures/6a_rho_regions.png, figures/6a_distribution_pool.png. Fichiers : data/processed/pricer_longrun.parquet, pricer_annual_rates.parquet, pricer_rho.parquet, pricer_rho_retained.parquet, pricer_factor.json. Mis a jour le 15/11 (decisions de Sam sur 6a : cible du retrecissement, facteur persistant).

## 1. LGD de reference (curseurs du dashboard, pas des verites)
| famille | LGD | source | statut |
|---|---|---|---|
| immobilier (re) | 35 % | Bale II, IRB fondation : creance garantie par de l'immobilier = 35 % | reference reglementaire |
| entreprises (C&I) (ci) | 40 % | Bale III final, IRB fondation : entreprise, senior non garanti = 40 % (Bale II : 45 %) | reference reglementaire |
| consommation (con) | 70 % | melange cartes (~85 %) / auto (~50 %) / prets personnels ; pas de reference unique | a verifier |
| autres (other) | 45 % | Bale II, IRB fondation : senior non garanti = 45 % | reference reglementaire |
- Sous-types, pour plus tard (tous a verifier, sources dans config/pricer.yaml) : immobilier residentiel 30 % ; immobilier commercial 35 % ; construction 50 % ; multifamilial 35 % ; cartes de credit 85 % ; credit auto 50 %.
- Usage : taux de defaut implicite = pertes / LGD (les pertes FDIC sont nettes des recuperations). Valeurs de Bale (45, 40 et 35 %) controlees dans le texte consolide (CRE32) ; seule la consommation n'a pas de reference reglementaire. Sensibilite de rho a des LGD toutes multipliees par 0,75 ou 1,25 : immobilier 0,230 / 0,201, entreprises 0,090 / 0,079 : le choix de la LGD deplace peu rho.

## 2. Pertes de long terme (cibles du retour a la moyenne de 6b)
| famille | top 100 | hors top 100 | toutes | mediane (toutes) | pire annee (toutes) | moyenne 2000-2025 (toutes) | « pooled » (toutes) |
|---|---|---|---|---|---|---|---|
| total | 0,96 | 0,59 | 0,86 | 0,65 | 2,68 (2010) | 0,83 | 0,77 |
| immobilier | 0,49 | 0,30 | 0,41 | 0,16 | 2,25 (2009) | 0,40 | 0,39 |
| entreprises (C&I) | 0,73 | 0,85 | 0,77 | 0,52 | 2,37 (2009) | 0,69 | 0,64 |
| consommation | 2,56 | 1,79 | 2,38 | 2,23 | 5,95 (2010) | 2,67 | 2,46 |
| autres | 0,54 | 0,30 | 0,46 | 0,23 | 2,92 (1990) | 0,26 | 0,28 |
- Sous-types depuis 1992 (top 100 / hors top 100) : immobilier residentiel 0,40 / 0,18 ; immobilier commercial 0,38 / 0,21 ; construction 0,98 / 0,73 ; multifamilial 0,30 / 0,26 ; cartes de credit 4,45 / 5,62.
- Par region (hors top 100, moyenne 1985-2025) : total de 0,39 (Atlantique centre) a 1,29 (Montagnes) ; immobilier de 0,21 (Atlantique centre) a 0,40 (Montagnes) ; entreprises (C&I) de 0,66 (Centre nord-est) a 1,30 (Montagnes).
- **La moyenne est tiree par les crises : la mediane est bien plus basse (immobilier 0,16 contre 0,41).** Moyenne = moyenne des 41 taux annuels, chacun calcule en dollars (somme des pertes / encours moyen). Le top 100 perd plus que le reste, sauf en entreprises ; « autres » du top 100 est gonfle par 1987-91 (dette des pays en developpement : 0,54 contre 0,26 depuis 2000). Mediane, moyenne recente et « pooled » sont dans le fichier, comme variantes pour 6b.

## 3. Correlation rho
- Series annuelles de taux de defaut implicites, plancher de 2 points de base (une annee a pertes nulles ou negatives n'a pas d'image par Phi^-1 ; immobilier : 2 annees sur 41 au national). Erreur type : bootstrap par blocs de 5 ans, 2000 tirages. National par famille, toutes banques :
| famille | moments Phi^-1 (retenu) | ± erreur type | max. de vraisemblance | moments directs | top 100 / hors top 100 | corrige de l'autocorrelation | conditionnel a 1 an | Bale IRB |
|---|---|---|---|---|---|---|---|---|
| immobilier | **0,213** | 0,047 | 0,209 | 0,173 | 0,241 / 0,162 | 0,280 | 0,059 | hypothecaire 0,15 |
| entreprises (C&I) | **0,083** | 0,010 | 0,081 | 0,078 | 0,088 / 0,073 | 0,098 | 0,032 | entreprises 0,12-0,24 |
| consommation | **0,027** | 0,009 | 0,027 | 0,033 | 0,024 / 0,018 | 0,032 | 0,010 | revolving 0,04 ; autre detail 0,03-0,16 |
| autres | **0,141** | 0,042 | 0,138 | 0,178 | 0,169 / 0,054 | 0,165 | 0,061 | entreprises 0,12-0,24 |
| total | **0,064** | 0,018 | 0,063 | 0,078 | 0,068 / 0,077 | 0,082 | 0,020 | - |
- **Maximum de vraisemblance et moments de Phi^-1 sont le meme estimateur** : dans le modele, Phi^-1(taux de defaut) suit une loi normale de variance v = rho / (1 - rho), donc rho = v / (1 + v) ; la vraisemblance divise la variance par n au lieu de n - 1 (ecart de 2 %), ce que l'optimisation numerique confirme. La vraie comparaison est avec les moments directs (variance des taux eux-memes) : memes ordres de grandeur, ecart le plus net en immobilier (0,173 contre 0,213), sensible aux annees presque sans perte (plancher a 1 ou 5 points de base : 0,221 / 0,192).
- **Face a Bale : meme ordre des familles ; immobilier au-dessus (0,21 contre 0,15), entreprises en dessous (0,08 contre 0,12-0,24), consommation au bas de la fourchette (0,03 contre 0,03-0,16).** Plausible : Bale est volontairement prudent pour les entreprises, et notre immobilier contient construction et immobilier commercial, avec 2008-2011. Par region (banques hors top 100), tri par rapport retenu :
| region | pertes totales : brut | ± erreur type | poids w | retreci | immobilier : brut | retreci | rapport retenu | rho retenu immobilier | entreprises | consommation | ancienne version (cible = national) : rapport | rho immobilier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nouvelle-Angleterre | 0,142 | 0,034 | 0,49 | 0,123 | 0,216 | 0,205 | 1,73 | 0,368 | 0,144 | 0,047 | 1,59 | 0,340 |
| Pacifique | 0,196 | 0,043 | 0,37 | 0,138 | 0,277 | 0,228 | 1,66 | 0,353 | 0,138 | 0,045 | 1,57 | 0,336 |
| Montagnes | 0,046 | 0,011 | 0,91 | 0,051 | 0,298 | 0,240 | 1,59 | 0,340 | 0,133 | 0,044 | 1,50 | 0,319 |
| Centre nord-est | 0,097 | 0,030 | 0,55 | 0,100 | 0,154 | 0,181 | 1,40 | 0,299 | 0,117 | 0,038 | 1,22 | 0,259 |
| Atlantique sud | 0,089 | 0,027 | 0,61 | 0,095 | 0,182 | 0,193 | 1,33 | 0,284 | 0,111 | 0,036 | 1,15 | 0,244 |
| Centre nord-ouest | 0,088 | 0,023 | 0,67 | 0,093 | 0,162 | 0,176 | 1,30 | 0,278 | 0,108 | 0,036 | 1,18 | 0,252 |
| Centre sud-ouest | 0,120 | 0,040 | 0,40 | 0,110 | 0,239 | 0,213 | 1,30 | 0,277 | 0,108 | 0,036 | 1,18 | 0,251 |
| Centre sud-est | 0,086 | 0,022 | 0,70 | 0,091 | 0,150 | 0,173 | 1,11 | 0,237 | 0,093 | 0,031 | 0,98 | 0,208 |
| Atlantique centre | 0,070 | 0,015 | 0,82 | 0,076 | 0,114 | 0,139 | 0,96 | 0,205 | 0,080 | 0,026 | 0,88 | 0,187 |
- **Retrecissement vers la MOYENNE DES 9 REGIONS (decision Sam, 15/11), et non plus vers le national** : rho retreci = cible + w x (rho region - cible), w = tau2 / (tau2 + erreur type^2), tau2 = dispersion des rho regionaux autour de la cible - moyenne des erreurs types^2 (plancher 0) : une region mal estimee est ramenee a la cible. Raison : le rho national (hors top 100 : pertes totales 0,077, immobilier 0,162) est abaisse par la diversification entre regions, dont les crises ne tombent pas en meme temps ; la moyenne des regions est plus haute (0,104 et 0,199) et un pool SRT est concentre. Effet : rapport moyen des regions 1,25 -> 1,38 (de 0,96 a 1,73 ; ancienne version dans les deux dernieres colonnes et dans les fichiers : ratio_national, rho_national). « National » (rapport 1) reste le choix d'un pool reparti sur tout le pays.
- **rho(region, famille) retenu = rho national de la famille x rapport de la region** (4 + 9 parametres au lieu de 36 ; bornes 0,01 - 0,50). Rapport = moyenne sur les 4 familles, ponderee par les encours (immobilier 65 %), de rho retreci de la famille dans la region / rho national de la famille. Il n'est PAS mesure sur les pertes totales, faussees par la composition des portefeuilles : Montagnes a le rho immobilier le plus haut (0,298) mais le rho total le plus bas (0,046), les banques de cartes de l'Utah lissant le total (le rapport y vaudrait 0,67 au lieu de 1,59). Correlation avec les 36 cases estimees directement puis retrecies : 0,90.

## 4. Formule fermee et exemple chiffre
- vasicek.py : dans l'etat Z de l'economie, part du pool en defaut = Phi((Phi^-1(PD) - racine(rho) Z) / racine(1 - rho)) ; perte = LGD x cette part. VaR(q) = LGD x Phi((Phi^-1(PD) + racine(rho) Phi^-1(q)) / racine(1 - rho)). ES et perte attendue d'une tranche [A, D] : formules exactes a la loi normale a deux variables, verifiees par integration numerique et par un Monte Carlo sur un pool de 5 000 prets (tests/test_vasicek.py).
- **Exemple : pool de 1 Md$ de prets aux entreprises d'une banque hors top 100, tranche 0 % - 8 % (80,0 M$), horizon 1 an.** Perte de long terme 0,85 %, LGD 40 %, donc PD 2,13 % ; rho 0,083. Perte attendue de la tranche : 10,6 % de son nominal = 8,5 M$ (toute la perte attendue du pool). VaR 99 % : pool 3,13 %, tranche 39,1 % = 31,3 M$. ES 99 % : tranche 47,7 % = 38,1 M$. Probabilite d'effacer la tranche : 0,001 %. Avec le rho de Bale (0,161) : VaR 58,1 %, ES 73,5 % ; avec rho = 0,05 : 30,5 % et 35,7 %. La perte attendue de cette tranche epaisse ne depend presque pas de rho ; rho joue sur la queue.
- Pool de plusieurs familles (equivalent_pool, pour la formule fermee seulement ; 6b simule chaque famille) : PD = moyenne ponderee par les encours ; LGD = perte attendue / PD (perte attendue conservee) ; rho = celui qui conserve la variance de la perte quand toutes les familles suivent le meme facteur (prudent). Composition moyenne hors top 100 : PD 1,25 %, LGD 44,5 %, rho 0,105 ; VaR 99 % du pool 2,58 % contre 2,69 % pour le calcul exact (-4 %).

## Limites et points douteux
- **41 points annuels tres autocorreles (0,75 a 0,88) : en pratique 4 ou 5 cycles.** Erreurs types de 0,01 a 0,05 ; la variance est sous-estimee d'environ un quart (rho corrige : immobilier 0,28, entreprises 0,10). A l'inverse, une fois connue l'annee precedente, l'alea a un an est bien plus petit (rho conditionnel 0,01 a 0,06). Decision du 15/11 pour 6b : facteur PERSISTANT, Z(t) = phi Z(t-1) + racine(1 - phi^2) x alea, phi = 0,83 = autocorrelation a un an de Phi^-1(taux de defaut), moyenne des familles ponderee par les encours (pricer_factor.json ; corrige du biais de petit echantillon : 0,91).
- Region = Etat du siege : ne vaut que pour les banques hors top 100, seules utilisees pour les regions. Cible du retrecissement : reglage rho.shrink_target (regional_mean ou national). rho national de la famille = toutes banques, proche du top 100 et au-dessus du hors top 100 (prudent pour une petite banque).
- LGD constante : toute la variation des pertes est attribuee aux defauts alors qu'en crise la LGD monte aussi ; c'est un « rho de pertes », coherent dans le pricer mais pas comparable terme a terme a Bale. LGD consommation et sous-types a verifier (config/pricer.yaml) ; LGD immobilier 20 % dans Bale III final : non verifie.
- Plancher de 2 points de base : pese sur l'immobilier (Montagnes et Pacifique : 7 annees planchees). « Autres » peu fiable (0,05 hors top 100, 0,17 top 100). Vasicek = loi normale, queue mince : copule de Student en 6b.
