# Cas pratique guidé (brique 8e) : choix des banques

Écrit par `uv run python scripts/case_study_select.py` le 10/12/2026 (call reports FDIC du 30/09/2026). Les chiffres sont ceux du dashboard (mêmes fonctions : `app/lib/case_study.py`). Paire retenue dans `app/case_study.yaml`.

## Critères

- **Univers** : banques hors top 100 du dernier call report, dans le domaine du modèle, immobilier et entreprises (C&I) dans le domaine avec prévisions positives, encours bruts de 1 à 8 Md$, portefeuille classique de banque régionale (immobilier 60-90 %, C&I 8-35 %, consommation + autres ≤ 15 %), nom lisible (aucun mot abrégé ou tronqué), siège dans un des 50 États ou DC : **190 banques**.
- **Banque A** : décile le plus risqué de son groupe selon `predict_bank` ; **risquée sur l'année** (décision du 10/12) : provisions sur 4 trimestres (`provision_rate_4q`), pertes sur 4 trimestres (`nco_rate_4q`) ou prêts non performants (`npl_ratio`) dans les 10 % les plus hauts des banques hors top 100 ; SHAP clair : les 3 plus fortes contributions à la hausse sont des variables bancaires parlantes et font au moins la moitié des contributions positives ; la plus forte et au moins 2 des 3 sont ces variables annuelles, qui pèsent plus que celles du seul dernier trimestre (`provision_rate`, `nco_rate_q`). Banques du décile le plus risqué dans l'univers : 15.
- **Banque B** : parmi les 15 % les plus sûres de son groupe.
- **Paire** : encours dans un rapport ≤ 2,5 ; répartition immobilier / C&I de chaque banque à moins de 12 points de celle du pool ; aucun avertissement du pricer sauf « décile le plus risqué » pour A.
- **Deal identique** : pool de 300 M$, immobilier / C&I = moyenne des deux bilans arrondie à 5 points, tranche 0-8 %, 5 ans, rendement exigé 10 %, autres réglages par défaut (copule gaussienne, qualité du pool 1, pas d'amortissement, 50 000 trajectoires).
- **Coupons** (pas de 0,25 point) : B = coupon juste + 0,50 à 0,75 point (GO) ; A = coupon juste − 1 à 1,25 point (NO-GO), plafonné à 16 % ; 10 % ≤ coupons ≤ 16 %, A ≥ B + 1 point, marge de A ≥ −250 pb. Marges assez larges pour résister à une mise à jour trimestrielle des prévisions.
- **Rejeu 2007-2011** (rejeu par banque, défaut du pricer depuis le 10/12 : multiples de crise de la région × perte attendue du pool, qui part de la prévision de la banque) : perte de la tranche A au moins 25 points au-dessus de celle de B.
- **Classement** : 2 × clarté SHAP + part annuelle du SHAP + écart de rejeu + écart de rang (percentile) − 0,3 × |log(rapport de taille)| ; 3 paires avec des banques A différentes (et B différentes si possible). Paires admissibles : **6**.

## Trois paires candidates

| # | Banque A (rang) | Banque B (rang) | Encours A / B (Md$) | Pool immo / C&I | Coupon juste A / B | Coupon proposé A / B | Marge A / B (pb) | Rejeu 2007-11 A / B (ancien rejeu) | Risque relatif A / B | Clarté SHAP A (part annuelle) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (retenue) | Meridian Bank (PA, 220/4038) | Fairfield County Bank (CT, 3816/4038) | 2.21 / 1.51 | 85 / 15 | 16.15 % / 12.03 % | 15.00 % / 12.75 % | -115 / +72 | 51% / 15% (47% / 26%) | 1.32 / 0.06 | 64% (53%) |
| 2 | Eaglebank (MD, 272/4038) | West Bank (IA, 3510/4038) | 6.58 / 3.00 | 80 / 20 | 15.34 % / 12.28 % | 14.25 % / 13.00 % | -109 / +72 | 91% / 35% (88% / 64%) | 1.04 / 0.07 | 58% (58%) |
| 3 | County National Bank (MI, 277/4038) | Shinhan Bank America (NY, 3455/4038) | 1.14 / 1.77 | 80 / 20 | 15.73 % / 12.43 % | 14.50 % / 13.00 % | -123 / +57 | 93% / 29% (88% / 48%) | 1.16 / 0.10 | 52% (34%) |

Variables SHAP des banques A (3 plus fortes contributions à la hausse) : paire 1 : npl_ratio, nco_rate_4q, npl_change_yoy ; paire 2 : nco_rate_4q, npl_ratio, provision_rate_4q ; paire 3 : npl_ratio, provision_rate, nco_rate_4q.

Variables annuelles des banques A (valeur, centile parmi les banques hors top 100) : paire 1 : provision_rate_4q 0.67 % (centile 94) ; nco_rate_4q 0.71 % (centile 95) ; npl_ratio 3.55 % (centile 95) ; paire 2 : provision_rate_4q 0.75 % (centile 95) ; nco_rate_4q 1.29 % (centile 97) ; npl_ratio 2.73 % (centile 93) ; paire 3 : provision_rate_4q 0.45 % (centile 89) ; nco_rate_4q 0.43 % (centile 91) ; npl_ratio 2.43 % (centile 91).

Risque relatif = perte attendue du pool en année 1 (prévision de la banque) / perte de long terme du segment ; ancien rejeu = `replay_base="segment"` (perte de long terme du segment, sans la prévision).

## Paire retenue : Meridian Bank (PA) contre Fairfield County Bank (CT)

- **A, Meridian Bank** (CERT 57777, Middle Atlantic) : rang 220 sur 4038 (décile le plus risqué), prévision 0.60 % ; SHAP : Nonperforming loan ratio 3.55% (+0.120 pt); Net charge-off rate, trailing year 0.71% (+0.038 pt); NPL ratio change, 1 year +1.02 pp (+0.037 pt).
- **B, Fairfield County Bank** (CERT 18213, New England) : rang 3816 sur 4038, prévision 0.01 % ; SHAP vers le bas : Provision rate, trailing year 0.03% (-0.139 pt); Nonperforming loan ratio 0.05% (-0.088 pt); Provision rate, quarter -0.04% (-0.045 pt).
- Deal : pool 300 M$, immobilier 85 % / C&I 15 %, tranche 0-8 %, 5 ans, rendement exigé 10 %.
- A propose 15.00 %, coupon juste 16.15 % : **NO-GO** (-115 pb) ; B propose 12.75 %, coupon juste 12.03 % : **GO** (+72 pb).
- Perte attendue de la tranche : A 27.1%, B 10.6% ; effacement : A 2.8%, B 1.2%.
- Rejeu 2007-2011 (départ 2007, à partir de la prévision de chaque banque) : tranche A 51% (TRI 3.5%), tranche B 15% (TRI 9.9%). Risque relatif du pool : A 1.32, B 0.06 fois la perte de long terme du segment. L'écart mêle le risque propre des banques et l'histoire de la région du pool (Middle Atlantic contre New England) : avec l'ancien rejeu (région seule), 47% contre 26%.
- Négociation : A devient GO à 16.25 % (coupon juste arrondi au quart de point supérieur, marge +10 pb).

## Changer de paire

Mettre `selected: 2` (ou 3) dans `app/case_study.yaml`, ou `uv run python scripts/case_study_select.py --pair 2` ; puis `uv run pytest tests/test_dashboard_case_study.py`, les captures (`scripts/capture_case_study.py`) et le PDF (`scripts/build_case_study_pdf.py`).

Après chaque Update data, les prévisions changent : `uv run python scripts/case_study_select.py --check` dit si l'histoire tient encore (A NO-GO, B GO, explication SHAP de A sur des variables annuelles, rejeu nettement pire pour A) ; sinon relancer la sélection.
