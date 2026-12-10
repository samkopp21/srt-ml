# Cas pratique guidé (brique 8e) : choix des banques

Écrit par `uv run python scripts/case_study_select.py` le 10/12/2026 (call reports FDIC du 30/09/2026). Les chiffres sont ceux du dashboard (mêmes fonctions : `app/lib/case_study.py`). Paire retenue dans `app/case_study.yaml`.

## Critères

- **Univers** : banques hors top 100 du dernier call report, dans le domaine du modèle, immobilier et entreprises (C&I) dans le domaine avec prévisions positives, encours bruts de 1 à 8 Md$, portefeuille classique de banque régionale (immobilier 60-90 %, C&I 8-35 %, consommation + autres ≤ 15 %), nom lisible (aucun mot abrégé ou tronqué), siège dans un des 50 États ou DC : **190 banques**.
- **Banque A** : décile le plus risqué de son groupe selon `predict_bank` ; SHAP clair : les 3 plus fortes contributions à la hausse sont des variables bancaires parlantes (qualité du crédit, pertes passées, capital, rentabilité, croissance) et font au moins la moitié des contributions positives.
- **Banque B** : parmi les 15 % les plus sûres de son groupe.
- **Paire** : encours dans un rapport ≤ 2,5 ; répartition immobilier / C&I de chaque banque à moins de 12 points de celle du pool ; aucun avertissement du pricer sauf « décile le plus risqué » pour A.
- **Deal identique** : pool de 300 M$, immobilier / C&I = moyenne des deux bilans arrondie à 5 points, tranche 0-8 %, 5 ans, rendement exigé 10 %, autres réglages par défaut (copule gaussienne, qualité du pool 1, pas d'amortissement, 50 000 trajectoires).
- **Coupons** (pas de 0,25 point) : B = coupon juste + 0,50 à 0,75 point (GO) ; A = coupon juste − 1 à 1,25 point (NO-GO), plafonné à 16 % ; 10 % ≤ coupons ≤ 16 %, A ≥ B + 1 point, marge de A ≥ −250 pb. Marges assez larges pour résister à une mise à jour trimestrielle des prévisions.
- **Rejeu 2007-2011** : perte de la tranche A au moins 25 points au-dessus de celle de B.
- **Classement** : 2 × clarté SHAP + écart de rejeu + écart de rang (percentile) − 0,3 × |log(rapport de taille)| ; 3 paires avec des banques A différentes (et B différentes si possible). Paires admissibles : **7**.

## Trois paires candidates

| # | Banque A (rang) | Banque B (rang) | Encours A / B (Md$) | Pool immo / C&I | Coupon juste A / B | Coupon proposé A / B | Marge A / B (pb) | Rejeu 2007-11 A / B | Clarté SHAP A |
|---|---|---|---|---|---|---|---|---|---|
| 1 (retenue) | First Bank Midwest (IN, 224/4038) | Fairfield County Bank (CT, 3816/4038) | 2.03 / 1.51 | 85 / 15 | 15.16 % / 12.03 % | 14.00 % / 12.75 % | -116 / +72 | 87% / 26% | 66% |
| 2 | County National Bank (MI, 277/4038) | Fairfield County Bank (CT, 3816/4038) | 1.14 / 1.51 | 85 / 15 | 15.23 % / 12.03 % | 14.00 % / 12.75 % | -123 / +72 | 87% / 26% | 52% |
| 3 | Bank of Commerce (ID, 226/4038) | Shinhan Bank America (NY, 3455/4038) | 1.79 / 1.77 | 80 / 20 | 16.25 % / 12.43 % | 15.00 % / 13.00 % | -125 / +57 | 73% / 48% | 63% |

Variables SHAP des banques A (3 plus fortes contributions à la hausse) : paire 1 : provision_rate, nco_rate_4q, nco_rate_q ; paire 2 : npl_ratio, provision_rate, nco_rate_4q ; paire 3 : provision_rate, nco_con_rate_4q, nco_rate_q.

## Paire retenue : First Bank Midwest (IN) contre Fairfield County Bank (CT)

- **A, First Bank Midwest** (CERT 28533, East North Central) : rang 224 sur 4038 (décile le plus risqué), prévision 0.60 % ; SHAP : Provision rate, quarter 1.21% (+0.146 pt); Net charge-off rate, trailing year 0.54% (+0.037 pt); Net charge-off rate, quarter 1.20% (+0.031 pt).
- **B, Fairfield County Bank** (CERT 18213, New England) : rang 3816 sur 4038, prévision 0.01 % ; SHAP vers le bas : Provision rate, trailing year 0.03% (-0.139 pt); Nonperforming loan ratio 0.05% (-0.088 pt); Provision rate, quarter -0.04% (-0.045 pt).
- Deal : pool 300 M$, immobilier 85 % / C&I 15 %, tranche 0-8 %, 5 ans, rendement exigé 10 %.
- A propose 14.00 %, coupon juste 15.16 % : **NO-GO** (-116 pb) ; B propose 12.75 %, coupon juste 12.03 % : **GO** (+72 pb).
- Perte attendue de la tranche : A 23.1%, B 10.6% ; effacement : A 4.1%, B 1.2%.
- Rejeu 2007-2011 (départ 2007) : tranche A 87% (TRI -13.2%), tranche B 26% (TRI 7.5%). ATTENTION : le rejeu n'utilise pas la prévision de la banque, seulement la perte de long terme et l'histoire de la RÉGION du pool (East North Central contre New England) : l'écart vient de la géographie.
- Négociation : A devient GO à 15.25 % (coupon juste arrondi au quart de point supérieur, marge +9 pb).

## Changer de paire

Mettre `selected: 2` (ou 3) dans `app/case_study.yaml`, ou `uv run python scripts/case_study_select.py --pair 2` ; puis `uv run pytest tests/test_dashboard_case_study.py`, les captures (`scripts/capture_case_study.py`) et le PDF (`scripts/build_case_study_pdf.py`).

Après chaque Update data, les prévisions changent : `uv run python scripts/case_study_select.py --check` dit si l'histoire tient encore (A NO-GO, B GO, rejeu nettement pire pour A) ; sinon relancer la sélection.
