# Dashboard 8c — cinq onglets (17/11/2026)
Branche : `essai-codex-8c`, créée depuis `essai-codex-8b` / `0ed42ff`, sans merge ni rebase.
Lancement : `uv run python -m streamlit run app/main.py` ; Python officiel 3.12.10 conservé.

- Overview : pertes observées/prévues, histoire Fed 1985+, carte médiane/pondérée, macro datée.
- Bank explorer : recherche FDIC, bilan, historique/groupe, `predict_bank`, rang et avertissements.
- SHAP local à la demande : arbres sauvegardés, contributions au LightGBM brut, pont hybride séparé.
- Model performance : prévisions hors échantillon, groupes/périodes/modèles, erreurs par banque et en dollars.
- AR panel(t) toujours présent ; Fed AR(t−1) garde son propre réalisé et son décalage explicite.
- Alerte : 84,4 % de 917 observations pré-faillite parmi 154 686, plis 2007–2011, horizon éligible 3–4 trimestres.
- Features : SHAP enregistrés des plis 2008/2015/2025 (73 279 lignes), effets par décile, catalogue anglais de 52 variables.
- Data and method : sources datées, entonnoir réel, cible/survie/publication, contrôle panel/Fed et limites.
- SRT pricer reste l'accueil ; Style preview conservé ; C&I terracotta.

Fichiers : cinq pages `app/app_pages/`, nouveaux `app/lib/{explorer,performance,feature_views,feature_labels,method}.py`.
Fondations ajustées : `charts.py`, `data.py`, `theme.py`, `main.py` et `scripts/build_dashboard_data.py`.
QA : `tests/test_dashboard*.py`, `scripts/benchmark_dashboard_tabs.py`, `scripts/capture_dashboard_tabs.py` (script supprime le 10/12, casse par le style dense : remplace par `scripts/capture_dashboard_dense.py` et `scripts/capture_retouches.py`).
Fond de carte Plotly embarqué dans `app/assets/` : plus de requête CDN pour les contours.
Données : FDIC/FRED/marché déjà présents, panel/cibles/NCO, prévisions 4/5c/5d, SHAP 5c, modèles et `hybrid.json`.
Aucun entraînement, téléchargement de données financières, changement métier, modèle ou dépendance.
Préparation complète sans exemple pricer : 58 s ; 24 fichiers légers avec exemples existants, environ 4 Mo.
Lectures en cache par date/taille ; SHAP par banque/cible à la demande ; sources modifiées signalées.

Mesures AppTest, processus neuf par page, secondes (premier / interaction en cache) :
Overview 2,03 / 0,13 ; Bank explorer 23,37 / 0,13 ; Model performance 3,34 / 0,41.
Features 3,44 / 0,14 ; Data and method 3,31 / 0,10.
Mesures serveur, imports compris ; hors peinture navigateur/réseau/démarrage Python, machine en cours de travail.
SHAP local Texas Bank : 0,352 / 0,004 s ; `predict_bank` isolé : 6,709 / 0,003 s.
Tests : état initial 279/279 (558 s) ; dashboard intégré 62/62 (135 s) ; suite finale 309/309 (681 s), pricer inclus.
Dernière finition SHAP : 10/10 (34 s) ; 16 captures réelles sombre/clair `docs/figures/8c_*` (10 pages + détails).

Limites : premier chargement production coûteux ; historique individuel/SHAP local demandent les sources locales.
Les tuiles prévoient 4 179 banques ; observations disponibles pour 4 163, exclusions visibles.
Carte : 50 États et DC ; neuf banques de territoires/siège inconnu omises ; siège ≠ géographie des prêts.
Top 100 production inclut 11 thrifts au-dessus du seuil commercial ; les 111 banques sont annoncées.
SHAP historique limité à trois plis ; association non causale ; classement ≠ probabilité de faillite.
Crises non anticipées, faux pic Covid et sélection hybride influencée par les tests restent visibles.
Pricer : qualité/amortissement saisis, prêts égaux et géographie approximative ; aucune validation nouvelle de ces hypothèses.
