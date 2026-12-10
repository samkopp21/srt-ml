# Dashboard 8b — onglet SRT pricer (17/11/2026)

Branche de travail : `essai-codex-8b`, sans merge ni rebase.
Lancer : `uv run python -m streamlit run app/main.py`.
Le pricer est maintenant la page d'accueil ; tous ses textes sont en anglais.

## Fichiers et lecture des resultats
- `app/app_pages/5_SRT_pricer.py` ouvre le bureau de pricing.
- `app/lib/pricer_page.py` gere les saisies, vues, comparaison et telechargements.
- `app/lib/pricing.py` relie les API existantes, cache, traduit les garde-fous et exporte.
- `app/lib/charts.py` conserve le gabarit unique et ajoute le rejeu sur bande Monte Carlo.
- `theme.py`, `data.py`, Style preview et le constructeur de donnees appliquent les corrections 8a.
- `pricer.py` et sa configuration ne changent que pour la decision 6c et ses libelles.

## Utilisation
Choisir une banque par nom/CERT ou saisir les pertes annuelles par famille.
La fiche bancaire vient de `predict_bank` : total, familles, rang et alerte de decile.
Le pool reste distinct du bilan ; les quatre curseurs somment toujours a 100 %.
Les Etats selectionnes ont des poids egaux ; aide explicite pour le choix vide.
Regler tranche, duree, rendement, coupon facultatif, puis cliquer « Price deal ».
Les options avancees couvrent LGD, rho, copule, persistance, qualite et amortissement.
Elles couvrent aussi nombre de prets, demi-vie, long terme et 10 000 a 500 000 simulations.
Sans coupon : « Fair coupon only » ; sinon GO/NO-GO et marge contre le coupon juste.
`tail_enabled=False` : le coupon de queue reste affiche, sans contraindre le verdict.
Les vues proposent distributions, pertes annuelles, flux, sensibilites, copules et crises.
Les sensibilites gardent le nombre de simulations et la graine du deal ; calcul a l'ouverture.
« Add to comparison » conserve les deals en session ; CSV metriques/flux et resume texte.
Les exports figent les entrees, pertes utilisees, parametres, sorties et avertissements.
Les saisies survivent aux changements d'onglet ; un prix ancien est clairement signale.

## Corrections et verification
C&I terracotta sombre/clair ; carte mediane par defaut, moyenne ponderee en option.
Agregat unique : previsions retenues ponderees par LNLSGR au dernier call report.
Definition visible dans l'aide et Data and method ; perimetre documente.
Tests : `uv run pytest` = 279/279 ; AppTest couvre banque/manuelle, curseurs, verdicts, vues et comparaison.
Mesure Texas Bank, 50 000 : prix 0,129 s, cache 0,004 s, analyses 1,247 s.
Premier chargement des previsions : 5,325 s ; il precede le bouton de pricing.
Captures reelles : `figures/8b_pricer_dark.png` et `figures/8b_pricer_light.png`.
Reproduction : `uv run --with playwright python scripts/capture_dashboard_pricer.py` (serveur actif) (script supprime le 10/12, casse par le style dense : remplace par `scripts/capture_dashboard_dense.py` et `scripts/capture_retouches.py`).
Limites : qualite/amortissement saisis, prets egaux, regions moyennes ; aucun nouveau calibrage.
