# Dashboard (brique 8) : exigences visuelles de Sam (15/11/2026)

Exigence : graphiques TRÈS beaux, lisibles et en couleurs ; interface qui ressemble à un vrai logiciel professionnel (desk de trading, outil de risque), PAS à une appli générée par IA. Tout en anglais.

## Thème (validé, maquette « A v2 »)
- Sombre inspiré terminal, retenu (pas d'imitation de Bloomberg) + BOUTON MODE CLAIR (projection).
- Fond #0b0d10, panneaux #12151a, filets #262a30, texte #c4c8ce, titres #e8eaed, texte secondaire #6f7680.
- Polices : IBM Plex Sans Condensed (texte), IBM Plex Mono (tous les chiffres, alignés).
- Coins carrés, filets fins, pas de cartes arrondies, pas d'emoji, pas de dégradé, pas d'ombre.

## Couleurs des graphiques (sens fixe dans toute l'appli)
- Accent principal ambre #f2a541 (série mise en avant, modèle retenu).
- Palette catégorielle sobre et distincte, lisible sur fond sombre ET clair : ambre #f2a541, bleu acier #5b9bd5, sarcelle #3fb6a8, violet doux #a78bfa, gris #8a9099 (référence, benchmark, naïf).
- Sens : vert #4cc38a = GO / favorable ; rouge #e05252 = alerte, perte totale de tranche, crise ; jamais de vert/rouge pour autre chose.
- Types de prêts toujours de la même couleur partout : immobilier = bleu acier, entreprises (C&I) = terracotta #c68b73 en sombre / #a65f42 en clair, consommation = sarcelle, autres = violet. Terracotta distinct du rouge d'alerte ; ambre réservé à la série mise en avant et au modèle retenu (correction Sam, 8b).
- Crises surlignées par des bandes verticales très discrètes (gris, opacité faible) avec étiquette courte (S&L, GFC, Covid).
- Mode clair : mêmes teintes légèrement assombries pour garder le contraste.

## Règles des graphiques (gabarit Plotly unique)
- Un seul template Plotly défini une fois (fond transparent, grille horizontale très légère, pas de grille verticale, axes fins, polices du thème).
- Titre court en haut à gauche + sous-titre avec l'unité ; source en petit sous le graphique.
- Axes avec unités (%, M$, pb) et formats propres (séparateurs, 1 ou 2 décimales).
- Infobulles soignées (format des nombres, unités, date), légende horizontale en haut ou étiquettes directes en bout de courbe plutôt que légende.
- Pas plus de 4-5 séries par graphique ; la série importante en ambre plus épaisse, les autres plus fines ou en gris.
- Repères annotés quand utile : ligne VaR 99, attachement / détachement, coupon proposé vs juste.
- Densité de vrai logiciel : tuiles de chiffres clés de tailles différentes selon l'importance, horodatage des données dans l'en-tête, tableaux denses alignés à droite pour les nombres.
- Carte par État du siège : médiane des prévisions des banques par défaut ; moyenne pondérée par les encours en option. Afficher la statistique choisie dans le graphique.
- Prévision agrégée des tuiles : moyenne des prévisions retenues, pondérée par les prêts bruts (LNLSGR) au dernier call report, pour les banques du domaine avec prêts positifs et prévision disponible. Définition partagée avec la page Data and method.
- Verdict sans coupon proposé : « Fair coupon only » ; sinon « GO » ou « NO-GO » avec marge en pb.
