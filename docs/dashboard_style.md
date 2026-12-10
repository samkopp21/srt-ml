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

## Densité (demande Sam du 10/12/2026, branche dashboard-dense ; rapport docs/dashboard_dense.md)
Style terminal DENSE : l'essentiel visible à l'ouverture d'un onglet en 1920 x 1080 à 100 % (graphiques principaux sans défiler), les explications à un clic. Ne jamais supprimer une information : la réduire, la regrouper ou la replier.
- Pas de grand titre ni de phrase de présentation en haut des pages : le nom de l'onglet est dans le bandeau fixe (components.header_strip), sa description dans une bulle (?) à côté (components.PAGE_HELP).
- Un seul menu « About this view » par page, dans le bandeau à droite du nom de l'onglet (`with components.about():`, `components.about_section(titre)`) : notes de méthode, lignes de couverture, définitions, guides de lecture, limites. Bulles help= sur les saisies.
- Restent visibles seulement les avertissements qui changent une décision (garde-fous du pricer, décile le plus risqué, banque hors domaine, données périmées), en version courte d'une ligne et détail replié (pricer : « Guardrails (n) » + « Guardrail details », SOUS les graphiques depuis le 10/12 au soir, annoncés par un repère rouge « ⚠ n guardrail(s) ↓ » dans la tuile Decision, seulement s'il y a une alerte).
- Marges et espaces divisés par deux (theme.py, bloc « density ») ; titres de section petits (0,7 rem, majuscules) et collés à leur contenu ; libellés de saisie 0,68 rem ; champs de 30 px.
- Tuiles KPI en bandeau compact : libellé et sous-libellé sur UNE ligne (sous-libellé coupé avec « … », texte complet au survol), valeur dessous ; hauteur ~55 px. Exception : les 5 tuiles du haut du pricer sont « empilées » (charts.kpi_tiles(..., stacked=True) : libellé + repère, valeur, sous-libellé entier sur sa ligne ; ~77 px).
- Sélecteurs sur une ligne au-dessus de leur graphique, libellé replié (label_visibility="collapsed") quand le titre de section suffit ; graphiques côte à côte dès que la largeur le permet (hauteur 300-360 px).
- Lignes d'information secondaires (pool, rendement exigé, temps de calcul, nombre de lignes) : components.info_line, petite police mono, une ligne.
- Contenu de page dans UN emplacement (main.py : components.page_slot) vidé à chaque changement d'onglet : rien d'un onglet précédent ne peut rester affiché en bas (bug de la tuile fantôme).
- Contrôle : `uv run --with playwright python scripts/capture_dashboard_dense.py --port 8519 --prefix dense_after --fold --ghost` (captures sombre / clair, bas des graphiques < 1080 px, tuile fantôme).
- EXCEPTION (décision Sam 10/12/2026, rapport docs/dashboard_welcome.md) : la page d'accueil Welcome (vidéo d'introduction + cas pratique) n'est PAS dense : une colonne centrée de 1100 px au plus, texte plus grand, plus d'espace ; mêmes couleurs et polices, sombre et clair. Seule entorse au style : la vidéo a des coins légèrement arrondis (6 px) et un halo ambre discret. Toutes ses règles CSS sont limitées au conteneur « welcome » (bloc Welcome de app/lib/theme.py).
