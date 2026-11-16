# Brique 8a : fondations du dashboard (15/11/2026)

**Lancer** : `uv run python -m streamlit run app/main.py` (Smart App Control bloque `streamlit.exe`, comme pyarrow 26.0.1). Données du dashboard : `uv run python scripts/build_dashboard_data.py` (9 s). Tests : `uv run pytest` = 264/264 (246 + 18 nouveaux).

| Fichier | Rôle |
|---|---|
| app/main.py | point d'entrée : configuration, thème, onglets en haut (st.navigation), bandeau fixe, barre latérale |
| app/app_pages/ | un fichier par onglet (6 pages « coming in 8b/8c » + 0_Style_preview.py, à retirer en 8d) |
| app/lib/theme.py | jetons de couleur sombre / clair, polices, CSS (masque menu, bouton Deploy, pied de page, barre colorée) |
| app/lib/charts.py | gabarits Plotly srt_dark / srt_light ; line_chart, bar_chart, histogram_with_markers, heatmap, choropleth_us, kpi_tiles |
| app/lib/data.py, components.py, sidebar.py | lecture en cache de data/dashboard/, composants (bandeau, sections, tableaux denses), barre latérale |
| scripts/build_dashboard_data.py | 12 petits fichiers (3,8 Mo, non ignorés par Git : serviront à la mise en ligne) dans data/dashboard/ ; option `--out` |
| .streamlit/config.toml | thème sombre, IBM Plex Sans Condensed + IBM Plex Mono (Google Fonts), coins carrés |

**Thème** : couleurs exactes de docs/dashboard_style.md. Mode clair = mêmes teintes assombries (contraste ≥ 3,3:1 sur blanc, vérifié). Streamlit ne sait pas changer de thème depuis le code : config.toml fixe le sombre, le CSS de theme.py bascule tout (variables `--srt-*`) et chaque graphique prend le gabarit du mode. `?theme=light` dans l'adresse ouvre directement en clair.

**Barre latérale** : dates FDIC / FRED / construction, modèle de production (LightGBM, entraîné le 14/11, 134 arbres), choix lgbm / rf, bouton « Update data » (7 étapes : FRED, FDIC, marché, panel, entraînement, paramètres du pricer, fichiers du dashboard ; désactivé en ligne avec explication), interrupteur « Light mode ».

**Rapidité** : exécution serveur 0,16 s pour la page de style (0,01 s pour les autres) ; les modèles ne sont jamais chargés par les pages de 8a (le deal d'exemple est précalculé).

**Page de style** (à valider par Sam) : tuiles (prévision à 1 an : toutes 0,60 %, top 100 0,67 %, smaller banks 0,31 %), historique Fed 1985-2026 avec S&L / GFC / Covid, carte par État (smaller banks par défaut), distribution des pertes de tranche du deal Texas Bank de 6b (coupon juste 15,88 % ; espérance 21,8 %, VaR 95 61 %, ES 95 81 %, VaR 99 100 %, effacement 1,14 %), tableau dense, signification des couleurs.

![sombre](figures/8a_style_dark.png)
![clair](figures/8a_style_light.png)

**Douteux / à décider**
1. Dossier `app/app_pages/` au lieu de `app/pages/` : le nom `pages/` déclenche l'ancienne détection automatique de Streamlit, en conflit avec st.navigation (fenêtre « Page not found » et page grisée constatées).
2. Mode clair par CSS : `st.dataframe` (dessiné en canvas) ne suit PAS le mode clair → utiliser `components.html_table` ; listes déroulantes et curseurs à revérifier en clair en 8b/8c.
3. Choix lgbm / rf : ne pilote que les vues de back-test (seul LightGBM est en production).
4. Prévisions des tuiles = prévision retenue (hybride) pondérée par les prêts bruts de toutes les banques du domaine : 0,60 / 0,67 / 0,31 %, contre 0,57 / 0,63 / 0,32 % en 5c (lgbm brut, périmètre commercial 3f). Une seule définition à choisir pour 8b.
5. Carte « All banks » par État du SIÈGE : dominée par les banques de cartes (Virginie 2,6 % = Capital One, Utah, Dakota du Sud) ; d'où « smaller banks » par défaut.
6. Polices Google Fonts et fond de carte Plotly chargés depuis Internet (sans réseau : polices de secours, carte vide).
7. Bouton « Update data » non testé de bout en bout (10 min, téléchargements) ; commandes vérifiées une par une dans le code.
8. Texte secondaire #6f7680 : contraste 4,0:1 sur les panneaux (sous la norme AA 4,5:1 pour le petit texte) ; gardé car fixé par la maquette.
9. Catalogue des variables encore en français (config/features.yaml) : traduction à faire en 8b.
