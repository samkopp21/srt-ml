# Mise en ligne du dashboard (Streamlit Community Cloud) : pas a pas

Pour Sam. Duree : 30 a 45 minutes la premiere fois. Les commandes sont a taper dans le terminal de VS Code
(PowerShell), dans le dossier du projet `C:\Users\samko\Projets\ML SRT`.

## 0. Ce qui part en ligne, et ce qui n'y part pas

- **Part sur GitHub** : le code (`app/`, `src/`, `scripts/`, `tests/`), la configuration (`config/`,
  `.streamlit/`), la documentation (`docs/`), les modeles de production (`models/`, 2 Mo) et la copie
  allegee des donnees pour l'appli en ligne (`deploy/`, environ 7 Mo).
- **Ne part jamais** (fichier `.gitignore`) : `.env` (la cle FRED), `data/raw/` (telechargements),
  `data/processed/` (panel de 400 Mo), `data/dashboard/`, `.venv/`, `outputs/`.
- L'appli en ligne n'a **pas besoin de la cle FRED** : elle ne telecharge rien. Ne la mettez nulle part sur
  GitHub ni dans les « Secrets » de Streamlit.
- En ligne, le bouton « Update data » est desactive (avec une explication) et seules les banques du dernier
  call report sont proposees ; tout le reste fonctionne (pricer, SHAP, graphiques).

## 1. Verifier que tout est pret en local

```powershell
uv run pytest
uv run python scripts/build_deploy.py
git status
```

- `pytest` doit finir par « passed » sans « failed » (environ 10 minutes).
- `build_deploy.py` refait la copie `deploy/` a partir des donnees locales et affiche sa taille
  (« deploy/ : 29 fichiers, 6.9 Mo (FDIC 2026Q3, ... »). S'il dit que les fichiers ne correspondent pas aux modeles, lancer
  d'abord `uv run python scripts/build_dashboard_data.py`.
- `git status` doit dire « nothing to commit, working tree clean ». Sinon : `git add .` puis
  `git commit -m "mise a jour avant mise en ligne"`.

**Si git repond « dubious ownership »** (le dossier `.git` a ete cree par un autre utilisateur Windows,
Codex) : une seule fois, pour dire a Git que ce dossier est sur,

```powershell
git config --global --add safe.directory "C:/Users/samko/Projets/ML SRT"
```

(Sinon, il faut ecrire `git -c safe.directory="C:/Users/samko/Projets/ML SRT"` devant chaque commande git.)

## 2. Controler qu'aucun secret ni donnee lourde ne sera envoye

```powershell
git ls-files | Select-String -Pattern "\.env$", "data/raw/", "data/processed/"
git check-ignore -v .env data/raw/x data/processed/x
git count-objects -vH
```

- La 1re commande ne doit **rien** afficher (aucun de ces fichiers n'est suivi par Git).
- La 2e doit afficher, pour chacun, la ligne de `.gitignore` qui l'exclut.
- La 3e donne la taille de tout l'historique (« size » ou « size-pack ») : environ 22 Mo au 08/12/2026
  (quelques Mo de plus a chaque mise a jour des donnees). Si c'est plus de 100 Mo, s'arreter et demander.

## 3. Creer le depot GitHub PRIVE

1. Se connecter sur <https://github.com> (creer un compte gratuit si besoin).
2. En haut a droite : **+** puis **New repository**.
3. Repository name : `srt-ml`. Cocher **Private**.
4. Ne rien cocher d'autre (pas de README, pas de .gitignore, pas de licence : le projet les a deja).
5. **Create repository**. GitHub affiche l'adresse du depot, par exemple
   `https://github.com/VOTRE-NOM/srt-ml.git` (remplacer VOTRE-NOM par votre identifiant GitHub).

## 4. Envoyer le projet sur GitHub

```powershell
git remote add origin https://github.com/VOTRE-NOM/srt-ml.git
git push -u origin master
```

- La branche du projet s'appelle `master` (c'est normal).
- Au premier `push`, une fenetre de connexion GitHub s'ouvre (Git Credential Manager, installe avec Git) :
  se connecter dans le navigateur et autoriser. Ensuite plus besoin.
- Verifier sur la page du depot que l'on voit `app/`, `deploy/`, `models/`, `README.md`, et **pas** de
  dossier `data/raw` ni de fichier `.env`.

## 5. Creer l'appli sur Streamlit Community Cloud

1. Aller sur <https://share.streamlit.io> et choisir **Continue with GitHub** ; autoriser Streamlit.
   Pour un depot prive, accepter l'acces aux depots prives quand Streamlit le demande.
2. En haut a droite : **Create app**, puis **Yup, I have an app**.
3. Remplir :
   - Repository : `VOTRE-NOM/srt-ml`
   - Branch : `master`
   - Main file path : `app/main.py`
   - App URL (facultatif) : par exemple `srt-ml-desk`
4. **Advanced settings** : Python version **3.12** (le projet est fait pour 3.12 ; ce choix ne peut plus
   etre change ensuite sans supprimer et recreer l'appli). Ne rien mettre dans « Secrets ». **Save**.
5. **Deploy**. La premiere installation prend 3 a 8 minutes : Streamlit lit `app/requirements.txt`
   (61 librairies, versions exactes de `uv.lock`) et `packages.txt` (bibliotheque systeme pour LightGBM).

Pourquoi `app/requirements.txt` et pas a la racine : Streamlit cherche d'abord a cote du fichier principal
(`app/main.py`), puis a la racine ; a la racine il trouverait `uv.lock`, qui passe avant un requirements.txt.

## 6. Verifier l'appli en ligne

- L'onglet **SRT pricer** s'ouvre avec Texas Bank (CERT 21074) ; cliquer **Price deal** : coupon juste
  affiche en une ou deux secondes.
- Dans la barre de gauche, **Update data** est grise ; en passant la souris dessus, une bulle explique
  pourquoi.
- **Bank explorer** : JPMorgan (CERT 628), historique depuis 1985 ; « Load local SHAP explanation »
  fonctionne.
- En cas d'erreur : menu **Manage app** (en bas a droite de l'appli) puis les journaux (logs). Erreur
  « libgomp » : verifier que `packages.txt` est bien a la racine du depot.

## 7. Donner l'acces au professeur

Une appli creee depuis un depot prive est **privee par defaut** (visible par vous seul).

1. Ouvrir l'appli, cliquer **Share** en haut a droite.
2. Taper l'adresse e-mail du professeur, cliquer **Invite**.
3. Il recoit un e-mail avec le lien. Il se connecte avec Google si son adresse est un compte Google,
   sinon avec un lien a usage unique recu par e-mail.

Limites a connaitre : une seule appli privee par compte Streamlit gratuit ; l'invite ne peut pas inviter
d'autres personnes ; il ne voit pas le code (le depot GitHub reste prive, l'inviter aussi sur GitHub
seulement si vous voulez qu'il lise le code : depot > Settings > Collaborators > Add people).

## 8. Mettre a jour la version en ligne plus tard

En local : bouton **Update data** (ou `uv run python scripts/update_all.py`). La derniere etape refait
`deploy/`. Puis :

```powershell
uv run pytest
git add .
git commit -m "donnees FDIC T4 2026"
git push
```

Streamlit Community Cloud voit le nouveau commit et relance l'appli tout seul (une a deux minutes).
Apres un `git push`, verifier en ligne la date « FDIC call reports » dans la barre de gauche.
