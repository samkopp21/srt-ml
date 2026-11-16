# SRT-ML : pertes sur prets des banques US, pricer SRT

Projet individuel du cours Machine Learning (emlyon, prof. Coqueret)

From macro and bank data, I forecast next-year loan losses of US banks by size, and use the forecast to price first-loss SRT tranches.

## Installation

1. Installer [uv](https://docs.astral.sh/uv/).
2. Copier `.env.example` en `.env` et renseigner la cle FRED (gratuite).
3. `uv sync --extra dev` : cree l'environnement (Python 3.12) et installe les librairies.
4. `uv run pytest` : verifie que tout est en place.

## Structure

    src/srt_ml/     code du projet, un module par etape (donnees, features, modeles, pricer, signal)
    tests/          tests automatiques (pytest)
    data/raw/       donnees brutes telechargees (non versionnees)
    data/processed/ donnees nettoyees en Parquet (non versionnees)
    app/            dashboard Streamlit
    notebooks/      exploration et figures du rapport

## Donnees

FRED (API, cle gratuite), FDIC BankFind API (sans cle), Yahoo Finance (yfinance). Voir `CLAUDE.md` pour le detail des series et des champs.
