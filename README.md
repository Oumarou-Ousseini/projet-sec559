# Projet de synthese UE SEC 559 - Steganalyse video par Deep Learning
Universite de Maroua - ENSP - INFOTEL - IC5 Crypto. Remise : 24 decembre 2026.

## Installation locale (legere)
```
python -m venv .venv
.venv\Scripts\activate          (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
python check_env.py
pytest -q
```
TensorFlow : facultatif en local (pip install -r requirements-tf.txt). Entrainement sur Colab/Kaggle.

## Structure
src/stego (insertion, extraction) - src/features (DCT, DWT, syndrome) - src/models (A, B, DeepFake)
notebooks - android - paper (article) - docs/journal.md - results/experiments.csv

## Regles
Graine 42 ; train/val/test separes PAR VIDEO ; ne jamais versionner videos ni modeles.
