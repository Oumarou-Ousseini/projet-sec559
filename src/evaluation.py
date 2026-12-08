"""Metriques de steganalyse (bloc 5 du cours) : AUC, P_E = min (P_FA + P_MD) / 2, exactitude."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def metriques(y_vrai, score) -> dict:
    y_vrai, score = np.asarray(y_vrai), np.asarray(score)
    fpr, tpr, seuils = roc_curve(y_vrai, score)
    pe = float(np.min(0.5 * (fpr + 1 - tpr)))
    return {"auc": float(roc_auc_score(y_vrai, score)), "pe": pe, "exactitude_pe": 1 - pe}


def _exactitude_equilibree(y_vrai, score, seuil) -> float:
    """Moyenne du taux de vrais positifs et du taux de vrais negatifs (insensible au desequilibre cover/stego)."""
    y_vrai, pred = np.asarray(y_vrai), np.asarray(score) >= seuil
    tpr = np.mean(pred[y_vrai == 1]) if np.any(y_vrai == 1) else 0.0
    tnr = np.mean(~pred[y_vrai == 0]) if np.any(y_vrai == 0) else 0.0
    return float(0.5 * (tpr + tnr))


def meilleur_seuil(y_vrai, score) -> float:
    """Seuil qui maximise l'exactitude equilibree (a choisir sur la VALIDATION, jamais sur le test)."""
    y_vrai, score = np.asarray(y_vrai), np.asarray(score)
    candidats = np.unique(score)
    if len(candidats) > 400:
        candidats = np.quantile(score, np.linspace(0, 1, 400))
    exact = [_exactitude_equilibree(y_vrai, score, s) for s in candidats]
    return float(candidats[int(np.argmax(exact))])


def exactitude(y_vrai, score, seuil) -> float:
    """Exactitude equilibree au seuil donne (egale a l'exactitude usuelle quand les classes sont equilibrees)."""
    return _exactitude_equilibree(y_vrai, score, seuil)
