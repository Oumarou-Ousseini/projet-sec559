"""Baseline classique : caracteristiques manuelles (histogrammes, syndromes) + regression logistique.
Sert de point de comparaison pour les reseaux (bloc 8 du cours).  Lancer : python scripts/baseline.py"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.chargeur import VARIANTES, charger_entrees
from src.evaluation import exactitude, meilleur_seuil, metriques
from src.features.preparation import NB_HIST

ALPHA_VARIANTE = {"0.1": 0.1, "0.2": 0.2, "0.4": 0.4}


def assembler(e):
    """Matrice de caracteristiques, etiquettes (0 cover / 1 stego), taux vrais, variante de chaque ligne."""
    X, y, a, var = [e["cover"][1]], [np.zeros(len(e["cover"][1]))], [np.zeros(len(e["cover"][1]))], ["cover"] * len(e["cover"][1])
    for v in VARIANTES:
        vec = e["stego"][v][1]
        X.append(vec)
        y.append(np.ones(len(vec)))
        a.append(e["alpha_cont"] if v == "cont" else np.full(len(vec), ALPHA_VARIANTE[v]))
        var += [v] * len(vec)
    return np.concatenate(X), np.concatenate(y), np.concatenate(a), np.array(var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--qf", type=int, default=60)
    a = ap.parse_args()
    tr, va, te = (assembler(charger_entrees(a.dossier, s, a.qf)) for s in ("train", "val", "test"))
    print(f"train {len(tr[0])} lignes | val {len(va[0])} | test {len(te[0])}\n")

    for nom, cols in (("histogrammes seuls", slice(0, NB_HIST)), ("histogrammes + syndromes (codes correcteurs)", slice(0, None))):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
        clf.fit(tr[0][:, cols], tr[1])
        s_val = clf.decision_function(va[0][:, cols])
        seuil = meilleur_seuil(va[1], s_val)
        s_te = clf.decision_function(te[0][:, cols])
        print(f"=== Detection - {nom}")
        print("taux   |   AUC   |   P_E   | exactitude (seuil de la validation)")
        for v in VARIANTES:
            m = (te[3] == "cover") | (te[3] == v)
            r = metriques(te[1][m], s_te[m])
            print(f"{v:6s} | {r['auc']:.3f}   | {r['pe']:.3f}   | {exactitude(te[1][m], s_te[m], seuil):.3f}")
        print()

    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(tr[0], tr[2])
    p = reg.predict(te[0])
    m = te[3] == "cont"
    print("=== Estimation du taux d'insertion (regression de Ridge, toutes caracteristiques)")
    print(f"erreur absolue moyenne sur les stego a taux continu : {np.mean(np.abs(p[m] - te[2][m])):.3f} bpnzAC")
    print(f"(reference : predire toujours la moyenne -> {np.mean(np.abs(te[2][m] - np.mean(tr[2][tr[3] == 'cont']))):.3f})")


if __name__ == "__main__":
    main()
