"""Estimation de la TAILLE du message (taux d'insertion en bpnzAC) par regression sur caracteristiques.
Compare plusieurs estimateurs a un estimateur 'constant' (reference) et convertit le taux en nombre d'octets.
Lancer : python scripts/estimer_taille.py"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.chargeur import VARIANTES, charger_entrees
from scripts.baseline import ALPHA_VARIANTE, assembler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--qf", type=int, default=60)
    a = ap.parse_args()
    tr, va, te = (assembler(charger_entrees(a.dossier, s, a.qf)) for s in ("train", "val", "test"))
    # on apprend sur les stego uniquement (un cover n'a pas de taux a estimer)
    masque = lambda d: d[3] != "cover"
    Xtr, ytr = tr[0][masque(tr)], tr[2][masque(tr)]
    Xva, yva = va[0][masque(va)], va[2][masque(va)]
    Xte, yte, vte = te[0][masque(te)], te[2][masque(te)], te[3][masque(te)]

    modeles = {
        "constant (reference)": None,
        "Ridge (lineaire)": make_pipeline(StandardScaler(), Ridge(alpha=3.0)),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, random_state=42),
    }
    print("estimateur            | erreur abs. moyenne (bpnzAC) : validation | test | erreur relative test")
    meilleur, meilleur_val = None, 9
    for nom, m in modeles.items():
        if m is None:
            pv, pt = np.full(len(yva), ytr.mean()), np.full(len(yte), ytr.mean())
        else:
            m.fit(Xtr, ytr)
            pv, pt = m.predict(Xva), m.predict(Xte)
        mv, mt = np.mean(np.abs(pv - yva)), np.mean(np.abs(pt - yte))
        rel = np.mean(np.abs(pt - yte) / yte)
        print(f"{nom:21s} | {mv:.3f} | {mt:.3f} | {100 * rel:.0f} %")
        if m is not None and mv < meilleur_val:
            meilleur, meilleur_val, nom_m = m, mv, nom
    print(f"\nMeilleur estimateur (choisi sur la validation) : {nom_m}")
    pt = meilleur.predict(Xte)
    print("Erreur par taux d'insertion reel (test) :")
    for v in VARIANTES[:3]:
        k = vte == v
        print(f"  taux reel {ALPHA_VARIANTE[v]:.1f} -> estime en moyenne {pt[k].mean():.3f} (ecart-type {pt[k].std():.3f})")
    os.makedirs("models", exist_ok=True)
    joblib.dump(meilleur, os.path.join("models", "estimateur_taille.joblib"))
    print("\nEstimateur enregistre : models/estimateur_taille.joblib")
    print("Conversion en taille : octets de charge ~ (taux x nombre de coefficients utilisables - 64) / 8")


if __name__ == "__main__":
    main()
