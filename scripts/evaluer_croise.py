"""Evaluation CROISEE : A (entraine sur stego-DCT) sur le jeu stego-ONDELETTES, et B (entraine sur stego-ondelettes)
sur le jeu stego-DCT. Montre qu'un detecteur est specifique au DOMAINE dans lequel le message a ete cache.
Lancer : python scripts/evaluer_croise.py [--A A_seul] [--B B] [--dct data/cache/v1] [--ond data/cache/v1W]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

import src.models.modele_A  # noqa: F401  (enregistre les couches personnalisees)
from src.data.chargeur import VARIANTES, charger_entrees, charger_entrees_B, fenetres
from src.evaluation import metriques
from src.features.preparation import NB_VECTEUR


def auc_A(nom, dossier, sans_vecteur):
    modele = tf.keras.models.load_model(os.path.join("models", f"{nom}.keras"), compile=False)
    z = np.load(os.path.join("models", f"{nom}_norm.npz"))
    norm = lambda x: np.clip((x - z["mu"]) / z["sd"], -5, 5).astype(np.float32)
    e = charger_entrees(dossier, "test")
    def sc(cartes, vec):
        v = np.zeros_like(vec) if sans_vecteur else norm(vec)
        return modele.predict({"cartes": cartes, "vecteur": v}, batch_size=16, verbose=0)[0].ravel()
    c = sc(*e["cover"])
    return {v: metriques(np.r_[np.zeros(len(c)), np.ones(len(e["cover"][0]))], np.r_[c, sc(*e["stego"][v])])["auc"] for v in VARIANTES[:3]}


def auc_B(nom, dossier):
    modele = tf.keras.models.load_model(os.path.join("models", f"{nom}.keras"), compile=False)
    z = np.load(os.path.join("models", f"{nom}_norm.npz"))
    T = modele.input_shape[1]
    norm = lambda x: (np.clip((x - z["mu"]) / z["sd"], -5, 5) * z["masque"]).astype(np.float32)
    F = fenetres(charger_entrees_B(dossier, "test"), T, max(1, T // 2))
    sc = lambda M: modele.predict(norm(M.reshape(-1, M.shape[-1])).reshape(M.shape), batch_size=64, verbose=0)[0].ravel()
    c = sc(F["cover"])
    return {v: metriques(np.r_[np.zeros(len(c)), np.ones(len(c))], np.r_[c, sc(F["stego"][v])])["auc"] for v in VARIANTES[:3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", default="A_seul")
    ap.add_argument("--B", default="B")
    ap.add_argument("--dct", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--ond", default=os.path.join("data", "cache", "v1W"))
    ap.add_argument("--A-avec-vecteur", action="store_true")
    a = ap.parse_args()
    print("AUC sur le jeu de TEST (taux 0,1 / 0,2 / 0,4)\n")
    print("detecteur                      | stego-DCT                | stego-ONDELETTES")
    ra_d, ra_o = auc_A(a.A, a.dct, not a.A_avec_vecteur), auc_A(a.A, a.ond, not a.A_avec_vecteur)
    rb_d, rb_o = auc_B(a.B, a.dct), auc_B(a.B, a.ond)
    f = lambda r: " / ".join(f"{r[v]:.3f}" for v in VARIANTES[:3])
    print(f"A  (cartes DCT)    {a.A:11s} | {f(ra_d)}  | {f(ra_o)}")
    print(f"B  (ondelettes+GRU) {a.B:10s} | {f(rb_d)}  | {f(rb_o)}")
    print("\nLecture : la diagonale (A sur DCT, B sur ondelettes) est le cas 'domaine connu' ; l'autre diagonale mesure la generalisation.")


if __name__ == "__main__":
    main()
