"""Convertit l'algorithme A (CNN sur cartes DCT) en TensorFlow Lite et verifie la fidelite.
Lancer : python scripts/convertir_tflite.py --nom A_seul [--dossier data/cache/v1] [--blocs 36 44]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

import src.models.modele_A  # noqa: F401
import json

from src.data.chargeur import VARIANTES, charger_entrees
from src.evaluation import meilleur_seuil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", default="A_seul")
    ap.add_argument("--dossier", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--blocs", type=int, nargs=2, default=[36, 44], help="hauteur et largeur en blocs 8x8 (36 44 = 288x352)")
    a = ap.parse_args()
    modele = tf.keras.models.load_model(os.path.join("models", f"{a.nom}.keras"), compile=False)
    H, W = a.blocs
    # modele de deploiement : une seule entree (les cartes), taille fixe
    entree = tf.keras.Input((H, W, 64), batch_size=1, name="cartes")
    sorties = modele({"cartes": entree, "vecteur": tf.zeros((1, modele.input_shape[1][-1]))}) if isinstance(modele.input_shape, list) else modele(entree)
    # UNE seule sortie (1, 2) = [detection, taux] : evite toute ambiguite sur l'ordre des sorties TFLite
    dep = tf.keras.Model(entree, tf.keras.layers.Concatenate(name="sortie")([sorties[0], sorties[1]]))
    os.makedirs("models", exist_ok=True)
    resultats = {}
    for etiquette, config in (("float32", lambda c: None), ("float16", lambda c: (setattr(c, "optimizations", [tf.lite.Optimize.DEFAULT]),
                                                                              setattr(c.target_spec, "supported_types", [tf.float16])))):
        conv = tf.lite.TFLiteConverter.from_keras_model(dep)
        config(conv)
        flat = conv.convert()
        chemin = os.path.join("models", f"{a.nom}_{etiquette}.tflite")
        open(chemin, "wb").write(flat)
        resultats[etiquette] = (chemin, len(flat) / 1e6)

    e = charger_entrees(a.dossier, "test")
    X = np.concatenate([e["cover"][0][:5], e["stego"]["0.4"][0][:5], e["stego"]["0.1"][0][:5]]).astype(np.float32)
    ref = dep.predict(X, batch_size=1, verbose=0)                     # (15, 2) : colonne 0 = detection, 1 = taux
    print("\nFidelite (15 frames du jeu de test) : ecart maximal entre Keras et TFLite")
    for etiquette, (chemin, taille) in resultats.items():
        it = tf.lite.Interpreter(model_path=chemin)
        it.allocate_tensors()
        ei, so = it.get_input_details()[0], it.get_output_details()[0]
        sortie = []
        for x in X:
            it.set_tensor(ei["index"], x[None])
            it.invoke()
            sortie.append(it.get_tensor(so["index"]).ravel())
        sortie = np.array(sortie)
        print(f"  {etiquette}: {taille:.2f} Mo | ecart detection {np.abs(sortie[:, 0] - ref[:, 0]).max():.2e} | ecart taux {np.abs(sortie[:, 1] - ref[:, 1]).max():.2e}")
    np.savez(os.path.join("models", f"{a.nom}_vecteurs_test.npz"), entrees=X, sortie=ref)
    # seuil de decision choisi sur la VALIDATION (exactitude equilibree), enregistre pour l'application
    ev = charger_entrees(a.dossier, "val")
    sc_c = dep.predict(ev["cover"][0].astype(np.float32), batch_size=8, verbose=0)[:, 0]
    sc_s = np.concatenate([dep.predict(ev["stego"][v][0].astype(np.float32), batch_size=8, verbose=0)[:, 0] for v in VARIANTES])
    seuil = meilleur_seuil(np.r_[np.zeros(len(sc_c)), np.ones(len(sc_s))], np.r_[sc_c, sc_s])
    config = {"modele": f"{a.nom}_float32.tflite", "seuil_detection": round(seuil, 4), "qf": 60,
              "blocs_h": H, "blocs_w": W, "sortie": "[detection, taux]"}
    json.dump(config, open(os.path.join("models", "app_config.json"), "w"), indent=2)
    print("Configuration de l'application : models/app_config.json", config)
    print(f"\nVecteurs de test pour l'application Android : models/{a.nom}_vecteurs_test.npz")


if __name__ == "__main__":
    main()
