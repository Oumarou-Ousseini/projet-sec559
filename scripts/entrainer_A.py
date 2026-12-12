"""Entraine l'algorithme A (CNN sur cartes DCT + branche syndromes) : detection + estimation du taux.
Lancer : python scripts/entrainer_A.py [--epochs 30] [--sans-vecteur]     Resultats dans results/ et models/."""
import argparse
import csv
import datetime
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data.chargeur import VARIANTES, charger_entrees
from src.evaluation import exactitude, meilleur_seuil, metriques
from src.features.preparation import NB_VECTEUR
from src.models.modele_A import construire_A

ALPHA_VARIANTE = {"0.1": 0.1, "0.2": 0.2, "0.4": 0.4}


def alpha_de(e, v, idx):
    return e["alpha_cont"][idx] if v == "cont" else ALPHA_VARIANTE[v]


def construire_epoque(e, rng, crop, norm, sans_vecteur, rep=1):
    """Une epoque : pour chaque frame, un cover et un stego (taux tire au hasard), meme recoupe pour les deux."""
    cartes_c, vec_c = e["cover"]
    n, hb, wb = cartes_c.shape[:3]
    X = np.empty((2 * n * rep, crop, crop, 64), np.int8)
    V = np.zeros((2 * n * rep, NB_VECTEUR), np.float32)
    det = np.zeros(2 * n * rep, np.float32)
    alpha = np.full(2 * n * rep, -1.0, np.float32)    # -1 = cover : pas de taux a estimer (voir perte_alpha)
    k = 0
    for _ in range(rep):
        for i in range(n):
            y0, x0 = rng.integers(0, hb - crop + 1), rng.integers(0, wb - crop + 1)
            v = VARIANTES[rng.integers(0, len(VARIANTES))]
            cartes_s, vec_s = e["stego"][v]
            X[k] = cartes_c[i, y0:y0 + crop, x0:x0 + crop]
            X[k + 1] = cartes_s[i, y0:y0 + crop, x0:x0 + crop]
            if not sans_vecteur:
                V[k], V[k + 1] = norm(vec_c[i]), norm(vec_s[i])
            det[k + 1] = 1
            alpha[k + 1] = alpha_de(e, v, i)
            k += 2
    ordre = rng.permutation(2 * n * rep)
    return X[ordre], V[ordre], det[ordre], alpha[ordre]


def predire(modele, cartes, vec, norm, sans_vecteur):
    v = np.zeros_like(vec) if sans_vecteur else norm(vec)
    det, alpha = modele.predict({"cartes": cartes, "vecteur": v}, batch_size=16, verbose=0)
    return det.ravel(), alpha.ravel()


def evaluer(modele, e, norm, sans_vecteur):
    """Evalue sur frames entieres. Retourne (resultats par taux, scores)."""
    sc_c, al_c = predire(modele, *e["cover"], norm, sans_vecteur)
    res, scores, alphas = {}, {"cover": sc_c}, {"cover": al_c}
    for v in VARIANTES:
        sc_s, al_s = predire(modele, *e["stego"][v], norm, sans_vecteur)
        scores[v], alphas[v] = sc_s, al_s
        y = np.r_[np.zeros(len(sc_c)), np.ones(len(sc_s))]
        res[v] = metriques(y, np.r_[sc_c, sc_s])
    y_tous = np.r_[np.zeros(len(sc_c)), np.ones(sum(len(scores[v]) for v in VARIANTES))]
    s_tous = np.r_[sc_c, np.concatenate([scores[v] for v in VARIANTES])]
    res["tous"] = metriques(y_tous, s_tous)
    res["mae_alpha_cont"] = float(np.mean(np.abs(alphas["cont"] - e["alpha_cont"])))
    return res, scores, alphas, (y_tous, s_tous)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rep", type=int, default=4, help="tirages (recoupe + taux) par frame et par epoque")
    ap.add_argument("--crop", type=int, default=24, help="taille des recoupes en blocs 8x8 (24 = 192 pixels)")
    ap.add_argument("--filtres", type=int, default=48)
    ap.add_argument("--lot", type=int, default=32)
    ap.add_argument("--graine", type=int, default=42)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--qf", type=int, default=60)
    ap.add_argument("--sans-vecteur", action="store_true", help="ablation : retire la branche syndromes/histogrammes")
    ap.add_argument("--sans-indicateurs", action="store_true", help="ablation : entree = valeurs brutes /8 seulement (le reseau seul n'apprend alors rien)")
    ap.add_argument("--critere", choices=["auc", "composite"], default="composite",
                    help="selection du meilleur modele : AUC seule, ou AUC moins l'erreur d'estimation du taux")
    ap.add_argument("--nom", default="A")
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Chargement et preparation des entrees (mise en cache au premier lancement)...")
    tr, va, te = (charger_entrees(a.dossier, s, a.qf) for s in ("train", "val", "test"))
    tout = np.concatenate([tr["cover"][1]] + [tr["stego"][v][1] for v in VARIANTES])
    mu, sd = tout.mean(0), tout.std(0) + 1e-6
    norm = lambda x: np.clip((x - mu) / sd, -5, 5).astype(np.float32)      # ecretage : evite les extrapolations
    print(f"train {len(tr['cover'][0])} frames | val {len(va['cover'][0])} | test {len(te['cover'][0])}")

    modele = construire_A(NB_VECTEUR, a.filtres, avec_vecteur=not a.sans_vecteur, indicateurs=not a.sans_indicateurs)
    print(f"Reseau : {modele.count_params():,} parametres | vecteur : {'NON (ablation)' if a.sans_vecteur else 'oui'}\n")
    meilleur, attente, hist = -1.0, 0, []
    poids = os.path.join("models", f"{a.nom}.weights.h5")
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        X, V, det, al = construire_epoque(tr, rng, a.crop, norm, a.sans_vecteur, a.rep)
        h = modele.fit({"cartes": X, "vecteur": V}, {"detection": det, "alpha": al}, batch_size=a.lot,
                       epochs=1, shuffle=True, verbose=0)
        r, *_ = evaluer(modele, va, norm, a.sans_vecteur)
        hist.append((ep, h.history["loss"][0], r["tous"]["auc"], r["tous"]["pe"], r["mae_alpha_cont"]))
        marque = ""
        crit = r["tous"]["auc"] - (r["mae_alpha_cont"] if a.critere == "composite" else 0.0)
        if crit > meilleur:
            meilleur, attente, marque = crit, 0, "  <- meilleur"
            modele.save_weights(poids)
        else:
            attente += 1
        print(f"epoque {ep:3d} | perte {h.history['loss'][0]:.4f} | validation : AUC {r['tous']['auc']:.3f}  "
              f"P_E {r['tous']['pe']:.3f}  erreur taux {r['mae_alpha_cont']:.3f} | {time.time() - t0:.0f}s{marque}")
        if attente >= a.patience:
            print("arret anticipe (pas d'amelioration sur la validation)")
            break

    modele.load_weights(poids)
    modele.save(os.path.join("models", f"{a.nom}.keras"))
    np.savez(os.path.join("models", f"{a.nom}_norm.npz"), mu=mu, sd=sd)

    r_val, sc_val, _, (yv, sv) = evaluer(modele, va, norm, a.sans_vecteur)
    seuil = meilleur_seuil(yv, sv)
    r_te, sc_te, al_te, (yt, st) = evaluer(modele, te, norm, a.sans_vecteur)
    print(f"\n=== RESULTATS SUR LE TEST (seuil choisi sur la validation : {seuil:.3f})")
    print("taux   |   AUC   |   P_E   | exactitude")
    lignes = []
    for v in VARIANTES + ("tous",):
        if v == "tous":
            y, s = yt, st
        else:
            y = np.r_[np.zeros(len(sc_te["cover"])), np.ones(len(sc_te[v]))]
            s = np.r_[sc_te["cover"], sc_te[v]]
        ex = exactitude(y, s, seuil)
        print(f"{v:6s} | {r_te[v]['auc']:.3f}   | {r_te[v]['pe']:.3f}   | {ex:.3f}")
        lignes.append([a.nom, v, round(r_te[v]["auc"], 4), round(r_te[v]["pe"], 4), round(ex, 4)])
    print(f"\nEstimation du taux d'insertion (stego a taux continu) : erreur absolue moyenne {r_te['mae_alpha_cont']:.3f} bpnzAC")
    ecart_rel = np.mean(np.abs(al_te['cont'] - te['alpha_cont']) / np.maximum(te['alpha_cont'], 1e-6))
    print(f"erreur relative moyenne : {100 * ecart_rel:.0f} %")

    with open(os.path.join("results", f"{a.nom}_resultats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modele", "taux", "auc", "pe", "exactitude"])
        w.writerows(lignes)
    with open(os.path.join("results", "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), a.nom, "P3", "CNN cartes DCT" + (" sans indicateurs" if a.sans_indicateurs else " + indicateurs") + (" sans vecteur" if a.sans_vecteur else " + syndromes"),
                                a.dossier, "0.1/0.2/0.4/cont", a.graine, f"epochs={a.epochs};crop={a.crop};filtres={a.filtres};indic={not a.sans_indicateurs};rep={a.rep}",
                                round(lignes[-1][4], 4), round(lignes[-1][2], 4), round(lignes[-1][3], 4),
                                f"erreur taux={r_te['mae_alpha_cont']:.3f}"])

    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for v in VARIANTES:
        y = np.r_[np.zeros(len(sc_te["cover"])), np.ones(len(sc_te[v]))]
        fpr, tpr, _ = roc_curve(y, np.r_[sc_te["cover"], sc_te[v]])
        ax[0].plot(fpr, tpr, label=f"taux {v} (AUC {r_te[v]['auc']:.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set_title("Courbes ROC (test)"); ax[0].set_xlabel("fausses alarmes"); ax[0].set_ylabel("detections"); ax[0].legend()
    ax[1].scatter(te["alpha_cont"], al_te["cont"], s=14)
    ax[1].plot([0, 0.5], [0, 0.5], "k--", lw=0.7)
    ax[1].set_title("Estimation du taux (test)"); ax[1].set_xlabel("taux reel"); ax[1].set_ylabel("taux estime")
    e_ = np.array(hist)
    ax[2].plot(e_[:, 0], e_[:, 2], label="AUC validation"); ax[2].plot(e_[:, 0], e_[:, 3], label="P_E validation")
    ax[2].set_title("Apprentissage"); ax[2].set_xlabel("epoque"); ax[2].legend()
    plt.tight_layout()
    plt.savefig(os.path.join("results", f"{a.nom}_figures.png"), dpi=110)
    print(f"\nFigures : results/{a.nom}_figures.png | modele : models/{a.nom}.keras")


if __name__ == "__main__":
    main()
