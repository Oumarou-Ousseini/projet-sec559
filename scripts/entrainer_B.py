"""Entraine l'algorithme B (ondelettes + composante temporelle GRU) : detection + estimation du taux.
Lancer : python scripts/entrainer_B.py [--T 6] [--sans-temps] [--sans-syndrome]"""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.chargeur import VARIANTES, charger_entrees_B, fenetres
from src.evaluation import exactitude, meilleur_seuil, metriques
from src.features.syndrome import NB_CARACTERISTIQUES
from src.models.modele_B import construire_B


def alpha_fenetre(f, v, i):
    return float(f["alpha"][v][i])


def epoque(f, rng, norm, rep):
    W = len(f["cover"])
    T, nf = f["cover"].shape[1:]
    X = np.zeros((2 * W * rep, T, nf), np.float32)
    det = np.zeros(2 * W * rep, np.float32)
    al = np.full(2 * W * rep, -1.0, np.float32)
    k = 0
    for _ in range(rep):
        for i in range(W):
            v = VARIANTES[rng.integers(0, len(VARIANTES))]
            X[k], X[k + 1] = norm(f["cover"][i]), norm(f["stego"][v][i])
            det[k + 1], al[k + 1] = 1, alpha_fenetre(f, v, i)
            k += 2
    o = rng.permutation(len(X))
    return X[o], det[o], al[o]


def predire(modele, M, norm):
    n = len(M)
    d, a = modele.predict(norm(M.reshape(-1, M.shape[-1])).reshape(M.shape), batch_size=64, verbose=0)
    return d.ravel(), a.ravel()


def evaluer(modele, f, norm):
    sc_c, _ = predire(modele, f["cover"], norm)
    res, sc, al = {}, {}, {}
    for v in VARIANTES:
        sc[v], al[v] = predire(modele, f["stego"][v], norm)
        res[v] = metriques(np.r_[np.zeros(len(sc_c)), np.ones(len(sc[v]))], np.r_[sc_c, sc[v]])
    y = np.r_[np.zeros(len(sc_c)), np.ones(sum(len(sc[v]) for v in VARIANTES))]
    s = np.r_[sc_c, np.concatenate([sc[v] for v in VARIANTES])]
    res["tous"] = metriques(y, s)
    res["mae_alpha"] = float(np.mean(np.abs(al["cont"] - f["alpha"]["cont"])))
    return res, sc_c, sc, al, (y, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dossier", default=os.path.join("data", "cache", "v1W"), help="jeu stego-ONDELETTES (genere par generer_dataset_W.py)")
    ap.add_argument("--T", type=int, default=6, help="nombre de frames par fenetre temporelle")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--rep", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--graine", type=int, default=42)
    ap.add_argument("--sans-temps", action="store_true", help="ablation : moyenne au lieu du GRU")
    ap.add_argument("--sans-syndrome", action="store_true", help="ablation : retire les caracteristiques 'codes correcteurs'")
    ap.add_argument("--critere", choices=["auc", "composite"], default="composite",
                    help="selection du meilleur modele : AUC seule, ou AUC moins l'erreur d'estimation du taux")
    ap.add_argument("--nom", default="B")
    a = ap.parse_args()
    tf.keras.utils.set_random_seed(a.graine)
    rng = np.random.default_rng(a.graine)
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Chargement des caracteristiques en ondelettes (calcul au premier lancement, puis cache)...")
    E = {s: charger_entrees_B(a.dossier, s) for s in ("train", "val", "test")}
    nf = E["train"]["cover"].shape[1]
    masque = np.ones(nf, np.float32)
    if a.sans_syndrome:
        masque[-NB_CARACTERISTIQUES:] = 0
    tout = np.concatenate([E["train"]["cover"]] + [E["train"]["stego"][v] for v in VARIANTES])
    mu, sd = tout.mean(0), tout.std(0) + 1e-6
    norm = lambda x: (np.clip((x - mu) / sd, -5, 5) * masque).astype(np.float32)
    F = {"train": fenetres(E["train"], a.T, 1), "val": fenetres(E["val"], a.T, max(1, a.T // 2)),
         "test": fenetres(E["test"], a.T, max(1, a.T // 2))}
    print(f"fenetres de {a.T} frames : train {len(F['train']['cover'])} | val {len(F['val']['cover'])} | test {len(F['test']['cover'])}")

    # ---- reference : regression logistique frame par frame sur les memes caracteristiques
    Xtr = np.concatenate([E["train"]["cover"]] + [E["train"]["stego"][v] for v in VARIANTES])
    ytr = np.r_[np.zeros(len(E["train"]["cover"])), np.ones(len(Xtr) - len(E["train"]["cover"]))]
    ref = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    ref.fit(np.clip(Xtr * masque, -1e6, 1e6), ytr)
    print("\nReference (regression logistique, UNE frame a la fois) - AUC test :", end=" ")
    sc_c = ref.decision_function(E["test"]["cover"] * masque)
    for v in VARIANTES[:3]:
        s = ref.decision_function(E["test"]["stego"][v] * masque)
        print(f"{v}: {metriques(np.r_[np.zeros(len(sc_c)), np.ones(len(s))], np.r_[sc_c, s])['auc']:.3f}", end="  ")
    print("\n")

    modele = construire_B(nf, a.T, temps=not a.sans_temps)
    print(f"Reseau B : {modele.count_params():,} parametres | temps : {'GRU' if not a.sans_temps else 'NON (moyenne)'} | syndromes : {'NON (ablation)' if a.sans_syndrome else 'oui'}\n")
    meilleur, attente, hist = -1.0, 0, []
    poids = os.path.join("models", f"{a.nom}.weights.h5")
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        X, det, al = epoque(F["train"], rng, norm, a.rep)
        h = modele.fit(X, {"detection": det, "alpha": al}, batch_size=32, epochs=1, shuffle=True, verbose=0)
        r = evaluer(modele, F["val"], norm)[0]
        hist.append((ep, h.history["loss"][0], r["tous"]["auc"], r["tous"]["pe"], r["mae_alpha"]))
        marque = ""
        crit = r["tous"]["auc"] - (r["mae_alpha"] if a.critere == "composite" else 0.0)
        if crit > meilleur:
            meilleur, attente, marque = crit, 0, "  <- meilleur"
            modele.save_weights(poids)
        else:
            attente += 1
        print(f"epoque {ep:3d} | perte {h.history['loss'][0]:.4f} | validation : AUC {r['tous']['auc']:.3f}  P_E {r['tous']['pe']:.3f}  erreur taux {r['mae_alpha']:.3f} | {time.time() - t0:.0f}s{marque}")
        if attente >= a.patience:
            print("arret anticipe (pas d'amelioration sur la validation)")
            break

    modele.load_weights(poids)
    modele.save(os.path.join("models", f"{a.nom}.keras"))
    np.savez(os.path.join("models", f"{a.nom}_norm.npz"), mu=mu, sd=sd, masque=masque)
    _, scv_c, scv, _, (yv, sv) = evaluer(modele, F["val"], norm)
    seuil = meilleur_seuil(yv, sv)
    r_te, sc_c, sc, al, (yt, st) = evaluer(modele, F["test"], norm)
    print(f"\n=== RESULTATS B SUR LE TEST, fenetres de {a.T} frames (seuil choisi sur la validation : {seuil:.3f})")
    print("taux   |   AUC   |   P_E   | exactitude")
    lignes = []
    for v in VARIANTES + ("tous",):
        y, s = (yt, st) if v == "tous" else (np.r_[np.zeros(len(sc_c)), np.ones(len(sc[v]))], np.r_[sc_c, sc[v]])
        ex = exactitude(y, s, seuil)
        print(f"{v:6s} | {r_te[v]['auc']:.3f}   | {r_te[v]['pe']:.3f}   | {ex:.3f}")
        lignes.append([a.nom, v, round(r_te[v]["auc"], 4), round(r_te[v]["pe"], 4), round(ex, 4)])
    print(f"\nEstimation du taux d'insertion (stego a taux continu) : erreur absolue moyenne {r_te['mae_alpha']:.3f} bpnzAC")

    with open(os.path.join("results", f"{a.nom}_resultats.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["modele", "taux", "auc", "pe", "exactitude"]); w.writerows(lignes)
    with open(os.path.join("results", "experiments.csv"), "a", newline="") as f:
        csv.writer(f).writerow([datetime.date.today().isoformat(), a.nom, "P4", "ondelettes + " + ("GRU" if not a.sans_temps else "moyenne") + ("" if not a.sans_syndrome else " sans syndromes"),
                                a.dossier, "0.1/0.2/0.4/cont", a.graine, f"T={a.T};epochs={a.epochs};rep={a.rep}",
                                round(lignes[-1][4], 4), round(lignes[-1][2], 4), round(lignes[-1][3], 4), f"erreur taux={r_te['mae_alpha']:.3f}"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for v in VARIANTES:
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(sc_c)), np.ones(len(sc[v]))], np.r_[sc_c, sc[v]])
        ax[0].plot(fpr, tpr, label=f"taux {v} (AUC {r_te[v]['auc']:.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7); ax[0].set_title("ROC - algorithme B (test)"); ax[0].legend()
    ax[1].scatter(F["test"]["alpha"]["cont"], al["cont"], s=14); ax[1].plot([0, 0.5], [0, 0.5], "k--", lw=0.7)
    ax[1].set_title("Estimation du taux (test)"); ax[1].set_xlabel("taux reel"); ax[1].set_ylabel("taux estime")
    e_ = np.array(hist); ax[2].plot(e_[:, 0], e_[:, 2], label="AUC validation"); ax[2].plot(e_[:, 0], e_[:, 3], label="P_E validation")
    ax[2].set_title("Apprentissage"); ax[2].legend()
    plt.tight_layout(); plt.savefig(os.path.join("results", f"{a.nom}_figures.png"), dpi=110)
    print(f"\nFigures : results/{a.nom}_figures.png | modele : models/{a.nom}.keras")


if __name__ == "__main__":
    main()
