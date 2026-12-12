"""Chargement du jeu de donnees genere par scripts/generer_dataset.py, avec mise en cache des entrees."""
import csv
import os

import numpy as np

from src.features.preparation import preparer_frames

VARIANTES = ("0.1", "0.2", "0.4", "cont")


def sequences_du_split(dossier: str, split: str):
    with open(os.path.join(dossier, "splits.csv"), encoding="utf-8") as f:
        return [r["sequence"] for r in csv.DictReader(f) if r["split"] == split]


def charger_pixels(dossier: str, split: str):
    """Retourne un dictionnaire : cover (N,H,W), stego[variante] (N,H,W), alpha_cont (N,), sequence (N,)."""
    covers, stegos, alphas, seqs = [], {v: [] for v in VARIANTES}, [], []
    for nom in sequences_du_split(dossier, split):
        d = np.load(os.path.join(dossier, f"{nom}.npz"))
        if "cover" not in d.files:
            continue
        covers.append(d["cover"])
        for v in ("0.1", "0.2", "0.4"):
            stegos[v].append(d[f"stego_{v}"])
        stegos["cont"].append(d["stego_cont"])
        alphas.append(d["alpha_cont"])
        seqs += [nom] * len(d["cover"])
    return {"cover": np.concatenate(covers), "stego": {v: np.concatenate(s) for v, s in stegos.items()},
            "alpha_cont": np.concatenate(alphas), "sequence": np.array(seqs)}


def charger_entrees(dossier: str, split: str, qf: int = 60):
    """Retourne les cartes DCT et vecteurs de chaque variante (avec cache disque dans <dossier>/entrees_<split>.npz)."""
    chemin = os.path.join(dossier, f"entrees_{split}_qf{qf}.npz")
    if os.path.exists(chemin):
        z = np.load(chemin, allow_pickle=True)
        sortie = {"cover": (z["cartes_cover"], z["vec_cover"]),
                  "stego": {v: (z[f"cartes_{v}"], z[f"vec_{v}"]) for v in VARIANTES},
                  "alpha_cont": z["alpha_cont"], "sequence": z["sequence"]}
        return sortie
    px = charger_pixels(dossier, split)
    sauv, sortie = {}, {"stego": {}, "alpha_cont": px["alpha_cont"], "sequence": px["sequence"]}
    sortie["cover"] = preparer_frames(px["cover"], qf)
    sauv["cartes_cover"], sauv["vec_cover"] = sortie["cover"]
    for v in VARIANTES:
        sortie["stego"][v] = preparer_frames(px["stego"][v], qf)
        sauv[f"cartes_{v}"], sauv[f"vec_{v}"] = sortie["stego"][v]
    np.savez_compressed(chemin, alpha_cont=px["alpha_cont"], sequence=px["sequence"], **sauv)
    return sortie


# ------------------------------------------------------------------ algorithme B (ondelettes + temps)
def charger_entrees_B(dossier: str, split: str, n_jobs: int = -1):
    """Caracteristiques en ondelettes de chaque frame (cover et variantes), avec cache disque."""
    from joblib import Parallel, delayed

    from src.features.ondelettes import preparer_ondelettes
    chemin = os.path.join(dossier, f"entreesB2_{split}.npz")
    if os.path.exists(chemin):
        z = np.load(chemin, allow_pickle=True)
        return {"cover": z["cover"], "stego": {v: z[f"s_{v}"] for v in VARIANTES},
                "alpha_cont": z["alpha_cont"], "sequence": z["sequence"]}
    px = charger_pixels(dossier, split)

    def calcul(frames):
        morceaux = [frames[i:i + 8] for i in range(0, len(frames), 8)]
        return np.concatenate(Parallel(n_jobs=n_jobs)(delayed(preparer_ondelettes)(m) for m in morceaux))

    sortie = {"cover": calcul(px["cover"]), "stego": {v: calcul(px["stego"][v]) for v in VARIANTES},
              "alpha_cont": px["alpha_cont"], "sequence": px["sequence"]}
    np.savez_compressed(chemin, cover=sortie["cover"], alpha_cont=px["alpha_cont"], sequence=px["sequence"],
                        **{f"s_{v}": sortie["stego"][v] for v in VARIANTES})
    return sortie


def fenetres(e, T: int, pas: int = 1):
    """Fenetres de T frames CONSECUTIVES d'une meme sequence. Retourne un dict :
    cover (W,T,nf), stego[variante] (W,T,nf), alpha[variante] (W,) = taux moyen de la fenetre, sequence (W,)."""
    seq = e["sequence"]
    debuts = []
    for nom in dict.fromkeys(seq):                       # ordre d'apparition
        idx = np.flatnonzero(seq == nom)
        debuts += [idx[0] + k for k in range(0, len(idx) - T + 1, pas)]
    debuts = np.array(debuts)
    prend = lambda M: np.stack([M[d:d + T] for d in debuts])
    alpha = {v: (np.array([e["alpha_cont"][d:d + T].mean() for d in debuts]) if v == "cont"
                 else np.full(len(debuts), float(v))) for v in VARIANTES}
    return {"cover": prend(e["cover"]), "stego": {v: prend(e["stego"][v]) for v in VARIANTES},
            "alpha": alpha, "sequence": seq[debuts]}
