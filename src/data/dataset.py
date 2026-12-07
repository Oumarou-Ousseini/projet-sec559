"""Generation du jeu de donnees cover/stego (phase 2).

Pour chaque sequence source et chaque frame retenue :
  - 1 COVER (frame limitee a 16-235, quantifiee puis reconstruite, sans message)
  - 3 STEGO aux taux d'insertion 0,1 / 0,2 / 0,4 bit par coefficient AC non nul (bpnzAC)
  - 1 STEGO a taux CONTINU (tire au hasard entre 0,05 et 0,45) pour apprendre a ESTIMER la taille
Le taux alpha est exprime en bits par coefficient AC non nul UTILISABLE (pas de quantification <= 40).
Le message est aleatoire (assimile a du texte chiffre), la cle differe a chaque insertion.
Une frame dont l'une des extractions de controle echoue est ECARTEE pour toutes ses variantes.
"""
import os

import numpy as np

from src.features.dct import (QF_DEFAUT, fabriquer_paire, limiter_plage, lire_frames_y, psnr,
                              vecteur_ac, y_vers_coefficients)

TAUX = (0.1, 0.2, 0.4)
ALPHA_MIN, ALPHA_MAX = 0.05, 0.45
OCTETS_FIXES = 8                      # en-tete (4 o) + CRC-32 (4 o)


def choisir_p(alpha: float) -> int:
    """Plus grand p dont la capacite p/(2^p - 1) permet d'atteindre le taux alpha (efficacite maximale)."""
    for p in range(7, 1, -1):
        if p / (2 ** p - 1) >= alpha:
            return p
    raise ValueError(f"taux trop eleve : {alpha}")


def taille_charge(alpha: float, n_nz: int) -> int:
    """Nombre d'octets de charge utile pour atteindre le taux alpha (message complet = charge + 8 octets)."""
    return max(1, int((alpha * n_nz - 8 * OCTETS_FIXES) // 8))


def traiter_frames(frames, indices, graine: int, taux=TAUX, qf: int = QF_DEFAUT, continu: bool = True):
    """Retourne (donnees, meta, ecartees). donnees : dict de tableaux numpy ; meta : liste de dictionnaires."""
    rng = np.random.default_rng(graine)
    gardes, covers, stegos, cont, alphas_cont, meta, ecartees = [], [], {t: [] for t in taux}, [], [], [], 0
    for idx, y in zip(indices, frames):
        n_nz = int(np.count_nonzero(vecteur_ac(y_vers_coefficients(limiter_plage(y), qf), qf)))
        essais = [(str(t), t) for t in taux]
        if continu:
            essais.append(("cont", float(rng.uniform(ALPHA_MIN, ALPHA_MAX))))
        resultats, cover, ok = [], None, True
        for j, (nom, alpha) in enumerate(essais):
            p, nb = choisir_p(alpha), taille_charge(alpha, n_nz)
            cle = graine * 1_000_000 + int(idx) * 10 + j
            res = None
            while nb >= 1 and res is None:
                charge = bytes(rng.integers(0, 256, nb, dtype=np.uint8))
                try:
                    res = fabriquer_paire(y, charge, cle, qf, p)
                except ValueError:                       # capacite insuffisante : message un peu plus court
                    nb -= 8
            if res is None or not res[2]["extraction_ok"]:
                ok = False
                break
            yc, ys, inf = res
            cover = yc if cover is None else cover
            resultats.append((nom, alpha, p, nb, cle, ys, inf, psnr(yc, ys)))
        if not ok:
            ecartees += 1
            continue
        gardes.append(int(idx))
        covers.append(cover)
        for nom, alpha, p, nb, cle, ys, inf, ps in resultats:
            (cont if nom == "cont" else stegos[float(nom)]).append(ys)
            alpha_eff = (8 * (nb + OCTETS_FIXES)) / max(n_nz, 1)
            if nom == "cont":
                alphas_cont.append(alpha_eff)
            meta.append({"frame": int(idx), "variante": nom, "alpha_cible": round(alpha, 4),
                         "alpha_effectif": round(alpha_eff, 4), "p": p, "cle": cle, "octets_charge": nb,
                         "ac_non_nuls": n_nz, "modifications": inf["modifications"],
                         "psnr": round(ps, 2)})
    donnees = {"indices": np.array(gardes, dtype=np.int32)}
    if covers:
        donnees["cover"] = np.stack(covers)
        for t in taux:
            donnees[f"stego_{t}"] = np.stack(stegos[t])
        if continu:
            donnees["stego_cont"] = np.stack(cont)
            donnees["alpha_cont"] = np.array(alphas_cont, dtype=np.float32)
    return donnees, meta, ecartees


def traiter_sequence(args):
    """args = (chemin_video, nom, graine, pas, max_frames, dossier_sortie). Ecrit <dossier>/<nom>.npz."""
    chemin, nom, graine, pas, max_frames, sortie = args
    frames = lire_frames_y(chemin, pas=pas, max_frames=max_frames)
    indices = [i * pas for i in range(len(frames))]
    donnees, meta, ecartees = traiter_frames(frames, indices, graine)
    os.makedirs(sortie, exist_ok=True)
    np.savez_compressed(os.path.join(sortie, f"{nom}.npz"), **donnees)
    for m in meta:
        m["sequence"] = nom
    return nom, meta, ecartees, len(frames)
