"""Cree le jeu 'ondelettes' : memes covers que le jeu DCT, mais le message est cache dans les coefficients de
detail de la transformee de Haar entiere. Les memes sequences, frames et decoupages sont conserves.
Lancer :  python scripts/generer_dataset_W.py --source data/cache/v1 --sortie data/cache/v1W"""
import argparse
import csv
import glob
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.data.dataset import OCTETS_FIXES, TAUX, choisir_p, taille_charge
from src.features.dct import psnr
from src.features.iwt import fabriquer_paire_W, vecteur_details


def traiter(args):
    chemin, sortie, graine = args
    nom = os.path.basename(chemin)[:-4]
    d = np.load(chemin)
    if "cover" not in d.files:
        return nom, [], 0, 0
    covers, indices = np.clip(d["cover"], 4, 251).astype(np.uint8), d["indices"]   # marge : l'insertion modifie les pixels de +-1 a +-2
    rng = np.random.default_rng(graine)
    gardes, sorties, meta, ecartees = [], {f"stego_{t}": [] for t in TAUX} | {"stego_cont": []}, [], 0
    alphas = []
    for k, (idx, y) in enumerate(zip(indices, covers)):
        n_nz = int(np.count_nonzero(vecteur_details(y)))
        essais = [(str(t), t) for t in TAUX] + [("cont", float(rng.uniform(0.05, 0.45)))]
        res, ok = [], True
        for j, (nom_v, alpha) in enumerate(essais):
            p, nb = choisir_p(alpha), taille_charge(alpha, n_nz)
            cle = graine * 1_000_000 + int(idx) * 10 + j
            r = None
            while nb >= 1 and r is None:
                try:
                    r = fabriquer_paire_W(y, bytes(rng.integers(0, 256, nb, dtype=np.uint8)), cle, p)
                except ValueError:
                    nb -= 8
            if r is None or not r[1]["extraction_ok"]:
                ok = False
                break
            res.append((nom_v, alpha, p, nb, cle, r[0], r[1]))
        if not ok:
            ecartees += 1
            continue
        gardes.append(k)
        for nom_v, alpha, p, nb, cle, ys, inf in res:
            sorties["stego_cont" if nom_v == "cont" else f"stego_{nom_v}"].append(ys)
            ae = 8 * (nb + OCTETS_FIXES) / max(n_nz, 1)
            if nom_v == "cont":
                alphas.append(ae)
            meta.append({"sequence": nom, "frame": int(idx), "variante": nom_v, "alpha_cible": round(alpha, 4),
                         "alpha_effectif": round(ae, 4), "p": p, "cle": cle, "octets_charge": nb,
                         "ac_non_nuls": n_nz, "modifications": inf["modifications"], "psnr": round(psnr(y, ys), 2)})
    sel = np.array(gardes)
    donnees = {"indices": indices[sel], "cover": covers[sel]}
    donnees.update({k: np.stack(v) for k, v in sorties.items()})
    donnees["alpha_cont"] = np.array(alphas, dtype=np.float32)
    np.savez_compressed(os.path.join(sortie, f"{nom}.npz"), **donnees)
    return nom, meta, ecartees, len(covers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--sortie", default=os.path.join("data", "cache", "v1W"))
    ap.add_argument("--graine", type=int, default=43)
    ap.add_argument("--procs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    fichiers = sorted(f for f in glob.glob(os.path.join(a.source, "*.npz")) if "entrees" not in os.path.basename(f))
    shutil.copy(os.path.join(a.source, "splits.csv"), os.path.join(a.sortie, "splits.csv"))
    taches = [(f, a.sortie, a.graine + i) for i, f in enumerate(fichiers)]
    meta_tot = []
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        for nom, meta, ec, nb in ex.map(traiter, taches):
            meta_tot += meta
            print(f"  {nom:16s} frames {nb:3d} | ecartees {ec}")
    with open(os.path.join(a.sortie, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta_tot[0].keys()))
        w.writeheader()
        w.writerows(meta_tot)
    print("\nvariante | alpha effectif | psnr moyen (dB) | modifications / 1000 coefficients de detail non nuls | p")
    for var in ("0.1", "0.2", "0.4", "cont"):
        ms = [m for m in meta_tot if m["variante"] == var]
        print(f"{var:8s} | {np.mean([m['alpha_effectif'] for m in ms]):14.3f} | {np.mean([m['psnr'] for m in ms]):15.1f} | "
              f"{1000 * np.mean([m['modifications'] / m['ac_non_nuls'] for m in ms]):52.1f} | {sorted(set(m['p'] for m in ms))}")


if __name__ == "__main__":
    main()
