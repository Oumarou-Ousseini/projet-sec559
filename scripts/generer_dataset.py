"""Genere le jeu de donnees v1 (cover + stego) a partir des sequences de data/raw.
Lancer depuis la racine du projet :   python scripts/generer_dataset.py
Options : --pas 10 (une frame sur 10) --max-frames 30 --graine 42 --procs 6"""
import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # racine du projet

import numpy as np

from src.data.dataset import traiter_sequence

# Decoupage PAR SEQUENCE SOURCE (jamais par frame) : evite toute fuite de donnees.
TEST = {"foreman", "tempete", "news"}
VAL = {"coastguard", "hall_monitor"}


def split_de(nom: str) -> str:
    return "test" if nom in TEST else "val" if nom in VAL else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entree", default=os.path.join("data", "raw"))
    ap.add_argument("--sortie", default=os.path.join("data", "cache", "v1"))
    ap.add_argument("--motif", default="*_cif.y4m")
    ap.add_argument("--pas", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--graine", type=int, default=42)
    ap.add_argument("--procs", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()

    videos = sorted(glob.glob(os.path.join(a.entree, a.motif)))
    if not videos:
        sys.exit(f"Aucune video trouvee dans {a.entree} (motif {a.motif})")
    taches = []
    for i, v in enumerate(videos):
        nom = os.path.basename(v).split("_cif")[0].split(".")[0]
        taches.append((v, nom, a.graine + i, a.pas, a.max_frames, a.sortie))
    print(f"{len(taches)} sequences, {a.procs} processus, une frame sur {a.pas}, {a.max_frames} frames max")

    meta_tot, bilan = [], []
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        for nom, meta, ecartees, nb in ex.map(traiter_sequence, taches):
            bilan.append((nom, split_de(nom), nb, nb - ecartees, ecartees))
            for m in meta:
                m["split"] = split_de(nom)
            meta_tot += meta
            print(f"  {nom:16s} [{split_de(nom):5s}] frames lues {nb:3d} | gardees {nb - ecartees:3d} | ecartees {ecartees}")

    os.makedirs(a.sortie, exist_ok=True)
    champs = ["split", "sequence", "frame", "variante", "alpha_cible", "alpha_effectif", "p", "cle",
              "octets_charge", "ac_non_nuls", "modifications", "psnr"]
    with open(os.path.join(a.sortie, "meta.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs)
        w.writeheader()
        w.writerows(meta_tot)
    with open(os.path.join(a.sortie, "splits.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "split", "frames_lues", "frames_gardees", "frames_ecartees"])
        w.writerows(bilan)

    lignes = ["RAPPORT DU JEU DE DONNEES v1", ""]
    for sp in ("train", "val", "test"):
        seqs = [b for b in bilan if b[1] == sp]
        lignes.append(f"{sp:5s}: {len(seqs)} sequences, {sum(b[3] for b in seqs)} frames gardees "
                      f"({sum(b[4] for b in seqs)} ecartees)  -> {', '.join(b[0] for b in seqs)}")
    lignes += ["", "variante  | alpha effectif moyen | psnr moyen (dB) | modifications / 1000 AC non nuls | p utilises"]
    for var in ("0.1", "0.2", "0.4", "cont"):
        ms = [m for m in meta_tot if m["variante"] == var]
        if ms:
            lignes.append(f"{var:9s} | {np.mean([m['alpha_effectif'] for m in ms]):20.3f} | "
                          f"{np.mean([m['psnr'] for m in ms]):15.1f} | "
                          f"{1000 * np.mean([m['modifications'] / m['ac_non_nuls'] for m in ms]):32.1f} | "
                          f"{sorted(set(m['p'] for m in ms))}")
    rapport = "\n".join(lignes)
    print("\n" + rapport)
    with open(os.path.join(a.sortie, "rapport.txt"), "w", encoding="utf-8") as f:
        f.write(rapport + "\n")


if __name__ == "__main__":
    main()
