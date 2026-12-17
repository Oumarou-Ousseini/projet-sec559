"""Cree les videos de demonstration pour l'application Android : message cache (melange 'portable'),
video propre, en HEVC et VP9 SANS PERTE (les formats que le telephone sait lire).
Lancer : python scripts/creer_video_demo.py [--source data/raw/foreman_cif.y4m] [--cle 2026] [--message "..."]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import av
import numpy as np

from src.features.dct import extraire_depuis_frame, fabriquer_paire, lire_frames_y


def ecrire(chemin, frames, codec, options, tag=None):
    h, w = frames[0].shape
    sortie = av.open(chemin, "w")
    flux = sortie.add_stream(codec, rate=25)
    flux.width, flux.height, flux.pix_fmt, flux.options = w, h, "yuv420p", options
    if tag:
        try:
            flux.codec_context.codec_tag = tag
        except Exception:
            pass
    for y in frames:
        yuv = np.concatenate([y, np.full((h // 2, w), 128, np.uint8)], axis=0)
        for paquet in flux.encode(av.VideoFrame.from_ndarray(yuv, format="yuv420p")):
            sortie.mux(paquet)
    for paquet in flux.encode():
        sortie.mux(paquet)
    sortie.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.path.join("data", "raw", "foreman_cif.y4m"))
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--cle", type=int, default=2026)
    ap.add_argument("--taux", type=float, default=0.3, help="taux d'insertion vise (bits par coefficient non nul) : il faut >= 0,1 pour que la detection fonctionne")
    ap.add_argument("--message", default="Bonjour de Maroua - projet SEC559")
    ap.add_argument("--sortie", default=os.path.join("data", "stego", "demo_app"))
    a = ap.parse_args()
    os.makedirs(a.sortie, exist_ok=True)
    from src.data.dataset import choisir_p, taille_charge
    from src.features.dct import limiter_plage, vecteur_ac, y_vers_coefficients
    sources = lire_frames_y(a.source, pas=2, max_frames=a.frames)
    covers, stegos = [], []
    for y in sources:
        # le message est complete par du remplissage pour atteindre le taux voulu (sinon trop discret pour etre detecte)
        n_nz = int((vecteur_ac(y_vers_coefficients(limiter_plage(y))) != 0).sum())
        nb = taille_charge(a.taux, n_nz)
        texte = (a.message + " | " + "0123456789 " * (nb // 11 + 2))[:nb]
        a.p = choisir_p(a.taux)
        yc, ys, inf = fabriquer_paire(y, texte.encode("utf-8"), a.cle, p=a.p, portable=True)
        assert inf["extraction_ok"], "frame ecartee : choisissez une autre source"
        covers.append(yc)
        stegos.append(ys)
    print(f"{len(stegos)} frames generees ({stegos[0].shape[1]}x{stegos[0].shape[0]}), taux {a.taux}, message de {nb} octets par frame, cle {a.cle}, p = {a.p}")
    formats = [("hevc.mp4", "libx265", {"x265-params": "lossless=1:log-level=none"}, "hvc1"), ("vp9.webm", "libvpx-vp9", {"lossless": "1"}, None)]
    for etiquette, frames in (("stego", stegos), ("propre", covers)):
        for suffixe, codec, opts, tag in formats:
            chemin = os.path.join(a.sortie, f"demo_{etiquette}_{suffixe}")
            ecrire(chemin, frames, codec, opts, tag)
            lus = lire_frames_y(chemin)
            ident = sum(bool((x == y).all()) for x, y in zip(lus, frames))
            ok = sum(extraire_depuis_frame(y, a.cle, p=a.p, portable=True)[0] for y in lus)
            print(f"  {os.path.basename(chemin):26s} {os.path.getsize(chemin) / 1e6:5.2f} Mo | frames identiques {ident}/{len(frames)} | messages extraits {ok}/{len(frames)}")
    with open(os.path.join(a.sortie, "LISEZ-MOI.txt"), "w", encoding="utf-8") as f:
        f.write(f"Cle a saisir dans l'application : {a.cle}\nMessage cache : {a.message}\nParametre p : {a.p}\n"
                "Les videos 'propre' ne contiennent aucun message.\n")
    print(f"\nCopiez le dossier {a.sortie} sur le telephone. Cle a saisir dans l'application : {a.cle}")


if __name__ == "__main__":
    main()
