"""Test video de bout en bout (decision D1) :
   frames -> insertion -> video H.264 SANS PERTE -> relecture -> extraction
   puis meme chose avec une video H.264 NORMALE (CRF 18) pour voir ce que fait la recompression.
Lancer : python essai_video.py     (cree 2 videos dans data/stego/, a copier sur votre telephone pour le test D8)"""
import os
import numpy as np
import av
from skimage import data

from src.features.dct import extraire_depuis_frame, fabriquer_paire, lire_frames_y

os.makedirs("data/stego", exist_ok=True)
message = "Test video Maroua - SEC559".encode()
image = data.camera()
NB = 30

frames, cles = [], []
for i in range(NB):
    cle = 1000 + i
    _, ys, infos = fabriquer_paire(np.roll(image, 5 * i, axis=1), message, cle)
    assert infos["extraction_ok"], "frame ecartee"
    frames.append(ys)
    cles.append(cle)
print(f"{NB} frames stego generees (verification interne OK)")


def ecrire(chemin, options):
    sortie = av.open(chemin, "w")
    flux = sortie.add_stream("libx264", rate=25)
    flux.width, flux.height, flux.pix_fmt, flux.options = 512, 512, "yuv420p", options
    for ys in frames:
        yuv = np.concatenate([ys, np.full((256, 512), 128, np.uint8)], axis=0)   # chroma neutre
        for paquet in flux.encode(av.VideoFrame.from_ndarray(yuv, format="yuv420p")):
            sortie.mux(paquet)
    for paquet in flux.encode():
        sortie.mux(paquet)
    sortie.close()


for nom, options in [("data/stego/test_stego_sans_perte.mp4", {"qp": "0"}),
                     ("data/stego/test_stego_crf18.mp4", {"crf": "18"})]:
    ecrire(nom, options)
    lus = lire_frames_y(nom)
    reussites = sum(extraire_depuis_frame(y, c)[0] for y, c in zip(lus, cles))
    taille = os.path.getsize(nom) / 1e6
    identiques = sum(bool((y == f).all()) for y, f in zip(lus, frames))
    print(f"{nom}: {taille:.2f} Mo | frames identiques : {identiques}/{NB} | messages extraits : {reussites}/{NB}")
