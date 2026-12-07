"""Cree des videos stego SANS PERTE dans plusieurs formats pour tester lesquels votre telephone sait lire.
Lancer depuis la racine du projet :   python scripts/videos_test_telephone.py
Resultat : dossier data/stego/telephone/ (a copier sur le telephone)."""
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import av
import numpy as np
from PIL import Image
from skimage import data

from src.features.dct import extraire_depuis_frame, fabriquer_paire, lire_frames_y

SORTIE = os.path.join("data", "stego", "telephone")
os.makedirs(SORTIE, exist_ok=True)
H, L, NB = 288, 352, 30
message = "Test telephone SEC559".encode()
image = data.camera()[:H, :L]

frames, cles = [], []
for i in range(NB):
    cle = 500 + i
    _, ys, infos = fabriquer_paire(np.roll(image, 4 * i, axis=1), message, cle)
    assert infos["extraction_ok"]
    frames.append(ys)
    cles.append(cle)
print(f"{NB} frames stego {L}x{H} generees (verification interne OK)\n")


def ecrire(nom, codec, options, tag=None):
    chemin = os.path.join(SORTIE, nom)
    sortie = av.open(chemin, "w")
    flux = sortie.add_stream(codec, rate=25)
    flux.width, flux.height, flux.pix_fmt, flux.options = L, H, "yuv420p", options
    if tag:
        try:
            flux.codec_context.codec_tag = tag
        except Exception:
            pass
    for ys in frames:
        yuv = np.concatenate([ys, np.full((H // 2, L), 128, np.uint8)], axis=0)
        for paquet in flux.encode(av.VideoFrame.from_ndarray(yuv, format="yuv420p")):
            sortie.mux(paquet)
    for paquet in flux.encode():
        sortie.mux(paquet)
    sortie.close()
    return chemin


tests = [
    ("A_h264_sans_perte.mp4", "libx264", {"qp": "0"}, None, "H.264 sans perte (profil 4:4:4 Predictive : deja teste, ne se lit pas)"),
    ("B_hevc_sans_perte.mp4", "libx265", {"x265-params": "lossless=1:log-level=none"}, "hvc1", "H.265/HEVC sans perte (profil Main)"),
    ("C_vp9_sans_perte.webm", "libvpx-vp9", {"lossless": "1"}, None, "VP9 sans perte"),
    ("D_ffv1_reference_PC.mkv", "ffv1", {}, None, "FFV1 (reference pour le PC, ne sera pas lue par le telephone)"),
]
print("Format                      Taille    Relecture PC : Y identique | messages extraits")
for nom, codec, opts, tag, desc in tests:
    try:
        chemin = ecrire(nom, codec, opts, tag)
        lus = lire_frames_y(chemin)
        ident = sum(bool((a == b).all()) for a, b in zip(lus, frames))
        ok = sum(extraire_depuis_frame(y, c)[0] for y, c in zip(lus, cles))
        print(f"{nom:27s} {os.path.getsize(chemin) / 1e6:5.2f} Mo   {len(lus):3d} frames : {ident:2d}/{NB} | {ok:2d}/{NB}   <- {desc}")
    except Exception as e:
        print(f"{nom:27s} ECHEC : {type(e).__name__}: {e}")

# Plan B : sequence d'images PNG en niveaux de gris, dans une archive ZIP
png_dir = os.path.join(SORTIE, "png")
os.makedirs(png_dir, exist_ok=True)
with zipfile.ZipFile(os.path.join(SORTIE, "E_images_png.zip"), "w", zipfile.ZIP_STORED) as z:
    for i, y in enumerate(frames):
        chemin = os.path.join(png_dir, f"{i:05d}.png")
        Image.fromarray(y, mode="L").save(chemin)
        z.write(chemin, f"{i:05d}.png")
relus = [np.array(Image.open(os.path.join(png_dir, f"{i:05d}.png"))) for i in range(NB)]
ok_png = sum(extraire_depuis_frame(y, c)[0] for y, c in zip(relus, cles))
print(f"{'E_images_png.zip':27s} {os.path.getsize(os.path.join(SORTIE, 'E_images_png.zip')) / 1e6:5.2f} Mo   {NB:3d} images : relecture PC {ok_png}/{NB} messages extraits   <- plan B")
print(f"\nCopiez sur le telephone les fichiers A, B, C de {SORTIE} et ouvrez-les avec le lecteur video.")
print("Notez pour chacun : se lit / ne se lit pas / lit mais image bizarre.")
