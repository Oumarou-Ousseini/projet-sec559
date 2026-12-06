"""Demonstration du module DCT sur une image reelle (fournie avec scikit-image).
Lancer : python essai_dct.py      -> affiche des chiffres et cree results/demo_dct.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

from src.features.dct import (QF_DEFAUT, extraire_depuis_frame, fabriquer_paire, psnr,
                              vecteur_ac, y_vers_coefficients)

y = data.camera()
message = "Bonjour de Maroua - projet SEC559".encode()
cle, p = 2026, 3

y_cover, y_stego, infos = fabriquer_paire(y, message, cle, QF_DEFAUT, p)
ok, lu = extraire_depuis_frame(y_stego, cle, QF_DEFAUT, p)
print("Image :", y.shape, "| facteur de qualite :", QF_DEFAUT, "| p =", p)
print("Blocs 8x8 :", infos["blocs"], "| AC non nuls :", infos["ac_non_nuls"])
print("Message :", len(message), "octets | coefficients modifies :", infos["modifications"])
print(f"PSNR cover/stego : {psnr(y_cover, y_stego):.1f} dB")
print("Extraction (bonne cle) :", ok, lu.decode() if ok else "")
print("Extraction (mauvaise cle) :", extraire_depuis_frame(y_stego, cle + 1, QF_DEFAUT, p)[0])
print("Verification a la generation :", infos["extraction_ok"], "| blocs instables :", infos["blocs_instables"])

# Histogrammes des AC : l'insertion modifie les effectifs de +-1 et +-2 (trace detectable)
vc = vecteur_ac(y_vers_coefficients(y_cover, QF_DEFAUT))
vs = vecteur_ac(y_vers_coefficients(y_stego, QF_DEFAUT))
valeurs = np.arange(-5, 6)
hc = [int((vc == v).sum()) for v in valeurs]
hs = [int((vs == v).sum()) for v in valeurs]
print("\nvaleur  cover  stego  difference")
for v, a, b in zip(valeurs, hc, hs):
    if v != 0:
        print(f"{v:6d} {a:6d} {b:6d} {b - a:+6d}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ax[0].imshow(y_cover, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Cover (Y)"); ax[0].axis("off")
diff = np.abs(y_stego.astype(int) - y_cover.astype(int))
ax[1].imshow(diff * 40, cmap="inferno"); ax[1].set_title("|stego - cover| x40"); ax[1].axis("off")
idx = np.array([v for v in valeurs if v != 0])
ax[2].bar(idx - 0.2, [hc[list(valeurs).index(v)] for v in idx], 0.4, label="cover")
ax[2].bar(idx + 0.2, [hs[list(valeurs).index(v)] for v in idx], 0.4, label="stego")
ax[2].set_title("Histogramme des AC (hors 0)"); ax[2].legend()
plt.tight_layout()
import os; os.makedirs("results", exist_ok=True)
plt.savefig("results/demo_dct.png", dpi=110)
print("\nFigure enregistree : results/demo_dct.png")
