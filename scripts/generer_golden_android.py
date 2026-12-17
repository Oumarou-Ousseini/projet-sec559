"""Genere android/golden.txt : valeurs de reference Python pour verifier le code Java/Kotlin de l'application.
Lancer : python scripts/generer_golden_android.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.features.dct import (QF_DEFAUT, fabriquer_paire, vecteur_ac, y_vers_coefficients)
from src.stego.embed import permutation_portable
from tests.test_dct import image_synthetique

H, W, CLE, P = 96, 128, 2026, 3
MESSAGE = "Bonjour de Maroua - SEC559"
y = image_synthetique(h=H, w=W, graine=5)
_, y_stego, infos = fabriquer_paire(y, MESSAGE.encode(), CLE, QF_DEFAUT, P, portable=True)
assert infos["extraction_ok"]
q = y_vers_coefficients(y_stego, QF_DEFAUT)
cartes = np.clip(q, -8, 8).astype(np.int8)
cartes[..., 0, 0] = 0
v = vecteur_ac(q, QF_DEFAUT)
os.makedirs("android", exist_ok=True)
ints = lambda a: " ".join(str(int(x)) for x in np.asarray(a).ravel())
with open(os.path.join("android", "golden.txt"), "w") as f:
    f.write(f"H {H}\nW {W}\nQF {QF_DEFAUT}\nCLE {CLE}\nP {P}\nMESSAGE_HEX {MESSAGE.encode().hex()}\n")
    f.write(f"NZ {int(np.count_nonzero(v))}\n")
    f.write(f"Y {ints(y_stego)}\n")
    f.write(f"COEFFS {ints(q)}\n")
    f.write(f"CARTES {ints(cartes.reshape(H // 8, W // 8, 64))}\n")
    f.write(f"PERM1000 {ints(permutation_portable(1000, CLE))}\n")
print("android/golden.txt ecrit :", os.path.getsize("android/golden.txt") // 1024, "Ko | non nuls utilisables :", int(np.count_nonzero(v)))
