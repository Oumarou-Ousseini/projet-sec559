"""Caracteristiques 'codes correcteurs' (composante de l'algorithme A).

Idee (bloc 4 du cours) : on calcule le SYNDROME d'un code de Hamming sur les bits de poids faible (LSB)
des coefficients non nuls, par groupes de n = 2^p - 1 coefficients, en parcours naturel (sans la cle).
- Dans un cover, les LSB ne sont pas uniformes (ex. : les coefficients +-1 sont tous impairs), donc la
  distribution des syndromes n'est pas uniforme.
- L'insertion d'un message alea (chiffre) et le basculement de LSB uniformisent ces distributions.
On mesure l'ecart a l'uniforme (statistique du chi-deux, entropie) pour p = 3, 4, 5.
"""
import numpy as np

from src.stego.hamming import matrice_H

PS = (3, 4, 5)
NB_CARACTERISTIQUES = 1 + 2 * len(PS)


def vecteur_syndrome(v: np.ndarray, ps=PS) -> np.ndarray:
    """v : vecteur 1D de coefficients entiers (positions inutilisables = 0). Retourne 7 valeurs."""
    nz = v[v != 0]
    lsb = (nz & 1).astype(np.int64)
    sortie = [float(lsb.mean()) if len(lsb) else 0.5]
    for p in ps:
        n = 2 ** p - 1
        g = len(lsb) // n
        if g < 20:
            sortie += [0.0, 1.0]
            continue
        bits = lsb[:g * n].reshape(g, n)
        s = (bits @ matrice_H(p).T.astype(np.int64)) % 2
        indice = s @ (1 << np.arange(p - 1, -1, -1))
        h = np.bincount(indice, minlength=2 ** p) / g
        u = 1.0 / 2 ** p
        chi2 = g * np.sum((h - u) ** 2 / u)
        entropie = -np.sum(h[h > 0] * np.log2(h[h > 0])) / p
        sortie += [float(np.log1p(chi2)), float(entropie)]
    return np.array(sortie, dtype=np.float32)
