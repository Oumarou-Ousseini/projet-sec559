"""Insertion et extraction d'un message dans un tableau de coefficients (matrix embedding de Hamming).

Principe (voir bloc 4 du cours) :
1. On ne retient que les coefficients NON NULS (comme F5) : positions utilisables.
2. La CLE (graine) melange ces positions ; on les decoupe en groupes de n = 2^p - 1.
3. Chaque groupe porte p bits de message dans le syndrome de ses LSB :
   au plus UN coefficient du groupe change de +-1.
4. Un coefficient egal a +-1 n'est jamais ramene a 0 (il passe a +-2) : l'ensemble des
   positions utilisables reste identique, donc l'extraction retrouve les memes groupes.
"""
import numpy as np

from .hamming import extraire, inserer
from .message import (TAILLE_ENTETE_BITS, analyser_message, construire_message,
                      lire_entete, longueur_totale_bits)


_M64 = (1 << 64) - 1


def permutation_portable(n: int, cle: int) -> np.ndarray:
    """Melange de Fisher-Yates avec un generateur SplitMix64 : IDENTIQUE en Python et en Java/Kotlin
    (utilise par l'application Android ; le generateur de NumPy est difficile a reproduire ailleurs)."""
    etat = cle & _M64
    a = list(range(n))
    for i in range(n - 1, 0, -1):
        etat = (etat + 0x9E3779B97F4A7C15) & _M64
        z = etat
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
        z ^= z >> 31
        j = z % (i + 1)
        a[i], a[j] = a[j], a[i]
    return np.array(a, dtype=np.int64)


def _positions_melangees(coeffs: np.ndarray, cle: int, portable: bool = False):
    utiles = np.flatnonzero(coeffs != 0)
    ordre = permutation_portable(len(utiles), cle) if portable else np.random.default_rng(cle).permutation(len(utiles))
    return utiles, ordre


def capacite_bits(coeffs: np.ndarray, p: int = 3) -> int:
    """Nombre maximal de bits insérables."""
    n = 2 ** p - 1
    return (int(np.count_nonzero(coeffs)) // n) * p


def inserer_message(coeffs: np.ndarray, charge: bytes, cle: int, p: int = 3, portable: bool = False):
    """Retourne (coeffs_stego, nombre_de_coefficients_modifies)."""
    coeffs = np.array(coeffs, dtype=np.int64, copy=True)
    bits = construire_message(charge)
    n = 2 ** p - 1
    n_groupes = -(-len(bits) // p)
    utiles, ordre = _positions_melangees(coeffs, cle, portable)
    if n_groupes * n > len(utiles):
        raise ValueError(f"capacite insuffisante : {capacite_bits(coeffs, p)} bits disponibles, "
                         f"{len(bits)} necessaires")
    bits = np.concatenate([bits, np.zeros(n_groupes * p - len(bits), dtype=np.uint8)])
    rng = np.random.default_rng(cle + 1)
    modifs = 0
    for g in range(n_groupes):
        pos = utiles[ordre[g * n:(g + 1) * n]]
        lsb = (coeffs[pos] & 1).astype(np.uint8)
        _, j = inserer(lsb, bits[g * p:(g + 1) * p], p)
        if j is not None:
            k = pos[j]
            v = coeffs[k]
            if v == 1:
                coeffs[k] = 2
            elif v == -1:
                coeffs[k] = -2
            else:
                coeffs[k] = v + (1 if rng.random() < 0.5 else -1)
            modifs += 1
    return coeffs, modifs


def extraire_message(coeffs: np.ndarray, cle: int, p: int = 3, portable: bool = False):
    """Retourne (ok, charge). ok = False si la cle est fausse ou si le message est absent/corrompu."""
    coeffs = np.asarray(coeffs, dtype=np.int64)
    n = 2 ** p - 1
    utiles, ordre = _positions_melangees(coeffs, cle, portable)

    def lire(nb_groupes):
        if nb_groupes * n > len(utiles):
            return None
        morceaux = []
        for g in range(nb_groupes):
            pos = utiles[ordre[g * n:(g + 1) * n]]
            morceaux.append(extraire((coeffs[pos] & 1).astype(np.uint8), p))
        return np.concatenate(morceaux)

    entete = lire(-(-TAILLE_ENTETE_BITS // p))
    if entete is None:
        return False, b""
    longueur = lire_entete(entete)
    if longueur is None:
        return False, b""
    total = longueur_totale_bits(longueur)
    bits = lire(-(-total // p))
    if bits is None:
        return False, b""
    return analyser_message(bits[:total])


def efficacite(n_bits: int, n_modifs: int) -> float:
    """Bits inseres par coefficient modifie."""
    return float("inf") if n_modifs == 0 else n_bits / n_modifs
