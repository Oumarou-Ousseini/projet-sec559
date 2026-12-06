"""Matrix embedding avec un code de Hamming (bloc 4 du cours).
Insere p bits dans n = 2**p - 1 bits (LSB) en modifiant AU PLUS un bit."""
import numpy as np


def matrice_H(p: int) -> np.ndarray:
    n = 2 ** p - 1
    return np.array([[(j >> (p - 1 - i)) & 1 for j in range(1, n + 1)] for i in range(p)], dtype=np.uint8)


def syndrome(x: np.ndarray, p: int) -> np.ndarray:
    return matrice_H(p).dot(x.astype(np.uint8)) % 2


def inserer(x: np.ndarray, m: np.ndarray, p: int):
    """x : n LSB du cover ; m : p bits de message. Retourne (y, indice_modifie ou None)."""
    delta = (syndrome(x, p) + m) % 2
    pos = int("".join(map(str, delta)), 2)
    y = x.copy().astype(np.uint8)
    if pos > 0:
        y[pos - 1] ^= 1
        return y, pos - 1
    return y, None


def extraire(y: np.ndarray, p: int) -> np.ndarray:
    return syndrome(y, p)
