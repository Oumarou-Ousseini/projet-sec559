"""Preparation des entrees des modeles a partir des frames Y : cartes DCT, histogrammes, syndromes."""
import os

import numpy as np

from src.features.dct import QF_DEFAUT, QMAX_DEFAUT, vecteur_ac, y_vers_coefficients
from src.features.syndrome import NB_CARACTERISTIQUES, vecteur_syndrome

T_CLIP = 8
POSITIONS_BF = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (2, 1), (1, 2), (0, 3), (3, 0), (2, 2), (1, 3), (3, 1), (0, 4), (4, 0)]
NB_HIST = 12 + 2 + 2 * len(POSITIONS_BF)
NB_VECTEUR = NB_HIST + NB_CARACTERISTIQUES


def caracteristiques_histogramme(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """q : coefficients (nby, nbx, 8, 8) ; v : vecteur des positions utilisables. Retourne NB_HIST valeurs."""
    nz = v[v != 0]
    n = max(len(nz), 1)
    f = [np.sum(nz == x) / n for x in range(-6, 7) if x != 0]
    n1, n2, n3 = (np.sum(np.abs(nz) == k) for k in (1, 2, 3))
    f += [n1 / (n2 + 1), n2 / (n3 + 1)]
    for (a, b) in POSITIONS_BF:
        c = q[..., a, b].reshape(-1)
        c = c[c != 0]
        m = max(len(c), 1)
        f += [np.sum(np.abs(c) == 1) / m, np.sum(np.abs(c) == 2) / m]
    return np.array(f, dtype=np.float32)


def preparer_frames(frames, qf: int = QF_DEFAUT, qmax: int = QMAX_DEFAUT):
    """Retourne (cartes, vecteurs) :
    cartes   : int8 (N, nby, nbx, 64), coefficients ecretes a +-T_CLIP, DC mis a 0
    vecteurs : float32 (N, NB_VECTEUR), histogrammes (baseline) + syndromes (codes correcteurs)"""
    cartes, vecteurs = [], []
    for y in frames:
        q = y_vers_coefficients(y, qf)
        v = vecteur_ac(q, qf, qmax)
        c = np.clip(q, -T_CLIP, T_CLIP).astype(np.int8)
        c[..., 0, 0] = 0
        cartes.append(c.reshape(q.shape[0], q.shape[1], 64))
        vecteurs.append(np.concatenate([caracteristiques_histogramme(q, v), vecteur_syndrome(v)]))
    return np.stack(cartes), np.stack(vecteurs).astype(np.float32)
