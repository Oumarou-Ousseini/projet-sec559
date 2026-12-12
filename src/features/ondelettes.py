"""Domaine des ONDELETTES : caracteristiques de l'algorithme B.

Pour une frame Y : DWT 2D (db2, 3 niveaux) -> 9 sous-bandes de detail (LH, HL, HH x 3 niveaux).
 - 36 statistiques de base (moyenne absolue, variance, asymetrie, aplatissement) ;
 - 36 statistiques de l'ERREUR DE PREDICTION (Farid) : chaque |coefficient| est predit par ses voisins
   (spatiaux, de la bande parente et des autres orientations) ; la distribution de l'erreur est peu
   dependante du contenu, et l'insertion la perturbe ;
 - 30 comptages dans le domaine de Haar ENTIER (proportions de |d| = 0..6, rapports, parite) ;
 - 7 caracteristiques 'codes correcteurs' : syndromes de Hamming calcules sur les bits de poids faible
   des coefficients de detail d'une transformee de Haar ENTIERE (S-transform).
"""
import numpy as np
import pywt
from scipy.stats import kurtosis, skew

from src.features.syndrome import NB_CARACTERISTIQUES, vecteur_syndrome

NB_HAAR = 30
NB_ONDELETTES = 36 + 36 + NB_HAAR + NB_CARACTERISTIQUES


def _stats4(x: np.ndarray):
    x = x.ravel()
    return [float(np.var(x)), float(skew(x)), float(kurtosis(x)), float(np.mean(x))]


def haar_entier_details(y: np.ndarray) -> np.ndarray:
    """Transformee de Haar entiere (S-transform) a un niveau : retourne les 3 bandes de detail concatenees."""
    y = y.astype(np.int64)
    h, w = (y.shape[0] // 2) * 2, (y.shape[1] // 2) * 2
    y = y[:h, :w]
    a, b = y[:, 0::2], y[:, 1::2]
    s, d = (a + b) >> 1, a - b                       # lignes
    ss, sd = (s[0::2] + s[1::2]) >> 1, s[0::2] - s[1::2]   # colonnes de s
    ds, dd = (d[0::2] + d[1::2]) >> 1, d[0::2] - d[1::2]   # colonnes de d
    return np.concatenate([sd.ravel(), ds.ravel(), dd.ravel()])


def histogrammes_haar(y: np.ndarray) -> np.ndarray:
    """Comptages dans le domaine de Haar ENTIER, par bande de detail (LH, HL, HH) : proportions de |d| = 0..6,
    rapports n1/n2 et n2/n3, moyenne des bits de poids faible des coefficients non nuls. 3 x 10 = 30 valeurs.
    Ce sont les memes 'comptages de petites valeurs' que ceux de l'algorithme A, mais dans le domaine des ondelettes."""
    _, lh, hl, hh = iwt2_bandes(y)
    sortie = []
    for b in (lh, hl, hh):
        a = np.abs(b.ravel())
        n = max(len(a), 1)
        c = np.bincount(np.minimum(a, 7), minlength=8)[:7] / n            # |d| = 0..6
        nz = a[a > 0]
        sortie += list(c) + [c[1] / (c[2] + 1e-3), c[2] / (c[3] + 1e-3),
                             float(np.mean(nz & 1)) if len(nz) else 0.5]
    return np.array(sortie, dtype=np.float32)


def iwt2_bandes(y):
    from src.features.iwt import iwt2
    h, w = (y.shape[0] // 2) * 2, (y.shape[1] // 2) * 2
    return iwt2(y[:h, :w])


def _erreur_prediction(bandes, i: int, o: int):
    """Erreur (domaine log) de prediction de |coefficient| de la bande (niveau i, orientation o)."""
    b = np.abs(bandes[i][o])
    h, w = b.shape
    centre = b[1:-1, 1:-1]
    cols = [b[1:-1, :-2], b[1:-1, 2:], b[:-2, 1:-1], b[2:, 1:-1]]
    cols += [np.abs(bandes[i][k])[1:h - 1, 1:w - 1] for k in range(3) if k != o]
    if i > 1:                                          # bande parente (niveau plus grossier)
        p = np.kron(np.abs(bandes[i - 1][o]), np.ones((2, 2)))
        p = np.pad(p, ((0, max(0, h - p.shape[0])), (0, max(0, w - p.shape[1]))), mode="edge")[:h, :w]
        cols.append(p[1:-1, 1:-1])
    A = np.stack([c.ravel() for c in cols], axis=1)
    pas = max(1, len(A) // 20000)                      # sous-echantillonnage pour la vitesse
    poids, *_ = np.linalg.lstsq(A[::pas], centre.ravel()[::pas], rcond=None)
    err = np.log2(centre.ravel() + 1.0) - np.log2(np.abs(A @ poids) + 1.0)
    return err


def caracteristiques_ondelettes(y: np.ndarray, ondelette: str = "db2", niveaux: int = 3) -> np.ndarray:
    c = pywt.wavedec2(y.astype(np.float64) - 128.0, ondelette, level=niveaux)   # [LL, niveau grossier ... fin]
    base, erreurs = [], []
    for i in range(1, niveaux + 1):
        for o in range(3):
            x = c[i][o]
            base += [float(np.log1p(np.mean(np.abs(x)))), float(np.log1p(np.var(x))), float(skew(x.ravel())), float(kurtosis(x.ravel()))]
            erreurs += _stats4(_erreur_prediction(c, i, o))
    synd = vecteur_syndrome(haar_entier_details(y))
    return np.concatenate([base, erreurs, histogrammes_haar(y), synd]).astype(np.float32)


def preparer_ondelettes(frames) -> np.ndarray:
    return np.stack([caracteristiques_ondelettes(y) for y in frames])
