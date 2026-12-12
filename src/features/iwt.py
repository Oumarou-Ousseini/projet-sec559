"""Transformee en ondelettes de Haar ENTIERE (S-transform), exactement reversible.

Pour deux pixels (a, b) :  s = (a + b) >> 1   et   d = a - b        (directe)
                           a = s + ((d + 1) >> 1)  et  b = a - d    (inverse)
Toute paire d'entiers (s, d) correspond a une paire de pixels : on peut donc modifier les coefficients de
detail PUIS reconstruire les pixels SANS erreur d'arrondi (pas de probleme de re-quantification comme en DCT).
"""
import numpy as np

from src.stego.embed import extraire_message, inserer_message


def _avant(x, axe):
    a, b = (x[:, 0::2], x[:, 1::2]) if axe == 1 else (x[0::2], x[1::2])
    return (a + b) >> 1, a - b


def _arriere(s, d, axe):
    a = s + ((d + 1) >> 1)
    b = a - d
    forme = list(a.shape)
    forme[axe] *= 2
    x = np.empty(forme, dtype=np.int64)
    if axe == 1:
        x[:, 0::2], x[:, 1::2] = a, b
    else:
        x[0::2], x[1::2] = a, b
    return x


def iwt2(y: np.ndarray):
    """(H, W) -> bandes LL, LH, HL, HH (entiers). H et W doivent etre pairs."""
    s, d = _avant(y.astype(np.int64), 1)
    ll, lh = _avant(s, 0)
    hl, hh = _avant(d, 0)
    return ll, lh, hl, hh


def iiwt2(ll, lh, hl, hh):
    s = _arriere(ll, lh, 0)
    d = _arriere(hl, hh, 0)
    return _arriere(s, d, 1)


def vecteur_details(y: np.ndarray) -> np.ndarray:
    _, lh, hl, hh = iwt2(y)
    return np.concatenate([lh.ravel(), hl.ravel(), hh.ravel()])


def fabriquer_paire_W(y_cover: np.ndarray, charge: bytes, cle: int, p: int = 3):
    """Cache `charge` dans les coefficients de detail de Haar d'une frame cover. Retourne (y_stego, infos)."""
    ll, lh, hl, hh = iwt2(y_cover)
    v = np.concatenate([lh.ravel(), hl.ravel(), hh.ravel()])
    v_s, modifs = inserer_message(v, charge, cle, p)
    n = lh.size
    y_s = iiwt2(ll, v_s[:n].reshape(lh.shape), v_s[n:2 * n].reshape(hl.shape), v_s[2 * n:].reshape(hh.shape))
    ok_plage = bool(y_s.min() >= 0 and y_s.max() <= 255)
    y_s = np.clip(y_s, 0, 255).astype(np.uint8)
    ok, lu = extraire_depuis_frame_W(y_s, cle, p)
    return y_s, {"modifications": modifs, "details_non_nuls": int(np.count_nonzero(v)),
                 "extraction_ok": bool(ok and lu == charge and ok_plage)}


def extraire_depuis_frame_W(y: np.ndarray, cle: int, p: int = 3):
    return extraire_message(vecteur_details(y), cle, p)
