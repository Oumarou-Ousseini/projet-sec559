"""Domaine frequentiel : DCT 8x8, quantification de type JPEG/MPEG-2 intra, coefficients AC.

Chaine utilisee dans le projet (decision D1) :
    frame Y (uint8) -> blocs 8x8 -> DCT -> quantification -> coefficients entiers
    (insertion du message dans les AC non nuls) -> deqantification -> IDCT -> frame Y (uint8)

IMPORTANT : le COVER du jeu de donnees est lui aussi passe par quantification puis
reconstruction (fabriquer_paire). Sinon le detecteur apprendrait a reperer "la quantification"
et non "l'insertion".

Pourquoi la plage 16-235 et la reconstruction "stabilisee" ?
Quand on repasse en pixels entiers (arrondi, ecretage a 0/255), la re-quantification peut donner
quelques coefficients differents. Un seul coefficient non nul qui apparait ou disparait decale TOUTE
la selection des positions et l'extraction echoue. On evite cela : (1) en limitant la luminance a la
plage video legale 16-235 (pas d'ecretage), (2) en corrigeant par retro-action les blocs instables,
(3) en verifiant l'extraction a la generation de chaque frame.
"""
import numpy as np
from scipy.fft import dctn, idctn

PLAGE_Y = (16, 235)          # plage de luminance de la video 'legale' (BT.601)
QF_DEFAUT = 60

# Table de quantification de luminance JPEG (annexe K de la norme)
_TABLE_JPEG = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)


# ---------------------------------------------------------------- couleurs / lecture
def rgb_vers_y(rgb: np.ndarray) -> np.ndarray:
    """Luminance BT.601 : Y = 0,299 R + 0,587 G + 0,114 B, arrondie en uint8."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    return np.clip(np.rint(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)


def lire_frames_y(chemin: str, pas: int = 1, max_frames: int = None):
    """Lit un fichier video et retourne la liste des plans Y EXACTS (uint8), sans conversion de couleur.
    pas : on garde une frame sur `pas`. Necessite la bibliotheque PyAV (`av`)."""
    import av
    frames = []
    with av.open(chemin) as conteneur:
        flux = conteneur.streams.video[0]
        for i, frame in enumerate(conteneur.decode(flux)):
            if i % pas:
                continue
            h, w = frame.height, frame.width
            if frame.format.name.startswith(("yuv", "gray")):
                plan = frame.planes[0]                       # plan Y brut, sans conversion
                y = np.frombuffer(plan, dtype=np.uint8).reshape(h, plan.line_size)[:, :w].copy()
            else:
                y = rgb_vers_y(frame.to_ndarray(format="rgb24"))
            frames.append(y)
            if max_frames and len(frames) >= max_frames:
                break
    return frames


# ---------------------------------------------------------------- blocs
def decouper_blocs(y: np.ndarray, b: int = 8) -> np.ndarray:
    """(H, W) -> (H//b, W//b, b, b). Les bords non multiples de b sont ignores."""
    h, w = (y.shape[0] // b) * b, (y.shape[1] // b) * b
    y = y[:h, :w]
    return y.reshape(h // b, b, w // b, b).swapaxes(1, 2)


def assembler_blocs(blocs: np.ndarray) -> np.ndarray:
    nby, nbx, b, _ = blocs.shape
    return blocs.swapaxes(1, 2).reshape(nby * b, nbx * b)


# ---------------------------------------------------------------- DCT et quantification
def dct_blocs(blocs: np.ndarray) -> np.ndarray:
    """DCT 2D orthonormee de chaque bloc (apres decalage de niveau -128)."""
    return dctn(blocs.astype(np.float64) - 128.0, type=2, norm="ortho", axes=(-2, -1))


def idct_blocs(coeffs: np.ndarray) -> np.ndarray:
    return idctn(coeffs, type=2, norm="ortho", axes=(-2, -1)) + 128.0


def table_quantification(qf: int = QF_DEFAUT) -> np.ndarray:
    """Table 8x8 pour un facteur de qualite qf (1 a 100), formule habituelle de JPEG."""
    qf = int(np.clip(qf, 1, 100))
    echelle = 5000 / qf if qf < 50 else 200 - 2 * qf
    return np.clip(np.floor((_TABLE_JPEG * echelle + 50) / 100), 1, 255)


def y_vers_coefficients(y: np.ndarray, qf: int = QF_DEFAUT) -> np.ndarray:
    """Plan Y -> coefficients quantifies, tableau d'entiers de forme (nby, nbx, 8, 8)."""
    q = table_quantification(qf)
    return np.rint(dct_blocs(decouper_blocs(y)) / q).astype(np.int64)


def limiter_plage(y: np.ndarray) -> np.ndarray:
    """Limite la luminance a la plage video legale 16-235 (evite l'ecretage a la reconstruction)."""
    return np.clip(y, PLAGE_Y[0], PLAGE_Y[1]).astype(np.uint8)


def coefficients_vers_y(coeffs: np.ndarray, qf: int = QF_DEFAUT, essais: int = 6):
    """Coefficients quantifies -> plan Y (uint8).
    Dequantification, IDCT, arrondi, puis retro-action : les blocs dont la re-quantification ne
    redonne pas exactement `coeffs` sont corriges (jusqu'a `essais` fois).
    Retourne (y, nombre_de_blocs_encore_instables)."""
    Q = table_quantification(qf)
    x = idct_blocs(coeffs.astype(np.float64) * Q)
    for _ in range(essais + 1):
        y = np.clip(np.rint(assembler_blocs(x)), 0, 255).astype(np.uint8)
        q1 = y_vers_coefficients(y, qf)
        mauvais = (q1 != coeffs).any(axis=(2, 3))
        if not mauvais.any():
            return y, 0
        correction = idct_blocs((coeffs - q1).astype(np.float64) * Q) - 128.0
        x = x + correction * mauvais[:, :, None, None]
    return y, int(mauvais.sum())


# ---------------------------------------------------------------- lien avec le module d'insertion
def vecteur_ac(coeffs: np.ndarray) -> np.ndarray:
    """Vecteur 1D de tous les coefficients avec le DC (indice 0,0 de chaque bloc) mis a ZERO,
    donc non utilisable pour l'insertion. A donner a inserer_message / extraire_message."""
    v = coeffs.copy()
    v[..., 0, 0] = 0
    return v.reshape(-1)


def remettre_dc(vecteur: np.ndarray, coeffs_origine: np.ndarray) -> np.ndarray:
    """Operation inverse : remet les DC d'origine et redonne la forme (nby, nbx, 8, 8)."""
    out = vecteur.reshape(coeffs_origine.shape).copy()
    out[..., 0, 0] = coeffs_origine[..., 0, 0]
    return out


def fabriquer_paire(y: np.ndarray, charge: bytes, cle: int, qf: int = QF_DEFAUT, p: int = 3):
    """Retourne (y_cover, y_stego, infos).
    y_cover : frame limitee a 16-235, quantifiee puis reconstruite SANS message (le vrai cover du jeu).
    y_stego : meme frame avec le message cache dans les AC non nuls.
    infos['extraction_ok'] : vrai si le message est bien retrouve en relisant y_stego (verification).
    Une frame dont infos['extraction_ok'] est faux doit etre ECARTEE du jeu de donnees."""
    from src.stego.embed import inserer_message
    q = y_vers_coefficients(limiter_plage(y), qf)
    v_stego, modifs = inserer_message(vecteur_ac(q), charge, cle, p)
    q_stego = remettre_dc(v_stego, q)
    y_cover, instables_c = coefficients_vers_y(q, qf)
    y_stego, instables_s = coefficients_vers_y(q_stego, qf)
    ok, lu = extraire_depuis_frame(y_stego, cle, qf, p)
    infos = {"modifications": modifs, "ac_non_nuls": int(np.count_nonzero(vecteur_ac(q))),
             "blocs": q.shape[0] * q.shape[1], "blocs_instables": instables_c + instables_s,
             "extraction_ok": bool(ok and lu == charge)}
    return y_cover, y_stego, infos


def extraire_depuis_frame(y: np.ndarray, cle: int, qf: int = QF_DEFAUT, p: int = 3):
    """Relit une frame Y, recalcule ses coefficients quantifies, puis extrait le message."""
    from src.stego.embed import extraire_message
    return extraire_message(vecteur_ac(y_vers_coefficients(y, qf)), cle, p)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
