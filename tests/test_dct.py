import numpy as np
import pytest

from src.features.dct import (assembler_blocs, dct_blocs, decouper_blocs, extraire_depuis_frame,
                              fabriquer_paire, idct_blocs, limiter_plage, psnr,
                              table_quantification, vecteur_ac, y_vers_coefficients)


def image_synthetique(h=128, w=160, graine=3):
    """Image 'naturelle' factice : basses frequences + texture + bruit, dans la plage video."""
    rng = np.random.default_rng(graine)
    y, x = np.mgrid[0:h, 0:w]
    img = 120 + 40 * np.sin(x / 17.0 + graine) + 30 * np.cos(y / 11.0) + 12 * np.sin((x + y) / 5.0)
    img += rng.normal(0, 6, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_blocs_aller_retour():
    img = image_synthetique()
    assert (assembler_blocs(decouper_blocs(img)) == img).all()


def test_dct_idct_exacte():
    blocs = decouper_blocs(image_synthetique())
    assert np.allclose(idct_blocs(dct_blocs(blocs)), blocs, atol=1e-9)


def test_table_quantification():
    t50, t100 = table_quantification(50), table_quantification(100)
    assert t50[0, 0] == 16 and t50[7, 7] == 99          # table JPEG standard a qf=50
    assert (t100 == 1).all()


def test_limiter_plage():
    y = limiter_plage(np.array([[0, 16, 100, 235, 255]], dtype=np.uint8))
    assert y.min() == 32 and y.max() == 223


def test_dc_et_hautes_frequences_jamais_utilises():
    q = y_vers_coefficients(image_synthetique())
    v = vecteur_ac(q).reshape(q.shape)
    assert (v[..., 0, 0] == 0).all()                                  # DC exclu
    Q = table_quantification()
    assert (v[..., Q > 40] == 0).all()                                # pas de quantification eleve exclu
    assert np.count_nonzero(v) > 0


@pytest.mark.parametrize("p", [2, 3, 4])
@pytest.mark.parametrize("graine", [1, 2, 3])
def test_chaine_complete_cover_stego_extraction(p, graine):
    y = image_synthetique(graine=graine)
    msg = "Projet SEC559 Maroua".encode()
    y_cover, y_stego, infos = fabriquer_paire(y, msg, cle=2026 + graine, p=p)
    assert infos["extraction_ok"], infos
    ok, lu = extraire_depuis_frame(y_stego, 2026 + graine, p=p)
    assert ok and lu == msg
    assert psnr(y_cover, y_stego) > 40                      # modification tres discrete
    assert y_stego.dtype == np.uint8 and y_stego.min() >= 0 and y_stego.max() <= 255


def test_mauvaise_cle_et_cover_seul():
    y = image_synthetique()
    y_cover, y_stego, _ = fabriquer_paire(y, b"secret", cle=11)
    assert not extraire_depuis_frame(y_stego, 12)[0]
    assert not extraire_depuis_frame(y_cover, 11)[0]


def test_cover_different_de_stego():
    y_cover, y_stego, infos = fabriquer_paire(image_synthetique(), b"abc" * 10, cle=5)
    assert infos["modifications"] > 0 and (y_cover != y_stego).any()
