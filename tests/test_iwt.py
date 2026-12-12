import numpy as np

from src.features.iwt import extraire_depuis_frame_W, fabriquer_paire_W, iiwt2, iwt2
from tests.test_dct import image_synthetique


def test_haar_entier_parfaitement_reversible():
    y = np.random.default_rng(0).integers(0, 256, (64, 96))
    assert (iiwt2(*iwt2(y)) == y).all()


def test_nimporte_quels_entiers_donnent_des_pixels_coherents():
    rng = np.random.default_rng(1)
    bandes = [rng.integers(-5, 6, (8, 8)) for _ in range(4)]
    assert all((b == c).all() for b, c in zip(iwt2(iiwt2(*bandes)), bandes))     # (s, d) <-> pixels : bijection


def test_insertion_ondelettes_aller_retour():
    y = image_synthetique(h=96, w=128)
    for p in (3, 4, 5):
        ys, inf = fabriquer_paire_W(y, b"Maroua SEC559", 77, p)
        assert inf["extraction_ok"] and inf["modifications"] > 0
        assert np.abs(ys.astype(int) - y.astype(int)).max() <= 2
        assert not extraire_depuis_frame_W(ys, 78, p)[0]                          # mauvaise cle
        assert not extraire_depuis_frame_W(y, 77, p)[0]                           # cover seul
