import numpy as np

from src.features.ondelettes import NB_ONDELETTES, caracteristiques_ondelettes, histogrammes_haar
from tests.test_dct import image_synthetique


def test_caracteristiques_ondelettes_forme_et_valeurs():
    f = caracteristiques_ondelettes(image_synthetique(h=96, w=128))
    assert f.shape == (NB_ONDELETTES,) and np.isfinite(f).all()


def test_comptages_haar_sensibles_a_linsertion():
    from src.features.iwt import fabriquer_paire_W
    y = image_synthetique(h=96, w=128)
    ys, inf = fabriquer_paire_W(y, b"x" * 40, 5, 3)
    assert inf["extraction_ok"]
    assert np.abs(histogrammes_haar(ys) - histogrammes_haar(y)).max() > 0     # les comptages changent
