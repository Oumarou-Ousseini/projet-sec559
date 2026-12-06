import numpy as np
from src.stego.hamming import inserer, extraire


def test_exemple_du_cours():
    x = np.array([1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)
    m = np.array([1, 0, 1], dtype=np.uint8)
    y, pos = inserer(x, m, 3)
    assert pos == 4
    assert (y == np.array([1, 0, 1, 1, 1, 1, 0])).all()
    assert (extraire(y, 3) == m).all()


def test_aller_retour_et_une_modification_max():
    rng = np.random.default_rng(42)
    for p in (2, 3, 4, 5):
        n = 2 ** p - 1
        for _ in range(200):
            x = rng.integers(0, 2, n).astype(np.uint8)
            m = rng.integers(0, 2, p).astype(np.uint8)
            y, _ = inserer(x, m, p)
            assert (extraire(y, p) == m).all()
            assert int((x != y).sum()) <= 1
