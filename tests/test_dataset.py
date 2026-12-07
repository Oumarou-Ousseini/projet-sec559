import numpy as np
import pytest

from src.data.dataset import choisir_p, taille_charge, traiter_frames
from tests.test_dct import image_synthetique


def test_choisir_p():
    assert choisir_p(0.4) == 3 and choisir_p(0.2) == 4 and choisir_p(0.1) == 5
    assert choisir_p(0.05) == 7 and choisir_p(0.45) == 2
    with pytest.raises(ValueError):
        choisir_p(0.9)


def test_taille_charge():
    assert taille_charge(0.2, 30000) == (0.2 * 30000 - 64) // 8
    assert taille_charge(0.0001, 100) == 1


def test_traiter_frames_coherent_et_deterministe():
    frames = [image_synthetique(h=96, w=128, graine=g) for g in (1, 2, 3)]
    d1, m1, ec1 = traiter_frames(frames, [0, 10, 20], graine=7)
    d2, m2, ec2 = traiter_frames(frames, [0, 10, 20], graine=7)
    assert ec1 == 0 and len(d1["indices"]) == 3
    assert d1["cover"].shape == (3, 96, 128) and d1["stego_0.4"].shape == (3, 96, 128)
    assert d1["alpha_cont"].shape == (3,) and (d1["alpha_cont"] > 0.03).all()
    for cle in d1:                                             # meme graine -> memes donnees
        assert (d1[cle] == d2[cle]).all()
    assert len(m1) == 3 * 4                                    # 4 variantes par frame (3 taux + continu)
    for t in ("0.1", "0.2", "0.4"):
        assert (d1[f"stego_{t}"] != d1["cover"]).any()
    # plus le taux est eleve, plus il y a de modifications
    moy = {v: np.mean([m["modifications"] for m in m1 if m["variante"] == v]) for v in ("0.1", "0.2", "0.4")}
    assert moy["0.1"] < moy["0.2"] < moy["0.4"]
