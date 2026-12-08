import numpy as np
import pytest

from src.evaluation import meilleur_seuil, metriques
from src.features.preparation import NB_VECTEUR, preparer_frames
from src.features.syndrome import NB_CARACTERISTIQUES, vecteur_syndrome
from tests.test_dct import image_synthetique


def test_evaluation_separation_parfaite_et_hasard():
    y = np.r_[np.zeros(50), np.ones(50)]
    r = metriques(y, np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)])
    assert r["auc"] == 1.0 and r["pe"] == 0.0
    hasard = metriques(y, np.random.default_rng(0).random(100))
    assert 0.3 < hasard["auc"] < 0.7 and hasard["pe"] > 0.3
    assert 0.4 <= meilleur_seuil(y, np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]) <= 0.6


def test_syndrome_distingue_lsb_uniformes_et_biaises():
    rng = np.random.default_rng(1)
    uniformes = rng.integers(1, 9, 20000) * rng.choice([-1, 1], 20000)          # LSB ~ uniformes
    biaises = 2 * rng.integers(1, 5, 20000) + 1                                   # tous impairs
    a, b = vecteur_syndrome(uniformes.astype(np.int64)), vecteur_syndrome(biaises.astype(np.int64))
    assert a.shape == (NB_CARACTERISTIQUES,)
    assert b[1] > a[1] + 3                      # chi2 (log) du syndrome p=3 : tres superieur pour LSB biaises


def test_preparation_formes():
    frames = [image_synthetique(h=288, w=352, graine=g) for g in (1, 2)]
    cartes, vec = preparer_frames(frames)
    assert cartes.shape == (2, 36, 44, 64) and cartes.dtype == np.int8
    assert (cartes[..., 0] == 0).all() and np.abs(cartes).max() <= 8
    assert vec.shape == (2, NB_VECTEUR) and np.isfinite(vec).all()


def test_modele_A_sortie():
    tf = pytest.importorskip("tensorflow")
    from src.models.modele_A import construire_A
    m = construire_A(NB_VECTEUR, filtres=8)
    det, alpha = m.predict({"cartes": np.zeros((2, 24, 24, 64), np.int8),
                            "vecteur": np.zeros((2, NB_VECTEUR), np.float32)}, verbose=0)
    assert det.shape == (2, 1) and alpha.shape == (2, 1) and ((det >= 0) & (det <= 1)).all()
    det2, _ = m.predict({"cartes": np.zeros((1, 36, 44, 64), np.int8),         # frame entiere acceptee
                         "vecteur": np.zeros((1, NB_VECTEUR), np.float32)}, verbose=0)
    assert det2.shape == (1, 1)
