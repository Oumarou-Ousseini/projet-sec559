import numpy as np
import pytest

from src.stego.embed import capacite_bits, extraire_message, inserer_message
from src.stego.message import analyser_message, construire_message


def faux_coefficients(n=30000, graine=7):
    """Coefficients AC factices : beaucoup de zeros, quelques valeurs +-1, +-2..."""
    rng = np.random.default_rng(graine)
    return (rng.laplace(0, 1.2, n)).round().astype(np.int64)


def test_format_aller_retour():
    ok, charge = analyser_message(construire_message("Salut SEC559".encode()))
    assert ok and charge == "Salut SEC559".encode()


def test_format_detecte_un_bit_corrompu():
    bits = construire_message(b"abcdef")
    bits[40] ^= 1
    ok, _ = analyser_message(bits)
    assert not ok


@pytest.mark.parametrize("p", [2, 3, 4, 5])
def test_aller_retour_avec_cle(p):
    c = faux_coefficients()
    msg = "Message secret : projet SEC 559".encode()
    stego, modifs = inserer_message(c, msg, cle=1234, p=p)
    ok, lu = extraire_message(stego, cle=1234, p=p)
    assert ok and lu == msg


def test_mauvaise_cle_echoue():
    c = faux_coefficients()
    stego, _ = inserer_message(c, b"secret", cle=1234)
    ok, _ = extraire_message(stego, cle=4321)
    assert not ok


def test_cover_sans_message_echoue():
    ok, _ = extraire_message(faux_coefficients(), cle=1234)
    assert not ok


def test_modifications_limitees_et_zero_preserves():
    c = faux_coefficients()
    msg = b"x" * 200
    stego, modifs = inserer_message(c, msg, cle=99, p=3)
    diff = stego != c
    assert int(diff.sum()) == modifs
    assert np.abs(stego - c).max() == 1                   # chaque modification vaut exactement +-1
    assert ((c != 0) == (stego != 0)).all()               # aucun coefficient non nul ne devient nul
    n_groupes = -(-(len(construire_message(msg))) // 3)
    assert modifs <= n_groupes                            # au plus une modification par groupe


def test_capacite_insuffisante():
    petit = faux_coefficients(n=300)
    with pytest.raises(ValueError):
        inserer_message(petit, b"y" * 500, cle=1)
    assert capacite_bits(petit, 3) > 0


def test_mode_portable_aller_retour_et_permutation_valide():
    from src.stego.embed import permutation_portable
    perm = permutation_portable(500, 2026)
    assert sorted(perm.tolist()) == list(range(500))
    assert (permutation_portable(500, 2026) == perm).all() and (permutation_portable(500, 2027) != perm).any()
    c = faux_coefficients()
    stego, _ = inserer_message(c, "portable".encode(), cle=7, p=4, portable=True)
    assert extraire_message(stego, 7, 4, portable=True) == (True, "portable".encode())
    assert not extraire_message(stego, 7, 4, portable=False)[0]            # l'autre melange ne retrouve rien
