"""Format de message du projet (decision D7).

Structure en octets :  [MAGIC 2 o][LONGUEUR 2 o][CHARGE n o][CRC-32 4 o]
- MAGIC : marqueur fixe 0xA5C3, permet de reconnaitre un message valide
- LONGUEUR : nombre d'octets de la charge (0 a 65535)
- CRC-32 : controle d'integrite sur MAGIC + LONGUEUR + CHARGE
"""
import struct
import zlib

import numpy as np

MAGIC = 0xA5C3
TAILLE_ENTETE_BITS = 32          # MAGIC + LONGUEUR
TAILLE_CRC_BITS = 32


def octets_vers_bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def bits_vers_octets(bits) -> bytes:
    bits = np.asarray(bits, dtype=np.uint8)
    reste = (-len(bits)) % 8
    if reste:
        bits = np.concatenate([bits, np.zeros(reste, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


def construire_message(charge: bytes) -> np.ndarray:
    """Retourne le message complet sous forme de bits (tableau de 0/1)."""
    if len(charge) > 0xFFFF:
        raise ValueError("charge trop longue (65535 octets maximum)")
    entete = struct.pack(">HH", MAGIC, len(charge))
    crc = zlib.crc32(entete + charge) & 0xFFFFFFFF
    return octets_vers_bits(entete + charge + struct.pack(">I", crc))


def longueur_totale_bits(longueur_charge: int) -> int:
    return TAILLE_ENTETE_BITS + 8 * longueur_charge + TAILLE_CRC_BITS


def lire_entete(bits_entete):
    """A partir des 32 premiers bits : retourne la longueur de la charge, ou None si le marqueur est faux."""
    magic, longueur = struct.unpack(">HH", bits_vers_octets(bits_entete[:TAILLE_ENTETE_BITS]))
    return longueur if magic == MAGIC else None


def analyser_message(bits):
    """Retourne (ok, charge). ok est True seulement si marqueur ET CRC sont corrects."""
    b = bits_vers_octets(bits)
    if len(b) < 8:
        return False, b""
    magic, longueur = struct.unpack(">HH", b[:4])
    if magic != MAGIC or len(b) < 8 + longueur:
        return False, b""
    (crc_lu,) = struct.unpack(">I", b[4 + longueur:8 + longueur])
    if zlib.crc32(b[:4 + longueur]) & 0xFFFFFFFF != crc_lu:
        return False, b""
    return True, b[4:4 + longueur]
