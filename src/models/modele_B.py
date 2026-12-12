"""Algorithme B : caracteristiques en ONDELETTES de T frames consecutives -> reseau avec composante TEMPORELLE (GRU).
Chaque frame est d'abord encodee par un petit reseau dense partage ; un GRU lit la sequence des T encodages ;
deux sorties : detection (stego ou non) et estimation du taux d'insertion."""
import tensorflow as tf
from tensorflow.keras import layers, models

from src.models.modele_A import perte_alpha


def construire_B(nf: int, T: int, unites: int = 64, temps: bool = True):
    entree = layers.Input((T, nf), name="sequence")
    h = layers.Dense(unites, activation="relu")(entree)           # appliquee a chaque frame
    h = layers.Dropout(0.3)(h)
    h = layers.Dense(unites // 2, activation="relu")(h)
    z = layers.GRU(32)(h) if temps else layers.GlobalAveragePooling1D()(h)
    z = layers.Dense(32, activation="relu")(z)
    detection = layers.Dense(1, activation="sigmoid", name="detection")(z)
    alpha = layers.Dense(1, name="alpha")(z)
    modele = models.Model(entree, [detection, alpha])
    modele.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss={"detection": "binary_crossentropy", "alpha": perte_alpha},
                   loss_weights={"detection": 1.0, "alpha": 10.0})
    return modele
