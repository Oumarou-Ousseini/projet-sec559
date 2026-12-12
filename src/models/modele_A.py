"""Algorithme A : CNN sur les cartes DCT (domaine frequentiel) + branche 'codes correcteurs'.

Entrees : cartes DCT (H/8, W/8, 64) -- un canal par frequence -- et un vecteur de caracteristiques
(histogrammes + syndromes de Hamming). Sorties : detection (stego ou non) et estimation du taux d'insertion.
Reseau pleinement convolutif + moyenne globale : il accepte des recoupes pour l'entrainement et des
frames entieres pour l'evaluation."""
import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="sec559")
class Indicateurs(layers.Layer):
    """Donne au reseau un acces DIRECT au comptage des petites valeurs (celles que l'insertion modifie) :
    pour chaque frequence : valeur/8, indicateurs |v|=1, |v|=2, |v|>=3 et parite impaire (LSB = 1)."""

    def call(self, x):
        x = tf.cast(x, tf.float32)
        a = tf.abs(x)
        f = lambda c: tf.cast(c, tf.float32)
        return tf.concat([x / 8.0, f(tf.equal(a, 1.0)), f(tf.equal(a, 2.0)), f(a >= 3.0),
                          f(tf.equal(tf.math.floormod(a, 2.0), 1.0))], axis=-1)

    def compute_output_shape(self, forme):
        return (*forme[:-1], forme[-1] * 5)


@tf.keras.utils.register_keras_serializable(package="sec559")
def perte_alpha(y_vrai, y_pred):
    """Erreur absolue du taux d'insertion, calculee UNIQUEMENT sur les stego (cible < 0 = cover, ignore)."""
    masque = tf.cast(y_vrai >= 0, tf.float32)
    return tf.reduce_sum(masque * tf.abs(y_vrai - y_pred)) / (tf.reduce_sum(masque) + 1e-6)


def _bloc(x, f):
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def construire_A(nb_vecteur: int, filtres: int = 48, avec_vecteur: bool = True, indicateurs: bool = True):
    cartes = layers.Input((None, None, 64), name="cartes")
    vecteur = layers.Input((nb_vecteur,), name="vecteur")
    if indicateurs:
        x = Indicateurs()(cartes)
    else:
        x = layers.Rescaling(1.0 / 8)(cartes)      # convertit les int8 en flottants et met a l'echelle
    x = layers.Conv2D(filtres, 1, padding="same")(x)            # melange des 64 frequences
    for f in (filtres, filtres, 2 * filtres):
        x = _bloc(x, f)
    x = layers.AveragePooling2D(2, padding="same")(x)
    x = _bloc(x, 2 * filtres)
    x = layers.GlobalAveragePooling2D()(x)
    if avec_vecteur:
        v = layers.Dense(32, activation="relu")(vecteur)
        z = layers.Concatenate()([x, v])
    else:
        z = x
    z = layers.Dropout(0.3)(z)
    z = layers.Dense(64, activation="relu")(z)
    detection = layers.Dense(1, activation="sigmoid", name="detection")(z)
    alpha = layers.Dense(1, name="alpha")(z)
    modele = models.Model([cartes, vecteur], [detection, alpha])
    modele.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss={"detection": "binary_crossentropy", "alpha": perte_alpha},
                   loss_weights={"detection": 1.0, "alpha": 10.0})
    return modele
