"""Mesure ce que peut faire VOTRE machine pour le projet.  Lancer : python benchmark_machine.py
Duree : 1 a 3 minutes. Envoyez-moi tout ce qui s'affiche."""
import os, platform, time
import numpy as np

print("=== Machine ===")
print("Systeme :", platform.platform())
print("Processeur :", platform.processor())
print("Coeurs logiques :", os.cpu_count())
try:
    import psutil
    print(f"RAM : {psutil.virtual_memory().total / 1e9:.1f} Go")
except Exception:
    print("RAM : (installez psutil avec 'pip install psutil' pour l'afficher)")

# ---------------------------------------------------------------- 1. generation des donnees (CPU)
from src.features.dct import fabriquer_paire
h, w = 288, 352                                           # taille CIF
rng = np.random.default_rng(3)
yy, xx = np.mgrid[0:h, 0:w]
img = 120 + 40 * np.sin(xx / 17.0) + 30 * np.cos(yy / 11.0) + 12 * np.sin((xx + yy) / 5.0) + rng.normal(0, 6, (h, w))
img = np.clip(img, 0, 255).astype(np.uint8)
msg = b"x" * 60
fabriquer_paire(img, msg, 0)                              # echauffement
n = 15
t = time.perf_counter()
for i in range(n):
    fabriquer_paire(img, msg, i)
dt = (time.perf_counter() - t) / n
print("\n=== 1. Generation cover/stego (une seule coeur utilise) ===")
print(f"{dt * 1000:.0f} ms par paire de frames CIF")
paires = 14 * 40 * 3                                      # 14 sequences x 40 frames x 3 taux
print(f"Jeu de donnees v1 (environ {paires} paires) : environ {paires * dt / 60:.1f} minutes sur 1 coeur")

# ---------------------------------------------------------------- 2. entrainement d'un petit CNN
print("\n=== 2. Entrainement d'un CNN de steganalyse (taille realiste) ===")
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU visible par TensorFlow :", gpus if gpus else "aucun (Windows natif : normal)")
    from tensorflow.keras import layers, models
    entree = layers.Input((128, 128, 1))
    x = layers.Conv2D(30, 5, padding="same")(entree)
    for f in (32, 32, 64, 64, 128):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        if f in (32, 64):
            x = layers.AveragePooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    sortie = layers.Dense(1, activation="sigmoid")(x)
    modele = models.Model(entree, sortie)
    modele.compile("adam", "binary_crossentropy")
    X = np.random.rand(32, 128, 128, 1).astype("float32")
    Y = np.random.randint(0, 2, (32, 1)).astype("float32")
    modele.train_on_batch(X, Y)                           # echauffement
    t = time.perf_counter()
    pas = 8
    for _ in range(pas):
        modele.train_on_batch(X, Y)
    dt_pas = (time.perf_counter() - t) / pas
    debit = 32 / dt_pas
    print(f"{dt_pas:.2f} s par lot de 32 patchs 128x128 -> {debit:.0f} patchs/seconde")
    for N in (20000, 60000):
        print(f"1 epoch de {N} patchs : environ {N / debit / 60:.1f} minutes ; 20 epochs : {20 * N / debit / 3600:.1f} heures")
except Exception as e:
    print("TensorFlow indisponible ou erreur :", type(e).__name__, e)
print("\nFin du test.")
