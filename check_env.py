"""Verification de l'environnement - Projet SEC 559.  Lancer : python check_env.py"""
import importlib, shutil, subprocess, sys

print("Python :", sys.version.split()[0], "(recommande : 3.10 ou 3.11)")
ok = True
for nom, mod in [("numpy","numpy"),("scipy","scipy"),("pandas","pandas"),("scikit-learn","sklearn"),
                 ("opencv","cv2"),("PyAV","av"),("PyWavelets","pywt"),("scikit-image","skimage"),
                 ("galois","galois"),("reedsolo","reedsolo"),("pycryptodome","Crypto"),
                 ("matplotlib","matplotlib"),("pytest","pytest")]:
    try:
        m = importlib.import_module(mod)
        print(f"OK     {nom:14s}", getattr(m, "__version__", ""))
    except Exception as e:
        ok = False
        print(f"ERREUR {nom:14s}", type(e).__name__, e)

try:
    import tensorflow as tf
    print("OK     tensorflow    ", tf.__version__, "| GPU :", tf.config.list_physical_devices("GPU") or "aucun")
except Exception:
    print("INFO   tensorflow absent en local : facultatif (entrainement sur Colab/Kaggle)")

for exe in ("ffmpeg", "ffprobe", "git"):
    chemin = shutil.which(exe)
    print(("OK     " if chemin else "ERREUR ") + f"{exe:14s}", chemin or "introuvable dans le PATH")
    ok = ok and bool(chemin)

if shutil.which("ffmpeg"):
    sortie = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    print(("OK     " if "libx264" in sortie else "ERREUR ") + "encodeur libx264 present")
    ok = ok and ("libx264" in sortie)

print("\nRESULTAT :", "environnement pret" if ok else "il reste des erreurs a corriger")
