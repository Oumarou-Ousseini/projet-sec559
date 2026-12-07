"""Telecharge en LOCAL les sequences CIF de Xiph.org (collection de derf) dans data/raw.
Lancer depuis la racine du projet :  python scripts/telecharger_covers.py
Environ 500 Mo au total. Le script reprend ou il s'est arrete : relancez-le si la connexion coupe."""
import os
import sys
import urllib.request

SEQUENCES = ["akiyo", "bus", "coastguard", "container", "flower", "foreman", "hall_monitor",
             "husky", "mobile", "mother_daughter", "news", "silent", "tempete", "waterfall"]
BASE = "https://media.xiph.org/video/derf/y4m/{}_cif.y4m"
DOSSIER = os.path.join("data", "raw")
os.makedirs(DOSSIER, exist_ok=True)

echecs = []
for nom in SEQUENCES:
    dest = os.path.join(DOSSIER, f"{nom}_cif.y4m")
    if os.path.exists(dest) and os.path.getsize(dest) > 5e6:
        print(f"{nom:16s} deja present ({os.path.getsize(dest) / 1e6:.0f} Mo)")
        continue
    url = BASE.format(nom)
    tmp = dest + ".part"
    try:
        print(f"{nom:16s} telechargement...", end=" ", flush=True)
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            while True:
                bloc = r.read(1 << 20)
                if not bloc:
                    break
                f.write(bloc)
        if os.path.getsize(tmp) < 5e6:
            raise IOError("fichier trop petit (adresse incorrecte ?)")
        os.replace(tmp, dest)
        print(f"OK ({os.path.getsize(dest) / 1e6:.0f} Mo)")
    except Exception as e:
        echecs.append(nom)
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"ECHEC ({type(e).__name__}: {e})")

print("\nTermine. Echecs :", echecs if echecs else "aucun")
if echecs:
    print("Ouvrez https://media.xiph.org/video/derf/ , copiez l'adresse du lien CIF de la sequence "
          "en echec et envoyez-la moi.")
sys.exit(1 if echecs else 0)
