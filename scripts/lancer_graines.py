"""Lance TOUS les entrainements de comparaison, l'un apres l'autre, avec une seule commande (marche dans
PowerShell, cmd et le terminal de VS Code).  Lancer depuis la racine du projet :
    python scripts/lancer_graines.py
Options : --A 3 (graines de A)  --B 5 (graines de B)  --sans-final (ne refait pas A_seul)  --simuler (affiche sans lancer)
Chaque entrainement ecrit son journal complet dans results/logs/NOM.log ; seul un resume s'affiche ici."""
import argparse
import os
import subprocess
import sys
import time

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resume(chemin):
    garde = []
    try:
        for ligne in open(chemin, encoding="utf-8", errors="replace"):
            if ligne.startswith(("tous", "0.1 ", "0.2 ", "0.4 ", "cont")) or "Estimation du taux" in ligne:
                garde.append("    " + ligne.rstrip())
            if "Traceback" in ligne or "Error" in ligne[:40]:
                garde.append("    !! " + ligne.rstrip())
    except OSError:
        pass
    return "\n".join(garde[-8:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", type=int, default=3)
    ap.add_argument("--B", type=int, default=5)
    ap.add_argument("--sans-final", action="store_true")
    ap.add_argument("--simuler", action="store_true")
    a = ap.parse_args()
    py = sys.executable
    taches = []
    if not a.sans_final:
        taches.append(("A_seul", [py, "scripts/entrainer_A.py", "--sans-vecteur", "--nom", "A_seul"]))
    taches += [(f"A_seul_s{s}", [py, "scripts/entrainer_A.py", "--sans-vecteur", "--graine", str(s), "--nom", f"A_seul_s{s}"]) for s in range(1, a.A + 1)]
    taches += [(f"B_s{s}", [py, "scripts/entrainer_B.py", "--graine", str(s), "--nom", f"B_s{s}"]) for s in range(1, a.B + 1)]
    os.makedirs(os.path.join(RACINE, "results", "logs"), exist_ok=True)
    print(f"{len(taches)} entrainements a lancer.\n")
    debut = time.time()
    for i, (nom, cmd) in enumerate(taches, 1):
        log = os.path.join(RACINE, "results", "logs", f"{nom}.log")
        print(f"[{i}/{len(taches)}] {nom} : {' '.join(cmd[1:])}")
        if a.simuler:
            continue
        t = time.time()
        with open(log, "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, cwd=RACINE, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"    termine en {(time.time() - t) / 60:.1f} min (code {code}) - total ecoule {(time.time() - debut) / 60:.0f} min")
        print(resume(log))
    print("\nTout est termine. Lancez maintenant :  python scripts/evaluer_croise.py   puis   python scripts/resume_resultats.py")


if __name__ == "__main__":
    main()
