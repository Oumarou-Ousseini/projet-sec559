"""Rassemble results/*_resultats.csv : moyenne et ecart-type sur plusieurs graines, pret pour l'article.
Convention : les executions d'une meme configuration s'appellent  NOM_s1, NOM_s2, ...  (--nom NOM_s1 --graine 1).
Lancer : python scripts/resume_resultats.py"""
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

groupes = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(os.path.join("results", "*_resultats.csv"))):
    nom = os.path.basename(f)[:-len("_resultats.csv")]
    base = re.sub(r"_s\d+$", "", nom)
    for r in csv.DictReader(open(f, encoding="utf-8")):
        groupes[base][r["taux"]].append((float(r["auc"]), float(r["pe"]), nom))
print("configuration            | taux | AUC (moyenne +- ecart-type) | P_E (moyenne +- ecart-type) | executions")
for base, d in groupes.items():
    for taux in ("0.1", "0.2", "0.4", "cont", "tous"):
        if taux in d:
            auc = np.array([x[0] for x in d[taux]]); pe = np.array([x[1] for x in d[taux]])
            sd = lambda v: f"{v.std(ddof=1):.3f}" if len(v) > 1 else "  -  "
            print(f"{base:24s} | {taux:4s} | {auc.mean():.3f} +- {sd(auc)}            | {pe.mean():.3f} +- {sd(pe)}            | {len(auc)}")
    print("-" * 110)
