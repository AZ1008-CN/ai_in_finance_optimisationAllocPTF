# =============================================================================
# MAIN.PY : exécute tout le projet en une seule fois (point d'entrée du dépôt)
# =============================================================================
# Depuis la racine du dépôt :  python main.py   (ou bouton "Run" de VS Code)
# Les 9 étapes de src/ s'enchaînent dans l'ordre, puis les tests automatiques (tests/)
# vérifient les résultats. Si une étape plante, on s'arrête et l'erreur s'affiche.
#
# Sans internet (ou pour aller plus vite après le 1er lancement) :
# mettre TELECHARGER = False dans src/outils.py.
# =============================================================================

import os
import sys
import time
import subprocess

ETAPES = [
    ("src/01_donnees.py",        "Données : collecte + prétraitement"),
    ("src/02_exploration.py",    "Exploration + diagnostics économétriques"),
    ("src/03_features.py",       "Variables (stationnarité, doublons) + découpage"),
    ("src/04_modeles_ml.py",     "Modèles + validation + walk-forward + tests de prévision"),
    ("src/05_optimisation.py",   "Portefeuilles + backtest + frontière efficiente"),
    ("src/06_interpretation.py", "Interprétation + déploiement + suivi"),
    ("src/07_robustesse.py",     "Robustesse des conclusions"),
    ("src/08_visuels_powerpoint.py", "Tableaux et visuels pour le PowerPoint"),
    ("src/09_previsions_portefeuilles.py", "Prévisions des portefeuilles mois par mois"),
    ("tests/test_projet.py",             "Tests automatiques (formules, contraintes, fuite, reproductibilité)"),
]

DOSSIER = os.path.dirname(os.path.abspath(__file__))

# 0. Bibliothèques : celles qui manquent sont installées automatiquement (une seule fois)
import importlib.util
BIBLIOTHEQUES = {"yfinance": "yfinance", "pandas": "pandas", "numpy": "numpy", "scipy": "scipy",
                 "sklearn": "scikit-learn", "statsmodels": "statsmodels",
                 "matplotlib": "matplotlib", "seaborn": "seaborn", "requests": "requests",
                 "xlrd": "xlrd", "openpyxl": "openpyxl"}      # xlrd / openpyxl : fichiers Excel
manquantes = [paquet for module, paquet in BIBLIOTHEQUES.items()
              if importlib.util.find_spec(module) is None]
if manquantes:
    print("Installation des bibliothèques manquantes :", ", ".join(manquantes), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", *manquantes], check=True)

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",   # accents, affichage immédiat
           PYTHONWARNINGS="ignore")                  # masque les avertissements techniques
debut = time.time()

# Tout ce qui s'affiche est aussi enregistré dans journal_execution.txt (utile pour vérifier)
journal = open(os.path.join(DOSSIER, "journal_execution.txt"), "w", encoding="utf-8")


def afficher(texte):
    print(texte, flush=True)
    journal.write(texte + "\n")
    journal.flush()


for i, (script, titre) in enumerate(ETAPES, 1):
    afficher("\n" + "=" * 78)
    afficher(f"[{i}/{len(ETAPES)}] {script} - {titre}")
    afficher("=" * 78)
    t = time.time()
    processus = subprocess.Popen([sys.executable, os.path.join(DOSSIER, script)], cwd=DOSSIER,
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
    for ligne in processus.stdout:
        afficher(ligne.rstrip())
    code = processus.wait()
    if code != 0:
        afficher(f"\n>>> ARRÊT : {script} a rencontré une erreur (voir le message ci-dessus).")
        journal.close()
        sys.exit(code)
    afficher(f"--- {script} terminé en {time.time() - t:.0f} s")

afficher("\n" + "=" * 78)
afficher(f"PROJET TERMINÉ en {time.time() - debut:.0f} s")
print("  Tableaux   : dossier outputs/tables/")
print("  Graphiques : dossier outputs/figures/")
print("  Synthèse   : ouvrir selected_approach/approche_retenue.ipynb")
print("=" * 78)
