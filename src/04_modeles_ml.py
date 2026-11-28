# =============================================================================
# ÉTAPE 4 : MODÈLES ML = MODÉLISATION + VALIDATION + ÉVALUATION DES PRÉVISIONS
#           (cours séance 4 ; séance 3, slides 14 et 72 ; guide projet "Modeling" et
#            "Tips" : 1. baseline  2. feature engineering  3. comparer  4. interpréter)
# =============================================================================
# Modèles (outils.py) : Moyenne historique (baseline), Régression linéaire, Ridge,
#                       Random Forest, Combinaison (moyenne des 3 modèles ML)
#
# Méthode, tous les choix sont faits sur la VALIDATION :
#   1. VALIDATION EN WALK-FORWARD (2005 -> 2014, crise de 2008 incluse) : chaque année, ré-entraînement sur
#      tout le passé puis prévision ; on garde le meilleur réglage de chaque modèle.
#   2. DIAGNOSTIC sur/sous-apprentissage : R² train vs R² validation.
#   3. RÉTRÉCISSEMENT : part du signal ML à garder (k entre 0 et 1), estimée sur la
#      validation ; prévision ajustée = moyenne historique + k x (ML - moyenne historique),
#      puis prime prévue < 0 ramenée à 0 (Campbell & Thompson, 2008).
#   4. TEST EN WALK-FORWARD (2015 -> aujourd'hui), mesuré une seule fois.
#   5. ÉVALUATION : RMSE, MAE, R² hors échantillon, % de bons signes, test de Clark-West.
#      (le MAPE n'est PAS utilisé : il divise par le rendement réel, souvent proche de 0,
#       ce qui le fait exploser et le rend sans signification)
# =============================================================================

import os
import numpy as np
import pandas as pd
from outils import (DONNEES, RESULTATS, ACTIFS_RISQUES, MODELES, MODELES_ML, charger,
                    echantillon, construire, previsions_completes, r2_oos, clark_west)

print("=== ÉTAPE 4 : MODÈLES ML ===\n")
X = charger(DONNEES, "features.csv")
y = charger(DONNEES, "cibles.csv") * 100          # prime de risque en %
ech = echantillon(X.index)
train, valid = (ech == "Train").values, (ech == "Validation").values

# 1 + 3 + 4 : toute la chaîne de prévision (fonction commune, aussi utilisée par 07)
res = previsions_completes(X, y)
res["validation"].to_csv(os.path.join(RESULTATS, "04_validation.csv"), index=False)
print("VALIDATION (walk-forward 2005-2014) : R² hors échantillon par réglage, en %")
print(res["validation"].to_string(index=False))

reglages = pd.DataFrame([{"Actif": a, "Modèle": m, "Réglage": str(rg)}
                         for (a, m), rg in res["reglages"].items()])
reglages.to_csv(os.path.join(RESULTATS, "04_reglages.csv"), index=False)
k = pd.Series(res["k"]).unstack()[MODELES]
k.round(3).to_csv(os.path.join(RESULTATS, "04_retrecissement.csv"))
print("\nPART DU SIGNAL GARDÉE k (0 = le ML n'apporte rien, 1 = on garde tout) :")
print(k.round(2))


# 2. DIAGNOSTIC SUR / SOUS-APPRENTISSAGE (séance 4, slides 50-51)
#    R² train : explique-t-il ce qu'il a vu ? R² validation : explique-t-il du nouveau ?
reference = y.expanding().mean().shift(1)
val = res["validation"]
diag = []
for actif in ACTIFS_RISQUES:
    for nom in MODELES_ML:
        m = construire(nom, res["reglages"][(actif, nom)]).fit(X[train], y.loc[train, actif])
        yt = y.loc[train, actif]
        r2_val = val[(val["Actif"] == actif) & (val["Modèle"] == nom)]["R2 validation (%)"].max()
        diag.append({"Actif": actif, "Modèle": nom,
                     "R2 train (%)": r2_oos(yt, m.predict(X[train]), yt.mean()) * 100,
                     "R2 validation (%)": r2_val})
diag = pd.DataFrame(diag)
diag["Écart (points)"] = diag["R2 train (%)"] - diag["R2 validation (%)"]
diag.round(2).to_csv(os.path.join(RESULTATS, "04_diagnostic.csv"), index=False)
print("\nDIAGNOSTIC (R² train vs R² validation, en %) :")
print(diag.round(2).to_string(index=False))
print("Lecture : grand écart = sur-apprentissage ; les deux proches de 0 = signal faible.")


# 5. ÉVALUATION DES PRÉVISIONS SUR LE TEST (séance 4, slides 27-28)
brut, ajuste = res["test_brut"], res["test_ajuste"]
for tab, nom_fichier in [(brut, "04_predictions_test.csv"), (ajuste, "04_predictions_ajustees.csv"),
                         (res["valid_brut"], "04_predictions_validation.csv"),
                         (res["valid_ajuste"], "04_predictions_validation_ajustees.csv")]:
    t = tab.copy()
    t[[c for c in t.columns if c != "Actif"]] /= 100       # retour en décimal
    t.index.name = "Date"
    t.to_csv(os.path.join(RESULTATS, nom_fichier))

scores = []
for actif in ACTIFS_RISQUES:
    p, a = brut[brut["Actif"] == actif], ajuste[ajuste["Actif"] == actif]
    for nom in ["Prévision nulle"] + MODELES:
        e = p["Réel"] - p[nom]
        t, pval = (clark_west(p["Réel"], p["Moyenne historique"], p[nom])
                   if nom not in ["Moyenne historique", "Prévision nulle"] else (np.nan, np.nan))
        scores.append({"Actif": actif, "Modèle": nom,
                       "RMSE (%)": np.sqrt((e ** 2).mean()),
                       "MAE (%)": e.abs().mean(),
                       "R2 oos (%)": r2_oos(p["Réel"], p[nom], p["Moyenne historique"]) * 100,
                       "R2 oos ajusté (%)": (r2_oos(a["Réel"], a[nom], a["Moyenne historique"]) * 100
                                             if nom in MODELES else np.nan),
                       "Bon signe (%)": ((np.sign(p[nom]) == np.sign(p["Réel"])).mean() * 100
                                         if nom != "Prévision nulle" else np.nan),
                       "Clark-West t": t, "Clark-West p": pval})
scores = pd.DataFrame(scores).round(3)
scores.to_csv(os.path.join(RESULTATS, "04_scores_test.csv"), index=False)
mois_test = brut.index.unique()
print(f"\nÉVALUATION DES PRÉVISIONS sur le test ({mois_test.min().date()} -> "
      f"{mois_test.max().date()}, {len(mois_test)} mois)")
for actif in ACTIFS_RISQUES:
    print(f"\n--- {actif} ---")
    print(scores[scores["Actif"] == actif].drop(columns="Actif").to_string(index=False))
print("""
Lecture :
  R2 oos > 0           : mieux que la moyenne historique (prévision brute du modèle)
  R2 oos ajusté        : après rétrécissement et troncature (ce que le portefeuille utilise)
  Bon signe > 50 %     : mieux que pile ou face sur la direction
  Clark-West p < 5 %   : amélioration statistiquement significative
  Prévision nulle      : autre référence naïve (prime de risque = 0)""")
