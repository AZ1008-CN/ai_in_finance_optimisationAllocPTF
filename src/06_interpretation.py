# =============================================================================
# ÉTAPE 6 : INTERPRÉTATION + DÉPLOIEMENT + SUIVI
#   (guide projet "Interpretation : SHAP, LIME, feature importance" ; séance 6 slide 45 ;
#    séance 3 slides 12-13 et 23-27)
# =============================================================================
# PARTIE A - INTERPRÉTATION
#   1. Régression linéaire et Ridge : dans quel SENS joue chaque variable ? (coefficients)
#   2. Random Forest : quelles variables comptent ? IMPORTANCE PAR PERMUTATION, mesurée
#      sur la validation (on mélange une variable : si l'erreur augmente, elle comptait).
#      Plus fiable que l'importance par défaut des arbres, biaisée vers les variables continues.
#   3. Rendement ESTIMÉ vs RÉEL de chaque actif sur le test
# PARTIE B - DÉPLOIEMENT : modèles entraînés sur toutes les données -> allocation de la
#   mois prochain (illustration du modèle, pas un conseil d'investissement)
# PARTIE C - SUIVI : dérive des données (data drift), % de bons signes dans le temps
# =============================================================================

import os
import ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from outils import (DONNEES, RESULTATS, FIGURES, ACTIFS, ACTIFS_RISQUES, MODELES, MODELES_ML,
                    VOL_CIBLES, FIN_TRAIN, construire, charger, echantillon, optimiser, covariance)

print("=== ÉTAPE 6 : INTERPRÉTATION, DÉPLOIEMENT ET SUIVI ===\n")
X = charger(DONNEES, "features.csv")
y = charger(DONNEES, "cibles.csv") * 100
pred = charger(RESULTATS, "04_predictions_test.csv")
ech = echantillon(X.index)
train, valid, tv = (ech == "Train").values, (ech == "Validation").values, (ech != "Test").values

rg = pd.read_csv(os.path.join(RESULTATS, "04_reglages.csv"))
reglage = {(a, m): ast.literal_eval(s) for a, m, s in rg[["Actif", "Modèle", "Réglage"]].values}
k = charger(RESULTATS, "04_retrecissement.csv")

# #############################################################################
# PARTIE A : INTERPRÉTATION
# #############################################################################
coef_lin, coef_ridge, importances = {}, {}, {}
for actif in ACTIFS_RISQUES:
    # Coefficients sur Train + Validation, variables standardisées :
    # effet (en % de prime mensuelle) d'une hausse d'UN écart-type de la variable
    for nom, dico in [("Régression linéaire", coef_lin), ("Ridge", coef_ridge)]:
        m = construire(nom, reglage[(actif, nom)]).fit(X[tv], y.loc[tv, actif])
        dico[actif] = pd.Series(m[-1].coef_, index=X.columns)
    # Importance par permutation : entraîné sur Train, mesuré sur Validation
    rf = construire("Random Forest", reglage[(actif, "Random Forest")]).fit(X[train], y.loc[train, actif])
    pi = permutation_importance(rf, X[valid], y.loc[valid, actif], n_repeats=20,
                                random_state=42, scoring="neg_mean_squared_error")
    importances[actif] = pd.Series(pi.importances_mean, index=X.columns)

coef_lin, coef_ridge = pd.DataFrame(coef_lin), pd.DataFrame(coef_ridge)
importances = pd.DataFrame(importances)
pd.concat({"Régression linéaire": coef_lin, "Ridge": coef_ridge}, axis=1).round(4).to_csv(
    os.path.join(RESULTATS, "06_coefficients.csv"))
importances.to_csv(os.path.join(RESULTATS, "06_importance_permutation_rf.csv"))
for actif in ACTIFS_RISQUES:
    print(f"--- {actif} : 5 variables les plus utiles (Random Forest, permutation sur la validation) ---")
    print(importances[actif].sort_values(ascending=False).head(5).to_string(), "\n")
print("Lecture : importance <= 0 = mélanger la variable ne dégrade pas la prévision -> inutile.\n")

# 06a : importance par permutation
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, actif in zip(axes, ACTIFS_RISQUES):
    s = importances[actif].sort_values()
    ax.barh(s.index, s.values, color=["tab:grey" if v <= 0 else "tab:blue" for v in s])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"{actif} : importance par permutation (RF)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "06a_importance_permutation_rf.png"), dpi=150)

# 06b : coefficients, régression linéaire vs Ridge (la pénalité les rapproche de 0)
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, actif in zip(axes, ACTIFS_RISQUES):
    ordre = coef_lin[actif].sort_values().index
    pos = np.arange(len(ordre))
    ax.barh(pos - 0.2, coef_lin.loc[ordre, actif], height=0.4, label="Régression linéaire")
    ax.barh(pos + 0.2, coef_ridge.loc[ordre, actif], height=0.4, label="Ridge")
    ax.set_yticks(pos)
    ax.set_yticklabels(ordre)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"{actif} : coefficients (variables standardisées)")
axes[0].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "06b_coefficients.png"), dpi=150)

# 06c : RENDEMENT ESTIMÉ vs RÉEL de chaque actif (test)
#   Ligne 1 : valeur de 1 $ placé dans la prime de risque prévue vs réelle
#   Ligne 2 : chaque mois, prévision vs réel (zoom sur la zone des prévisions)
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for j, actif in enumerate(ACTIFS_RISQUES):
    p = pred[pred["Actif"] == actif]
    ax = axes[0, j]
    ax.plot(p.index, (1 + p["Réel"]).cumprod(), color="black", linewidth=2, label="Réel")
    for nom in MODELES:
        ax.plot(p.index, (1 + p[nom]).cumprod(), "--", label=f"Estimé : {nom}")
    ax.set_title(f"{actif} : prime de risque cumulée, estimé vs réel")
    ax.grid(alpha=0.3)
    ax = axes[1, j]
    for nom in ["Ridge", "Random Forest", "Combinaison"]:
        ax.scatter(p[nom] * 100, p["Réel"] * 100, s=8, alpha=0.5, label=nom)
    lim = max(p[MODELES_ML].abs().quantile(0.99).max() * 100 * 1.3, 0.2)
    ax.set_xlim(-lim, lim)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Prime estimée (% mensuel)")
    ax.set_ylabel("Prime réelle (% mensuel)")
    ax.set_title(f"{actif} : chaque mois (nuage vertical = peu de pouvoir prédictif)")
    ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8)
axes[1, 0].legend(fontsize=8)
plt.suptitle("Actifs : prime de risque estimée vs réelle sur le test (walk-forward)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "06c_actifs_estime_vs_reel.png"), dpi=150)
plt.close("all")


# #############################################################################
# PARTIE B : DÉPLOIEMENT
# #############################################################################
r = charger(DONNEES, "rendements_mensuels.csv")[ACTIFS]
macro = charger(DONNEES, "macro_mensuelles.csv")
dernieres = charger(DONNEES, "features_dernier_mois.csv")[X.columns]
methode = pd.read_csv(os.path.join(RESULTATS, "05_choix_covariance.csv")).groupby(
    "Méthode")["Écart à la cible (points)"].mean().idxmin()

primes = pd.DataFrame(index=MODELES, columns=ACTIFS_RISQUES, dtype=float)
for actif in ACTIFS_RISQUES:
    ref = y[actif].mean()
    brut = {nom: construire(nom, reglage[(actif, nom)]).fit(X, y[actif]).predict(dernieres)[0]
            for nom in MODELES_ML}
    brut["Combinaison"] = np.mean(list(brut.values()))
    primes.loc["Moyenne historique", actif] = ref
    for nom, v in brut.items():
        primes.loc[nom, actif] = ref + k.loc[actif, nom] * (v - ref)
primes = primes.clip(lower=0) / 100

cash = r["Cash"].iloc[-1]
cov = covariance(r, methode)
allocation = {}
for nom in MODELES:
    for vol in VOL_CIBLES:
        w, repli = optimiser(np.append(primes.loc[nom].values + cash, cash), cov, vol, cout=0)
        allocation[f"{nom} - vol {vol:.0%}" + (" (repli)" if repli else "")] = w
allocation = (pd.DataFrame(allocation, index=ACTIFS).T * 100).round(1)
allocation.to_csv(os.path.join(RESULTATS, "06_allocation_mois_prochain.csv"))
print("Primes de risque prévues pour le mois suivant (% mensuel, ajustées) :")
print((primes * 100).round(3))
print(f"\nDonnées jusqu'au {dernieres.index[-1].date()}. Allocation proposée (%) :")
print(allocation)
print("(Illustration du modèle, pas un conseil d'investissement.)\n")


# #############################################################################
# PARTIE C : SUIVI
# #############################################################################
# 1. Dérive des données : moyenne des 12 derniers mois vs Train, en écarts-types
variables = ["Taux10", "Spread_credit", "Inflation", "Rdt_dividendes", "Rdt_benefices", "Vol_realisee"]
ref = macro.loc[:FIN_TRAIN, variables]
recent = macro[variables].iloc[-12:]
derive = pd.DataFrame({"Moyenne Train": ref.mean(), "Moyenne 12 derniers mois": recent.mean(),
                       "Écart (en écarts-types)": (recent.mean() - ref.mean()) / ref.std()})
derive["Alerte"] = np.where(derive["Écart (en écarts-types)"].abs() > 2, "OUI", "non")
derive.round(2).to_csv(os.path.join(RESULTATS, "06_derive_donnees.csv"))
print("Dérive des données (data drift) :")
print(derive.round(2))

# 2. % de bons signes sur 24 mois glissants
fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
for ax, actif in zip(axes, ACTIFS_RISQUES):
    p = pred[pred["Actif"] == actif]
    for nom in ["Ridge", "Random Forest", "Combinaison"]:
        bon = (np.sign(p[nom]) == np.sign(p["Réel"])).astype(float).rolling(24).mean() * 100
        ax.plot(bon.index, bon, label=nom)
    ax.axhline(50, color="black", linestyle="--", label="50 % = hasard")
    ax.set_title(f"{actif} : % de bons signes sur 24 mois")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "06d_suivi.png"), dpi=150)
plt.close("all")

print("\nRègles de suivi proposées :")
print("  - une variable en alerte de dérive       -> ré-entraîner le modèle")
print("  - volatilité réalisée > cible + 2 points -> réduire le risque (figure 05e)")
print("  - bons signes < 50 % pendant 24 mois     -> revenir à la moyenne historique")
