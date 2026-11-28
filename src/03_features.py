# =============================================================================
# ÉTAPE 3 : FEATURE ENGINEERING + DÉCOUPAGE (cours séance 3, slides 52-53 et 72-73 ;
#           guide du prof, "Feature Engineering")
# =============================================================================
# Problème de régression supervisée, MENSUEL :
#   CIBLE   y : PRIME DE RISQUE de chaque actif pendant le mois t
#               = rendement de l'actif - rendement du cash (convention de la littérature :
#               on prévoit ce que l'actif rapporte EN PLUS d'un placement sans risque)
#   ENTRÉES X : informations connues à la FIN du mois t-1
#
# 19 variables candidates, celles de la littérature de référence (Welch & Goyal, 2008 ;
# Campbell & Thompson, 2008), chacune avec une intuition économique :
#   Par actif (SP500, Obligations, Or) :
#     mom1, mom3, mom12 : rendement des 1, 3 et 12 derniers mois (tendance / momentum)
#     vol12             : volatilité des 12 derniers mois (risque récent)
#   Marché :
#     Rdt_dividendes : dividendes / prix (actions chères -> rendements futurs plus faibles)
#     Rdt_benefices  : bénéfices / prix (même idée, inverse du PER)
#     Pente          : taux 10 ans - taux 3 mois (cycle : pente forte = prime de terme élevée)
#     Spread_credit  : obligations Baa - Aaa (aversion au risque, risque de récession)
#     Inflation      : sur 12 mois, publiée avec un mois de retard
#     Taux_reel      : taux 10 ans - inflation (moteur classique de l'or)
#     Vol_realisee   : volatilité du S&P dans le mois (stress du marché, ~ VIX avant 1990)
#
# Deux contrôles, décidés sur le TRAIN seulement (aucun regard sur le futur) :
#   1. STATIONNARITÉ (ADF + KPSS) : une variable non stationnaire est remplacée par son
#      écart à sa moyenne des 12 derniers mois (évite les fausses relations).
#   2. DOUBLONS : si deux variables sont corrélées à plus de 0,8, on garde la première
#      (évite des coefficients instables, multicolinéarité).
# =============================================================================

import os
import warnings
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from outils import DONNEES, RESULTATS, ACTIFS_RISQUES, FIN_TRAIN, charger, echantillon

warnings.filterwarnings("ignore")
print("=== ÉTAPE 3 : VARIABLES ET DÉCOUPAGE ===\n")
r = charger(DONNEES, "rendements_mensuels.csv")
macro = charger(DONNEES, "macro_mensuelles.csv")


def rendement_cumule(serie, n):
    """Rendement sur les n derniers mois : (1+r1) x ... x (1+rn) - 1"""
    return (1 + serie).rolling(n).apply(lambda x: x.prod(), raw=True) - 1


# 1. Les 19 variables candidates, calculées à la fin de chaque mois (passé seulement)
f = pd.DataFrame(index=r.index)
for actif in ACTIFS_RISQUES:
    f[f"{actif}_mom1"] = r[actif]
    f[f"{actif}_mom3"] = rendement_cumule(r[actif], 3)
    f[f"{actif}_mom12"] = rendement_cumule(r[actif], 12)
    f[f"{actif}_vol12"] = r[actif].rolling(12).std()
f["Rdt_dividendes"] = macro["Rdt_dividendes"]
f["Rdt_benefices"] = macro["Rdt_benefices"]
f["Pente"] = macro["Taux10"] - macro["TauxCash"]
f["Spread_credit"] = macro["Spread_credit"]
f["Inflation"] = macro["Inflation"]
f["Taux_reel"] = macro["Taux10"] - macro["Inflation"]
f["Vol_realisee"] = macro["Vol_realisee"]
f = f.dropna()


# 2. STATIONNARITÉ : tests sur le Train, transformation si besoin
decisions = []
train_f = f.loc[:FIN_TRAIN]
for v in list(f.columns):
    p_adf = adfuller(train_f[v], autolag="AIC")[1]
    p_kpss = kpss(train_f[v], regression="c", nlags="auto")[1]
    stationnaire = p_adf < 0.05 and p_kpss > 0.05
    if not stationnaire:
        f[v] = f[v] - f[v].rolling(12).mean()          # écart à la moyenne des 12 derniers mois
    decisions.append({"Variable": v, "ADF p": round(p_adf, 3), "KPSS p": round(p_kpss, 3),
                      "Stationnaire": "oui" if stationnaire else "non",
                      "Utilisée sous forme": "niveau" if stationnaire else "écart à sa moyenne 12 mois"})
f = f.dropna()


# 3. DOUBLONS : corrélation > 0,8 sur le Train -> on retire la seconde variable.
#    Ordre de priorité : d'abord les variables économiques de la littérature,
#    puis les variables calculées sur les prix.
corr = f.loc[:FIN_TRAIN].corr()
ECONOMIQUES = ["Rdt_dividendes", "Rdt_benefices", "Pente", "Spread_credit", "Inflation",
               "Taux_reel", "Vol_realisee"]
ordre = ECONOMIQUES + [v for v in f.columns if v not in ECONOMIQUES]
gardees = []
for v in ordre:
    doublon = [g for g in gardees if abs(corr.loc[v, g]) > 0.8]
    if doublon:
        print(f"  {v} retirée : corrélée à {corr.loc[v, doublon[0]]:+.2f} avec {doublon[0]}")
    else:
        gardees.append(v)
decisions = pd.DataFrame(decisions).set_index("Variable")
decisions["Gardée"] = ["oui" if v in gardees else "non (doublon)" for v in decisions.index]
decisions.to_csv(os.path.join(RESULTATS, "03_selection_variables.csv"))
print("\nDécisions sur les variables (tests sur le Train) :")
print(decisions.to_string())
f = f[[v for v in f.columns if v in gardees]]


# 4. Cible et décalage d'un mois : la ligne t contient ce qu'on savait fin t-1
#    (règle "aucune information du futur", cours séance 3, slides 53 et 55)
prime = r[ACTIFS_RISQUES].sub(r["Cash"], axis=0)
X = f.shift(1)
y = prime
ok = X.notna().all(axis=1) & y.notna().all(axis=1)
X, y = X[ok].loc["1981-01-01":], y[ok].loc["1981-01-01":]

# Contrôle anti-fuite : chaque ligne de X doit être égale à la ligne PRÉCÉDENTE de f
position = f.index.get_indexer(X.index)
assert (X.values == f.iloc[position - 1].values).all(), "Fuite de données !"

X.to_csv(os.path.join(DONNEES, "features.csv"))
y.to_csv(os.path.join(DONNEES, "cibles.csv"))
# Variables du tout dernier mois (non décalées) : servent au déploiement (étape 6)
f.iloc[[-1]].to_csv(os.path.join(DONNEES, "features_dernier_mois.csv"))

# 5. Découpage Train / Validation / Test
ech = echantillon(X.index)
print(f"\n{X.shape[1]} variables retenues, {len(X)} mois au total")
print("Découpage dans le temps :")
for nom in ["Train", "Validation", "Test"]:
    d = X.index[ech == nom]
    print(f"  {nom:<11}: {len(d):4d} mois  ({d[0].date()} -> {d[-1].date()})")
