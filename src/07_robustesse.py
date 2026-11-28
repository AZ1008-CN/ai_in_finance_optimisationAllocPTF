# =============================================================================
# ÉTAPE 7 : ROBUSTESSE (les conclusions tiennent-elles si on change les hypothèses ?)
# =============================================================================
# Un résultat sérieux ne doit pas dépendre d'un seul choix arbitraire. On refait le
# portefeuille équilibré (vol cible 8 %) en changeant UNE hypothèse à la fois :
#   1. Coûts de transaction : 0 %, 0,05 %, 0,10 %, 0,20 %, 0,50 %
#   2. Sous-périodes du test : 2015-2019 (marché calme), 2020-2021 (Covid),
#      2022 (inflation, hausse des taux), 2023+
#   3. Mandat : bornes du groupe vs simple interdiction de la vente à découvert
#   4. Méthode de covariance : échantillon 5 ans, EWMA, Ledoit-Wolf
#   5. Autre découpage : Train -> 1999, Validation 2000-2009, Test 2010 -> aujourd'hui
# Lecture : si le classement des stratégies reste le même, la conclusion est robuste.
# =============================================================================

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from outils import (DONNEES, RESULTATS, FIGURES, ACTIFS, ACTIFS_RISQUES, MODELES, BORNES_LARGES,
                    METHODES_COV, VOL_GRAPHIQUE as VOL, charger, backtest, sharpe, statistiques,
                    strategie_markowitz, strategie_fixe, strategie_variance_minimale,
                    previsions_completes)

print("=== ÉTAPE 7 : ROBUSTESSE (vol cible 8 %) ===\n")
r = charger(DONNEES, "rendements_mensuels.csv")[ACTIFS]
pred = charger(RESULTATS, "04_predictions_ajustees.csv")
mois_test = pred.index.unique().sort_values()
methode = pd.read_csv(os.path.join(RESULTATS, "05_choix_covariance.csv")).groupby(
    "Méthode")["Écart à la cible (points)"].mean().idxmin()
primes = {n: pred.pivot_table(index=pred.index, columns="Actif", values=n)[ACTIFS_RISQUES]
          for n in MODELES}
cash = r.loc[mois_test, "Cash"]


def sharpes(dates, primes_modeles, methode_cov=methode, bornes=None, cout=0.001):
    """Sharpe de chaque stratégie (modèles + 2 références) sur les dates données."""
    kw = {} if bornes is None else {"bornes": bornes}
    rend = {}
    for nom in MODELES:
        rend[nom] = backtest(r, dates, strategie_markowitz(r, primes_modeles[nom], VOL, methode_cov,
                                                           cout=cout, **kw), cout)[0]["Réel"]
    rend["Équipondéré"] = backtest(r, dates, strategie_fixe([0.25] * 4), cout)[0]["Réel"]
    rend["Variance minimale"] = backtest(r, dates, strategie_variance_minimale(r, methode_cov, **kw),
                                         cout)[0]["Réel"]
    return pd.DataFrame(rend)


resultats = {}

# 1. Coûts de transaction
couts = {}
for c in [0.0, 0.0005, 0.001, 0.002, 0.005]:
    couts[f"{c:.2%}"] = sharpe(sharpes(mois_test, primes, cout=c), cash)
couts = pd.DataFrame(couts)
resultats["1. Coûts"] = couts
print("1. SHARPE selon les coûts de transaction :")
print(couts.round(3), "\n")

# 2. Sous-périodes (rendements de l'étape 5, vol cible 8 %)
strat = pd.read_csv(os.path.join(RESULTATS, "05_rendements_strategies.csv"), parse_dates=["Date"])
strat = strat[strat["Vol cible"] == VOL].set_index("Date").drop(columns="Vol cible")
periodes = {"2015-2019": ("2015", "2019"), "2020-2021": ("2020", "2021"), "2022": ("2022", "2022"),
            "2023+": ("2023", "2100")}
sous = pd.DataFrame({nom: sharpe(strat.loc[a:b], r.loc[strat.loc[a:b].index, "Cash"])
                     for nom, (a, b) in periodes.items()})
resultats["2. Sous-périodes"] = sous
print("2. SHARPE par sous-période :")
print(sous.round(3), "\n")

# 3. Mandat large (simple interdiction de la vente à découvert)
mandat = pd.DataFrame({"Mandat du groupe": couts["0.10%"],
                       "Sans mandat (0-100 %)": sharpe(sharpes(mois_test, primes, bornes=BORNES_LARGES), cash)})
resultats["3. Mandat"] = mandat
print("3. SHARPE selon le mandat :")
print(mandat.round(3), "\n")

# 4. Méthode de covariance
cov = pd.DataFrame({m: sharpe(sharpes(mois_test, primes, methode_cov=m), cash) for m in METHODES_COV})
resultats["4. Covariance"] = cov
print(f"4. SHARPE selon la covariance (retenue sur la validation : {methode}) :")
print(cov.round(3), "\n")

# 5. Autre découpage dans le temps
X = charger(DONNEES, "features.csv")
y = charger(DONNEES, "cibles.csv") * 100
res = previsions_completes(X, y, fin_train="1999-12-31", fin_validation="2009-12-31")
aj = res["test_ajuste"]
aj[[c for c in aj.columns if c != "Actif"]] /= 100
dates2 = aj.index.unique().sort_values()
primes2 = {n: aj.pivot_table(index=aj.index, columns="Actif", values=n)[ACTIFS_RISQUES] for n in MODELES}
decoupage = pd.DataFrame({
    "Test 2015+ (principal)": couts["0.10%"],
    "Test 2010+ (train -> 1999)": sharpe(sharpes(dates2, primes2), r.loc[dates2, "Cash"])})
resultats["5. Découpage"] = decoupage
print("5. SHARPE selon le découpage :")
print(decoupage.round(3), "\n")

pd.concat(resultats, axis=1).round(4).to_csv(os.path.join(RESULTATS, "07_robustesse.csv"))

# Synthèse : le classement change-t-il ?
rangs = pd.concat(resultats, axis=1).rank(ascending=False)
print("Rang moyen de chaque stratégie sur tous les scénarios (1 = meilleure) :")
print(rangs.mean(axis=1).sort_values().round(1).to_string())

# Graphique : Sharpe selon les coûts
plt.figure(figsize=(10, 5))
for nom in couts.index:
    plt.plot(couts.columns, couts.loc[nom], "--" if nom in ["Équipondéré", "Variance minimale"] else "-o",
             label=nom)
plt.xlabel("Coût de transaction")
plt.ylabel("Sharpe (test, vol cible 8 %)")
plt.title("Robustesse : Sharpe selon le niveau des coûts")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.savefig(os.path.join(FIGURES, "07a_robustesse_couts.png"), dpi=150)
plt.close("all")
