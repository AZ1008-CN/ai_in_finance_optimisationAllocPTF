# =============================================================================
# ÉTAPE 2 : EXPLORATION + DIAGNOSTICS ÉCONOMÉTRIQUES (guide projet, "Data Exploration")
# =============================================================================
# Avant de modéliser, on regarde les données :
#   - rendement, risque, Sharpe, drawdown, VaR de chaque actif
#   - performance dans le temps et découpage Train / Validation / Test
#   - corrélations (base de la diversification)
#   - distributions (les rendements suivent-ils une loi normale ?)
#   - variables de marché dans le temps
# Puis 4 tests statistiques, calculés sur le TRAIN seulement :
#   ADF et KPSS   : la série est-elle stationnaire (stable dans le temps) ?
#   Ljung-Box     : les rendements passés aident-ils à prévoir les suivants ?
#   ARCH (Engle)  : la volatilité est-elle prévisible (les mois agités se suivent) ?
# =============================================================================

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")              # graphiques enregistrés en fichiers, sans fenêtre
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from outils import (DONNEES, FIGURES, RESULTATS, ACTIFS_RISQUES, FIN_TRAIN,
                    FIN_VALIDATION, charger, statistiques)

print("=== ÉTAPE 2 : EXPLORATION ET DIAGNOSTICS ===\n")
r = charger(DONNEES, "rendements_mensuels.csv")
macro = charger(DONNEES, "macro_mensuelles.csv")

# 1. Tableau des statistiques annualisées
stats = statistiques(r, r["Cash"])
stats["Pire mois"] = r.min()
stats["Asymétrie"] = r.skew()     # 0 pour une loi normale
stats["Kurtosis"] = r.kurt()      # 0 pour une loi normale ; > 0 = queues épaisses
print("Statistiques annualisées (toute la période) :")
print(stats.round(3))
stats.round(4).to_csv(os.path.join(RESULTATS, "02_stats_actifs.csv"))

# 2. Performance cumulée + zones Train / Validation / Test
cumul = (1 + r).cumprod()
plt.figure(figsize=(11, 5))
for actif in r.columns:
    plt.plot(cumul.index, cumul[actif], label=actif)
plt.axvspan(cumul.index[0], pd.Timestamp(FIN_TRAIN), color="tab:blue", alpha=0.06)
plt.axvspan(pd.Timestamp(FIN_TRAIN), pd.Timestamp(FIN_VALIDATION), color="tab:orange", alpha=0.10)
plt.axvspan(pd.Timestamp(FIN_VALIDATION), cumul.index[-1], color="tab:green", alpha=0.08)
for x, txt in [("2008-01-01", "TRAIN"), ("2016-01-01", "VALIDATION"), ("2022-06-01", "TEST")]:
    plt.text(pd.Timestamp(x), cumul.max().max() * 0.8, txt, fontsize=11, color="dimgrey")
plt.yscale("log")
plt.title(f"Valeur de 1 $ investi en {cumul.index[0].year} et découpage Train / Validation / Test")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(FIGURES, "02a_performance_decoupage.png"), dpi=150)

# 3. Matrice de corrélation
plt.figure(figsize=(6, 5))
sns.heatmap(r.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Corrélations des rendements mensuels")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "02b_correlations.png"), dpi=150)

# 4. Corrélation glissante actions / obligations sur 5 ans (60 mois)
corr = r["SP500"].rolling(60).corr(r["Obligations"])
plt.figure(figsize=(11, 4))
plt.plot(corr.index, corr)
plt.axhline(0, color="black", linewidth=1)
plt.title("Corrélation glissante 5 ans : S&P 500 / Obligations (elle change de signe en 2000 et en 2022)")
plt.grid(alpha=0.3)
plt.savefig(os.path.join(FIGURES, "02c_correlation_glissante.png"), dpi=150)

# 5. Distributions des rendements mensuels
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, actif in zip(axes, ACTIFS_RISQUES):
    ax.hist(r[actif], bins=60)
    ax.set_title(actif)
plt.suptitle("Distribution des rendements mensuels")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "02d_distributions.png"), dpi=150)

# 6. Variables de marché dans le temps
vue = macro[["Taux10", "Spread_credit", "Inflation", "Rdt_dividendes", "Rdt_benefices",
             "Vol_realisee"]].copy()
vue["Pente 10a-3m"] = macro["Taux10"] - macro["TauxCash"]
vue.plot(subplots=True, layout=(4, 2), figsize=(12, 10), legend=False, title=list(vue.columns))
plt.suptitle("Variables de marché (mensuelles, depuis 1979)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "02e_macro.png"), dpi=150)
plt.close("all")


# -----------------------------------------------------------------------------
# 7. TESTS STATISTIQUES (sur le TRAIN : aucune décision ne regarde le futur)
# -----------------------------------------------------------------------------
def p_adf(s):
    """ADF : hypothèse nulle = racine unitaire (NON stationnaire). p < 5 % -> stationnaire."""
    return adfuller(s.dropna(), autolag="AIC")[1]

def p_kpss(s):
    """KPSS : hypothèse nulle = stationnaire. p < 5 % -> NON stationnaire."""
    return kpss(s.dropna(), regression="c", nlags="auto")[1]

train = r.loc[:FIN_TRAIN]
lignes = []
for actif in ACTIFS_RISQUES:
    s = train[actif]
    lignes.append({
        "Série": f"Rendement {actif}",
        "ADF p": p_adf(s), "KPSS p": p_kpss(s),
        "Ljung-Box p (rendements, 6 mois)": acorr_ljungbox(s, lags=[6])["lb_pvalue"].iloc[0],
        "Ljung-Box p (rendements², 6 mois)": acorr_ljungbox(s ** 2, lags=[6])["lb_pvalue"].iloc[0],
        "ARCH p (6 mois)": het_arch(s - s.mean(), nlags=6)[1],
    })
niveaux = macro.loc[:FIN_TRAIN].copy()
niveaux["Pente"] = niveaux["Taux10"] - niveaux["TauxCash"]
for v in ["Taux10", "Pente", "Spread_credit", "Inflation", "Rdt_dividendes", "Rdt_benefices",
          "Vol_realisee"]:
    lignes.append({"Série": f"Niveau {v}", "ADF p": p_adf(niveaux[v]), "KPSS p": p_kpss(niveaux[v])})
tests = pd.DataFrame(lignes).set_index("Série")
tests["Stationnaire ?"] = ((tests["ADF p"] < 0.05) & (tests["KPSS p"] > 0.05)).map({True: "oui", False: "non"})
tests.round(4).to_csv(os.path.join(RESULTATS, "02_tests_series.csv"))
print("\nTESTS STATISTIQUES (Train, p-values) :")
print(tests.round(3).to_string())
print("""
Lecture :
  - rendements stationnaires (ADF p < 5 %, KPSS p > 5 %) : on peut les modéliser ;
  - Ljung-Box sur les rendements : peu ou pas d'autocorrélation -> rendements presque
    imprévisibles à partir de leur propre passé (marché quasi efficient) ;
  - Ljung-Box sur les rendements² et test ARCH : p ~ 0 -> la VOLATILITÉ est prévisible
    (les mois agités se suivent). D'où une covariance qui réagit vite (EWMA) ;
  - niveaux de taux, rendement des dividendes, inflation : souvent NON stationnaires
    (tendance longue 1980-2020) -> transformés à l'étape 3.""")

# 8. Graphique : autocorrélation des rendements vs des rendements² (S&P 500, Train)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (serie, titre) in zip(axes, [(train["SP500"], "Rendements"),
                                     (train["SP500"] ** 2, "Rendements au carré (volatilité)")]):
    valeurs = acf(serie, nlags=12)[1:]
    ax.bar(range(1, 13), valeurs)
    borne = 1.96 / len(serie) ** 0.5
    ax.axhline(borne, color="red", linestyle="--")
    ax.axhline(-borne, color="red", linestyle="--")
    ax.set_title(f"S&P 500 : autocorrélation des {titre.lower()}")
    ax.set_xlabel("Décalage (mois)")
    ax.grid(alpha=0.3)
plt.suptitle("Le rendement est presque imprévisible ; la volatilité, elle, est persistante "
             "(pointillés = seuil de significativité 5 %)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "02f_autocorrelations.png"), dpi=150)
plt.close("all")
print("\nGraphiques enregistrés dans :", FIGURES)
