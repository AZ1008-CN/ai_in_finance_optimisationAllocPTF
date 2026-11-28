# =============================================================================
# TESTS.PY : tests automatiques du projet (lancé à la fin de lancer_tout.py)
# =============================================================================
# Un projet quantitatif sérieux vérifie ses calculs automatiquement. 6 familles de tests :
#   A. Formules financières     : sur des séries dont on connaît la réponse à l'avance
#   B. Covariance               : symétrique, définie positive, bonne annualisation
#   C. Optimisation             : bornes du mandat, somme = 100 %, volatilité <= cible, stabilité,
#                                 cas limite (cible impossible), effet des coûts
#   D. Absence de fuite de données : modifier le FUTUR ne doit rien changer au PRÉSENT
#   E. Reproductibilité         : deux calculs identiques donnent le même résultat
#   F. Intégrité des résultats  : fichiers produits cohérents (si le projet a tourné)
# Lancement seul : python tests.py   -> affiche OK / ÉCHEC pour chaque test.
# =============================================================================

import os
import sys
import warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # accès à src/outils.py
import numpy as np
import pandas as pd
from outils import (ACTIFS, ACTIFS_RISQUES, BORNES, DONNEES, RESULTATS, METHODES_COV,
                    PERIODES_PAR_AN, VOL_CIBLES, charger, statistiques, r2_oos, clark_west,
                    coefficient_retrecissement, covariance, est_definie_positive, optimiser,
                    variance_minimale, deriver, walk_forward, strategie_markowitz,
                    test_sharpe_bootstrap, backtest)

warnings.filterwarnings("ignore")
print("=== TESTS AUTOMATIQUES ===\n")
resultats = []


def test(nom, condition):
    resultats.append((nom, bool(condition)))
    print(f"  [{'OK   ' if condition else 'ÉCHEC'}] {nom}")


rng = np.random.default_rng(0)
dates = pd.date_range("1985-01-31", periods=400, freq="ME")
r_simu = pd.DataFrame(rng.normal([0.008, 0.003, 0.004, 0.002], [0.045, 0.02, 0.045, 0.0005],
                                 size=(400, 4)), index=dates, columns=ACTIFS)


# -----------------------------------------------------------------------------
print("A. Formules financières")
# -----------------------------------------------------------------------------
const = pd.DataFrame({"x": [0.001] * 12})
st = statistiques(const, pd.Series(0.0, index=const.index))
test("rendement annuel = (1 + r)^12 - 1 pour un rendement constant",
     np.isclose(st.loc["x", "Rendement annuel"], 1.001 ** 12 - 1))
test("volatilité nulle et max drawdown nul pour un rendement constant",
     np.isclose(st.loc["x", "Volatilité"], 0) and np.isclose(st.loc["x", "Max drawdown"], 0))

alt = pd.DataFrame({"x": [0.02, -0.01] * 26})
st = statistiques(alt, pd.Series(0.0, index=alt.index))
test("volatilité = écart-type mensuel x racine(12)",
     np.isclose(st.loc["x", "Volatilité"], alt["x"].std() * np.sqrt(12)))
test("Sharpe = moyenne x 12 / volatilité (cash nul)",
     np.isclose(st.loc["x", "Sharpe"], alt["x"].mean() * 12 / (alt["x"].std() * np.sqrt(12))))
test("max drawdown = -1 % (une seule baisse de 1 %)", np.isclose(st.loc["x", "Max drawdown"], -0.01))
test("CER = moyenne annuelle - gamma/2 x variance annuelle",
     np.isclose(st.loc["x", "CER"], alt["x"].mean() * 12 - 3 / 2 * alt["x"].var() * 12))

pertes = pd.DataFrame({"x": -np.arange(1, 101) / 1000})        # pertes de 0,1 % à 10 %
st = statistiques(pertes, pd.Series(0.0, index=pertes.index))
test("VaR 95 % <= CVaR 95 % (la CVaR est la moyenne des pires pertes)",
     st.loc["x", "VaR 95% mensuelle"] <= st.loc["x", "CVaR 95% mensuelle"])
test("VaR 95 % ~ 9,5 % sur des pertes de 0,1 % à 10 %",
     abs(st.loc["x", "VaR 95% mensuelle"] - 0.095) < 0.002)

reel = pd.Series(rng.normal(0, 1, 300))
ref = pd.Series(np.zeros(300))
test("R² hors échantillon = 0 si le modèle = la référence", np.isclose(r2_oos(reel, ref, ref), 0))
test("R² hors échantillon = 1 si la prévision est parfaite", np.isclose(r2_oos(reel, reel, ref), 1))
bon = reel * 0.5 + pd.Series(rng.normal(0, 0.1, 300))
test("Clark-West détecte un vrai signal (p < 5 %)", clark_west(reel, ref, bon)[1] < 0.05)
test("rétrécissement k = 1 si le modèle est parfait",
     np.isclose(coefficient_retrecissement(reel, ref, reel), 1))
test("rétrécissement k = 0 si le modèle se trompe toujours de sens",
     np.isclose(coefficient_retrecissement(reel, ref, -reel), 0))
_, p = test_sharpe_bootstrap(r_simu["SP500"], r_simu["SP500"], r_simu["Cash"], n=200)
test("bootstrap : deux stratégies identiques -> écart non significatif", p > 0.5)


# -----------------------------------------------------------------------------
print("\nB. Covariance")
# -----------------------------------------------------------------------------
for m in METHODES_COV:
    test(f"covariance {m} : symétrique et définie positive",
         est_definie_positive(covariance(r_simu, m)))
test("covariance échantillon = covariance pandas des 60 derniers mois x 12",
     np.allclose(covariance(r_simu, "Échantillon 5 ans"), r_simu.iloc[-60:].cov().values * 12))


# -----------------------------------------------------------------------------
print("\nC. Optimisation")
# -----------------------------------------------------------------------------
cov = covariance(r_simu, "Échantillon 5 ans")
lo = np.array([BORNES[a][0] for a in ACTIFS])
hi = np.array([BORNES[a][1] for a in ACTIFS])
ok_bornes, ok_somme, ok_vol = True, True, True
for _ in range(30):
    mu = rng.normal(0.001, 0.002, 4)
    for vol in VOL_CIBLES:
        w, repli = optimiser(mu, cov, vol)
        ok_bornes &= bool(np.all(w >= lo - 1e-6) and np.all(w <= hi + 1e-6))
        ok_somme &= bool(np.isclose(w.sum(), 1))
        ok_vol &= bool(repli or np.sqrt(w @ cov @ w) <= vol + 1e-4)
test("poids toujours dans les bornes du mandat (pas de vente à découvert)", ok_bornes)
test("somme des poids = 100 %", ok_somme)
test("volatilité ex ante <= cible (hors mois de repli)", ok_vol)

w, repli = optimiser(np.array([0.001] * 4), cov, 0.001)
test("cas limite : cible de 0,1 % impossible -> repli sur la variance minimale",
     repli and np.allclose(w, variance_minimale(cov), atol=1e-6))

wmin = variance_minimale(cov)
aleatoires = rng.dirichlet(np.ones(4), 5000)
dans_mandat = aleatoires[np.all((aleatoires >= lo) & (aleatoires <= hi), axis=1)]
test("variance minimale <= variance de tout portefeuille aléatoire du mandat",
     wmin @ cov @ wmin <= min(x @ cov @ x for x in dans_mandat) + 1e-10)

w_avant = np.array([0.40, 0.30, 0.10, 0.20])
mu = np.array([0.003, 0.0, 0.0, 0.0003])
w_cher, _ = optimiser(mu, cov, 0.11, w_avant, cout=0.05)
w_gratuit, _ = optimiser(mu, cov, 0.11, w_avant, cout=0.0)
test("coûts élevés -> on échange moins qu'avec des coûts nuls",
     np.abs(w_cher - w_avant).sum() < np.abs(w_gratuit - w_avant).sum())
primes_s = pd.DataFrame(rng.normal(0.001, 0.0005, (400, 3)), index=dates, columns=ACTIFS_RISQUES)
mois_s = dates[200:260]
bt1, _ = backtest(r_simu, mois_s, strategie_markowitz(r_simu, primes_s, 0.08, "Échantillon 5 ans"))
bt2, _ = backtest(r_simu, mois_s, strategie_markowitz(r_simu, primes_s * (1 + 1e-7), 0.08,
                                                           "Échantillon 5 ans"))
test("stabilité numérique : prévisions perturbées de 0,00001 % -> même backtest",
     np.allclose(bt1["Réel"], bt2["Réel"], atol=1e-6))
test("dérive des poids : la somme reste 100 %",
     np.isclose(deriver(w_avant, np.array([0.05, -0.02, 0.10, 0.0])).sum(), 1))


# -----------------------------------------------------------------------------
print("\nD. Absence de fuite de données (look-ahead bias)")
# -----------------------------------------------------------------------------
X_s = pd.DataFrame(rng.normal(size=(400, 3)), index=dates)
y_s = pd.Series(rng.normal(size=400), index=dates)
p1 = walk_forward(X_s, y_s, "Régression linéaire", {}, [2015])
X_f, y_f = X_s.copy(), y_s.copy()
futur = dates >= "2016-01-01"
X_f[futur], y_f[futur] = 99.0, 99.0                    # on "invente" un futur absurde
p2 = walk_forward(X_f, y_f, "Régression linéaire", {}, [2015])
test("walk-forward : changer le futur (2016+) ne change pas les prévisions de 2015",
     np.allclose(p1, p2))

d = dates[300]
primes = pd.DataFrame(0.001, index=dates, columns=ACTIFS_RISQUES)
w1 = strategie_markowitz(r_simu, primes, 0.08, "Échantillon 5 ans")(d, None)[0]
r_f = r_simu.copy()
r_f.loc[d:, ACTIFS_RISQUES] = 0.5                     # rendements absurdes à partir de d
w2 = strategie_markowitz(r_f, primes, 0.08, "Échantillon 5 ans")(d, None)[0]
test("portefeuille : le risque utilisé à la date t n'utilise pas le rendement de t ni après",
     np.allclose(w1, w2))

if os.path.exists(os.path.join(DONNEES, "features.csv")):
    X = charger(DONNEES, "features.csv")
    y = charger(DONNEES, "cibles.csv")
    r = charger(DONNEES, "rendements_mensuels.csv")
    test("variables et cibles ont exactement les mêmes dates", X.index.equals(y.index))
    test("cible = rendement de l'actif - rendement du cash (même mois)",
         np.allclose(y.values, (r.loc[y.index, ACTIFS_RISQUES].values
                                - r.loc[y.index, ["Cash"]].values)))


# -----------------------------------------------------------------------------
print("\nE. Reproductibilité")
# -----------------------------------------------------------------------------
rf = {"max_depth": 2, "min_samples_leaf": 20}
a = walk_forward(X_s, y_s, "Random Forest", rf, [2015, 2016])
b = walk_forward(X_s, y_s, "Random Forest", rf, [2015, 2016])
test("Random Forest : deux entraînements identiques -> mêmes prévisions (graine fixée)",
     np.allclose(a, b))


# -----------------------------------------------------------------------------
print("\nF. Intégrité des résultats du projet")
# -----------------------------------------------------------------------------
fichier_poids = os.path.join(RESULTATS, "05_poids.csv")
if os.path.exists(fichier_poids):
    poids = pd.read_csv(fichier_poids)[ACTIFS]
    test("backtest : tous les poids dans le mandat",
         ((poids >= lo - 1e-6) & (poids <= hi + 1e-6)).all().all())
    test("backtest : chaque mois, somme des poids = 100 %", np.allclose(poids.sum(axis=1), 1))
    perf = pd.read_csv(os.path.join(RESULTATS, "05_performances.csv"))
    test("performances : volatilités positives, max drawdowns négatifs ou nuls",
         (perf["Volatilité"] > 0).all() and (perf["Max drawdown"] <= 0).all())
    scores = pd.read_csv(os.path.join(RESULTATS, "04_scores_test.csv"))
    ref = scores[scores["Modèle"] == "Moyenne historique"]["R2 oos (%)"]
    test("la référence (moyenne historique) a un R² hors échantillon de 0", np.allclose(ref, 0))
else:
    print("  (résultats absents : lancer d'abord lancer_tout.py)")


# -----------------------------------------------------------------------------
echecs = [n for n, ok in resultats if not ok]
print(f"\n{len(resultats) - len(echecs)} / {len(resultats)} tests réussis.")
if echecs:
    print("ÉCHECS :", *echecs, sep="\n  - ")
    sys.exit(1)
print("Tous les tests sont passés.")
