# =============================================================================
# ÉTAPE 5 : OPTIMISATION DU PORTEFEUILLE (guide projet, Project 5 : "Build portfolio
#           optimization" ; mesures demandées : Sharpe, max drawdown, rendement ajusté du risque)
# =============================================================================
# Chaque mois du test (2015 -> aujourd'hui) :
#   rendement attendu de chaque actif = cash + prime de risque prévue (ajustée, étape 4)
#   risque = covariance estimée sur le passé, méthode choisie sur la VALIDATION
#   Markowitz : rendement maximal sous volatilité <= cible, dans le mandat,
#               coûts de transaction INCLUS dans la décision
#   Simulation réaliste : les coûts sont payés sur l'écart avec les poids qui ont dérivé
# 4 profils de risque (5 %, 8 %, 11 %, 15 %) ; 2 références sans prévision, avec les mêmes coûts :
#   Équipondéré (25 % chaque actif, rééquilibré chaque mois) et Variance minimale.
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from outils import (DONNEES, RESULTATS, FIGURES, ACTIFS, ACTIFS_RISQUES, MODELES, BORNES,
                    VOL_CIBLES, VOL_GRAPHIQUE, METHODES_COV, PERIODES_PAR_AN, charger,
                    echantillon, covariance, est_definie_positive, optimiser,
                    variance_minimale, backtest, statistiques, test_sharpe_bootstrap,
                    strategie_markowitz, strategie_fixe, strategie_variance_minimale,
                    figures_performance, analyse_allocations)

print("=== ÉTAPE 5 : OPTIMISATION DU PORTEFEUILLE ===\n")
r = charger(DONNEES, "rendements_mensuels.csv")[ACTIFS]
y = charger(DONNEES, "cibles.csv")                         # prime de risque réelle (décimal)
pred = charger(RESULTATS, "04_predictions_ajustees.csv")    # primes prévues ajustées (décimal)
mois_test = pred.index.unique().sort_values()
r_test = r.loc[mois_test]


# -----------------------------------------------------------------------------
# 1. CHOIX DE LA MÉTHODE DE COVARIANCE SUR LA VALIDATION (2005-2014)
#    Critère : la volatilité réalisée doit être la plus proche possible de la cible.
#    On utilise la moyenne historique (pas de ML) pour ne pas mélanger les choix.
# -----------------------------------------------------------------------------
ech = echantillon(y.index)
dates_valid = y.index[ech == "Validation"]
prime_hist = y.expanding().mean().shift(1).clip(lower=0)
choix = []
for methode in METHODES_COV:
    for vol in [v for v in VOL_CIBLES if v < 0.5]:     # le profil sans plafond ne dépend pas de la covariance
        bt, _ = backtest(r, dates_valid, strategie_markowitz(r, prime_hist, vol, methode))
        choix.append({"Méthode": methode, "Vol cible": vol,
                      "Vol réalisée": bt["Réel"].std() * np.sqrt(PERIODES_PAR_AN)})
choix = pd.DataFrame(choix)
choix["Écart à la cible (points)"] = (choix["Vol réalisée"] - choix["Vol cible"]).abs() * 100
resume = choix.groupby("Méthode")["Écart à la cible (points)"].mean()
METHODE = resume.idxmin()
choix.round(4).to_csv(os.path.join(RESULTATS, "05_choix_covariance.csv"), index=False)
print("Choix de la covariance sur la VALIDATION (écart moyen vol réalisée / cible, en points) :")
print(resume.round(2).to_string())
print(f"-> méthode retenue : {METHODE}\n")
assert est_definie_positive(covariance(r.loc[:mois_test[0]].iloc[:-1], METHODE))


# -----------------------------------------------------------------------------
# 2. BACKTEST SUR LE TEST
# -----------------------------------------------------------------------------
primes = {nom: pred.pivot_table(index=pred.index, columns="Actif", values=nom)[ACTIFS_RISQUES]
          for nom in MODELES}
ref_eq, poids_eq = backtest(r, mois_test, strategie_fixe([0.25] * 4))
ref_vm, poids_vm = backtest(r, mois_test, strategie_variance_minimale(r, METHODE))
references = {"Équipondéré": ref_eq, "Variance minimale": ref_vm}

tout, series, estimes, poids_g, details = [], {}, {}, {}, {}
poids_ref = {"Équipondéré": poids_eq, "Variance minimale": poids_vm}
poids_tous = {}                      # poids de chaque modèle, pour chaque profil de risque
print(f"PORTEFEUILLES sur le test ({mois_test[0].date()} -> {mois_test[-1].date()}), "
      "coûts 0,10 % inclus")
for vol in VOL_CIBLES:
    res = {}
    for nom in MODELES:
        bt, w = backtest(r, mois_test, strategie_markowitz(r, primes[nom], vol, METHODE))
        res[nom] = bt
        poids_tous[(vol, nom)] = w
        if vol == VOL_GRAPHIQUE:
            poids_g[nom] = w
    res.update(references)
    details[vol] = pd.concat({n: bt for n, bt in res.items()}, names=["Stratégie", "Date"])
    rend = pd.DataFrame({n: bt["Réel"] for n, bt in res.items()})
    st = statistiques(rend, r_test["Cash"])
    st["Gain de CER vs moyenne hist. (pts/an)"] = (st["CER"] - st.loc["Moyenne historique", "CER"]) * 100
    st["Rotation mensuelle"] = pd.Series({n: bt["Rotation"].mean() for n, bt in res.items()})
    st["Mois en repli (%)"] = pd.Series({n: bt["Repli"].mean() * 100 for n, bt in res.items()})
    pvals = {}
    for n in rend.columns:
        if n != "Moyenne historique":
            pvals[n] = test_sharpe_bootstrap(rend[n], rend["Moyenne historique"], r_test["Cash"])[1]
    st["p-value Sharpe vs moy. hist."] = pd.Series(pvals)
    st.insert(0, "Vol cible", f"{vol:.0%}")
    tout.append(st)
    series[vol] = rend
    estimes[vol] = pd.DataFrame({n: res[n]["Estimé"] for n in MODELES})
    print(f"\n===== Volatilité cible {vol:.0%} =====")
    print(st.drop(columns="Vol cible").round(3).to_string())

perf = pd.concat(tout)
perf.index.name = "Stratégie"
perf.round(4).to_csv(os.path.join(RESULTATS, "05_performances.csv"))
for vol in VOL_CIBLES:
    series[vol].index.name = "Date"
sg, est = series[VOL_GRAPHIQUE], estimes[VOL_GRAPHIQUE]
pd.concat(series, names=["Vol cible", "Date"]).to_csv(os.path.join(RESULTATS, "05_rendements_strategies.csv"))
est.index.name = "Date"
est.to_csv(os.path.join(RESULTATS, "05_rendements_estimes.csv"))
pd.concat(poids_g, names=["Modèle", "Date"]).to_csv(os.path.join(RESULTATS, "05_poids.csv"))
# détails mois par mois de chaque backtest (rendement réel net, estimé avant frais, rotation, repli)
pd.concat({f"{v:.0%}": details[v] for v in VOL_CIBLES}, names=["Vol cible", "Stratégie", "Date"]).to_csv(
    os.path.join(RESULTATS, "05_details_backtests.csv"))
pd.concat(poids_ref, names=["Stratégie", "Date"]).to_csv(os.path.join(RESULTATS, "05_poids_references.csv"))
pd.Series({"Méthode de covariance retenue": METHODE}).to_csv(os.path.join(RESULTATS, "05_methode_covariance.csv"))
print("""
Lecture :
  volatilité réalisée proche de la cible = risque bien maîtrisé ;
  Sharpe, Sortino, Calmar, CER : rendement ajusté du risque (plus haut = mieux) ;
  gain de CER > 0 : un investisseur paierait pour utiliser le modèle plutôt que la moyenne historique ;
  p-value < 5 % : écart de Sharpe significatif (bootstrap par blocs) ;
  mois en repli : cible inatteignable, portefeuille de variance minimale utilisé.""")


# -----------------------------------------------------------------------------
# 3. GRAPHIQUES (profil équilibré, vol cible 8 %)
# -----------------------------------------------------------------------------
REF = list(references)
# 05a (valeur de 1 $ après frais) et 05g (performance relative à la moyenne historique),
# calculés sur les rendements NETS réalisés du test, mêmes dates pour tous ;
# 05h, 05i, 05j : allocations des modèles et attribution de la performance par actif.
# Pour CHAQUE profil de risque (fichiers suffixés _vol5, _vol8, _vol11), plus le profil
# principal (VOL_GRAPHIQUE) sous les noms sans suffixe.
for vol in VOL_CIBLES:
    suffixe = f"_vol{round(vol * 100)}" if vol < 0.5 else "_sans_contrainte"
    for suf in ([suffixe, ""] if vol == VOL_GRAPHIQUE else [suffixe]):
        ecarts = figures_performance(series[vol], vol, suffixe=suf)
        ecarts.round(3).to_csv(os.path.join(RESULTATS, f"05_ecarts_relatifs{suf}.csv"))
        poids_vol = pd.concat({nom: poids_tous[(vol, nom)] for nom in MODELES},
                              names=["Modèle", "Date"]).reset_index()
        poids_moyens, attribution = analyse_allocations(poids_vol, r, vol, suffixe=suf)
    print(f"\n===== Profil {vol:.0%} : capital final et écart relatif à la moyenne historique =====")
    print(ecarts.round(2).to_string())
    print("Attribution : écart de contribution vs moyenne historique (points de % par an, avant frais) :")
    print(attribution["Écart vs moyenne historique (pts/an)"].round(2).to_string())
pd.concat({f"{v:.0%}": pd.concat({nom: poids_tous[(v, nom)] for nom in MODELES}, names=["Modèle", "Date"])
           for v in VOL_CIBLES}, names=["Vol cible", "Modèle", "Date"]).to_csv(
    os.path.join(RESULTATS, "05_poids_tous_profils.csv"))

sharpe_g = perf[perf["Vol cible"] == f"{VOL_GRAPHIQUE:.0%}"]["Sharpe"]
meilleur_ml = sharpe_g.loc[MODELES[1:]].idxmax()
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for ax, nom in zip(axes, ["Moyenne historique", meilleur_ml]):
    w = poids_g[nom]
    ax.stackplot(w.index, w.T.values, labels=ACTIFS, alpha=0.85)
    ax.set_title(f"Allocation mensuelle - {nom} (vol cible {VOL_GRAPHIQUE:.0%})")
    ax.set_ylim(0, 1)
axes[0].legend(loc="upper left", ncol=4)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "05b_poids.png"), dpi=150)

tab = perf.reset_index().pivot(index="Stratégie", columns="Vol cible", values="Sharpe")
tab = tab.loc[MODELES + REF, [f"{v:.0%}" for v in VOL_CIBLES]]
tab.plot(kind="bar", figsize=(11, 5), rot=15, title="Ratio de Sharpe sur le test, par profil de risque")
plt.ylabel("Sharpe")
plt.xlabel("")
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "05c_sharpe.png"), dpi=150)

# 05d : PORTEFEUILLE ESTIMÉ (ce que le modèle promettait) vs RÉEL (ce qui a été obtenu)
fig, axes = plt.subplots(1, len(MODELES), figsize=(20, 5), sharey=True)
for ax, nom in zip(axes, MODELES):
    ax.plot(est.index, (1 + est[nom]).cumprod(), "--", label="Estimé (promis)")
    ax.plot(sg.index, (1 + sg[nom]).cumprod(), label="Réel (obtenu)")
    ax.set_title(nom)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Valeur de 1 $")
axes[0].legend(loc="upper left")
plt.suptitle(f"Portefeuille : rendement estimé vs réel, vol cible {VOL_GRAPHIQUE:.0%}")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "05d_portefeuille_estime_vs_reel.png"), dpi=150)

# 05e : volatilité réalisée sur 12 mois glissants vs cible
vol_gl = sg.rolling(12).std() * np.sqrt(PERIODES_PAR_AN) * 100
plt.figure(figsize=(11, 5))
for nom in vol_gl.columns:
    plt.plot(vol_gl.index, vol_gl[nom], "--" if nom in REF else "-", label=nom)
plt.axhline(VOL_GRAPHIQUE * 100, color="black", linewidth=1.5, label="Cible")
plt.title(f"Volatilité réalisée sur 12 mois glissants (%) - covariance {METHODE}")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(FIGURES, "05e_volatilite_glissante.png"), dpi=150)
plt.close("all")


# -----------------------------------------------------------------------------
# 4. FRONTIÈRE EFFICIENTE (théorie moderne du portefeuille), à la dernière date
#    rendements attendus = moyenne historique ; risque = covariance retenue
# -----------------------------------------------------------------------------
cov = covariance(r, METHODE)
mu_an = r.mean().values * PERIODES_PAR_AN


def frontiere(bornes):
    lo = [bornes[a][0] for a in ACTIFS]
    hi = [bornes[a][1] for a in ACTIFS]
    w_min = variance_minimale(cov, bornes)
    res_max = minimize(lambda w: -w @ mu_an, w_min, method="SLSQP", bounds=list(zip(lo, hi)),
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    points = []
    for cible in np.linspace(w_min @ mu_an, res_max.x @ mu_an, 30):
        res = minimize(lambda w: w @ cov @ w * 1e4, w_min, method="SLSQP", bounds=list(zip(lo, hi)),
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1},
                                    {"type": "eq", "fun": lambda w, c=cible: w @ mu_an - c}])
        if res.success:
            points.append((np.sqrt(res.x @ cov @ res.x), res.x @ mu_an))
    return np.array(points)


plt.figure(figsize=(9, 6))
for bornes, nom, style in [({a: (0, 1) for a in ACTIFS}, "Sans vente à découvert", "-"),
                           (BORNES, "Avec le mandat", "--")]:
    f = frontiere(bornes)
    plt.plot(f[:, 0] * 100, f[:, 1] * 100, style, linewidth=2, label=f"Frontière : {nom}")
vols = np.sqrt(np.diag(cov))
plt.scatter(vols * 100, mu_an * 100, color="black", zorder=3)
for i, a in enumerate(ACTIFS):
    plt.annotate(a, (vols[i] * 100, mu_an[i] * 100), xytext=(5, 5), textcoords="offset points")
for vol in VOL_CIBLES:
    w, _ = optimiser(np.r_[mu_an / PERIODES_PAR_AN], cov, vol, cout=0)
    plt.scatter(np.sqrt(w @ cov @ w) * 100, w @ mu_an * 100, marker="*", s=200, zorder=4,
                label=f"Portefeuille vol cible {vol:.0%}")
plt.xlabel("Volatilité annuelle (%)")
plt.ylabel("Rendement annuel attendu (%)")
plt.title(f"Frontière efficiente au {r.index[-1].date()} (rendements = moyenne historique)")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.savefig(os.path.join(FIGURES, "05f_frontiere_efficiente.png"), dpi=150)
plt.close("all")

ecart = (sg[MODELES].mean() - est[MODELES].mean()) * PERIODES_PAR_AN * 100
print("\nRendement réel - rendement estimé (points de % par an) :", ecart.round(2).to_dict())
print(f"Meilleur modèle ML (vol {VOL_GRAPHIQUE:.0%}) selon le Sharpe : {meilleur_ml}")
