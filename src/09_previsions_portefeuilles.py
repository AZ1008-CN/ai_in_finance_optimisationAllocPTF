# =============================================================================
# ÉTAPE 9 : PRÉVISIONS DES PORTEFEUILLES À LA FRÉQUENCE RÉELLE (sans lissage)
# =============================================================================
# Relit le détail mensuel des backtests (05_details_backtests.csv), sans rien recalculer :
#   prévu   = poids décidés x (cash + primes ajustées) - frais de la période
#   réalisé = poids décidés x rendements réels       - mêmes frais
# Les frais (0,10 % x rotation) sont connus au moment de la décision : ils sont retirés
# des deux côtés, l'erreur prévu - réalisé ne dépend donc que des rendements.
#   09a : nuage de points prévu vs réalisé, un panneau par stratégie
#   09b : erreur de chaque mois (prévu - réalisé), en points de base
# Sorties : outputs/figures/<script>/ et outputs/tables/powerpoint/ (préfixe 09_).
# Lancement : python 09_previsions_portefeuilles.py
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from outils import RESULTATS, FIGURES, MODELES, VOL_CIBLES, PERIODES_PAR_AN, COUT_TRANSACTION, COULEURS

FIG = FIGURES                                  # outputs/figures/0X_.../
RES = os.path.join(RESULTATS, "powerpoint")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 12,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
UNITE = "mois" if PERIODES_PAR_AN == 12 else "semaine"

print("=== ÉTAPE 9 : PRÉVISIONS DES PORTEFEUILLES, PÉRIODE PAR PÉRIODE ===\n")
det = pd.read_csv(os.path.join(RESULTATS, "05_details_backtests.csv"), parse_dates=["Date"])
stats = []
for vol in VOL_CIBLES:
    suf = f"vol{round(vol * 100)}" if vol < 0.5 else "sans_contrainte"
    d = {s: det[(det["Vol cible"] == f"{vol:.0%}") & (det["Stratégie"] == s)].set_index("Date")
         for s in MODELES}
    series = {s: pd.DataFrame({"Prévu (%)": (t["Estimé"] - COUT_TRANSACTION * t["Rotation"]) * 100,
                               "Réalisé (%)": t["Réel"] * 100}) for s, t in d.items()}
    dates = series[MODELES[0]].index
    periode = f"{dates[0]:%m/%Y} - {dates[-1]:%m/%Y}"
    pd.concat(series, axis=1).round(4).to_csv(os.path.join(RES, f"09_prevu_realise_{suf}.csv"))

    # statistiques par stratégie
    for s, t in series.items():
        e = (t["Prévu (%)"] - t["Réalisé (%)"]) * 100           # en pb
        pente, constante = np.polyfit(t["Prévu (%)"], t["Réalisé (%)"], 1)
        stats.append({"Vol cible": f"{vol:.0%}", "Stratégie": s, "Obs.": len(t),
                      "Prévu moyen (%)": t["Prévu (%)"].mean(), "Réalisé moyen (%)": t["Réalisé (%)"].mean(),
                      "Écart-type prévu (%)": t["Prévu (%)"].std(), "Écart-type réalisé (%)": t["Réalisé (%)"].std(),
                      "Corrélation": t.corr().iloc[0, 1], "Pente réalisé/prévu": pente,
                      "Biais moyen (pb)": e.mean(), "Erreur absolue moyenne (pb)": e.abs().mean(),
                      "Mois surestimés (%)": (e > 0).mean() * 100,
                      "Bon signe (%)": (np.sign(t["Prévu (%)"]) == np.sign(t["Réalisé (%)"])).mean() * 100})

    # 09a : nuages de points
    toutes = pd.concat(series.values())
    xlo, xhi = toutes["Prévu (%)"].min(), toutes["Prévu (%)"].max()
    ylo, yhi = toutes["Réalisé (%)"].min(), toutes["Réalisé (%)"].max()
    xm, ym = 0.15 * (xhi - xlo), 0.06 * (yhi - ylo)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    for ax, s in zip(axes.ravel(), MODELES):
        t = series[s]
        ax.scatter(t["Prévu (%)"], t["Réalisé (%)"], s=22, color=COULEURS[s], alpha=0.65, edgecolor="none")
        diag = np.array([min(xlo - xm, ylo), max(xhi + xm, yhi)])
        ax.plot(diag, diag, color="black", linewidth=1.5, label="Prévision parfaite (réalisé = prévu)")
        pente, cst = np.polyfit(t["Prévu (%)"], t["Réalisé (%)"], 1)
        xs = np.linspace(xlo - xm, xhi + xm, 50)
        ax.plot(xs, cst + pente * xs, "--", color=COULEURS[s], linewidth=2, label="Droite de régression")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_xlim(xlo - xm, xhi + xm)
        ax.set_ylim(ylo - ym, yhi + ym)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        ax.yaxis.set_major_locator(mtick.MultipleLocator(2))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.set_title(s, color=COULEURS[s], weight="bold")
        ax.text(0.03, 0.97, f"corrélation {t.corr().iloc[0, 1]:+.2f}\npente {pente:+.2f}\n"
                f"prévu : écart-type {t['Prévu (%)'].std():.2f} %\nréalisé : écart-type {t['Réalisé (%)'].std():.2f} %",
                transform=ax.transAxes, va="top", fontsize=11,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="lightgrey"))
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel(f"Rendement net prévu du {UNITE} (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Rendement net réalisé du {UNITE} (%)")
    axes[0, 2].set_xlabel(f"Rendement net prévu du {UNITE} (%)")
    axes[1, 2].axis("off")
    from matplotlib.lines import Line2D
    axes[1, 2].legend(handles=[Line2D([], [], color="black", linewidth=1.5, label="Prévision parfaite (réalisé = prévu)"),
                               Line2D([], [], color="dimgrey", linestyle="--", linewidth=2,
                                      label="Droite de régression (couleur du modèle)")],
                      loc="upper left", frameon=False, fontsize=13)
    axes[1, 2].text(0, 0.68, f"1 point = 1 {UNITE} du test ({len(dates)} points),\nmêmes poids décidés et mêmes frais "
                    "pour\nle prévu et le réalisé.\n\nAttention : axes à des échelles différentes\n(l'axe horizontal "
                    "est zoomé), sinon le\nnuage serait une bande verticale.\n\nPente 1 et points sur la diagonale =\n"
                    "prévision parfaite ; pente 0 = la prévision\nn'explique pas le réalisé.",
                    transform=axes[1, 2].transAxes, va="top", fontsize=12)
    fig.suptitle(f"Rendement prévu vs réalisé du portefeuille, {UNITE} par {UNITE} - vol cible {vol:.0%}, "
                 f"test {periode}", fontsize=16)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"09a_nuage_prevu_realise_{suf}_test.png"))
    plt.close(fig)

    # 09b : erreur de chaque mois, en pb
    err = {s: (t["Prévu (%)"] - t["Réalisé (%)"]) * 100 for s, t in series.items()}
    pd.DataFrame(err).round(2).to_csv(os.path.join(RES, f"09_erreur_mensuelle_{suf}.csv"))
    lim = max(e.abs().max() for e in err.values()) * 1.08
    fig, axes = plt.subplots(len(MODELES), 1, figsize=(16, 2.6 * len(MODELES)), sharex=True)
    for ax, s in zip(axes, MODELES):
        e = err[s]
        ax.bar(e.index, e.values, width=25, color=np.where(e > 0, "#d62728", "#1f77b4"), alpha=0.75)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"{s}   (biais moyen {e.mean():+.0f} pb, erreur absolue moyenne {e.abs().mean():.0f} pb, "
                     f"surestimation {(e > 0).mean():.0%} des {UNITE})", loc="left", fontsize=13,
                     color=COULEURS[s], weight="bold")
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylabel("pb")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(handles=[Patch(color="#d62728", alpha=0.75, label="Surestimation (prévu > réalisé)"),
                            Patch(color="#1f77b4", alpha=0.75, label="Sous-estimation (prévu < réalisé)")],
                   loc="upper left", ncol=2, fontsize=11, bbox_to_anchor=(0, 1.42), frameon=False)
    fig.suptitle(f"Erreur de prévision du portefeuille, {UNITE} par {UNITE} (prévu - réalisé, nets de frais) - "
                 f"vol cible {vol:.0%}, test {periode}\nErreur de prévision, pb par {UNITE} ; +100 pb = le portefeuille "
                 f"a rapporté 1 point de % de moins que prévu ce {UNITE}-là", fontsize=15, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"09b_erreur_mensuelle_{suf}_test.png"))
    plt.close(fig)

stats = pd.DataFrame(stats)
stats.round(3).to_csv(os.path.join(RES, "09_statistiques_prevu_realise.csv"), index=False)
print(stats.round(2).to_string(index=False))
