# =============================================================================
# ÉTAPE 8 : TABLEAUX ET VISUELS POUR LE POWERPOINT
# =============================================================================
# Ce script NE refait AUCUNE prévision ni AUCUN backtest : il relit les résultats
# exacts des étapes 3, 4 et 5 (CSV) et produit :
#   1. un contrôle du protocole (fréquence, cible, dates, cohérence cible / prévisions /
#      optimiseur, cohérence poids / frais) ;
#   2. la cross-validation chronologique : frise, tableau des fenêtres, stabilité ;
#   3. les erreurs de prévision par actif (validation / test, brutes / ajustées) et
#      au niveau des portefeuilles ;
#   4. les performances finales après frais, les poids moyens et la faisabilité ;
#   5. les nouveaux graphiques : écart de capital, rendement 12 mois estimé vs réalisé,
#      erreur moyenne de prévision sur 12 mois.
# Sorties : outputs/figures/<script>/ et outputs/tables/powerpoint/ (préfixe 08_), les anciennes
# figures ne sont pas modifiées.
# Lancement : python 08_visuels_powerpoint.py   (après 01 -> 05, ou via lancer_tout.py)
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
from outils import (DONNEES, RESULTATS, FIGURES, ACTIFS, ACTIFS_RISQUES, MODELES, MODELES_ML,
                    BORNES, VOL_CIBLES, PERIODES_PAR_AN, COUT_TRANSACTION, FIN_TRAIN,
                    FIN_VALIDATION, GRILLES, COULEURS, REFERENCE, charger, covariance,
                    deriver, statistiques, _positions_etiquettes)

FIG = FIGURES                                  # outputs/figures/0X_.../
RES = os.path.join(RESULTATS, "powerpoint")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
                     "legend.fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
BLEU, ORANGE, GRIS = "#1f77b4", "#ff7f0e", "#9e9e9e"
STRATS = MODELES                                   # 5 stratégies Markowitz, ordre imposé
REFS = ["Équipondéré", "Variance minimale"]
UNITE = "mois" if PERIODES_PAR_AN == 12 else "semaine"
UNITES = "mois" if PERIODES_PAR_AN == 12 else "semaines"
FENETRE = 12 if PERIODES_PAR_AN == 12 else 52
FREQ_TXT = "mensuelle" if PERIODES_PAR_AN == 12 else "hebdomadaire"


def suffixe(vol):
    return f"vol{round(vol * 100)}" if vol < 0.5 else "sans_contrainte"


def sauver(fig, nom):
    fig.savefig(os.path.join(FIG, nom))
    plt.close(fig)


def _dessiner_table(ax, df, meilleurs=None, fmt=None, taille=12):
    """Remplit ax (sans axes) avec le tableau df ; meilleures valeurs en gras sur fond vert."""
    import textwrap
    fmt = fmt or {}
    cellules = [[fmt.get(c, "{:.1f}").format(v) if isinstance(v, (int, float, np.floating))
                 and not pd.isna(v) else ("" if pd.isna(v) else str(v)) for c, v in row.items()]
                for _, row in df.iterrows()]
    entetes = ["\n".join(textwrap.wrap(str(c).replace("\n", " "), 16)) for c in df.columns]
    ax.axis("off")
    t = ax.table(cellText=cellules, rowLabels=[str(i) for i in df.index], colLabels=entetes,
                 cellLoc="center", rowLoc="left", bbox=[0.17, 0, 0.83, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(taille)
    n_ent = max(e.count("\n") + 1 for e in entetes)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor("#dde6f0")
            c.set_text_props(weight="bold")
            c.set_height(c.get_height() * (0.6 + 0.45 * n_ent))
    for col, regle in (meilleurs or {}).items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() == 0:
            continue
        if regle == "abs":
            gagnants = s.index[np.isclose(s.abs(), s.abs().min())]
        else:
            gagnants = s.index[np.isclose(s, s.min() if regle == "min" else s.max())]
        j = list(df.columns).index(col)
        for idx in gagnants:
            i = list(df.index).index(idx) + 1
            t[i, j].set_facecolor("#c8e6c9")
            t[i, j].set_text_props(weight="bold")
    return n_ent


def table_png(df, nom, titre, note="", meilleurs=None, largeur_col=None, fmt=None):
    """Tableau lisible en PNG (une figure = un tableau, sans espace perdu)."""
    n_l, n_c = df.shape
    larg = largeur_col or 1.9
    n_ent = max(len(str(c)) // 16 + 1 + str(c).count("\n") for c in df.columns)
    h_table = 0.42 * n_l + 0.35 * (1 + n_ent)
    h_note = 0.28 * (note.count("\n") + 1) + 0.25 if note else 0.1
    fig = plt.figure(figsize=(2.9 / 0.83 * 0.83 + larg * n_c + 0.6, h_table + 0.7 + h_note))
    H = h_table + 0.7 + h_note
    ax = fig.add_axes([0.01, h_note / H, 0.98, h_table / H])
    _dessiner_table(ax, df, meilleurs, fmt)
    fig.text(0.01, 1 - 0.25 / H, titre, fontsize=14, weight="bold", va="top")
    if note:
        fig.text(0.01, 0.04 / H, note, fontsize=10.5, va="bottom", color="#333333")
    fig.savefig(os.path.join(FIG, nom), bbox_inches=None)
    plt.close(fig)


print("=== ÉTAPE 8 : TABLEAUX ET VISUELS POUR LE POWERPOINT ===\n")
r = charger(DONNEES, "rendements_mensuels.csv")[ACTIFS]
X = charger(DONNEES, "features.csv")
y = charger(DONNEES, "cibles.csv")                                   # prime de risque, décimal
p_test = {"brut": charger(RESULTATS, "04_predictions_test.csv"),
          "ajusté": charger(RESULTATS, "04_predictions_ajustees.csv")}
p_val = {"brut": charger(RESULTATS, "04_predictions_validation.csv"),
         "ajusté": charger(RESULTATS, "04_predictions_validation_ajustees.csv")}
reglages = pd.read_csv(os.path.join(RESULTATS, "04_reglages.csv"))
k = pd.read_csv(os.path.join(RESULTATS, "04_retrecissement.csv"), index_col=0)
details = pd.read_csv(os.path.join(RESULTATS, "05_details_backtests.csv"), parse_dates=["Date"])
poids = pd.read_csv(os.path.join(RESULTATS, "05_poids_tous_profils.csv"), parse_dates=["Date"])
poids_ref = pd.read_csv(os.path.join(RESULTATS, "05_poids_references.csv"), parse_dates=["Date"])
METHODE = pd.read_csv(os.path.join(RESULTATS, "05_methode_covariance.csv"), index_col=0).iloc[0, 0]
mois_test = p_test["ajusté"].index.unique().sort_values()
mois_val = p_val["brut"].index.unique().sort_values()
periode_test = f"{mois_test[0]:%m/%Y} - {mois_test[-1]:%m/%Y}"


def w_de(vol, strat):
    if strat in REFS:
        t = poids_ref[poids_ref["Stratégie"] == strat]
    else:
        t = poids[(poids["Vol cible"] == f"{vol:.0%}") & (poids["Modèle"] == strat)]
    return t.set_index("Date")[ACTIFS].loc[mois_test]


def bt_de(vol, strat):
    t = details[(details["Vol cible"] == f"{vol:.0%}") & (details["Stratégie"] == strat)]
    return t.set_index("Date").loc[mois_test]


def primes(tab, nom):
    return tab.pivot_table(index=tab.index, columns="Actif", values=nom)[ACTIFS_RISQUES]


# =============================================================================
# 1. VÉRIFICATION DU PROTOCOLE
# =============================================================================
controles = []
# 1a. la cible est bien la prime de risque = rendement de l'actif - cash
ecart_cible = (y[ACTIFS_RISQUES] - r.loc[y.index, ACTIFS_RISQUES].sub(r.loc[y.index, "Cash"], axis=0)).abs().max().max()
controles.append(("Cible = rendement de l'actif - cash (écart max)", f"{ecart_cible:.1e}"))
# 1b. réel des prévisions = cible
ecart_reel = max((p_test["brut"]["Réel"].values -
                  y.loc[p_test["brut"].index, :].values[np.arange(len(p_test["brut"])),
                  [ACTIFS_RISQUES.index(a) for a in p_test["brut"]["Actif"]]]).__abs__().max(), 0)
controles.append(("Colonne « Réel » des prévisions = cible (écart max)", f"{ecart_reel:.1e}"))
# 1c / 1d. optimiseur : rendement attendu = cash + prime ajustée ; réel = w.r - frais
ecarts_est, ecarts_reel, ecarts_rot = [], [], []
for vol in VOL_CIBLES:
    for strat in STRATS + REFS:
        w, bt = w_de(vol, strat), bt_de(vol, strat)
        if strat in STRATS:
            mu = primes(p_test["ajusté"], strat).loc[mois_test].add(r.loc[mois_test, "Cash"], axis=0)
            mu["Cash"] = r.loc[mois_test, "Cash"]
            ecarts_est.append((w.values * mu[ACTIFS].values).sum(1) - bt["Estimé"].values)
        rot = [0.0]
        for i in range(1, len(mois_test)):
            rot.append(np.abs(w.iloc[i].values - deriver(w.iloc[i - 1].values, r.loc[mois_test[i - 1]].values)).sum())
        ecarts_rot.append(np.array(rot) - bt["Rotation"].values)
        ecarts_reel.append((w.values * r.loc[mois_test, ACTIFS].values).sum(1)
                           - COUT_TRANSACTION * bt["Rotation"].values - bt["Réel"].values)
controles.append(("Estimé du backtest = poids x (cash + prime ajustée) (écart max)",
                  f"{np.abs(np.concatenate(ecarts_est)).max():.1e}"))
controles.append(("Rotation = |poids décidés - poids dérivés| (écart max)",
                  f"{np.abs(np.concatenate(ecarts_rot)).max():.1e}"))
controles.append(("Réel = poids x rendements - 0,10 % x rotation (écart max)",
                  f"{np.abs(np.concatenate(ecarts_reel)).max():.1e}"))

n_train = int((X.index <= FIN_TRAIN).sum())
protocole = pd.DataFrame([
    ("Fréquence effective", f"{FREQ_TXT} (fin de mois), {PERIODES_PAR_AN} périodes par an"),
    ("Cible prédite", "prime de risque du mois suivant = rendement simple de l'actif - T-bill 3 mois"),
    ("Actifs risqués", ", ".join(ACTIFS_RISQUES) + " (+ Cash, rendement connu d'avance)"),
    ("Variables", f"{X.shape[1]} variables, toutes décalées d'un mois (connues à la décision)"),
    ("Modèles", ", ".join(MODELES)),
    ("Apprentissage initial", f"{X.index[0]:%m/%Y} - {pd.Timestamp(FIN_TRAIN):%m/%Y} ({n_train} mois)"),
    ("Validation", f"{mois_val[0]:%m/%Y} - {mois_val[-1]:%m/%Y} ({len(mois_val)} mois), "
                   f"walk-forward annuel : {len(mois_val) // 12} fenêtres"),
    ("Test final", f"{periode_test} ({len(mois_test)} mois), réentraînement annuel, réglages figés"),
    ("Choisi sur la validation", "hyperparamètres, coefficient k, méthode de covariance"),
    ("Appris sur le train seulement", "stationnarisation, retrait des doublons, standardisation"),
    ("Combinaison", "moyenne simple des 3 modèles ML (aucun poids estimé)"),
    ("Volatilités cibles", ", ".join(f"{v:.0%}" for v in VOL_CIBLES)),
    ("Covariance", f"{METHODE}, 60 mois passés"),
    ("Frais", f"{COUT_TRANSACTION:.2%} du montant échangé, payés sur l'écart avec les poids dérivés"),
    ("Optimiseur", "max w.(cash + prime prévue ajustée) - frais, sous w'Σw <= cible², mandat"),
] + controles, columns=["Élément", "Valeur"]).set_index("Élément")
protocole.to_csv(os.path.join(RES, "08_protocole_et_controles.csv"))
table_png(protocole, "08_protocole_et_controles.png", "Protocole vérifié et contrôles de cohérence",
          largeur_col=10.5)
print(protocole.to_string(), "\n")


# =============================================================================
# 2. CROSS-VALIDATION CHRONOLOGIQUE
# =============================================================================
annees_val = sorted(mois_val.year.unique())
annees_test = sorted(mois_test.year.unique())
r_brut = charger(DONNEES, "rendements_mensuels.csv")
fenetres = []
for i, an in enumerate(annees_val, 1):
    tr = X.index[X.index < pd.Timestamp(f"{an}-01-01")]
    va = X.index[X.index.year == an]
    fenetres.append({"Fenêtre": f"V{i}", "Début apprentissage": f"{tr[0]:%m/%Y}",
                     "Fin apprentissage": f"{tr[-1]:%m/%Y}", "Obs. apprentissage": len(tr),
                     "Début validation": f"{va[0]:%m/%Y}", "Fin validation": f"{va[-1]:%m/%Y}",
                     "Obs. validation": len(va)})
tr = X.index[X.index <= FIN_VALIDATION]
fenetres.append({"Fenêtre": "Test final", "Début apprentissage": f"{tr[0]:%m/%Y}",
                 "Fin apprentissage": f"{tr[-1]:%m/%Y} puis +1 an chaque année",
                 "Obs. apprentissage": f"{len(tr)} -> {int((X.index < mois_test[-1].replace(month=1, day=1)).sum())}",
                 "Début validation": f"{mois_test[0]:%m/%Y}", "Fin validation": f"{mois_test[-1]:%m/%Y}",
                 "Obs. validation": len(mois_test)})
fenetres = pd.DataFrame(fenetres).set_index("Fenêtre")
fenetres = fenetres.rename(columns={"Début validation": "Début évaluation", "Fin validation": "Fin évaluation",
                                    "Obs. validation": "Obs. évaluation"})
fenetres.to_csv(os.path.join(RES, "08_fenetres_cross_validation.csv"))
note_f = (f"Effectifs après préparation des données : rendements bruts disponibles dès {r_brut.index[0]:%m/%Y}, "
          f"premières variables complètes en {X.index[0]:%m/%Y}\n(12 mois de momentum + 12 mois d'écart à la moyenne "
          f"et décalage d'un mois). {len(X)} mois au total, aucune valeur manquante.")
table_png(fenetres, "08_tableau_fenetres_cv.png",
          "Fenêtres de validation chronologique (walk-forward élargi, réentraînement chaque 1er janvier)",
          note=note_f, largeur_col=2.3, fmt={"Obs. apprentissage": "{:.0f}", "Obs. évaluation": "{:.0f}"})

# A. Frise chronologique
fig, ax = plt.subplots(figsize=(15, 7.5))
lignes = list(range(len(annees_val), 0, -1))
debut = X.index[0]
for (an, ligne) in zip(annees_val, lignes):
    d_val = pd.Timestamp(f"{an}-01-01")
    ax.barh(ligne, d_val - debut, left=debut, color=BLEU, height=0.6)
    ax.barh(ligne, pd.Timestamp(f"{an + 1}-01-01") - d_val, left=d_val, color=ORANGE, height=0.6)
    ax.text(debut - pd.DateOffset(months=6), ligne, f"V{an - annees_val[0] + 1} ({an})", ha="right", va="center", fontsize=12)
d_test = pd.Timestamp(f"{annees_test[0]}-01-01")
ax.barh(-0.6, d_test - debut, left=debut, color=BLEU, height=0.6, alpha=0.45)
ax.barh(-0.6, mois_test[-1] + pd.DateOffset(days=1) - d_test, left=d_test, color=GRIS, height=0.6)
ax.text(debut - pd.DateOffset(months=6), -0.6, "Test final", ha="right", va="center", fontsize=12, weight="bold")
ax.axhline(0.2, color="black", linewidth=0.8, linestyle="--")
ax.axvline(pd.Timestamp(FIN_VALIDATION), color="black", linewidth=1)
ax.set_yticks([])
ax.set_ylim(-1.3, len(annees_val) + 0.8)
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(debut - pd.DateOffset(years=5), mois_test[-1] + pd.DateOffset(months=6))
ax.grid(alpha=0.3, axis="x")
ax.legend(handles=[Patch(color=BLEU, label="Apprentissage (tout le passé)"),
                   Patch(color=ORANGE, label="Validation (1 an, choix des réglages et de k)"),
                   Patch(color=GRIS, label=f"Test final {periode_test} (réglages figés, réentraînement annuel)")],
          loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=11, frameon=False)
ax.set_title("Validation chronologique : on apprend sur le passé, on évalue l'année suivante")
sauver(fig, "08_frise_cross_validation.png")

# C. Stabilité des prévisions (brutes, réglages retenus) par fenêtre
stab = []
for actif in ACTIFS_RISQUES:
    p = p_val["brut"][p_val["brut"]["Actif"] == actif]
    for an in annees_val:
        q = p[p.index.year == an]
        rmse_ref = np.sqrt(((q[REFERENCE] - q["Réel"]) ** 2).mean())
        for nom in MODELES_ML + ["Combinaison"]:
            rmse = np.sqrt(((q[nom] - q["Réel"]) ** 2).mean())
            stab.append({"Actif": actif, "Fenêtre": an, "Modèle": nom,
                         "Amélioration RMSE (%)": 100 * (1 - rmse / rmse_ref)})
stab = pd.DataFrame(stab)
stab.round(2).to_csv(os.path.join(RES, "08_stabilite_validation.csv"), index=False)
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
for ax, actif in zip(axes, ACTIFS_RISQUES):
    s = stab[stab["Actif"] == actif].pivot(index="Fenêtre", columns="Modèle", values="Amélioration RMSE (%)")
    for nom in MODELES_ML + ["Combinaison"]:
        ax.plot(s.index, s[nom], marker="o", color=COULEURS[nom], linewidth=2, label=nom)
    ax.axhline(0, color="black", linewidth=2)
    ax.set_title(actif)
    ax.set_xticks(annees_val, [f"V{i}\n{a}" for i, a in enumerate(annees_val, 1)], fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Amélioration de la RMSE vs moyenne historique")
axes[0].legend(loc="lower left", fontsize=10)
fig.suptitle("Stabilité des prévisions : 100 x (1 - RMSE modèle / RMSE moyenne historique), par fenêtre "
             "de validation\n> 0 % = erreur plus faible que la moyenne historique. Prévisions brutes, "
             "réglages retenus sur l'ensemble de la validation", fontsize=14)
fig.tight_layout()
sauver(fig, "08_stabilite_previsions_validation.png")
gagnees = stab.assign(pos=stab["Amélioration RMSE (%)"] > 0).groupby(["Actif", "Modèle"])["pos"].sum()
print("Fenêtres de validation (sur 10) où le modèle bat la moyenne historique :")
print(gagnees.unstack().to_string(), "\n")


# =============================================================================
# 3. ERREURS DE PRÉVISION
# =============================================================================
def mesures(p, ref):
    """p : prévisions (colonnes modèles + Réel), ref : moyenne historique BRUTE (passé seulement)."""
    out = {}
    for nom in MODELES:
        e = p[nom] - p["Réel"]
        out[nom] = {"MAE (pb)": e.abs().mean() * 1e4, "RMSE (pb)": np.sqrt((e ** 2).mean()) * 1e4,
                    "Biais (pb)": e.mean() * 1e4,
                    "R² oos (%)": 100 * (1 - (e ** 2).sum() / ((ref - p["Réel"]) ** 2).sum())}
    return pd.DataFrame(out).T


erreurs = []
regles = {"MAE (pb)": "min", "RMSE (pb)": "min", "Biais (pb)": "abs", "R² oos (%)": "max"}
for ens, pp in [("Validation", p_val), ("Test", p_test)]:
    for actif in ACTIFS_RISQUES:
        blocs = {}
        for version in ["brut", "ajusté"]:
            p = pp[version][pp[version]["Actif"] == actif]
            ref = pp["brut"][pp["brut"]["Actif"] == actif][REFERENCE]
            m = mesures(p, ref)
            blocs[version] = m
            m2 = m.copy()
            m2.insert(0, "Fin", f"{p.index[-1]:%m/%Y}")
            m2.insert(0, "Début", f"{p.index[0]:%m/%Y}")
            m2.insert(0, "Obs.", len(p))
            m2.insert(0, "Version", "Brute" if version == "brut" else "Ajustée (optimiseur)")
            m2.insert(0, "Actif", actif)
            m2.insert(0, "Ensemble", ens)
            erreurs.append(m2.rename_axis("Modèle").reset_index())
        # PNG : un tableau par actif et par ensemble (brutes en haut, ajustées en bas)
        p = pp["brut"][pp["brut"]["Actif"] == actif]
        fig, axs = plt.subplots(2, 1, figsize=(12.5, 7.2), gridspec_kw={"hspace": 0.45})
        for ax, version, titre in zip(axs, ["brut", "ajusté"],
                                      ["Prévisions brutes", "Prévisions ajustées (rétrécissement k + prime >= 0), utilisées par l'optimiseur"]):
            _dessiner_table(ax, blocs[version], regles)
            ax.set_title(titre, fontsize=13, loc="left", weight="bold")
        fig.suptitle(f"{actif} - erreurs de prévision, {ens.lower()} {p.index[0]:%m/%Y} - {p.index[-1]:%m/%Y} "
                     f"({len(p)} mois)", fontsize=15, weight="bold")
        fig.text(0.01, -0.06, f"Cible : prime de risque {FREQ_TXT} ({actif} - cash). MAE, RMSE et biais en points de base "
                 f"par {UNITE} ; biais = prévision - réalisé.\nR² oos = 1 - Σ erreurs² modèle / Σ erreurs² moyenne "
                 f"historique brute (calculée avec le passé seulement), en %. Vert = meilleure valeur."
                 + ("\nValidation : réglages et k choisis sur ces mêmes mois -> scores optimistes."
                    if ens == "Validation" else ""), fontsize=10.5)
        fig.tight_layout()
        sauver(fig, f"08_erreurs_{actif}_{ens.lower()}.png")
erreurs = pd.concat(erreurs)
erreurs.round(2).to_csv(os.path.join(RES, "08_erreurs_prevision_actifs.csv"), index=False)

# Effet de la correction de référence pour le R² ajusté (04 utilisait la moyenne historique tronquée)
ancien = pd.read_csv(os.path.join(RESULTATS, "04_scores_test.csv"))
comp = erreurs[(erreurs["Ensemble"] == "Test") & (erreurs["Version"] != "Brute")][["Actif", "Modèle", "R² oos (%)"]]
comp = comp.merge(ancien[["Actif", "Modèle", "R2 oos ajusté (%)"]], on=["Actif", "Modèle"])
comp.columns = ["Actif", "Modèle", "R² ajusté, réf. brute (%)", "R² ajusté, réf. tronquée (04) (%)"]
comp.round(2).to_csv(os.path.join(RES, "08_correction_reference_r2.csv"), index=False)
print("Test, R² oos des prévisions ajustées (référence brute vs tronquée) :")
print(comp.round(2).to_string(index=False), "\n")

# Erreurs au niveau des portefeuilles (mêmes poids, mêmes frais)
hist_brut = primes(p_test["brut"], REFERENCE).loc[mois_test]
port_err, series_port = [], {}
for vol in VOL_CIBLES:
    lignes = {}
    for strat in STRATS:
        w, bt = w_de(vol, strat), bt_de(vol, strat)
        frais = COUT_TRANSACTION * bt["Rotation"]
        prevu = bt["Estimé"] - frais                                   # même convention de frais
        mu_ref = hist_brut.add(r.loc[mois_test, "Cash"], axis=0)
        mu_ref["Cash"] = r.loc[mois_test, "Cash"]
        prevu_ref = (w.values * mu_ref[ACTIFS].values).sum(1) - frais
        e = prevu - bt["Réel"]
        lignes[strat] = {"MAE (pb)": e.abs().mean() * 1e4, "RMSE (pb)": np.sqrt((e ** 2).mean()) * 1e4,
                         "Biais (pb)": e.mean() * 1e4,
                         "R² oos (%)": 100 * (1 - (e ** 2).sum() / ((prevu_ref - bt["Réel"]) ** 2).sum())}
        series_port[(vol, strat)] = pd.DataFrame({"Estimé": prevu, "Réalisé": bt["Réel"]})
    t = pd.DataFrame(lignes).T
    t.insert(0, "Obs.", len(mois_test))
    t.to_csv(os.path.join(RES, f"08_erreurs_portefeuilles_{suffixe(vol)}.csv"))
    port_err.append(t.assign(**{"Vol cible": f"{vol:.0%}"}))
    table_png(t, f"08_erreurs_portefeuilles_{suffixe(vol)}_test.png",
              f"Erreurs de prévision des portefeuilles - vol cible {vol:.0%}, test {periode_test}",
              note=("Prévu = poids décidés x (cash + primes ajustées) - frais ; réalisé = rendement net. Pb par mois ; "
                    "biais = prévu - réalisé.\nR² : référence = mêmes poids x moyennes historiques disponibles à "
                    "chaque date, mêmes frais. Vert = meilleure valeur."),
              meilleurs=regles, fmt={"Obs.": "{:.0f}"}, largeur_col=1.9)
pd.concat(port_err).to_csv(os.path.join(RES, "08_erreurs_portefeuilles_tous_profils.csv"))


# =============================================================================
# 4. PERFORMANCES FINALES, POIDS MOYENS, FAISABILITÉ
# =============================================================================
synth = []
for vol in VOL_CIBLES:
    rend = pd.DataFrame({s: bt_de(vol, s)["Réel"] for s in STRATS + REFS})
    st = statistiques(rend, r.loc[mois_test, "Cash"])
    rot = pd.Series({s: bt_de(vol, s)["Rotation"].mean() for s in STRATS + REFS})
    couts = pd.Series({s: (COUT_TRANSACTION * bt_de(vol, s)["Rotation"]).sum() for s in STRATS + REFS})
    t = pd.DataFrame({"Rendement net annualisé (%)": st["Rendement annuel"] * 100,
                      "Volatilité réalisée (%)": st["Volatilité"] * 100,
                      "Sharpe": st["Sharpe"], "Drawdown max (%)": st["Max drawdown"] * 100,
                      "Rotation moyenne / mois (%)": rot * 100,
                      "Coûts cumulés (% du capital)": couts * 100})
    t.to_csv(os.path.join(RES, f"08_performances_{suffixe(vol)}.csv"))
    synth.append(t.assign(**{"Vol cible": f"{vol:.0%}"}))
    table_png(t.round(2), f"08_performances_{suffixe(vol)}_test.png",
              f"Performances après frais - vol cible {vol:.0%}, test {periode_test} ({len(mois_test)} mois)",
              note=(f"Mêmes dates, mandat, frais ({COUT_TRANSACTION:.2%}) et covariance ({METHODE}) pour toutes les stratégies. "
                    "Équipondéré et variance minimale n'ont pas de cible :\nleur volatilité réalisée est indiquée. "
                    "Coûts cumulés = Σ 0,10 % x rotation mensuelle (en % du capital de chaque mois, somme simple) ; "
                    "achat initial non facturé."),
              meilleurs={"Rendement net annualisé (%)": "max", "Sharpe": "max", "Drawdown max (%)": "max"},
              fmt={c: "{:.2f}" for c in t.columns}, largeur_col=2.1)
pd.concat(synth).to_csv(os.path.join(RES, "08_performances_tous_profils.csv"))

faisab = []
for vol in VOL_CIBLES:
    for strat in STRATS + REFS:
        w, bt = w_de(vol, strat), bt_de(vol, strat)
        vol_ex = np.array([np.sqrt(w.loc[d].values @ covariance(r.loc[:d].iloc[:-1], METHODE) @ w.loc[d].values)
                           for d in mois_test])
        repli = bt["Repli"].astype(bool).values
        depass = (vol_ex > vol + 1e-4) & ~repli if strat in STRATS else np.zeros(len(vol_ex), bool)
        faisab.append({"Vol cible": f"{vol:.0%}", "Stratégie": strat,
                       **{f"{a} (%)": w[a].mean() * 100 for a in ACTIFS},
                       "Mois en repli (%)": repli.mean() * 100 if strat in STRATS else np.nan,
                       "Vol ex ante moyenne (%)": vol_ex.mean() * 100,
                       "Vol ex ante max hors repli (%)": (vol_ex[~repli].max() * 100 if (~repli).any() else np.nan),
                       "Dépassements du plafond hors repli": int(depass.sum()) if strat in STRATS else np.nan,
                       "Vol réalisée (%)": bt["Réel"].std() * np.sqrt(PERIODES_PAR_AN) * 100})
faisab = pd.DataFrame(faisab)
faisab.round(2).to_csv(os.path.join(RES, "08_poids_moyens_et_faisabilite.csv"), index=False)
for vol in VOL_CIBLES:
    t = faisab[faisab["Vol cible"] == f"{vol:.0%}"].drop(columns="Vol cible").set_index("Stratégie")
    t.columns = [c.replace(" hors repli", "\nhors repli").replace("Vol ex ante", "Vol ex ante").replace("Mois en repli", "Mois en\nrepli")
                 .replace("Dépassements du plafond", "Dépassements\nplafond") for c in t.columns]
    table_png(t, f"08_poids_faisabilite_{suffixe(vol)}_test.png",
              f"Poids moyens et faisabilité - vol cible {vol:.0%}, test {periode_test}",
              note=("Repli = cible inatteignable dans le mandat -> portefeuille de variance minimale. Vol ex ante = "
                    f"racine(w'Σw) avec la covariance {METHODE} estimée au moment de la décision."),
              fmt={c: ("{:.0f}" if "Dépassements" in c else "{:.1f}") for c in t.columns}, largeur_col=1.75)
print("Poids moyens et faisabilité :")
print(faisab.round(1).to_string(index=False), "\n")


# =============================================================================
# 5. NOUVEAUX GRAPHIQUES
# =============================================================================
ecarts_finaux = {}
for vol in VOL_CIBLES:
    # A. Écart de capital net face à la moyenne historique
    rend = pd.DataFrame({s: bt_de(vol, s)["Réel"] for s in STRATS})
    cap = (1 + rend).cumprod()
    rel = 100 * (cap.div(cap[REFERENCE], axis=0) - 1)
    autres = [s for s in STRATS if s != REFERENCE]
    ecarts_finaux[f"{vol:.0%}"] = rel[autres].iloc[-1]
    bas, haut = min(rel[autres].min().min(), 0), max(rel[autres].max().max(), 0)
    marge = max(0.08 * (haut - bas), 0.1)
    fig, ax = plt.subplots(figsize=(14, 7))
    pos = _positions_etiquettes({s: rel[s].iloc[-1] for s in autres}, 0.05 * (haut - bas + 2 * marge))
    for s in autres:
        ax.plot(rel.index, rel[s], color=COULEURS[s], linewidth=2.2, label=s)
        ax.annotate(f"{rel[s].iloc[-1]:+.1f} %", xy=(rel.index[-1], pos[s]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=COULEURS[s], fontsize=13, weight="bold")
    ax.axhline(0, color=COULEURS[REFERENCE], linewidth=2.5, label="Moyenne historique (référence, 0 %)")
    ax.set_ylim(bas - marge, haut + marge)
    ax.set_xlim(rel.index[0], rel.index[-1] + pd.DateOffset(months=14))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1 if haut - bas < 5 else 0))
    ax.set_ylabel("Écart de capital vs moyenne historique")
    ax.set_title(f"Écart de capital net face à la moyenne historique\nTest {periode_test}, volatilité cible "
                 f"{vol:.0%}, après frais")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.text(0.01, -0.02, "Note : écart RELATIF de capital = 100 x (capital de la stratégie / capital de la moyenne "
             "historique - 1), et non un écart de rendement annuel en points.", fontsize=11)
    sauver(fig, f"08_ecart_capital_{suffixe(vol)}_test.png")

    # B. Rendement 12 mois glissants estimé vs réalisé  /  C. erreur moyenne glissante
    glis, err = {}, {}
    for s in STRATS:
        d = series_port[(vol, s)]
        glis[s] = 100 * ((1 + d).rolling(FENETRE).apply(np.prod, raw=True) - 1)
        err[s] = 1e4 * (d["Estimé"] - d["Réalisé"]).rolling(FENETRE).mean()
    pd.concat(glis, axis=1).dropna().round(3).to_csv(os.path.join(RES, f"08_rendement_12m_{suffixe(vol)}.csv"))
    pd.DataFrame(err).dropna().round(2).to_csv(os.path.join(RES, f"08_erreur_moyenne_12m_{suffixe(vol)}.csv"))

    lo = min(g.min().min() for g in glis.values())
    hi = max(g.max().max() for g in glis.values())
    m = 0.06 * (hi - lo)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), sharex=True)
    for ax, s in zip(axes.ravel(), STRATS):
        g = glis[s].dropna()
        ax.plot(g.index, g["Estimé"], "--", color=BLEU, linewidth=2, label="Estimé")
        ax.plot(g.index, g["Réalisé"], color=ORANGE, linewidth=2, label="Réalisé")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylim(lo - m, hi + m)
        ax.set_title(s, color=COULEURS[s], weight="bold")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Rendement composé sur {FENETRE} {UNITES}")
    axes[1, 2].axis("off")
    axes[1, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", fontsize=14, frameon=False)
    axes[1, 2].text(0, 0.62, f"Chaque point = 100 x (Π(1 + r) - 1) sur les\n{FENETRE} derniers {UNITES}, rendements "
                    "nets de frais.\n\nL'estimé agrège les {f} prévisions\nmensuelles successives faites pendant\n"
                    "la fenêtre : ce n'est PAS une prévision\nà 12 mois faite au début de celle-ci.".replace("{f}", str(FENETRE)),
                    fontsize=12, va="top", transform=axes[1, 2].transAxes)
    fig.suptitle(f"Portefeuille : rendement estimé et réalisé sur {FENETRE} {UNITES} glissants - vol cible "
                 f"{vol:.0%}, test {periode_test}", fontsize=16)
    fig.tight_layout()
    sauver(fig, f"08_rendement_12m_estime_realise_{suffixe(vol)}_test.png")

    lo = min(e.min() for e in err.values())
    hi = max(e.max() for e in err.values())
    m = 0.08 * (hi - lo)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), sharex=True)
    for ax, s in zip(axes.ravel(), STRATS):
        e = err[s].dropna()
        ax.plot(e.index, e, color="black", linewidth=1.8)
        ax.fill_between(e.index, e, 0, where=e > 0, color="red", alpha=0.25, interpolate=True)
        ax.fill_between(e.index, e, 0, where=e < 0, color="blue", alpha=0.25, interpolate=True)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylim(min(lo - m, -m), max(hi + m, m))
        ax.set_title(f"{s}  (moyenne {(series_port[(vol, s)]['Estimé'] - series_port[(vol, s)]['Réalisé']).mean() * 1e4:+.0f} pb)",
                     color=COULEURS[s], weight="bold")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Erreur moyenne de prévision,\npb par {UNITE}")
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles=[Patch(color="red", alpha=0.3, label="Surestimation (estimé > réalisé)"),
                               Patch(color="blue", alpha=0.3, label="Sous-estimation (estimé < réalisé)")],
                      loc="upper left", fontsize=13, frameon=False)
    axes[1, 2].text(0, 0.62, f"Erreur du {UNITE} = rendement prévu - rendement réalisé\n(nets de frais), moyenne sur "
                    f"{FENETRE} {UNITES} x 10 000.\n\nLecture : +10 pb = surestimation moyenne de\n0,10 point de % "
                    f"par {UNITE} sur la fenêtre.", fontsize=12, va="top", transform=axes[1, 2].transAxes)
    fig.suptitle(f"Erreur moyenne de prévision du portefeuille sur {FENETRE} {UNITES} glissants - vol cible "
                 f"{vol:.0%}, test {periode_test}", fontsize=16)
    fig.tight_layout()
    sauver(fig, f"08_erreur_moyenne_12m_{suffixe(vol)}_test.png")

ecarts_finaux = pd.DataFrame(ecarts_finaux)
ecarts_finaux.round(2).to_csv(os.path.join(RES, "08_ecart_capital_final.csv"))
print("Écart de capital final vs moyenne historique (%) :")
print(ecarts_finaux.round(1).to_string())
print(f"\nFichiers : {len(os.listdir(FIG))} figures dans {FIG}, "
      f"{len(os.listdir(RES))} tableaux dans {RES}")
