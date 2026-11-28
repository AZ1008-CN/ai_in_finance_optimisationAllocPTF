# =============================================================================
# OUTILS.PY : paramètres et fonctions communs à tous les scripts
# =============================================================================
# Ce fichier ne se lance pas tout seul : les scripts 01 à 07 et tests.py
# l'importent avec   from outils import ...   Il doit rester dans le même dossier.
# Pour changer un réglage du projet (dates, mandat, profils de risque...), c'est ICI.
#
# CONVENTIONS (identiques dans tout le projet) :
#   - rendements SIMPLES  r_t = P_t / P_t-1 - 1 (ils s'additionnent entre actifs
#     d'un portefeuille, contrairement aux rendements logarithmiques) ;
#   - données MENSUELLES (fin de mois), annualisation avec 12 mois :
#       rendement moyen x 12, volatilité x racine(12), variance/covariance x 12 ;
#   - "Rendement annuel" = rendement GÉOMÉTRIQUE (ce que l'investisseur a vraiment
#     gagné par an) ; Sharpe et Sortino = moyenne ARITHMÉTIQUE des rendements en
#     excès du cash (convention standard de ces ratios) ;
#   - le modèle prévoit la PRIME DE RISQUE = rendement de l'actif - rendement du cash.
# =============================================================================

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")      # masque les avertissements techniques


# -----------------------------------------------------------------------------
# 1. DOSSIERS DU PROJET (créés automatiquement)
# -----------------------------------------------------------------------------
DOSSIER = os.path.dirname(os.path.abspath(__file__))     # src/ : les scripts
RACINE = os.path.dirname(DOSSIER)                         # racine du dépôt GitHub
BRUTES = os.path.join(RACINE, "data", "raw")              # données téléchargées, non modifiées
DONNEES = os.path.join(RACINE, "data", "processed")       # données nettoyées, variables et cibles
RESULTATS = os.path.join(RACINE, "outputs", "tables")     # tableaux de résultats (CSV)
# graphiques (PNG) : un sous-dossier par étape, du nom du script lancé (ex. figures/05_optimisation/)
_ETAPE = os.path.splitext(os.path.basename(sys.argv[0]))[0]
FIGURES = os.path.join(RACINE, "outputs", "figures", _ETAPE if _ETAPE[:2].isdigit() else "")

for d in [BRUTES, DONNEES, RESULTATS, FIGURES]:
    os.makedirs(d, exist_ok=True)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


# -----------------------------------------------------------------------------
# 2. PARAMÈTRES DU PROJET
# -----------------------------------------------------------------------------
TELECHARGER = False    # False = instantané figé de donnees/brutes/ (résultats reproductibles) ; True = mettre à jour depuis internet

ACTIFS_RISQUES = ["SP500", "Obligations", "Or"]   # actifs dont on prévoit la prime de risque
ACTIFS = ACTIFS_RISQUES + ["Cash"]                 # + le cash (T-bill, rendement connu d'avance)

FREQUENCE = "ME"           # données mensuelles, arrêtées en fin de mois
PERIODES_PAR_AN = 12

# Découpage dans le temps (cours séance 3, slides 72-73 : "Past -> Future")
FIN_TRAIN = "2004-12-31"        # Train      : 1981 -> 2004 (le modèle apprend, 24 ans)
FIN_VALIDATION = "2014-12-31"   # Validation : 2005 -> 2014 (on choisit TOUS les réglages ;
                                #              contient la crise de 2008)
                                # Test       : 2015 -> aujourd'hui (mesuré une seule fois)

# Mandat de gestion : poids minimum et maximum de chaque actif (pas de vente à découvert)
BORNES = {"SP500": (0.20, 0.80), "Obligations": (0.10, 0.60),
          "Or": (0.00, 0.30), "Cash": (0.00, 0.25)}     # or : 30 % maximum (20 % dans les versions précédentes)
BORNES_LARGES = {a: (0.0, 1.0) for a in ACTIFS}     # robustesse : simple interdiction du short

class VolSansContrainte(float):
    """Plafond de volatilité de 100 % : jamais atteint, donc AUCUNE contrainte de risque
    (le mandat, lui, reste appliqué)."""
    def __format__(self, spec):
        return "sans contrainte"


SANS_CONTRAINTE = VolSansContrainte(1.0)
# 5 profils : prudent, équilibré, dynamique, offensif, et mandat seul (sans plafond de volatilité)
VOL_CIBLES = [0.05, 0.08, 0.11, 0.15, SANS_CONTRAINTE]
VOL_GRAPHIQUE = 0.08              # profil utilisé pour les graphiques
COUT_TRANSACTION = 0.001          # 0,10 % du montant échangé
AVERSION_RISQUE = 3               # investisseur moyenne-variance (calcul du CER)

FENETRE_COV = 60                  # 5 ans de données mensuelles pour estimer le risque
DEMI_VIE_EWMA = 12                # EWMA : le poids d'un mois est divisé par 2 chaque année
METHODES_COV = ["Échantillon 5 ans", "EWMA", "Ledoit-Wolf"]   # choisie sur la validation


# -----------------------------------------------------------------------------
# 3. LES MODÈLES (cours séance 4 ; guide du prof, "Step 5 - Modeling")
# -----------------------------------------------------------------------------
#   Moyenne historique  : méthode classique, seuil à battre (baseline)
#   Régression linéaire : relation linéaire entre variables et prime de risque
#   Ridge               : régression linéaire PÉNALISÉE, limite le sur-apprentissage
#   Random Forest       : 200 arbres de décision moyennés, capte le non linéaire
#   Combinaison         : moyenne des 3 modèles ML (les erreurs se compensent)
MODELES_ML = ["Régression linéaire", "Ridge", "Random Forest"]
MODELES = ["Moyenne historique"] + MODELES_ML + ["Combinaison"]

GRILLES = {   # réglages testés sur la validation
    "Régression linéaire": [{}],
    "Ridge":               [{"alpha": a} for a in [1, 10, 100, 1000, 10000]],
    "Random Forest":       [{"max_depth": p, "min_samples_leaf": f} for p in [2, 3] for f in [10, 30]],
}


def construire(nom, reglage):
    """Crée un modèle non entraîné. StandardScaler (séance 3, slide 36) : variables
    ramenées à moyenne 0 / écart-type 1, appris sur l'entraînement seulement ;
    les coefficients deviennent comparables entre eux."""
    if nom == "Régression linéaire":
        return make_pipeline(StandardScaler(), LinearRegression())
    if nom == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(**reglage))
    if nom == "Random Forest":
        return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, **reglage)
    raise ValueError(nom)


# -----------------------------------------------------------------------------
# 4. FONCTIONS GÉNÉRALES
# -----------------------------------------------------------------------------
def charger(dossier, nom):
    """Lit un CSV dont la 1re colonne contient des dates."""
    return pd.read_csv(os.path.join(dossier, nom), index_col=0, parse_dates=True)


def echantillon(dates, fin_train=FIN_TRAIN, fin_validation=FIN_VALIDATION):
    """Renvoie 'Train', 'Validation' ou 'Test' pour chaque date."""
    dates = pd.DatetimeIndex(dates)
    return pd.Series(np.where(dates <= fin_train, "Train",
                     np.where(dates <= fin_validation, "Validation", "Test")), index=dates)


# -----------------------------------------------------------------------------
# 5. PRÉVISIONS
# -----------------------------------------------------------------------------
def walk_forward(X, y, nom, reglage, annees):
    """WALK-FORWARD ÉLARGI : chaque 1er janvier, le modèle est ré-entraîné sur TOUT le
    passé, puis prévoit chaque mois de l'année. Aucune donnée future n'est utilisée."""
    prev = pd.Series(np.nan, index=X.index)
    for an in annees:
        passe = X.index < pd.Timestamp(f"{an}-01-01")
        mois_an = X.index.year == an
        if mois_an.any():
            m = construire(nom, reglage).fit(X[passe], y[passe])
            prev[mois_an] = m.predict(X[mois_an])
    return prev.dropna()


def r2_oos(reel, prevu, reference):
    """R² hors échantillon (Campbell & Thompson, 2008) :
    1 - erreurs² du modèle / erreurs² de la référence. > 0 : le modèle fait mieux."""
    return 1 - ((reel - prevu) ** 2).sum() / ((reel - reference) ** 2).sum()


def clark_west(reel, prevu_ref, prevu_modele, lags=4):
    """Test de Clark & West (2007) : le modèle prévoit-il SIGNIFICATIVEMENT mieux que
    la référence ? Renvoie (statistique t, p-value unilatérale). Écarts-types de
    Newey-West (robustes à l'autocorrélation et à l'hétéroscédasticité)."""
    import statsmodels.api as sm
    from scipy.stats import norm
    f = (reel - prevu_ref) ** 2 - ((reel - prevu_modele) ** 2 - (prevu_ref - prevu_modele) ** 2)
    if np.allclose(f.std(), 0):
        return np.nan, np.nan
    res = sm.OLS(f.values, np.ones(len(f))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    t = res.tvalues[0]
    return t, 1 - norm.cdf(t)


def coefficient_retrecissement(reel, reference, prevu):
    """Part du signal ML à garder, k entre 0 et 1, calculée sur la VALIDATION :
    prévision ajustée = référence + k x (prévision ML - référence).
    k est la pente qui minimise l'erreur quadratique ; k = 0 : le ML n'apporte rien,
    k = 1 : on garde toute la prévision ML."""
    ecart = prevu - reference
    if (ecart ** 2).sum() == 0:
        return 0.0
    return float(np.clip(((reel - reference) * ecart).sum() / (ecart ** 2).sum(), 0, 1))


def previsions_completes(X, y, fin_train=FIN_TRAIN, fin_validation=FIN_VALIDATION):
    """Toute la chaîne de prévision pour un découpage donné (utilisée par 04 et 07).
    y = prime de risque (en %). Renvoie un dictionnaire avec :
      validation : prévisions walk-forward sur la validation, pour chaque réglage
      reglages   : meilleur réglage par (actif, modèle), choisi sur la validation
      k          : coefficient de rétrécissement par (actif, modèle)
      test_brut / test_ajuste : prévisions sur le test (brutes / ajustées)."""
    ech = echantillon(X.index, fin_train, fin_validation)
    ans_valid = sorted(X.index[ech == "Validation"].year.unique())
    ans_test = sorted(X.index[ech == "Test"].year.unique())
    reference = y.expanding().mean().shift(1)          # moyenne historique, passé seulement
    valid, test = (ech == "Validation").values, (ech == "Test").values

    lignes, reglages, k = [], {}, {}
    brut, ajuste, val_brut, val_ajuste = [], [], [], []
    for actif in y.columns:
        ref_v = reference.loc[valid, actif]
        y_v = y.loc[valid, actif]
        prev_v = {}
        # 1. Validation : chaque réglage en walk-forward, on garde le meilleur
        for nom in MODELES_ML:
            meilleur = None
            for reglage in GRILLES[nom]:
                p = walk_forward(X, y[actif], nom, reglage, ans_valid)
                score = r2_oos(y_v, p, ref_v)
                lignes.append({"Actif": actif, "Modèle": nom, "Réglage": str(reglage),
                               "R2 validation (%)": round(score * 100, 2)})
                if meilleur is None or score > meilleur[0]:
                    meilleur = (score, reglage, p)
            reglages[(actif, nom)] = meilleur[1]
            prev_v[nom] = meilleur[2]
        prev_v["Combinaison"] = pd.concat(prev_v.values(), axis=1).mean(axis=1)
        lignes.append({"Actif": actif, "Modèle": "Combinaison", "Réglage": "moyenne des 3",
                       "R2 validation (%)": round(r2_oos(y_v, prev_v["Combinaison"], ref_v) * 100, 2)})
        # 2. Rétrécissement, calculé sur la validation
        k[(actif, "Moyenne historique")] = 1.0
        for nom in MODELES_ML + ["Combinaison"]:
            k[(actif, nom)] = coefficient_retrecissement(y_v, ref_v, prev_v[nom])
        # prévisions de validation conservées (réglages retenus), brutes et ajustées
        # (attention : réglages et k sont choisis sur ces mêmes mois -> scores optimistes)
        pv = pd.DataFrame(prev_v)[MODELES_ML + ["Combinaison"]]
        pv.insert(0, "Moyenne historique", ref_v)
        av = pv.copy()
        for nom in MODELES:
            av[nom] = ref_v + k[(actif, nom)] * (pv[nom] - ref_v)
        av = av.clip(lower=0)
        for t in (pv, av):
            t["Actif"], t["Réel"] = actif, y_v
        val_brut.append(pv)
        val_ajuste.append(av)
        # 3. Test : walk-forward avec les réglages retenus
        p = pd.DataFrame(index=X.index[test])
        p["Prévision nulle"] = 0.0
        p["Moyenne historique"] = reference.loc[test, actif]
        for nom in MODELES_ML:
            p[nom] = walk_forward(X, y[actif], nom, reglages[(actif, nom)], ans_test)
        p["Combinaison"] = p[MODELES_ML].mean(axis=1)
        a = p[MODELES].copy()
        for nom in MODELES:
            a[nom] = p["Moyenne historique"] + k[(actif, nom)] * (p[nom] - p["Moyenne historique"])
        a = a.clip(lower=0)      # Campbell & Thompson : une prime de risque prévue < 0 est ramenée à 0
        p["Actif"], a["Actif"] = actif, actif
        p["Réel"], a["Réel"] = y.loc[test, actif], y.loc[test, actif]
        brut.append(p)
        ajuste.append(a)
    return {"validation": pd.DataFrame(lignes), "reglages": reglages, "k": k,
            "test_brut": pd.concat(brut), "test_ajuste": pd.concat(ajuste),
            "valid_brut": pd.concat(val_brut), "valid_ajuste": pd.concat(val_ajuste)}


# -----------------------------------------------------------------------------
# 6. RISQUE : MATRICE DE COVARIANCE
# -----------------------------------------------------------------------------
def covariance(r_passe, methode):
    """Covariance ANNUELLE estimée sur les rendements passés uniquement.
      Échantillon 5 ans : covariance classique des 60 derniers mois
      EWMA              : mois récents plus pondérés (réagit vite aux crises)
      Ledoit-Wolf       : covariance 5 ans "rétrécie" vers une cible simple (moins bruitée)"""
    r = r_passe.iloc[-FENETRE_COV:]
    if methode == "Échantillon 5 ans":
        cov = r.cov().values
    elif methode == "EWMA":
        poids = 0.5 ** (np.arange(len(r))[::-1] / DEMI_VIE_EWMA)
        poids = poids / poids.sum()
        ecarts = r.values - poids @ r.values
        cov = (ecarts * poids[:, None]).T @ ecarts
    elif methode == "Ledoit-Wolf":
        cov = LedoitWolf().fit(r.values).covariance_
    else:
        raise ValueError(methode)
    return cov * PERIODES_PAR_AN


def est_definie_positive(cov):
    """Une covariance valide est symétrique et a toutes ses valeurs propres >= 0."""
    return np.allclose(cov, cov.T) and np.linalg.eigvalsh(cov).min() > -1e-12


# -----------------------------------------------------------------------------
# 7. OPTIMISATION DU PORTEFEUILLE
# -----------------------------------------------------------------------------
def _bornes(bornes):
    return [bornes[a] for a in ACTIFS]


def _depart(bornes):
    """Point de départ qui respecte les bornes : le minimum de chaque actif, le reste
    réparti proportionnellement à la place disponible."""
    lo = np.array([b[0] for b in _bornes(bornes)])
    hi = np.array([b[1] for b in _bornes(bornes)])
    return lo + (1 - lo.sum()) * (hi - lo) / (hi - lo).sum()


def variance_minimale(cov, bornes=BORNES):
    """Portefeuille le moins risqué possible dans le mandat (aucune prévision de rendement)."""
    res = minimize(lambda w: w @ cov @ w * 1e4, _depart(bornes), method="SLSQP",
                   bounds=_bornes(bornes),
                   constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}])
    return res.x / res.x.sum()


def optimiser(mu, cov, vol_cible, w_avant=None, bornes=BORNES, cout=COUT_TRANSACTION):
    """
    MARKOWITZ SOUS CONTRAINTE DE RISQUE, coûts inclus dans la décision :
        MAXIMISER  w . mu  -  coût x somme |w - w_avant|
        SOUS       w' Cov w <= vol_cible²,  somme des poids = 100 %,
                   poids dans les bornes du mandat (pas de vente à découvert)
    mu : rendements attendus MENSUELS ; cov : covariance ANNUELLE.

    Formulation robuste (problème convexe, sans point anguleux) : la valeur absolue
    |w - w_avant| est remplacée par une variable a >= |w - w_avant| (deux contraintes
    linéaires). Les dérivées exactes sont fournies à l'optimiseur, et on part de 3 points
    différents en gardant la meilleure solution : le résultat ne dépend plus d'un
    échec numérique ponctuel (même résultat d'un ordinateur à l'autre).

    Renvoie (poids, repli). repli = True si la cible est vraiment inatteignable : on prend
    alors le portefeuille de variance minimale, le plus prudent autorisé.
    """
    n = len(mu)
    w0 = np.zeros(n) if w_avant is None else np.asarray(w_avant, dtype=float)
    echelle = 1e4                                        # objectif en points de base
    objectif = lambda x: -echelle * (x[:n] @ mu - cout * x[n:].sum())
    gradient = lambda x: -echelle * np.concatenate([mu, -cout * np.ones(n)])
    contraintes = [
        {"type": "eq", "fun": lambda x: x[:n].sum() - 1,
         "jac": lambda x: np.concatenate([np.ones(n), np.zeros(n)])},
        {"type": "ineq", "fun": lambda x: (vol_cible ** 2 - x[:n] @ cov @ x[:n]) * 100,
         "jac": lambda x: np.concatenate([-2 * cov @ x[:n], np.zeros(n)]) * 100},
        {"type": "ineq", "fun": lambda x: x[n:] - (x[:n] - w0),
         "jac": lambda x: np.hstack([-np.eye(n), np.eye(n)])},
        {"type": "ineq", "fun": lambda x: x[n:] + (x[:n] - w0),
         "jac": lambda x: np.hstack([np.eye(n), np.eye(n)])},
    ]
    limites = _bornes(bornes) + [(0, 2)] * n
    lo = np.array([b[0] for b in _bornes(bornes)])
    hi = np.array([b[1] for b in _bornes(bornes)])
    departs = [_depart(bornes), variance_minimale(cov, bornes)]
    if w_avant is not None:
        departs.append(np.clip(w0, lo, hi) / np.clip(w0, lo, hi).sum())
    meilleur = None
    for d in departs:
        res = minimize(objectif, np.concatenate([d, np.abs(d - w0)]), jac=gradient,
                       method="SLSQP", bounds=limites, constraints=contraintes,
                       options={"maxiter": 500, "ftol": 1e-12})
        w = np.clip(res.x[:n], lo, hi)
        w = w / w.sum()
        faisable = (np.sqrt(w @ cov @ w) <= vol_cible + 1e-4)
        if faisable:
            valeur = w @ mu - cout * np.abs(w - w0).sum()
            if meilleur is None or valeur > meilleur[0] + 1e-12:
                meilleur = (valeur, w)
    if meilleur is None:
        return variance_minimale(cov, bornes), True
    return meilleur[1], False


def deriver(w, r):
    """Poids en fin de mois : chaque ligne a varié avec son actif (avant rééquilibrage)."""
    v = w * (1 + r)
    return v / v.sum()


def backtest(r, dates, choisir, cout=COUT_TRANSACTION):
    """Simulation mois par mois, réaliste :
      1. on décide les poids w avec l'information disponible (fonction choisir) ;
      2. on paie les coûts sur l'écart entre w et les poids qui ont DÉRIVÉ ;
      3. on encaisse le rendement du mois.
    choisir(date, w_derive) -> (w, rendement estimé, repli)."""
    w_derive = None
    lignes, poids = [], {}
    for date in dates:
        w, estime, repli = choisir(date, w_derive)
        rotation = np.abs(w - (w_derive if w_derive is not None else w)).sum()
        rt = r.loc[date].values
        lignes.append({"Date": date, "Réel": w @ rt - cout * rotation, "Estimé": estime,
                       "Rotation": rotation, "Repli": repli})
        poids[date] = w
        w_derive = deriver(w, rt)
    return pd.DataFrame(lignes).set_index("Date"), pd.DataFrame(poids, index=ACTIFS).T


def strategie_markowitz(r, primes, vol, methode, bornes=BORNES, cout=COUT_TRANSACTION):
    """Règle de décision pour backtest() : chaque mois, Markowitz avec
    rendement attendu = cash + prime de risque prévue, covariance sur le passé seulement.
    primes : DataFrame (dates x actifs risqués), en décimal."""
    def choisir(date, w_derive):
        cov = covariance(r.loc[:date].iloc[:-1], methode)      # rendements AVANT la date
        cash = r.loc[date, "Cash"]
        mu = np.append(primes.loc[date, ACTIFS_RISQUES].values + cash, cash)
        w, repli = optimiser(mu, cov, vol, w_derive, bornes, cout)
        return w, w @ mu, repli
    return choisir


def strategie_fixe(w_fixe):
    """Poids constants, rééquilibrés chaque mois (ex. équipondéré)."""
    return lambda date, w_derive: (np.array(w_fixe, dtype=float), np.nan, False)


def strategie_variance_minimale(r, methode, bornes=BORNES):
    def choisir(date, w_derive):
        return variance_minimale(covariance(r.loc[:date].iloc[:-1], methode), bornes), np.nan, False
    return choisir


# -----------------------------------------------------------------------------
# 8. MESURES DE PERFORMANCE
# -----------------------------------------------------------------------------
def statistiques(rendements, cash, gamma=AVERSION_RISQUE):
    """Mesures ANNUALISÉES (données mensuelles, 12 mois) :
      Rendement annuel : géométrique ; Volatilité : écart-type x racine(12)
      Sharpe  : excès de rendement moyen / volatilité de l'excès
      Sortino : excès de rendement moyen / volatilité des seuls mois négatifs
      Max drawdown : pire perte depuis un sommet ; Calmar : rendement annuel / |max drawdown|
      VaR 95 % : perte mensuelle dépassée 1 mois sur 20
      CVaR 95 % : perte MOYENNE de ces 5 % pires mois
      CER : rendement "équivalent certain" d'un investisseur moyenne-variance
            (aversion au risque gamma) : rendement moyen - gamma/2 x variance."""
    rendements = pd.DataFrame(rendements)
    cumul = (1 + rendements).cumprod()
    exces = rendements.sub(cash, axis=0)
    vol_exces = exces.std() * np.sqrt(PERIODES_PAR_AN)
    vol_baisse = exces.clip(upper=0).pow(2).mean().pow(0.5) * np.sqrt(PERIODES_PAR_AN)
    rend_annuel = cumul.iloc[-1] ** (PERIODES_PAR_AN / len(rendements)) - 1
    max_dd = (cumul / cumul.cummax() - 1).min()
    var95 = -rendements.quantile(0.05)
    cvar95 = -rendements[rendements.le(-var95)].mean()
    moyenne = rendements.mean() * PERIODES_PAR_AN
    variance = rendements.var() * PERIODES_PAR_AN
    return pd.DataFrame({
        "Rendement annuel": rend_annuel,
        "Volatilité": rendements.std() * np.sqrt(PERIODES_PAR_AN),
        "Sharpe": exces.mean() * PERIODES_PAR_AN / vol_exces.where(vol_exces > 1e-8),
        "Sortino": exces.mean() * PERIODES_PAR_AN / vol_baisse.where(vol_baisse > 1e-8),
        "Max drawdown": max_dd,
        "Calmar": rend_annuel / max_dd.abs().where(max_dd.abs() > 1e-4),
        "VaR 95% mensuelle": var95,
        "CVaR 95% mensuelle": cvar95,
        "CER": moyenne - gamma / 2 * variance,
    })


def sharpe(rendements, cash):
    """Ratio de Sharpe annualisé d'une série (Series) ou de plusieurs (DataFrame, une par colonne)."""
    exces = rendements.sub(cash, axis=0) if isinstance(rendements, pd.DataFrame) else rendements - cash
    return exces.mean() / exces.std() * np.sqrt(PERIODES_PAR_AN)


def test_sharpe_bootstrap(a, b, cash, n=2000, bloc=6, graine=42):
    """Le Sharpe de a est-il significativement différent de celui de b ?
    Bootstrap par BLOCS de 6 mois (garde l'autocorrélation des rendements) :
    on tire 2 000 historiques fictifs et on regarde combien de fois l'écart change de signe.
    Renvoie (écart de Sharpe, p-value bilatérale)."""
    rng = np.random.default_rng(graine)
    a, b, cash = a.values, b.values, cash.values
    T = len(a)
    ecart = sharpe(pd.Series(a), pd.Series(cash)) - sharpe(pd.Series(b), pd.Series(cash))
    ecarts = []
    for _ in range(n):
        debuts = rng.integers(0, T - bloc, size=T // bloc + 1)
        idx = np.concatenate([np.arange(d, d + bloc) for d in debuts])[:T]
        ea, eb = a[idx] - cash[idx], b[idx] - cash[idx]
        ecarts.append(ea.mean() / ea.std() - eb.mean() / eb.std())
    ecarts = np.array(ecarts) * np.sqrt(PERIODES_PAR_AN)
    p = 2 * min((ecarts <= 0).mean(), (ecarts >= 0).mean())
    return ecart, min(p, 1.0)


# -----------------------------------------------------------------------------
# 9. GRAPHIQUES DE PERFORMANCE (utilisés par 05_optimisation.py)
# -----------------------------------------------------------------------------
REFERENCE = "Moyenne historique"
COULEURS = {"Moyenne historique": "tab:blue", "Régression linéaire": "tab:orange",
            "Ridge": "tab:green", "Random Forest": "tab:red", "Combinaison": "tab:purple"}


def _positions_etiquettes(valeurs, ecart_min):
    """Positions verticales des étiquettes de fin de courbe, espacées d'au moins ecart_min."""
    ordre = sorted(valeurs, key=valeurs.get)
    pos, precedent = {}, None
    for nom in ordre:
        y = valeurs[nom] if precedent is None else max(valeurs[nom], precedent + ecart_min)
        pos[nom], precedent = y, y
    return pos


def figures_performance(rendements, vol_cible, dossier=FIGURES, suffixe=""):
    """Deux graphiques à partir des rendements NETS réalisés (frais inclus) du backtest :
      05a : valeur de 1 $ investi pour les 5 portefeuilles (axe commun en dollars) ;
      05g : performance relative à la moyenne historique, en %, à chaque date :
            100 x (capital de la stratégie / capital de la moyenne historique - 1).
    Renvoie le tableau capital final / écart relatif final."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    r = rendements[list(COULEURS)].dropna()              # mêmes dates pour toutes les stratégies
    capital = (1 + r).cumprod()
    relatif = 100 * (capital.div(capital[REFERENCE], axis=0) - 1)
    periode = f"{r.index[0]:%m/%Y} - {r.index[-1]:%m/%Y}"
    fin = capital.iloc[-1]
    tableau = pd.DataFrame({"Capital final ($)": fin,
                            "Écart relatif vs moyenne historique (%)": relatif.iloc[-1]})

    # 05g : performance nette relative
    fig, ax = plt.subplots(figsize=(12, 6))
    strategies = [m for m in COULEURS if m != REFERENCE]
    bas, haut = min(relatif.min().min(), 0), max(relatif.max().max(), 0)
    marge = 0.1 * (haut - bas)
    pos = _positions_etiquettes({m: relatif[m].iloc[-1] for m in strategies}, 0.045 * (haut - bas))
    for nom in strategies:
        ax.plot(relatif.index, relatif[nom], color=COULEURS[nom], linewidth=2,
                label=f"{nom} : {relatif[nom].iloc[-1]:+.1f} %")
        ax.annotate(f"{relatif[nom].iloc[-1]:+.1f} %", xy=(relatif.index[-1], pos[nom]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    color=COULEURS[nom], fontsize=10, fontweight="bold")
    ax.axhline(0, color="black", linewidth=2, label=f"{REFERENCE} (référence) : 0 %")
    ax.set_ylim(bas - marge, haut + marge)
    ax.set_xlim(relatif.index[0], relatif.index[-1] + pd.DateOffset(months=10))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylabel("Écart de capital vs moyenne historique")
    ax.set_title(f"Performance nette relative au portefeuille moyenne historique\n"
                 f"Test {periode}, volatilité cible {vol_cible:.0%}, frais inclus")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(dossier, f"05g_performance_relative{suffixe}.png"), dpi=150)

    # 05a : valeur de 1 $ investi après frais
    fig, ax = plt.subplots(figsize=(12, 6))
    pos = _positions_etiquettes(fin.to_dict(), 0.045 * (capital.max().max() - capital.min().min()))
    for nom in COULEURS:
        ax.plot(capital.index, capital[nom], color=COULEURS[nom],
                linewidth=2.5 if nom == REFERENCE else 1.8, label=f"{nom} : {fin[nom]:.2f} $")
        ax.annotate(f"{fin[nom]:.2f} $", xy=(capital.index[-1], pos[nom]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=COULEURS[nom], fontsize=10)
    ax.axhline(1, color="grey", linewidth=0.8)
    ax.set_xlim(capital.index[0], capital.index[-1] + pd.DateOffset(months=10))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:.2f} $"))
    ax.set_ylabel("Valeur de 1 $ investi")
    ax.set_title(f"Valeur de 1 $ investi après frais\n"
                 f"Test uniquement ({periode}), volatilité cible {vol_cible:.0%}")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(dossier, f"05a_backtest_test{suffixe}.png"), dpi=150)
    plt.close("all")
    return tableau


COULEURS_ACTIFS = {"SP500": "tab:blue", "Obligations": "tab:green", "Or": "goldenrod",
                   "Cash": "lightgrey"}
SOUS_PERIODES = {"2015-2019": ("2015", "2019"), "2020-2022": ("2020", "2022"),
                 "2023-2026": ("2023", "2100")}


def analyse_allocations(poids, rendements, vol_cible, dossier_fig=FIGURES, dossier_res=RESULTATS,
                        suffixe=""):
    """Analyse des allocations du backtest (poids décidés chaque mois, profil vol_cible).
      05h : allocation dans le temps, un graphique par modèle (aires empilées)
      05i : poids de chaque actif dans le temps, les 5 modèles superposés + bornes du mandat
      05j : attribution : d'où vient l'écart de rendement avec la moyenne historique ?
    Tableaux : 05_poids_moyens.csv (par sous-période), 05_attribution.csv.
    Attribution : contribution d'un actif = moyenne de (poids x rendement de l'actif) x 12,
    en points de % par an, avant frais ; la somme des actifs = rendement brut du portefeuille."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick

    poids = poids.copy()
    poids["Date"] = pd.to_datetime(poids["Date"])
    modeles = [m for m in COULEURS if m in poids["Modèle"].unique()]
    w = {m: poids[poids["Modèle"] == m].set_index("Date")[ACTIFS].clip(lower=0) for m in modeles}
    dates = w[REFERENCE].index
    r = rendements.loc[dates, ACTIFS]
    periode = f"{dates[0]:%m/%Y} - {dates[-1]:%m/%Y}"

    # 1. Poids moyens par sous-période
    lignes = []
    for m in modeles:
        for nom, (a, b) in list(SOUS_PERIODES.items()) + [("Total", ("1900", "2100"))]:
            moy = w[m].loc[a:b].mean() * 100
            lignes.append({"Modèle": m, "Période": nom, **moy.round(1).to_dict()})
    moyens = pd.DataFrame(lignes).set_index(["Modèle", "Période"])
    moyens.to_csv(os.path.join(dossier_res, f"05_poids_moyens{suffixe}.csv"))

    # 2. Attribution de la performance par actif (points de % par an, avant frais)
    contrib = pd.DataFrame({m: (w[m] * r).mean() * PERIODES_PAR_AN * 100 for m in modeles}).T
    contrib["Total brut"] = contrib.sum(axis=1)
    ecart = contrib.sub(contrib.loc[REFERENCE], axis=1)
    attribution = pd.concat({"Contribution (pts/an)": contrib,
                             "Écart vs moyenne historique (pts/an)": ecart}, axis=1)
    attribution.round(2).to_csv(os.path.join(dossier_res, f"05_attribution{suffixe}.csv"))

    # 05h : allocation dans le temps, un panneau par modèle
    fig, axes = plt.subplots(len(modeles), 1, figsize=(12, 2.4 * len(modeles)), sharex=True)
    for ax, m in zip(axes, modeles):
        ax.stackplot(dates, w[m].T.values, colors=[COULEURS_ACTIFS[a] for a in ACTIFS],
                     labels=ACTIFS, alpha=0.9)
        for d in ["2020-01-01", "2023-01-01"]:
            ax.axvline(pd.Timestamp(d), color="black", linestyle="--", linewidth=0.8)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_title(f"{m}  (moyenne : actions {w[m]['SP500'].mean():.0%}, obligations "
                     f"{w[m]['Obligations'].mean():.0%}, or {w[m]['Or'].mean():.0%}, "
                     f"cash {w[m]['Cash'].mean():.0%})", fontsize=10, loc="left")
    axes[0].legend(loc="upper left", ncol=4, fontsize=8, bbox_to_anchor=(0, 1.45))
    fig.suptitle(f"Allocation mensuelle par modèle - test {periode}, volatilité cible {vol_cible:.0%}")
    fig.tight_layout()
    fig.savefig(os.path.join(dossier_fig, f"05h_allocations_par_modele{suffixe}.png"), dpi=150)

    # 05i : chaque actif, les 5 modèles superposés
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, actif in zip(axes.ravel(), ACTIFS):
        for m in modeles:
            ax.plot(dates, w[m][actif] * 100, color=COULEURS[m],
                    linewidth=2.5 if m == REFERENCE else 1.5, label=m,
                    alpha=1 if m in (REFERENCE, "Random Forest") else 0.8)
        lo, hi = BORNES[actif]
        for borne in (lo, hi):
            ax.axhline(borne * 100, color="grey", linestyle=":", linewidth=1)
        ax.set_title(f"{actif} (mandat {lo:.0%} - {hi:.0%})")
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.set_ylim(-3, hi * 100 + 5)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Poids de chaque actif selon le modèle - test {periode}, volatilité cible {vol_cible:.0%}")
    fig.tight_layout()
    fig.savefig(os.path.join(dossier_fig, f"05i_poids_par_actif{suffixe}.png"), dpi=150)

    # 05j : attribution de l'écart de rendement vs moyenne historique
    autres = [m for m in modeles if m != REFERENCE]
    fig, ax = plt.subplots(figsize=(11, 5))
    largeur = 0.8 / len(ACTIFS)
    x = np.arange(len(autres))
    for i, actif in enumerate(ACTIFS):
        valeurs = ecart.loc[autres, actif]
        barres = ax.bar(x + (i - 1.5) * largeur, valeurs, largeur, color=COULEURS_ACTIFS[actif],
                        edgecolor="black", linewidth=0.5, label=actif)
        ax.bar_label(barres, fmt="%+.2f", fontsize=8, padding=2)
    ax.axhline(0, color="black", linewidth=1.5)
    ax.set_xticks(x, [f"{m}\n(total {ecart.loc[m, 'Total brut']:+.2f} pt/an)" for m in autres])
    ax.set_ylabel("Écart de contribution vs moyenne historique\n(points de % par an, avant frais)")
    ax.set_title(f"D'où vient l'écart de rendement avec la moyenne historique ? - test {periode}, "
                 f"volatilité cible {vol_cible:.0%}")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(dossier_fig, f"05j_attribution{suffixe}.png"), dpi=150)
    plt.close("all")
    return moyens, attribution
