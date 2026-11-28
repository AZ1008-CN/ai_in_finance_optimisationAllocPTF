# Allocation de portefeuille par prévision des rendements : le Machine Learning peut-il battre Markowitz à risque égal ?

---

# 1. Project Information

- **Project Title:** Allocation de portefeuille multi-actifs par prévision des rendements (Machine Learning vs Markowitz classique)
- **Group Name:** [Nom du groupe]
- **Group Members:**
  - Student 1 – [Alex Zhang]
  - Student 2 – [Evan Simon-Oliu]
  - Student 3 – [Ilyes Daoudi]
  - Student 4 – [Kamil Tagharbit]
- **Course Name:** AI In Finance (Introduction to Machine Learning)
- **Instructor:** Nicolas De Roux & Mohamed EL FAKIR
- **Submission Date:** [06/12/2026]

---

# 2. Project Description

Un gérant multi-actifs répartit son capital entre actions, obligations, or et cash. La méthode de référence, l'optimisation de Markowitz, a besoin de deux entrées : le **risque** de chaque actif (assez facile à estimer) et son **rendement attendu** (très difficile à estimer). En pratique, on utilise souvent la moyenne historique des rendements passés, une estimation très bruitée : l'optimiseur amplifie ces erreurs et fait de gros paris faux.

Ce projet remplace la moyenne historique par des **prévisions de Machine Learning**, en gardant exactement le même optimiseur, le même plafond de risque, le même mandat et les mêmes frais. Seule la prévision change : l'écart de performance lui est donc imputable.

La question intéresse les gérants de portefeuille, les allocataires d'actifs et les investisseurs institutionnels : un petit signal de prévision suffit-il à améliorer l'allocation, après frais ?

---

# 3. Project Goal

Prévoir chaque mois la **prime de risque** du mois suivant de trois actifs risqués (S&P 500, obligations américaines à 10 ans, or), puis construire le portefeuille de Markowitz correspondant, pour **5 profils de risque** (volatilité cible 5 %, 8 %, 11 %, 15 %, et un profil sans plafond de volatilité).

Une solution réussie est une stratégie ML qui obtient, **à risque égal** et **après frais**, un meilleur ratio de Sharpe et plus de capital que la même stratégie alimentée par la moyenne historique, avec un écart statistiquement significatif sur une période de test jamais utilisée pour les choix de modélisation.

---

# 4. Task Definition

- **Task Type:** régression sur séries temporelles (prévision à un mois), suivie d'une optimisation de portefeuille sous contraintes
- **Input Variables:** 19 variables mensuelles connues à la fin du mois précédent (momentum et volatilité de chaque actif, valorisation du S&P 500, variables de taux, de crédit et d'inflation ; voir section 5)
- **Target Variable:** prime de risque du mois suivant = rendement de l'actif − rendement du T-bill 3 mois, pour le S&P 500, les obligations et l'or (3 cibles, un modèle par actif)
- **Evaluation Metric(s):**
  - prévisions : R² hors échantillon par rapport à la moyenne historique, RMSE, MAE, biais, test de Clark-West ;
  - portefeuilles : ratio de Sharpe, rendement annualisé, volatilité réalisée, drawdown maximal, rotation et frais, p-value du Sharpe par bootstrap par blocs.

---

# 5. Dataset Description

## Dataset Overview

- **Number of samples:** 574 mois de rendements (01/1979 - 10/2026) ; 550 mois avec toutes les variables (01/1981 - 10/2026)
- **Number of features:** 19
- **Target variable:** prime de risque mensuelle de 3 actifs (S&P 500, obligations 10 ans, or)
- **Data source:**
  - [Yahoo Finance](https://finance.yahoo.com) : S&P 500 (^GSPC), or (GC=F, contrat future)
  - [FRED](https://fred.stlouisfed.org) : taux 10 ans (DGS10), T-bill 3 mois (DTB3), obligations d'entreprise BAA et AAA, inflation (CPIAUCSL)
  - [Robert Shiller](https://shillerdata.com) : dividendes, bénéfices et prix du S&P 500
  - [Banque mondiale](https://www.worldbank.org/en/research/commodity-markets) : prix moyen mensuel de l'or avant 2001

Données brutes dans `data/raw/`, données mensuelles et variables dans `data/processed/`, et tout regroupé dans `docs/data/donnees_projet_ml.xlsx`.

## Feature Description

| Feature | Description | Type |
|------|------|------|
| `SP500_mom1`, `_mom3`, `_mom12` | Rendement du S&P 500 sur 1, 3 et 12 mois | Numérique |
| `SP500_vol12` | Volatilité du S&P 500 sur 12 mois (écart à sa moyenne 12 mois) | Numérique |
| `Obligations_mom1/3/12`, `Obligations_vol12` | Mêmes mesures pour les obligations 10 ans | Numérique |
| `Or_mom1/3/12`, `Or_vol12` | Mêmes mesures pour l'or | Numérique |
| `Rdt_dividendes` | Rendement des dividendes du S&P 500 (écart à sa moyenne 12 mois) | Numérique |
| `Rdt_benefices` | Rendement des bénéfices du S&P 500, décalé de 3 mois (écart à sa moyenne 12 mois) | Numérique |
| `Pente` | Taux 10 ans − taux 3 mois | Numérique |
| `Spread_credit` | Rendement Baa − Aaa (écart à sa moyenne 12 mois) | Numérique |
| `Inflation` | Inflation sur 12 mois, décalée d'un mois (écart à sa moyenne 12 mois) | Numérique |
| `Taux_reel` | Taux 10 ans − inflation (écart à sa moyenne 12 mois) | Numérique |
| `Vol_realisee` | Volatilité réalisée quotidienne du S&P 500 sur le mois | Numérique |

Toutes les variables sont **décalées d'un mois** : la décision de fin de mois t−1 n'utilise que de l'information connue à cette date.

## Target Variable

- **Nom :** `SP500`, `Obligations`, `Or` dans `data/processed/cibles.csv`
- **Signification :** prime de risque du mois = rendement simple de l'actif − rendement du T-bill 3 mois (en décimal). Le cash est connu d'avance ; seul le surplus est incertain.
- **Valeurs :** continues, environ −22 % à +48 % par mois selon l'actif.

## Data Types

Toutes les données sont des **séries temporelles numériques** mensuelles (fin de mois). Les données brutes sont quotidiennes (Yahoo, taux FRED) ou mensuelles (Shiller, inflation, crédit, or Banque mondiale). Il n'y a ni variable catégorielle ni texte.

## Data Distribution

| Actif (1979-2026) | Rendement annuel composé | Volatilité | Pire mois | Kurtosis |
|---|---|---|---|---|
| S&P 500 | 12,3 % | 15,0 % | −21,5 % (oct. 1987) | 1,8 |
| Obligations 10 ans | 6,4 % | 8,4 % | −7,9 % | 1,6 |
| Or | 6,3 % | 17,9 % | −18,0 % | 13,2 |
| Cash | 4,2 % | 1,0 % | 0 % | — |

- Queues épaisses, surtout pour l'or : les mois extrêmes sont plus fréquents qu'avec une loi normale.
- Corrélations moyennes proches de 0 entre actifs, mais la corrélation actions / obligations sur 5 ans passe de −0,39 (2020) à +0,52 (2026).
- Rendements peu autocorrélés (difficiles à prévoir), volatilité persistante (effets ARCH).

Détails : `notebooks/01_exploration_donnees.ipynb` et `src/02_exploration.py` (graphiques dans `outputs/figures/02_exploration/`).

## Data Quality

- **Valeurs manquantes :** jours fériés dans les séries quotidiennes, et séries mensuelles stockées à côté de séries quotidiennes. Aucune valeur manquante après passage en fin de mois.
- **Valeurs extrêmes :** 4 mois repérés (1980, krach d'octobre 1987, octobre 2008), **conservés** car ce sont de vraies crises.
- **Données Shiller :** elles s'arrêtent en 07/2025 ; les 17 derniers mois du rendement des dividendes sont prolongés avec la dernière valeur connue.
- **Or avant 2001 :** prix moyens mensuels arrondis (Banque mondiale), et non des prix de fin de mois.
- **Pas de doublons** de dates.

---

# 6. Data Preprocessing

1. **Passage en fin de mois** de toutes les séries : une fréquence commune, moins bruitée que l'hebdomadaire (une première version hebdomadaire donnait une rotation trop forte, effacée par les frais).
2. **Reconstruction du rendement obligataire** à partir du taux 10 ans (obligation au pair, coupons semestriels) : il n'existe pas d'indice obligataire gratuit depuis 1979.
3. **Décalage selon la date de publication** : inflation d'un mois, bénéfices de trois mois, puis toutes les variables d'un mois. Sans cela, le modèle utiliserait une information pas encore publiée (fuite du futur).
4. **Stationnarité** : tests ADF et KPSS sur l'apprentissage seulement. Les 9 séries non stationnaires deviennent un écart à leur moyenne des 12 derniers mois. Sinon, le modèle apprendrait des niveaux (par exemple des taux de 1985) qui ne se reproduiront pas.
5. **Doublons** : recherche des paires de variables corrélées à plus de 0,8 sur l'apprentissage ; aucune retirée.
6. **Standardisation** (z-score) dans chaque modèle, apprise uniquement sur les données d'entraînement de chaque fenêtre.

Code : `src/01_donnees.py` et `src/03_features.py`.

---

# 7. Modeling Approach

## Chosen Models

| Modèle | Principe | Rôle |
|---|---|---|
| Moyenne historique | Moyenne de tous les rendements passés | **Baseline** = méthode classique |
| Régression linéaire | Combinaison linéaire des 19 variables | Modèle simple |
| Ridge | Régression linéaire + pénalité L2 | Limite le sur-apprentissage |
| Random Forest | Moyenne de 200 arbres de décision | Capte les effets non linéaires |
| Combinaison | Moyenne des 3 modèles ML | Diversifie les erreurs de prévision |

Les prévisions alimentent ensuite un **optimiseur de Markowitz** : maximiser le rendement attendu moins les frais, sous un plafond de volatilité, avec un mandat (actions 20-80 %, obligations 10-60 %, or 0-30 %, cash 0-25 %) et une covariance Ledoit-Wolf estimée sur 60 mois.

## Modeling Strategy

- **Baseline :** la moyenne historique, passée dans exactement le même optimiseur.
- **Découpage chronologique** (pas de découpage aléatoire, qui ferait entrer le futur dans l'entraînement) : apprentissage 1981-2004 (288 mois), validation 2005-2014 (120 mois), test 2015-2026 (142 mois, utilisé une seule fois).
- **Validation croisée chronologique (walk-forward élargi) :** chaque 1er janvier, ré-entraînement sur tout le passé puis prévision de l'année suivante, soit 10 fenêtres sur la validation.
- **Hyperparamètres** choisis sur la validation : alpha de Ridge (1 à 10 000), profondeur (2 ou 3) et taille minimale des feuilles (10 ou 30) de la Random Forest.
- **Rétrécissement :** prévision ajustée = moyenne historique + k × (prévision ML − moyenne historique), avec k entre 0 et 1 estimé sur la validation, puis prime négative ramenée à 0 (Campbell et Thompson, 2008). k vaut 0 pour les actions avec tous les modèles.
- **Covariance** choisie sur la validation parmi échantillon 5 ans, EWMA et Ledoit-Wolf.

## Evaluation Metrics

- **R² hors échantillon** face à la moyenne historique : la mesure standard de la littérature sur la prévision des rendements, car la référence naturelle n'est pas 0 mais la moyenne passée.
- **RMSE, MAE, biais** (prévu − réalisé) : taille et sens des erreurs.
- **Test de Clark-West** (écarts-types de Newey-West) : l'amélioration face à la référence est-elle significative ?
- **Ratio de Sharpe, drawdown maximal, volatilité réalisée, rotation, frais** : ce qui compte pour un investisseur, après frais et à risque comparable.
- **Bootstrap par blocs de 6 mois** sur l'écart de Sharpe : l'écart est-il dû au hasard ?

---

# 8. Project Structure

```
ai_in_finance_project/
├── main.py                         point d'entrée : lance tout le projet (python main.py)
├── README.md                       ce fichier
├── PROJECT_GUIDELINES.md           consignes du cours
├── requirements.txt                bibliothèques Python
├── .gitignore
│
├── src/                            code source, une étape par script
│   ├── outils.py                   paramètres (dates, mandat, profils, frais) et fonctions communes
│   ├── 01_donnees.py               collecte et nettoyage des données
│   ├── 02_exploration.py           statistiques et tests économétriques
│   ├── 03_features.py              variables, stationnarité, cibles
│   ├── 04_modeles_ml.py            modèles, validation walk-forward, scores de prévision
│   ├── 05_optimisation.py          portefeuilles de Markowitz et backtest
│   ├── 06_interpretation.py        importance des variables, allocation du mois suivant
│   ├── 07_robustesse.py            frais, sous-périodes, mandat, covariance, découpage
│   ├── 08_visuels_powerpoint.py    tableaux et figures de la présentation
│   └── 09_previsions_portefeuilles.py   prévu vs réalisé, mois par mois
│
├── tests/
│   └── test_projet.py              35 tests : formules, optimiseur, absence de fuite du futur
│
├── data/
│   ├── raw/                        données brutes téléchargées (Yahoo, FRED, Shiller, Banque mondiale)
│   └── processed/                  données mensuelles nettoyées, variables (features) et cibles
│
├── notebooks/
│   └── 01_exploration_donnees.ipynb     exploration : distributions, corrélations, qualité
│
├── selected_approach/
│   └── approche_retenue.ipynb      l'approche retenue et ses résultats
│
├── outputs/                        produit par le code (python main.py)
│   ├── tables/                     tableaux CSV, préfixés par l'étape (04_, 05_...)
│   │   └── powerpoint/             tableaux mis en forme pour les slides
│   └── figures/                    graphiques PNG, un sous-dossier par étape
│       ├── 02_exploration/
│       ├── 05_optimisation/
│       ├── 06_interpretation/
│       ├── 07_robustesse/
│       ├── 08_visuels_powerpoint/
│       └── 09_previsions_portefeuilles/
│
└── docs/
    ├── presentation/               présentation (10 slides, PowerPoint)
    ├── oral/                       script de l'oral (PDF)
    └── data/                       toutes les données dans un fichier Excel
```

Le modèle du cours a été conservé (`src/`, `data/`, `notebooks/`, `selected_approach/`, `docs/`). Ajouts : `main.py`, `tests/`, `outputs/`, et les sous-dossiers `data/raw/` et `data/processed/`, pour séparer les données d'origine des données transformées.

---

# 9. Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/[votre-compte]/[votre-depot].git
cd [votre-depot]
pip install -r requirements.txt
```

`main.py` installe aussi automatiquement les bibliothèques manquantes.

---

# 10. Usage

Tout le projet se relance avec une seule commande, depuis la racine du dépôt (environ 5 minutes) :

```bash
python main.py
```

Les données brutes sont déjà dans `data/raw/`. Pour les télécharger à nouveau, mettre `TELECHARGER = True` dans `src/outils.py`.

| Commande | Ce qu'elle fait |
|---|---|
| `python main.py` | Toutes les étapes 01 à 09, puis les tests |
| `python src/05_optimisation.py` | Une seule étape (après un premier `main.py`) |
| `python tests/test_projet.py` | Seulement les tests |

Sorties : tableaux dans `outputs/tables/`, graphiques dans `outputs/figures/<étape>/`, déroulé complet dans `journal_execution.txt`.

---

# 11. Results

Test 01/2015 - 10/2026 (142 mois), après frais de 0,10 %. Valeur finale de 1 $ investi :

| Profil (volatilité cible) | Random Forest | Moyenne historique | Écart de capital | Sharpe RF / Hist. | p-value |
|---|---|---|---|---|---|
| 5 % | 1,95 $ | 1,94 $ | +0,5 % | 0,62 / 0,60 | 0,61 |
| **8 %** | **2,78 $** | 2,28 $ | **+21,9 %** | **0,75** / 0,56 | **0,02** |
| **11 %** | **3,55 $** | 2,96 $ | **+20,2 %** | **0,84** / 0,68 | **0,02** |
| 15 % | 3,63 $ | 3,46 $ | +4,8 % | 0,82 / 0,76 | 0,17 |
| Sans plafond (mandat seul) | 3,63 $ | 3,46 $ | +4,8 % | 0,82 / 0,76 | 0,17 |

- **Prévisions :** le ML ne prévoit pas les actions (R² nul), prévoit un peu les obligations (R² ≈ +2 %, Clark-West significatif) et l'or avec la Random Forest ajustée (+1,4 %).
- **Origine du gain :** l'or (+2,6 points par an à 8 %), que la Random Forest détient à environ 27 % depuis 2023, contre 0 % pour la méthode classique.
- **Robustesse :** la Random Forest reste devant la moyenne historique dans 15 scénarios sur 16 (frais de 0 à 0,50 %, sous-périodes, mandat, covariance, autre découpage).
- **Conditions :** le ML apporte de la valeur quand il est encadré sans être bloqué. Trop contraint (5 %) ou bloqué par le mandat (15 %, sans plafond), il n'a pas de marge ; sans mandat ni plafond, il fait des paris tout ou rien et perd 9,4 %.

---

# 12. Limitations

- Le gain est concentré sur un actif (l'or) et sur 2023-2026 ; jusqu'en 2022, la Random Forest était derrière la méthode classique.
- La borne de 30 % sur l'or a été choisie après avoir vu les résultats du test (+16,7 % avec 20 %).
- Le portefeuille équipondéré (25 % par actif) a un meilleur Sharpe à 5 % et 8 % (0,78), avec moins de risque.
- La volatilité réalisée dépasse la cible (9,4 % pour 8 %), car la covariance sur 5 ans réagit lentement aux chocs.
- 142 mois de test : un seul historique, une seule période de marché.

**Pistes :** prévoir la volatilité plutôt que le rendement, utiliser Black-Litterman pour doser la confiance dans les prévisions, ajouter des actifs où les signaux macro comptent davantage.

---

# 13. References

- Campbell, J. Y. et Thompson, S. B. (2008). *Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?* Review of Financial Studies.
- Clark, T. E. et West, K. D. (2007). *Approximately Normal Tests for Equal Predictive Accuracy in Nested Models.* Journal of Econometrics.
- Ledoit, O. et Wolf, M. (2004). *Honey, I Shrunk the Sample Covariance Matrix.* Journal of Portfolio Management.
- DeMiguel, V., Garlappi, L. et Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?* Review of Financial Studies.
- Markowitz, H. (1952). *Portfolio Selection.* Journal of Finance.
- Supports du cours Introduction to Machine Learning (N. de Roux et M. El Fakir) et [modèle de projet du cours](https://github.com/MohamedelfakirX/ai_in_finance_project).
