# =============================================================================
# ÉTAPE 1 : DONNÉES = COLLECTE + PRÉTRAITEMENT (données MENSUELLES depuis 1980)
#   (cours séance 3 slide 12 : "Data collection" et "Preprocessing" ;
#    guide du prof, "Data Exploration and Preprocessing")
# =============================================================================
# Pourquoi ces sources ? Aucun fonds ni ETF ne remonte à 1980 pour nos 4 actifs.
# On utilise donc les sources de référence de la recherche académique :
#
#   ACTIF / VARIABLE                SOURCE                           DEPUIS
#   S&P 500 (prix de fin de mois)   Yahoo Finance ^GSPC (journalier)  1927
#   Dividendes et bénéfices S&P     Robert Shiller (Yale), ie_data    1871
#   Obligations d'État 10 ans       FRED DGS10 (taux) -> rendement    1962
#                                   reconstruit (méthode standard, voir B3)
#   Or                              Banque mondiale (moyenne mensuelle) jusqu'en 2000,
#                                   puis Yahoo GC=F (fin de mois)     1960 / 2000
#   Cash (T-bill 3 mois)            FRED DTB3                         1954
#   Spread de crédit Baa - Aaa      FRED BAA, AAA                     1919
#   Inflation                       FRED CPIAUCSL                     1947
#
# PARTIE A - COLLECTE (internet nécessaire) : fichiers BRUTS dans donnees/brutes/
# PARTIE B - PRÉTRAITEMENT : rendements MENSUELS des 4 actifs + variables de marché
#
# Règle anti-fuite : chaque valeur est datée au moment où elle était CONNUE
# (prix de fin de mois ; inflation décalée d'un mois car publiée le mois suivant ;
#  bénéfices décalés de 3 mois car publiés avec retard).
# =============================================================================

import io
import os
import re
import numpy as np
import pandas as pd
from outils import BRUTES, DONNEES, RESULTATS, ACTIFS, ACTIFS_RISQUES, TELECHARGER, charger

print("=== ÉTAPE 1 : DONNÉES MENSUELLES (collecte + prétraitement) ===\n")
DEBUT = "1977-01-01"          # 3 ans avant 1980 : de quoi calculer les variables sur 12 mois
NAVIGATEUR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Projet-ML-Sorbonne"}
FICHIERS = ["yahoo_journalier.csv", "fred.csv", "shiller.csv", "or_banque_mondiale.csv"]


# #############################################################################
# PARTIE A : COLLECTE
# #############################################################################
def telecharger(url):
    import requests
    rep = requests.get(url, headers=NAVIGATEUR, timeout=60)
    rep.raise_for_status()
    return rep


def lien_dans_page(page, motif):
    """Cherche dans une page web le lien d'un fichier (les adresses changent souvent)."""
    html = telecharger(page).text
    liens = re.findall(r'href="([^"]*' + motif + r'[^"]*)"', html)
    if not liens:
        raise ValueError(f"lien '{motif}' introuvable sur {page}")
    lien = liens[0]
    return lien if lien.startswith("http") else requests_base(page) + lien


def requests_base(page):
    m = re.match(r"(https?://[^/]+)", page)
    return m.group(1)


def essayer(nom, fonctions):
    """Essaie plusieurs sources dans l'ordre ; s'arrête à la première qui marche."""
    erreurs = []
    for f in fonctions:
        try:
            return f()
        except Exception as e:
            erreurs.append(f"{f.__name__} : {e}")
    raise SystemExit(f"\n>>> Impossible de télécharger {nom}. Détail :\n  - " + "\n  - ".join(erreurs))


if TELECHARGER or not all(os.path.exists(os.path.join(BRUTES, f)) for f in FICHIERS):
    import yfinance as yf

    # A1. YAHOO : S&P 500 (journalier, pour le prix de fin de mois et la volatilité réalisée)
    #     et contrat or GC=F (disponible à partir de 2000)
    print("Yahoo Finance (^GSPC, GC=F)...")
    brut = yf.download(["^GSPC", "GC=F"], start=DEBUT, auto_adjust=False, progress=False)["Close"]
    yahoo = pd.DataFrame({"SP500_prix": brut["^GSPC"], "Or_contrat": brut["GC=F"]})
    if yahoo["SP500_prix"].dropna().empty:
        raise SystemExit("Yahoo n'a rien renvoyé pour ^GSPC. Relancez dans quelques minutes.")
    yahoo.index.name = "Date"
    yahoo.to_csv(os.path.join(BRUTES, "yahoo_journalier.csv"))
    print(f"  {len(yahoo)} jours, de {yahoo.index[0].date()} à {yahoo.index[-1].date()}")

    # A2. FRED (banque fédérale de Saint-Louis)
    print("FRED (DGS10, DTB3, BAA, AAA, CPIAUCSL)...")
    def fred(code):
        texte = telecharger(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}").text
        s = pd.read_csv(io.StringIO(texte), index_col=0, parse_dates=True).iloc[:, 0]
        return pd.to_numeric(s, errors="coerce").loc[DEBUT:]
    fr = pd.concat({"Taux10": fred("DGS10"), "TauxCash": fred("DTB3"), "BAA": fred("BAA"),
                    "AAA": fred("AAA"), "CPI": fred("CPIAUCSL")}, axis=1)
    fr.index.name = "Date"
    fr.to_csv(os.path.join(BRUTES, "fred.csv"))
    print(f"  {len(fr)} lignes, de {fr.index[0].date()} à {fr.index[-1].date()}")

    # A3. SHILLER : dividendes et bénéfices du S&P 500 (fichier Excel ie_data.xls)
    print("Robert Shiller (dividendes, bénéfices)...")
    # Le fichier à jour est sur shillerdata.com ; l'adresse de Yale est une ancienne copie
    def shiller_site():
        return telecharger(lien_dans_page("https://shillerdata.com/", r"ie_data\.xls")).content
    def shiller_lien_direct():
        return telecharger("https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/"
                           "downloads/c838cbf2-d3d1-49fe-b957-08441db9b674/ie_data.xls").content
    def shiller_yale():
        return telecharger("http://www.econ.yale.edu/~shiller/data/ie_data.xls").content
    contenu = essayer("les données de Shiller", [shiller_site, shiller_lien_direct, shiller_yale])
    feuille = pd.read_excel(io.BytesIO(contenu), sheet_name="Data", header=None)
    debut_table = feuille.index[feuille.iloc[:, 0].astype(str).str.strip() == "Date"][0]
    t = feuille.iloc[debut_table + 1:, :5]
    t.columns = ["Date", "P", "D", "E", "CPI"]
    t = t[pd.to_numeric(t["Date"], errors="coerce").notna()]
    annee = t["Date"].astype(float).astype(int)
    mois = ((t["Date"].astype(float) - annee) * 100).round().astype(int)   # 1871.1 = octobre
    t.index = pd.to_datetime(dict(year=annee, month=mois, day=1)) + pd.offsets.MonthEnd(0)
    shiller = t[["P", "D", "E"]].apply(pd.to_numeric, errors="coerce").loc[DEBUT:]
    shiller.index.name = "Date"
    shiller.to_csv(os.path.join(BRUTES, "shiller.csv"))
    print(f"  {len(shiller)} mois, de {shiller.index[0].date()} à {shiller.index[-1].date()}")

    # A4. OR avant 2000 : moyenne mensuelle de la Banque mondiale (« Pink Sheet »)
    print("Banque mondiale (prix de l'or mensuel)...")
    def or_banque_mondiale():
        lien = lien_dans_page("https://www.worldbank.org/en/research/commodity-markets",
                              r"CMO-Historical-Data-Monthly\.xlsx")
        x = pd.read_excel(io.BytesIO(telecharger(lien).content), sheet_name="Monthly Prices",
                          header=None)
        ligne = x.index[x.apply(lambda l: l.astype(str).str.strip().eq("Gold").any(), axis=1)][0]
        col = x.columns[x.loc[ligne].astype(str).str.strip().eq("Gold")][0]
        d = x.iloc[ligne + 1:, [0, col]].dropna()
        d = d[d.iloc[:, 0].astype(str).str.match(r"^\d{4}M\d{2}$")]
        idx = pd.to_datetime(d.iloc[:, 0].str.replace("M", "-") + "-01") + pd.offsets.MonthEnd(0)
        return pd.Series(pd.to_numeric(d.iloc[:, 1]).values, index=idx)
    def or_datahub():
        texte = telecharger("https://datahub.io/core/gold-prices/_r/-/data/monthly.csv").text
        d = pd.read_csv(io.StringIO(texte))
        idx = pd.to_datetime(d.iloc[:, 0].astype(str).str[:7] + "-01") + pd.offsets.MonthEnd(0)
        return pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=idx)
    or_bm = essayer("le prix de l'or", [or_banque_mondiale, or_datahub]).loc[DEBUT:]
    or_bm.rename("Or_moyenne").rename_axis("Date").to_frame().to_csv(
        os.path.join(BRUTES, "or_banque_mondiale.csv"))
    print(f"  {len(or_bm)} mois, de {or_bm.index[0].date()} à {or_bm.index[-1].date()}")
else:
    print("TELECHARGER = False : on réutilise l'instantané de donnees/brutes/")


# #############################################################################
# PARTIE B : PRÉTRAITEMENT
# #############################################################################
yahoo = charger(BRUTES, "yahoo_journalier.csv")
fr = charger(BRUTES, "fred.csv")
shiller = charger(BRUTES, "shiller.csv")
or_bm = charger(BRUTES, "or_banque_mondiale.csv")["Or_moyenne"]

# B1. Valeurs manquantes (jours fériés) : report de la dernière valeur, 5 jours maximum
manquants = pd.DataFrame({"Valeurs manquantes (avant)": pd.concat([yahoo, fr], axis=1)
                          .apply(lambda s: s.loc[s.first_valid_index():].isna().sum())})
yahoo = yahoo.ffill(limit=5)
fr = fr.ffill(limit=5)
manquants.to_csv(os.path.join(RESULTATS, "01_valeurs_manquantes.csv"))

# B2. Passage en MENSUEL : la dernière valeur connue de chaque mois (fin de mois)
fin = lambda d: d.resample("ME").last()
prix_sp = fin(yahoo["SP500_prix"])
or_contrat = fin(yahoo["Or_contrat"])
taux = fin(fr[["Taux10", "TauxCash"]])
mensuel_fred = fr[["BAA", "AAA", "CPI"]].resample("ME").last()     # séries déjà mensuelles
shiller = shiller.resample("ME").last()

# Volatilité réalisée du S&P 500 dans le mois (écarts-types des rendements journaliers,
# annualisés) : mesure du stress du marché disponible depuis 1928 (le VIX date de 1990)
vol_realisee = yahoo["SP500_prix"].pct_change().resample("ME").std() * np.sqrt(252)

# B3. RENDEMENTS MENSUELS DES 4 ACTIFS
r = pd.DataFrame(index=prix_sp.index)
# Actions : variation du prix de fin de mois + dividende du mois.
# Rendement des dividendes = dividende annuel / prix (Shiller). Les derniers mois sont
# publiés avec retard : on prolonge le dernier rendement connu (il bouge très lentement).
rdt_div = (shiller["D"] / shiller["P"]).reindex(prix_sp.index)
manque = rdt_div.index[rdt_div.index > rdt_div.last_valid_index()]
if len(manque):
    print(f"  Dividendes prolongés sur {len(manque)} mois récents (dernier connu : "
          f"{rdt_div.last_valid_index().date()})")
rdt_div = rdt_div.ffill()
r["SP500"] = prix_sp / prix_sp.shift(1) - 1 + rdt_div.shift(1) / 12

# Obligations : obligation d'État 10 ans achetée au pair en début de mois (coupon = taux du
# moment), revendue en fin de mois au nouveau taux. Rendement = coupon du mois + variation
# de prix due à la variation des taux (méthode standard des bases de données de rendements).
def rendement_obligation(y0, y1, maturite=10):
    c, y, n = y0 / 100, y1 / 100, (maturite - 1 / 12) * 2           # coupons semestriels
    prix = c / 2 * (1 - (1 + y / 2) ** -n) / (y / 2) + (1 + y / 2) ** -n
    return prix - 1 + c / 12
r["Obligations"] = rendement_obligation(taux["Taux10"].shift(1), taux["Taux10"])

# Or : moyenne mensuelle de la Banque mondiale jusqu'en 2000, puis prix de fin de mois du
# contrat GC=F (plus réaliste : c'est le prix auquel on peut vraiment acheter ou vendre)
or_r = or_bm.pct_change()
contrat_r = or_contrat.pct_change()
r["Or"] = or_r.reindex(r.index).where(r.index < "2001-01-01", contrat_r.reindex(r.index))

# Cash : le taux du T-bill connu en DÉBUT de mois (fin du mois précédent) / 12
r["Cash"] = taux["TauxCash"].shift(1) / 100 / 12

# B4. VARIABLES DE MARCHÉ (datées au moment où elles étaient connues)
inflation = mensuel_fred["CPI"].pct_change(12).shift(1) * 100     # publiée le mois suivant
rdt_ben = (shiller["E"] / shiller["P"]).reindex(r.index).shift(3).ffill()   # publiés ~3 mois plus tard
macro = pd.DataFrame(index=r.index)
macro["Taux10"] = taux["Taux10"]
macro["TauxCash"] = taux["TauxCash"]
macro["Spread_credit"] = (mensuel_fred["BAA"] - mensuel_fred["AAA"]).reindex(r.index)
macro["Inflation"] = inflation.reindex(r.index)
macro["Rdt_dividendes"] = rdt_div.reindex(r.index) * 100
macro["Rdt_benefices"] = rdt_ben * 100
macro["Vol_realisee"] = vol_realisee.reindex(r.index) * 100

# B5. PÉRIODE D'ÉTUDE : 1980 -> dernier mois COMPLET (le mois en cours est exclu)
dernier_jour = yahoo.index[-1]
complet = r.index <= (dernier_jour if dernier_jour.is_month_end else dernier_jour - pd.offsets.MonthEnd(1))
r, macro = r[complet], macro[complet]
r = r[ACTIFS].loc["1979-01-01":].dropna()
macro = macro.loc[r.index]
macro = macro.ffill(limit=3)          # les toutes dernières publications peuvent manquer
r.index.name = macro.index.name = "Date"

# B6. VALEURS EXTRÊMES (|z| > 4) : repérées, CONSERVÉES (vraies crises : 1987, 2008, 2020)
z = (r[ACTIFS_RISQUES] - r[ACTIFS_RISQUES].mean()) / r[ACTIFS_RISQUES].std()
extremes = r[ACTIFS_RISQUES][(z.abs() > 4).any(axis=1)].round(4)
extremes.to_csv(os.path.join(RESULTATS, "01_valeurs_extremes.csv"))
print(f"\nMois extrêmes (|z| > 4) : {len(extremes)}, conservés :")
print(extremes.to_string())

# B7. ENREGISTREMENT ET CONTRÔLES DE COHÉRENCE
r.to_csv(os.path.join(DONNEES, "rendements_mensuels.csv"))
macro.to_csv(os.path.join(DONNEES, "macro_mensuelles.csv"))
print(f"\nDonnées mensuelles : {len(r)} mois, de {r.index[0].date()} à {r.index[-1].date()}")
print("\nStatistiques des rendements MENSUELS :")
print(r.describe().round(4))
annuel = (1 + r).prod() ** (12 / len(r)) - 1
print("\nRendement annuel moyen depuis le début :", (annuel * 100).round(1).to_dict())
assert r["SP500"].std() > r["Obligations"].std(), "Actions moins risquées que les obligations ?"
assert 0.05 < annuel["SP500"] < 0.15, "Rendement des actions anormal : vérifier les données"
assert macro.notna().all().all(), "Variables de marché manquantes"
print("Contrôles de cohérence : OK")
