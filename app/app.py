import base64
from datetime import date, datetime, timedelta, timezone
import html
import json
import math
import random
import time
import unicodedata
import urllib.parse
from pathlib import Path
try:
    from zoneinfo import ZoneInfo

    FUSEAU_PARIS = ZoneInfo("Europe/Paris")
except Exception:
    FUSEAU_PARIS = None

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from streamlit_searchbox import st_searchbox

# Nom du cinéma affiché dans l'onglet et en haut de la page
NOM_CINEMA = "Zeste d'humour"

# Logo vectoriel intégré : mascotte orange souriante et clignant de l'œil avec sa feuille (aucun emoji)
SVG_ORANGE = (
    '<svg xmlns="http://www.w3.org/2000/svg" class="icone-orange" viewBox="0 0 100 100" width="1em" height="1em" aria-hidden="true">'
    '<path d="M53 22 C56 11, 70 4, 87 10 C82 21, 69 26, 53 22 Z" fill="#387C70"/>'
    '<path d="M54 21.5 C64 15, 74 12, 84 11" fill="none" stroke="#A8E1D3" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="50" cy="57" r="38" fill="#E36C38"/>'
    '<path d="M22.5 46 A30 30 0 0 1 42 28" fill="none" stroke="#EE9B74" stroke-width="6.5" stroke-linecap="round"/>'
    '<circle cx="42.5" cy="28" r="1.4" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="29" cy="36.5" r="1.3" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="75.5" cy="42.5" r="1.4" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="69" cy="77" r="1.6" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="61" cy="86" r="1.3" fill="#C8592C" opacity="0.6"/>'
    '<ellipse class="orange-oeil-ouvert" cx="37.5" cy="51.5" rx="4.2" ry="5.6" fill="#5C4D3C"/>'
    '<path d="M55.5 53 Q63 42.5 70.5 52.5" fill="none" stroke="#5C4D3C" stroke-width="4.6" stroke-linecap="round"/>'
    '<path class="orange-sourire" d="M31 67.5 Q50.5 83.5 70 66.5" fill="none" stroke="#5C4D3C" stroke-width="5" stroke-linecap="round"/>'
    "</svg>"
)
ICONE_ONGLET = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(SVG_ORANGE.encode("utf-8")).decode("ascii")
)
SVG_FLECHE_EXTERNE = (
    '<svg viewBox="0 0 24 24" width="0.92em" height="0.92em" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
    'style="flex-shrink: 0;">'
    '<path d="M7 17L17 7"/><path d="M7 7h10v10"/>'
    "</svg>"
)
SVG_YOUTUBE = (
    '<svg viewBox="0 0 24 17" width="18" height="13" aria-hidden="true" style="flex-shrink: 0;">'
    '<rect width="24" height="17" rx="4" fill="#FF0000"/>'
    '<polygon points="9.5 4.2 9.5 12.8 16.8 8.5" fill="#FFFFFF"/>'
    "</svg>"
)
CHEMIN_COEUR_SVG = (
    "M12 20.6C12 20.6 4 15.2 4 9.5C4 6.8 6.1 4.8 8.6 4.8"
    "C10.2 4.8 11.4 5.7 12 6.8C12.6 5.7 13.8 4.8 15.4 4.8"
    "C17.9 4.8 20 6.8 20 9.5C20 15.2 12 20.6 12 20.6Z"
)
SVG_COEUR_VIDE = (
    '<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="#FBF7EE" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    f'<path d="{CHEMIN_COEUR_SVG}"/>'
    "</svg>"
)
SVG_COEUR_PLEIN = (
    '<svg viewBox="0 0 24 24" width="17" height="17" fill="#FC7138" stroke="#FC7138" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    f'<path d="{CHEMIN_COEUR_SVG}"/>'
    "</svg>"
)
SVG_CATALOGUE = (
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="3" width="7" height="7" rx="1.5"/>'
    '<rect x="14" y="3" width="7" height="7" rx="1.5"/>'
    '<rect x="3" y="14" width="7" height="7" rx="1.5"/>'
    '<rect x="14" y="14" width="7" height="7" rx="1.5"/>'
    "</svg>"
)
SVG_PROGRAMME = (
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<rect x="3" y="4" width="18" height="17" rx="2"/>'
    '<line x1="16" y1="2" x2="16" y2="6"/>'
    '<line x1="8" y1="2" x2="8" y2="6"/>'
    '<line x1="3" y1="10" x2="21" y2="10"/>'
    "</svg>"
)
JOURS_SEMAINE_FR = ("Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche")
JOURS_COURTS_FR = ("Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim")
MOIS_FR = (
    "",
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
)
MAX_FAVORIS = 50
FILMS_PAR_LOT_CATALOGUE = 48
ORIGINES_CATALOGUE = {
    "tous": "Tous",
    "fr": "Productions françaises",
    "intl": "Internationales",
}
EPOQUES_CATALOGUE = (
    ("60s", 1960, 1969),
    ("70s", 1970, 1979),
    ("80s", 1980, 1989),
    ("90s", 1990, 1999),
    ("2000s", 2000, 2009),
    ("2010s", 2010, 2019),
    ("2020s", 2020, 2029),
)
TRIS_CATALOGUE = {"pop": "Popularité", "note": "Note", "annee": "Année"}
# Durée pendant laquelle le même film « À l'affiche » reste affiché à l'accueil (en secondes)
DUREE_A_L_AFFICHE_SECONDES = 120
# Mode Noël secret : True = activable par 3 clics rapides dans la zone secrète (éteint par défaut) ;
# False = aucun élément ni script de Noël n'est injecté (site strictement identique à la version sans Noël)
MODE_NOEL_DISPONIBLE = True
CATEGORIE_ACCUEIL_DEFAUT = "affiche"
CATEGORIES_ACCUEIL_VALIDES = (
    {"noel", "affiche", "incontournables", "fr", "famille"}
    if MODE_NOEL_DISPONIBLE
    else {"affiche", "incontournables", "fr", "famille"}
)
FILMS_NOEL = (
    "tt0084555",
    "tt0314331",
    "tt0283832",
    "tt0993789",
    "tt7018010",
    "tt0211286",
    "tt3532850",
    "tt1754455",
    "tt3332410",
    "tt14142950",
    "tt12754820",
    "tt23508832",
    "tt38504906",
    "tt0158530",
    "tt5851904",
)

SVG_ORANGE_NOEL = (
    '<svg xmlns="http://www.w3.org/2000/svg" class="icone-orange icone-orange-noel" viewBox="0 0 100 100" width="1em" height="1em" aria-hidden="true">'
    '<circle cx="50" cy="57" r="38" fill="#E36C38"/>'
    '<circle cx="29" cy="40" r="1.3" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="75.5" cy="46" r="1.4" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="69" cy="77" r="1.6" fill="#C8592C" opacity="0.6"/>'
    '<circle cx="61" cy="86" r="1.3" fill="#C8592C" opacity="0.6"/>'
    '<ellipse cx="37.5" cy="53.5" rx="4.2" ry="5.6" fill="#5C4D3C"/>'
    '<path d="M55.5 55 Q63 44.5 70.5 54.5" fill="none" stroke="#5C4D3C" stroke-width="4.6" stroke-linecap="round"/>'
    '<path d="M31 68.5 Q50.5 84.5 70 67.5" fill="none" stroke="#5C4D3C" stroke-width="5" stroke-linecap="round"/>'
    '<g transform="rotate(-10 50 34)">'
    '<path d="M17 37 C19 20, 33 7, 52 5 C68 3.5, 82 11, 90 24 C84 22, 78 21, 73 22 C77 27, 80 32, 83 37 Z" fill="#B8322A"/>'
    '<path d="M52 5 C68 3.5, 82 11, 90 24 C84 22, 78 21, 73 22 C70 15, 62 9, 52 5 Z" fill="#8E2620"/>'
    '<path d="M14 38 Q50 30 86 38" fill="none" stroke="#FBF1E3" stroke-width="10" stroke-linecap="round"/>'
    '<circle cx="91" cy="26" r="7" fill="#FBF1E3"/>'
    "</g>"
    "</svg>"
)


def _etoile_svg_points(cx, cy, r_ext, r_int=None):
    """Calcule les sommets SVG d'une étoile à 5 branches."""
    if r_int is None:
        r_int = r_ext * 0.42
    pts = []
    for k in range(10):
        angle = -math.pi / 2 + k * math.pi / 5
        rayon = r_ext if k % 2 == 0 else r_int
        pts.append(f"{cx + rayon * math.cos(angle):.1f},{cy + rayon * math.sin(angle):.1f}")
    return " ".join(pts)


def _generer_aiguilles_branche(x1, y1, x2, y2, nb_paires, longueur=13):
    """Génère des aiguilles de sapin des deux côtés d'une tige brune."""
    couleurs = ("#17483F", "#1F5C52", "#2E7A6C")
    dx = x2 - x1
    dy = y2 - y1
    norme = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norme, dy / norme
    nx, ny = -uy, ux
    aiguilles = [
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        'stroke="#5C4030" stroke-width="3.6" stroke-linecap="round"/>'
    ]
    for i in range(nb_paires):
        t = (i + 0.5) / nb_paires
        bx = x1 + dx * t
        by = y1 + dy * t
        c_haut = couleurs[i % len(couleurs)]
        c_bas = couleurs[(i + 1) % len(couleurs)]
        l_var = longueur * (0.78 + 0.28 * ((i % 3) / 2))
        for signe, couleur in ((1, c_haut), (-1, c_bas)):
            px = bx + (ux * 0.55 + nx * signe * 0.85) * l_var
            py = by + (uy * 0.55 + ny * signe * 0.85) * l_var
            aiguilles.append(
                f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
                f'stroke="{couleur}" stroke-width="2.1" stroke-linecap="round"/>'
            )
    return "".join(aiguilles)


def _generer_boule_svg(cx, y_attache, cy, rayon, couleur, bande_y_offset, classe_pendule, desktop_only=False):
    """Construit une boule de Noël suspendue avec fil fin, attache dorée, bande crème et reflet."""
    classe_extra = " hero-deco-desktop-only" if desktop_only else ""
    y_cap = cy - rayon - 3.2
    bande_x1 = cx - rayon * 0.94
    bande_x2 = cx + rayon * 0.94
    bande_cy = cy + bande_y_offset
    return (
        f'<g class="hero-deco-pendule {classe_pendule}{classe_extra}" style="transform-origin: {cx}px {y_attache}px;">'
        f'<line x1="{cx}" y1="{y_attache}" x2="{cx}" y2="{y_cap:.1f}" stroke="#D8CEBE" stroke-opacity="0.55" stroke-width="1.15"/>'
        f'<circle cx="{cx}" cy="{y_cap - 1.2:.1f}" r="1.6" fill="none" stroke="#E7C26B" stroke-width="1.1"/>'
        f'<rect x="{cx - 3.2:.1f}" y="{y_cap:.1f}" width="6.4" height="3.8" rx="1" fill="#E7C26B"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{rayon}" fill="{couleur}"/>'
        f'<path d="M{bande_x1:.1f} {cy - 0.5:.1f} Q{cx} {bande_cy:.1f} {bande_x2:.1f} {cy - 0.5:.1f}" '
        f'fill="none" stroke="#FBF1E3" stroke-opacity="0.82" stroke-width="{max(1.3, rayon * 0.12):.1f}" stroke-linecap="round"/>'
        f'<ellipse cx="{cx - rayon * 0.34:.1f}" cy="{cy - rayon * 0.34:.1f}" '
        f'rx="{rayon * 0.22:.1f}" ry="{rayon * 0.33:.1f}" '
        f'transform="rotate(-24 {cx - rayon * 0.34:.1f} {cy - rayon * 0.34:.1f})" fill="#FFFFFF" opacity="0.38"/>'
        "</g>"
    )


def _construire_svg_branches_noel():
    """Compose les branches de sapin et les 4 décorations du coin haut droit du bandeau."""
    branche_gauche = (
        '<g class="hero-deco-desktop-only">'
        + _generer_aiguilles_branche(260, 8, 55, 22, nb_paires=24, longueur=13.5)
        + "</g>"
    )
    branche_principale = _generer_aiguilles_branche(260, 12, 108, 66, nb_paires=20, longueur=14)
    branche_droite = _generer_aiguilles_branche(258, 18, 192, 92, nb_paires=12, longueur=12)

    boule_orange = _generer_boule_svg(
        cx=92, y_attache=19.5, cy=46, rayon=9.5, couleur="#FC7138",
        bande_y_offset=2.8, classe_pendule="hero-pendule-1", desktop_only=True,
    )
    boule_rouge = _generer_boule_svg(
        cx=144, y_attache=53, cy=83, rayon=15, couleur="#B8322A",
        bande_y_offset=4.2, classe_pendule="hero-pendule-2", desktop_only=False,
    )
    etoile = (
        '<g class="hero-deco-pendule hero-pendule-3 hero-deco-desktop-only" style="transform-origin: 186px 38px;">'
        '<line x1="186" y1="38" x2="186" y2="98" stroke="#D8CEBE" stroke-opacity="0.55" stroke-width="1.15"/>'
        f'<polygon points="{_etoile_svg_points(186, 111, 13.5, 5.8)}" fill="#E7C26B"/>'
        f'<polygon points="{_etoile_svg_points(186, 111, 7.5, 3.2)}" fill="#F6DF9B" opacity="0.55"/>'
        "</g>"
    )
    boule_canard = _generer_boule_svg(
        cx=226, y_attache=54, cy=86, rayon=12, couleur="#008575",
        bande_y_offset=3.4, classe_pendule="hero-pendule-4", desktop_only=False,
    )
    return (
        '<div class="hero-branches-noel" aria-hidden="true">'
        '<svg viewBox="0 0 260 155" width="380" height="226">'
        f"{branche_gauche}{branche_principale}{branche_droite}"
        f"{boule_orange}{boule_rouge}{etoile}{boule_canard}"
        "</svg>"
        "</div>"
    )


def _construire_svg_sapins_noel():
    """Construit 3 sapins géométriques minimalistes pour le coin bas droit du bandeau."""
    specs = [
        (26, 56, 32, 0.32),
        (82, 100, 56, 0.46),
        (140, 74, 42, 0.38),
    ]
    base_y = 112
    tronc_h = 8
    elements = []
    for cx, hauteur, largeur, opacite in specs:
        sommet_y = base_y - hauteur
        corps_h = hauteur - tronc_h - 6
        y1_top = sommet_y + 6
        y1_bot = y1_top + corps_h * 0.36
        y2_top = y1_top + corps_h * 0.24
        y2_bot = y1_top + corps_h * 0.68
        y3_top = y1_top + corps_h * 0.52
        y3_bot = base_y - tronc_h
        w1, w2, w3 = largeur * 0.26, largeur * 0.39, largeur * 0.5
        tronc_w = max(4.0, largeur * 0.14)
        elements.append(
            f'<g opacity="{opacite}">'
            f'<rect x="{cx - tronc_w / 2:.1f}" y="{y3_bot}" width="{tronc_w:.1f}" height="{tronc_h}" rx="1" fill="#4E3829"/>'
            f'<polygon points="{cx},{y3_top:.1f} {cx - w3:.1f},{y3_bot} {cx + w3:.1f},{y3_bot}" fill="#2E7A6C"/>'
            f'<polygon points="{cx},{y2_top:.1f} {cx - w2:.1f},{y2_bot:.1f} {cx + w2:.1f},{y2_bot:.1f}" fill="#2E7A6C"/>'
            f'<polygon points="{cx},{y1_top:.1f} {cx - w1:.1f},{y1_bot:.1f} {cx + w1:.1f},{y1_bot:.1f}" fill="#2E7A6C"/>'
            f'<polygon points="{_etoile_svg_points(cx, y1_top - 2.2, 4.6, 2.0)}" fill="#E7C26B"/>'
            "</g>"
        )
    return (
        '<div class="hero-sapins-noel" aria-hidden="true">'
        '<svg viewBox="0 0 172 112" width="166" height="108">'
        + "".join(elements)
        + "</svg>"
        "</div>"
    )


SVG_HERO_BRANCHES_NOEL = _construire_svg_branches_noel()
SVG_HERO_SAPINS_NOEL = _construire_svg_sapins_noel()

# Chemin vers le dossier des données propres (fonctionne quel que soit le dossier de lancement)
DOSSIER = Path(__file__).parent.parent / "data" / "propre"
FICHIER_RESUMES_FR = Path(__file__).parent / "resumes_fr.csv"
FICHIER_RESUMES_FR_REVUS = Path(__file__).parent / "resumes_fr_revus.csv"
FICHIER_EQUIPE = Path(__file__).parent / "equipe_films.csv"
FICHIER_BANDES_ANNONCES = Path(__file__).parent / "bandes_annonces.csv"
URL_BASE_AFFICHE = "https://image.tmdb.org/t/p/w500"

# Dictionnaire pour traduire les 21 genres du catalogue uniquement à l'affichage
GENRES_FR = {
    "Action": "Action",
    "Adventure": "Aventure",
    "Animation": "Animation",
    "Biography": "Biopic",
    "Comedy": "Comédie",
    "Crime": "Policier",
    "Documentary": "Documentaire",
    "Drama": "Drame",
    "Family": "Famille",
    "Fantasy": "Fantastique",
    "History": "Historique",
    "Horror": "Horreur",
    "Music": "Musique",
    "Musical": "Comédie musicale",
    "Mystery": "Mystère",
    "Romance": "Romance",
    "Sci-Fi": "Science-fiction",
    "Sport": "Sport",
    "Thriller": "Thriller",
    "War": "Guerre",
    "Western": "Western",
}

# Dictionnaire pour traduire les 119 pays de production du catalogue uniquement à l'affichage
PAYS_FR = {
    "Afghanistan": "Afghanistan",
    "Albania": "Albanie",
    "Algeria": "Algérie",
    "Argentina": "Argentine",
    "Armenia": "Arménie",
    "Australia": "Australie",
    "Austria": "Autriche",
    "Azerbaijan": "Azerbaïdjan",
    "Bangladesh": "Bangladesh",
    "Belgium": "Belgique",
    "Benin": "Bénin",
    "Bhutan": "Bhoutan",
    "Bosnia and Herzegovina": "Bosnie-Herzégovine",
    "Brazil": "Brésil",
    "Bulgaria": "Bulgarie",
    "Burkina Faso": "Burkina Faso",
    "Burundi": "Burundi",
    "Cameroon": "Cameroun",
    "Canada": "Canada",
    "Chile": "Chili",
    "China": "Chine",
    "Colombia": "Colombie",
    "Congo": "Congo",
    "Cote D'Ivoire": "Côte d'Ivoire",
    "Croatia": "Croatie",
    "Cuba": "Cuba",
    "Cyprus": "Chypre",
    "Czech Republic": "Tchéquie",
    "Czechoslovakia": "Tchécoslovaquie",
    "Denmark": "Danemark",
    "Egypt": "Égypte",
    "Estonia": "Estonie",
    "Finland": "Finlande",
    "France": "France",
    "Gabon": "Gabon",
    "Georgia": "Géorgie",
    "Germany": "Allemagne",
    "Ghana": "Ghana",
    "Greece": "Grèce",
    "Greenland": "Groenland",
    "Guatemala": "Guatemala",
    "Guinea": "Guinée",
    "Haiti": "Haïti",
    "Hong Kong": "Hong Kong",
    "Hungary": "Hongrie",
    "Iceland": "Islande",
    "India": "Inde",
    "Indonesia": "Indonésie",
    "Iran": "Iran",
    "Iraq": "Irak",
    "Ireland": "Irlande",
    "Israel": "Israël",
    "Italy": "Italie",
    "Japan": "Japon",
    "Jordan": "Jordanie",
    "Kazakhstan": "Kazakhstan",
    "Kenya": "Kenya",
    "Kosovo": "Kosovo",
    "Kyrgyz Republic": "Kirghizistan",
    "Latvia": "Lettonie",
    "Lebanon": "Liban",
    "Lithuania": "Lituanie",
    "Luxembourg": "Luxembourg",
    "Macedonia": "Macédoine",
    "Madagascar": "Madagascar",
    "Malaysia": "Malaisie",
    "Mali": "Mali",
    "Malta": "Malte",
    "Martinique": "Martinique",
    "Mauritania": "Mauritanie",
    "Mexico": "Mexique",
    "Morocco": "Maroc",
    "Myanmar": "Birmanie",
    "Nepal": "Népal",
    "Netherlands": "Pays-Bas",
    "Netherlands Antilles": "Antilles néerlandaises",
    "New Zealand": "Nouvelle-Zélande",
    "Niger": "Niger",
    "Nigeria": "Nigeria",
    "Norway": "Norvège",
    "Palestinian Territory": "Palestine",
    "Papua New Guinea": "Papouasie-Nouvelle-Guinée",
    "Peru": "Pérou",
    "Philippines": "Philippines",
    "Poland": "Pologne",
    "Portugal": "Portugal",
    "Qatar": "Qatar",
    "Romania": "Roumanie",
    "Russia": "Russie",
    "Senegal": "Sénégal",
    "Serbia": "Serbie",
    "Serbia and Montenegro": "Serbie-et-Monténégro",
    "Singapore": "Singapour",
    "Slovakia": "Slovaquie",
    "Slovenia": "Slovénie",
    "South Africa": "Afrique du Sud",
    "South Korea": "Corée du Sud",
    "Soviet Union": "Union soviétique",
    "Spain": "Espagne",
    "Sri Lanka": "Sri Lanka",
    "Swaziland": "Eswatini",
    "Sweden": "Suède",
    "Switzerland": "Suisse",
    "Taiwan": "Taïwan",
    "Tajikistan": "Tadjikistan",
    "Thailand": "Thaïlande",
    "Tunisia": "Tunisie",
    "Turkey": "Turquie",
    "Ukraine": "Ukraine",
    "United Arab Emirates": "Émirats arabes unis",
    "United Kingdom": "Royaume-Uni",
    "United States of America": "États-Unis",
    "Uruguay": "Uruguay",
    "Uzbekistan": "Ouzbékistan",
    "Venezuela": "Venezuela",
    "Yemen": "Yémen",
    "Yugoslavia": "Yougoslavie",
    "Zaire": "Zaïre",
    "Zambia": "Zambie",
}


@st.cache_data
def charger_donnees():
    """Charge le catalogue de films en lecture seule et nettoie les durées manquantes."""
    data = pd.read_csv(DOSSIER / "film_complet.csv")
    data = data.reset_index(drop=True)
    # On remplace les durées manquantes par la durée médiane du catalogue
    data["duree_min"] = data["duree_min"].fillna(data["duree_min"].median())
    return data


@st.cache_data
def charger_resumes_fr(chemin, date_modification):
    """Charge les résumés traduits en français depuis app/resumes_fr.csv.

    Le paramètre `date_modification` sert uniquement de clé de cache pour que
    Streamlit recharge automatiquement le fichier dès qu'il est modifié sur disque.
    """
    return pd.read_csv(
        chemin,
        dtype={"id_imdb": str, "resume_fr": str},
        keep_default_na=False,
    )


@st.cache_data
def charger_equipe(chemin, date_modification):
    """Charge le réalisateur, les acteurs et les scénaristes depuis app/equipe_films.csv.

    Le paramètre `date_modification` sert uniquement de clé de cache pour que
    Streamlit recharge automatiquement le fichier dès qu'il est modifié sur disque.
    """
    return pd.read_csv(
        chemin,
        dtype={"id_imdb": str, "realisateur": str, "acteurs": str, "scenaristes": str},
        keep_default_na=False,
    )


@st.cache_data
def charger_bandes_annonces(chemin, date_modification):
    """Charge les identifiants YouTube des bandes-annonces depuis app/bandes_annonces.csv.

    Le paramètre `date_modification` sert uniquement de clé de cache pour que
    Streamlit recharge automatiquement le fichier dès qu'il est modifié sur disque.
    """
    return pd.read_csv(
        chemin,
        dtype={"id_imdb": str, "youtube_id": str},
        keep_default_na=False,
    )


@st.cache_resource
def entrainer_modele(_data):
    """Prépare les caractéristiques des films et entraîne le modèle NearestNeighbors.

    Le '_' devant _data évite à Streamlit de hacher tout le DataFrame à chaque exécution.
    """
    colonnes_num = ["annee", "duree_min", "note_imdb", "nb_votes_imdb"]

    # Transformation des genres en colonnes binaires (0 ou 1)
    genres = _data["genres"].str.get_dummies(sep=",")
    X = pd.concat([_data[colonnes_num], genres], axis=1)

    # Colonne indiquant si le film est en français (1) ou non (0)
    X["francais"] = (_data["langue_originale"] == "fr").astype(int)

    # Réduction des écarts sur le nombre de votes, puis mise à l'échelle des colonnes numériques
    X["nb_votes_imdb"] = np.log1p(X["nb_votes_imdb"])
    scaler = StandardScaler().set_output(transform="pandas")
    X[colonnes_num] = scaler.fit_transform(X[colonnes_num])

    # Entraînement du modèle des plus proches voisins (6 car le film lui-même sera inclus)
    neighbors = NearestNeighbors(n_neighbors=6, metric="euclidean")
    neighbors.fit(X)

    return X, neighbors


def recommander(position, data, X, neighbors):
    """Retourne les 5 films les plus proches du film situé à `position`."""
    distances, indices = neighbors.kneighbors(X.iloc[[position]])

    # On retire le film sélectionné lui-même pour ne garder que les 5 recommandations
    indices_voisins = [i for i in indices[0] if i != position][:5]
    return data.iloc[indices_voisins]


def creer_affiche_maison(titre, annee):
    """Construit une affiche maison en <span> uniquement (compatible avec <a> et <p>)."""
    titre_html = html.escape(str(titre)) if pd.notna(titre) else ""
    annee_html = str(int(annee)) if pd.notna(annee) else ""
    return (
        '<span class="affiche-maison">'
        f'<span class="affiche-maison-marque">{SVG_ORANGE}<span>Zeste d\'humour</span></span>'
        f'<span class="affiche-maison-titre">{titre_html}</span>'
        f'<span class="affiche-maison-annee">{annee_html}</span>'
        "</span>"
    )


def obtenir_resume(film):
    """Retourne (texte_resume, est_en_anglais) : resumes_fr_revus, puis resumes_fr, puis anglais."""
    resume_en = "" if pd.isna(film.get("resume")) else str(film.get("resume")).strip()
    resume_fr_revu = (
        "" if pd.isna(film.get("resume_fr_revu")) else str(film.get("resume_fr_revu")).strip()
    )
    resume_fr = "" if pd.isna(film.get("resume_fr")) else str(film.get("resume_fr")).strip()

    # On privilégie les résumés revus, sinon resumes_fr.csv, sinon l'anglais
    if resume_fr_revu != "" and resume_fr_revu != resume_en:
        return resume_fr_revu, False

    if resume_fr != "" and resume_fr != resume_en:
        return resume_fr, False

    if resume_en != "":
        return resume_en, True

    return "Résumé non disponible", False


def traduire_genres(genres_texte):
    """Traduit une liste de genres séparés par des virgules (ex. 'Comedy,Drama' -> 'Comédie · Drame')."""
    if pd.isna(genres_texte) or str(genres_texte).strip() == "":
        return ""
    genres_separes = [g.strip() for g in str(genres_texte).split(",") if g.strip()]
    genres_traduits = [GENRES_FR.get(g, g) for g in genres_separes]
    return " · ".join(genres_traduits)


def formater_pays_production_fr(pays_texte, limite=3):
    """Traduit les pays de production en français et limite leur nombre à `limite`."""
    if pd.isna(pays_texte) or str(pays_texte).strip() == "":
        return ""
    pays_separes = [p.strip() for p in str(pays_texte).split(",") if p.strip()]
    if limite is not None:
        pays_separes = pays_separes[:limite]
    pays_traduits = [PAYS_FR.get(p, p) for p in pays_separes]
    return ", ".join(pays_traduits)


def _masque_production_francaise(catalogue):
    """Indique pour chaque film si `France` figure dans son champ `pays_production`."""
    if "pays_production" not in catalogue.columns:
        return pd.Series(False, index=catalogue.index)
    return catalogue["pays_production"].fillna("").apply(
        lambda val: any(pays.strip() == "France" for pays in str(val).split(","))
    )


def formater_duree(duree_min):
    """Transforme une durée en minutes au format '1 h 52' (ou '52 min' sous une heure)."""
    minutes = int(duree_min)
    heures = minutes // 60
    reste = minutes % 60
    if heures > 0:
        return f"{heures} h {reste:02d}"
    return f"{reste} min"


def limiter_noms(texte, limite=None):
    """Formate une liste de noms séparés par des virgules en gardant au plus `limite` noms."""
    if pd.isna(texte) or str(texte).strip() == "":
        return ""
    noms = [nom.strip() for nom in str(texte).split(",") if nom.strip()]
    if limite is not None:
        noms = noms[:limite]
    return ", ".join(noms)


def formater_etoiles(note_imdb):
    """Retourne deux couches d'étoiles superposées (fond gris, remplissage orange exact)."""
    note = min(max(float(note_imdb), 0.0), 10.0)
    largeur = round(note / 10.0 * 100.0, 1)
    return (
        f'<span class="etoiles-note" title="{note:.1f} / 10">'
        '<span class="etoiles-fond">★★★★★</span>'
        f'<span class="etoiles-remplissage" style="width: {largeur}%;">★★★★★</span>'
        "</span>"
    )


def _extraire_genres_fr(genres_texte, limite=None):
    """Retourne la liste des genres traduits en français (éventuellement tronquée à `limite`)."""
    genres_fr = traduire_genres(genres_texte)
    if not genres_fr:
        return []
    genres = [genre for genre in genres_fr.split(" · ") if genre]
    return genres[:limite] if limite is not None else genres


def generer_pastilles_html(genres_texte, limite=None):
    """Retourne les genres traduits sous forme de pastilles HTML <span>."""
    genres = _extraire_genres_fr(genres_texte, limite=limite)
    if not genres:
        return ""
    return "".join(
        f'<span class="pastille-genre">{html.escape(genre)}</span>'
        for genre in genres
    )


def afficher_genres_pastilles(genres_texte):
    """Affiche les genres traduits sous forme de pastilles arrondies."""
    pastilles = generer_pastilles_html(genres_texte)
    if not pastilles:
        return
    st.markdown(pastilles, unsafe_allow_html=True)


def appliquer_style():
    """Regroupe tout le CSS de la page (polices, bandeau, cartes, pastilles et survol)."""
    st.markdown(
        """
        <span class="ancrage-style-global"></span>
        <style>
        /* Importation des polices Google Fonts : PT Sans Narrow (titres) et Open Sans (texte) */
        @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&family=PT+Sans+Narrow:wght@700&display=swap');

        /* Masque l'en-tête technique Streamlit (Deploy et menu) */
        header[data-testid="stHeader"] {
            display: none;
        }

        /* Marges de la page réduites et adaptées à tous les écrans */
        .block-container {
            padding: 0.9rem clamp(0.75rem, 1.5vw, 1.8rem) 1rem clamp(0.75rem, 1.5vw, 1.8rem);
            max-width: 100%;
        }

        /* Police Open Sans adaptée à la taille d'écran (sans toucher aux icônes ni boutons primaires) */
        html, body, .stApp, li, label, input {
            font-family: 'Open Sans', sans-serif;
            font-size: clamp(0.88rem, 1.4vh, 1.02rem);
        }

        /* Texte blanc lisible et pas de retour à la ligne sur les boutons */
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primary"] p {
            color: #FFFFFF;
            font-weight: 600;
            white-space: nowrap;
        }
        [data-testid="stBaseButton-secondary"] {
            white-space: nowrap;
            background-color: #2B2420;
            border-color: #3E342E;
            color: #FBF7EE;
        }
        [data-testid="stBaseButton-secondary"]:hover {
            border-color: #FC7138;
            color: #FC7138;
        }

        /* Police PT Sans Narrow pour tous les titres et les éléments de marque */
        h1, h2, h3, .nav-logo, .hero-titre {
            font-family: 'PT Sans Narrow', sans-serif;
        }

        /* Sous-titres de sections et valeurs des indicateurs en vert canard éclairci pour fond sombre */
        h2, h3, [data-testid="stMetricValue"] {
            color: #2BB3A3;
            margin-top: 0;
        }

        /* Textes discrets et légendes bien lisibles sur fond brun très foncé */
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #CBBFAD;
        }

        /* Blocs dépliables accordés au thème sombre */
        [data-testid="stExpander"] {
            background-color: #2B2420;
            border-color: #3E342E;
            border-radius: 10px;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #FBF7EE;
        }

        /* Sort du flux uniquement les conteneurs de scripts (height="0px") et les 2 conteneurs de style */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"][height="0px"],
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.ancrage-style-global),
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.ancrage-style-noel) {
            position: absolute;
            width: 0;
            height: 0;
            overflow: hidden;
            margin: 0;
        }

        /* Mention des sources verticale discrète, fixée dans la marge droite en bas (hors flux) */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.pied-de-page) {
            position: fixed;
            width: 0;
            height: 0;
            margin: 0;
            padding: 0;
            overflow: visible;
            z-index: 30;
        }
        .pied-de-page {
            position: fixed;
            right: 6px;
            bottom: 16px;
            writing-mode: vertical-rl;
            transform: rotate(180deg);
            font-size: 11px;
            line-height: 1;
            letter-spacing: 0.04em;
            color: #8f7f70;
            opacity: 0.6;
            white-space: nowrap;
            margin: 0;
            padding: 0;
            pointer-events: auto;
            user-select: none;
            transition: opacity 0.15s ease;
        }
        .pied-de-page:hover {
            opacity: 1;
        }

        /* Masque la petite icône d'ancre ajoutée par Streamlit à côté des titres */
        [data-testid="stHeaderActionElements"],
        h1 a,
        h2 a,
        h3 a {
            display: none;
        }

        /* Barre de navigation plus sombre que le fond (#14100E) pour garder du relief */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :has(.nav-logo) {
            position: relative;
            z-index: 50;
            overflow: visible !important;
        }
        [data-testid="stMainBlockContainer"]:has(.catalogue-entete) > [data-testid="stVerticalBlock"] > :has(.nav-logo) {
            position: sticky;
            top: 0;
            z-index: 90;
            padding-top: 0.35rem;
            background-color: #1E1916;
            overflow: visible !important;
        }
        [data-testid="stMainBlockContainer"]:has(.catalogue-entete) [data-testid="stHorizontalBlock"]:has(.nav-logo) {
            background-color: #14100E;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.55);
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) {
            position: relative;
            z-index: 50;
            overflow: visible !important;
            background-color: #14100E;
            border: 1px solid #362D27;
            padding: 0.45rem 1.2rem;
            border-radius: 12px;
            gap: 0.65rem;
            align-items: center;
            margin-bottom: -0.35rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) {
            flex: 0 0 auto;
            width: auto;
            height: 2.5rem;
            display: flex;
            align-items: center;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) [data-testid="stElementContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) [data-testid="stMarkdown"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) [data-testid="stMarkdownContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) .nav-logo-wrap {
            width: auto;
            height: 2.5rem;
            margin: 0 !important;
            padding: 0 !important;
            display: flex;
            align-items: center;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(2) {
            position: relative;
            margin-left: auto;
            flex: 0 1 clamp(240px, 26vw, 410px);
            width: clamp(240px, 26vw, 410px);
            max-width: clamp(240px, 26vw, 410px);
            min-width: 14rem;
            height: 2.5rem;
            overflow: visible !important;
            display: block;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(2) div {
            width: 100%;
            margin: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(2) iframe {
            position: absolute !important;
            top: -19px !important;
            left: 0;
            width: 100% !important;
            max-height: none !important;
            z-index: 60;
        }
        a.nav-logo,
        a.nav-logo:hover,
        a.nav-logo:visited {
            text-decoration: none;
            color: #FC7138;
            font-size: clamp(1.5rem, 2.9vh, 2.1rem);
            font-weight: 700;
            line-height: 1.1;
            cursor: pointer;
            white-space: nowrap;
            display: inline-block;
        }
        .nav-logo-contenu {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
        }
        .icone-orange {
            flex-shrink: 0;
            display: inline-block;
        }
        .nav-logo .icone-orange {
            width: 1.28em;
            height: 1.28em;
        }

        /* Étoiles partielles superposées (fond gris #5C5852, remplissage orange #FC7138) */
        .etoiles-note {
            position: relative;
            display: inline-block;
            line-height: 1;
            vertical-align: -0.05em;
            letter-spacing: 0.04em;
        }
        .etoiles-fond {
            color: #5C5852;
        }
        .etoiles-remplissage {
            position: absolute;
            top: 0;
            left: 0;
            overflow: hidden;
            white-space: nowrap;
            color: #FC7138;
        }

        /* Icônes au trait fines en SVG intégré pour les boutons son et Un zeste de hasard */
        [data-testid="stElementContainer"]:has(.ancrage-son-on),
        [data-testid="stElementContainer"]:has(.ancrage-son-off),
        [data-testid="stElementContainer"]:has(.ancrage-hasard) {
            display: none;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-programme),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-catalogue),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) {
            flex: 0 0 auto;
            width: auto;
            display: flex;
            align-items: center;
            justify-content: flex-end;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-programme) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-catalogue) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-programme) [data-testid="stElementContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-catalogue) [data-testid="stElementContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste) [data-testid="stElementContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(button),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) [data-testid="stButton"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) [data-testid="stButton"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) [data-testid="stButton"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-programme),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-programme) [data-testid="stMarkdown"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-programme) [data-testid="stMarkdownContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) .nav-programme-wrap,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-catalogue),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-catalogue) [data-testid="stMarkdown"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-catalogue) [data-testid="stMarkdownContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) .nav-catalogue-wrap,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-ma-liste),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-ma-liste) [data-testid="stMarkdown"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(.nav-ma-liste) [data-testid="stMarkdownContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) .nav-ma-liste-wrap {
            width: auto;
            height: 2.5rem;
            min-height: 2.5rem;
            margin: 0 !important;
            padding: 0 !important;
            display: flex;
            align-items: center;
            gap: 0;
        }
        a.nav-programme,
        a.nav-programme:visited,
        a.nav-catalogue,
        a.nav-catalogue:visited,
        a.nav-ma-liste,
        a.nav-ma-liste:visited {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            height: 2.5rem;
            min-height: 2.5rem;
            margin: 0 !important;
            padding: 0 0.95rem;
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.16);
            background-color: rgba(255, 255, 255, 0.08);
            color: #FBF7EE;
            font-size: 0.92rem;
            font-weight: 600;
            line-height: 1;
            text-decoration: none;
            white-space: nowrap;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }
        a.nav-programme:hover,
        a.nav-programme.actif,
        a.nav-programme.actif:visited,
        a.nav-catalogue:hover,
        a.nav-catalogue.actif,
        a.nav-catalogue.actif:visited,
        a.nav-ma-liste:hover,
        a.nav-ma-liste.actif,
        a.nav-ma-liste.actif:visited {
            background-color: rgba(252, 113, 56, 0.18);
            border-color: #FC7138;
            color: #FC7138;
        }
        a.nav-programme svg,
        a.nav-catalogue svg,
        a.nav-ma-liste svg {
            display: block;
            width: 15px;
            height: 15px;
            flex-shrink: 0;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.5rem;
            height: 2.5rem;
            min-width: 2.5rem;
            min-height: 2.5rem;
            margin: 0 !important;
            padding: 0;
            border-radius: 50%;
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button:hover,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button:hover {
            background-color: rgba(252, 113, 56, 0.18);
            border-color: #FC7138;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button > div,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button > div,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button p,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button p {
            display: none;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button::before,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button::before {
            content: "";
            display: block;
            width: 1.3rem;
            height: 1.3rem;
            flex-shrink: 0;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button::before {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FBF7EE' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='11 5 6 9 2 9 2 15 6 15 11 19 11 5'/%3E%3Cpath d='M15.5 8.5a5 5 0 0 1 0 7'/%3E%3Cpath d='M18.8 5.8a9 9 0 0 1 0 12.4'/%3E%3C/svg%3E");
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button::before {
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FBF7EE' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='11 5 6 9 2 9 2 15 6 15 11 19 11 5'/%3E%3Cline x1='22' y1='9' x2='16' y2='15'/%3E%3Cline x1='16' y1='9' x2='22' y2='15'/%3E%3C/svg%3E");
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            height: 2.5rem;
            min-height: 2.5rem;
            margin: 0 !important;
            padding: 0 1rem;
            border-radius: 8px;
            font-size: 0.92rem;
            font-weight: 600;
            line-height: 1;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button p {
            margin: 0;
            font-size: inherit;
            font-weight: inherit;
            line-height: 1;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button::before {
            content: "";
            display: inline-block;
            width: 1.05rem;
            height: 1.05rem;
            flex-shrink: 0;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FBF7EE' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='4'/%3E%3Ccircle cx='8.5' cy='8.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='15.5' cy='8.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='12' cy='12' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='8.5' cy='15.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='15.5' cy='15.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3C/svg%3E") center/contain no-repeat;
        }

        /* Section « À l'affiche » et bandeau du film choisi avec fond flouté et voile sombre */
        .st-key-hero_bandeau,
        .st-key-hero_bandeau_fiche {
            position: relative;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 0;
            height: clamp(290px, 42.5vh, 560px);
            background-color: #14100E;
            border: 1px solid #362D27;
            border-radius: 14px;
            padding: clamp(0.75rem, 1.5vh, 1.35rem) clamp(1.4rem, 2.8vw, 2.4rem);
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
        }
        [data-testid="stElementContainer"]:has(.hero-fond),
        [data-testid="stElementContainer"]:has(.hero-fond-sans-affiche) {
            position: absolute;
            inset: 0;
            z-index: 0;
            margin: 0;
        }
        .hero-fond {
            position: absolute;
            inset: -18px;
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            filter: blur(11px) brightness(0.62);
            transform: scale(1.08);
            z-index: 0;
        }
        .hero-fond-sans-affiche {
            position: absolute;
            inset: 0;
            background:
                radial-gradient(circle at 18% 45%, rgba(252, 113, 56, 0.16) 0%, rgba(252, 113, 56, 0) 52%),
                linear-gradient(125deg, #2B2420 0%, #1E1916 58%, #161210 100%);
            z-index: 0;
        }
        .hero-voile {
            position: absolute;
            inset: 0;
            background: linear-gradient(
                90deg,
                rgba(30, 25, 22, 0.95) 0%,
                rgba(30, 25, 22, 0.82) 50%,
                rgba(30, 25, 22, 0.60) 100%
            );
            z-index: 1;
        }
        @keyframes zesteKenBurnsFond {
            0% {
                transform: translate3d(0%, 0%, 0) scale(1);
            }
            100% {
                transform: translate3d(-1.6%, -1.1%, 0) scale(1.08);
            }
        }
        @keyframes zesteProjecteurRespiration {
            0% {
                opacity: 0.14;
            }
            18% {
                opacity: 0.165;
            }
            23% {
                opacity: 0.152;
            }
            42% {
                opacity: 0.19;
            }
            50% {
                opacity: 0.20;
            }
            57% {
                opacity: 0.186;
            }
            74% {
                opacity: 0.195;
            }
            82% {
                opacity: 0.168;
            }
            100% {
                opacity: 0.14;
            }
        }
        @keyframes zesteClinOeilOrange {
            0%, 96.4%, 100% {
                transform: scaleY(1);
            }
            97.2%, 98.45% {
                transform: scaleY(0.14);
            }
        }
        @keyframes zesteSourireOrange {
            0%, 96.4%, 100% {
                transform: scale(1, 1);
            }
            97.2%, 98.45% {
                transform: scale(1.09, 1.04);
            }
        }
        .hero-projecteur {
            position: absolute;
            inset: 0;
            z-index: 2;
            pointer-events: none;
            overflow: hidden;
        }
        .hero-projecteur-faisceau {
            position: absolute;
            top: -50px;
            left: -40px;
            right: -40px;
            bottom: -40px;
            pointer-events: none;
            background: conic-gradient(
                from 223deg at 83% 44px,
                rgba(255, 217, 160, 0) 0deg,
                rgba(255, 217, 160, 0.25) 4deg,
                rgba(255, 217, 160, 0.72) 8.5deg,
                #FFD9A0 11deg,
                rgba(255, 217, 160, 0.72) 13.5deg,
                rgba(255, 217, 160, 0.25) 18deg,
                rgba(255, 217, 160, 0) 22deg,
                rgba(255, 217, 160, 0) 360deg
            );
            -webkit-mask-image: radial-gradient(
                ellipse 82% 88% at 83% 46px,
                #000 0%,
                rgba(0, 0, 0, 0.78) 28%,
                rgba(0, 0, 0, 0.34) 62%,
                transparent 95%
            );
            mask-image: radial-gradient(
                ellipse 82% 88% at 83% 46px,
                #000 0%,
                rgba(0, 0, 0, 0.78) 28%,
                rgba(0, 0, 0, 0.34) 62%,
                transparent 95%
            );
            filter: blur(40px);
            mix-blend-mode: screen;
            opacity: 0.18;
            animation: zesteProjecteurRespiration 9s ease-in-out infinite;
        }
        .hero-projecteur-halo {
            position: absolute;
            top: -54px;
            right: 4%;
            width: 240px;
            height: 120px;
            border-radius: 50%;
            pointer-events: none;
            background: radial-gradient(
                circle,
                rgba(255, 217, 160, 0.26) 0%,
                rgba(255, 217, 160, 0.08) 45%,
                rgba(255, 217, 160, 0) 75%
            );
            filter: blur(20px);
            mix-blend-mode: screen;
        }
        .hero-poussiere-canvas {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            display: block;
            pointer-events: none;
        }
        html:not(.zeste-noel-actif) .hero-fond {
            will-change: transform;
            animation: zesteKenBurnsFond 25s ease-in-out infinite alternate;
        }
        html:not(.zeste-noel-actif) a.nav-logo .icone-orange:not(.icone-orange-noel) .orange-oeil-ouvert {
            transform-box: view-box;
            transform-origin: 37.5px 51.5px;
            animation: zesteClinOeilOrange 20s ease-in-out infinite;
        }
        html:not(.zeste-noel-actif) a.nav-logo .icone-orange:not(.icone-orange-noel) .orange-sourire {
            transform-box: view-box;
            transform-origin: 50.5px 72px;
            animation: zesteSourireOrange 20s ease-in-out infinite;
        }
        html.zeste-noel-actif .hero-projecteur {
            display: none !important;
        }
        html.zeste-video-ouverte .hero-fond,
        html.zeste-video-ouverte .hero-projecteur-faisceau,
        html.zeste-video-ouverte a.nav-logo .icone-orange .orange-oeil-ouvert,
        html.zeste-video-ouverte a.nav-logo .icone-orange .orange-sourire,
        html.zeste-onglet-cache .hero-fond,
        html.zeste-onglet-cache .hero-projecteur-faisceau,
        html.zeste-onglet-cache a.nav-logo .icone-orange .orange-oeil-ouvert,
        html.zeste-onglet-cache a.nav-logo .icone-orange .orange-sourire {
            animation-play-state: paused !important;
        }
        .st-key-hero_contenu {
            position: relative;
            z-index: 2;
            width: 100%;
            gap: clamp(1.2rem, 2.6vw, 2.4rem);
            align-items: center;
        }
        .st-key-hero_contenu > [data-testid="stElementContainer"]:first-child {
            flex: 0 0 auto;
            width: auto;
        }
        .hero-poster-enveloppe {
            position: relative;
            flex-shrink: 0;
            display: inline-block;
        }
        a.hero-poster,
        .hero-poster-fiche {
            flex-shrink: 0;
            display: block;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
        }
        a.hero-poster img {
            height: clamp(245px, 42.5vh, 510px);
            max-height: 100%;
            width: auto;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            display: block;
            transition: transform 0.2s ease;
        }
        a.hero-poster:hover img {
            transform: scale(1.03);
        }
        .st-key-hero_bandeau_fiche {
            height: auto;
            min-height: clamp(235px, 35.5vh, 410px);
            padding: clamp(0.6rem, 1.15vh, 1.15rem) clamp(1.4rem, 2.8vw, 2.4rem);
            margin-bottom: 0.25rem;
        }
        .hero-poster-fiche {
            height: clamp(200px, 31vh, 365px);
            width: calc(clamp(200px, 31vh, 365px) * 2 / 3);
            aspect-ratio: 2 / 3;
        }
        .hero-poster-fiche img,
        .hero-poster-fiche .affiche-maison {
            width: 100%;
            height: 100%;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            display: block;
        }
        .hero-poster-fiche .affiche-maison {
            display: flex;
            border-radius: 0;
            box-shadow: none;
        }
        .st-key-hero_infos {
            flex: 1 1 0%;
            min-width: 0;
            max-width: 75ch;
            gap: 0.35rem;
        }
        .hero-badge {
            display: inline-block;
            color: #FC7138;
            font-size: clamp(0.75rem, 1.35vh, 0.85rem);
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 0 0 0.25rem 0;
        }
        .hero-titre {
            font-size: clamp(1.75rem, 4vh, 2.75rem);
            font-weight: 700;
            line-height: 1.06;
            color: #FFFFFF;
            margin: 0 0 0.3rem 0;
        }
        .st-key-hero_bandeau .hero-titre {
            font-size: clamp(1.95rem, 4.6vh, 3.2rem);
        }
        .hero-titre-original {
            color: #CBBFAD;
            font-size: clamp(0.84rem, 1.45vh, 0.96rem);
            margin: 0 0 0.35rem 0;
        }
        .hero-meta {
            color: #FCE3D6;
            font-size: clamp(0.9rem, 1.6vh, 1.05rem);
            font-weight: 600;
            margin: 0 0 0.45rem 0;
        }
        .hero-genres {
            display: flex;
            flex-wrap: wrap;
            gap: 0.3rem;
            margin: 0 0 0.5rem 0;
        }
        .hero-genres .pastille-genre {
            margin: 0;
        }
        .hero-resume {
            color: #FBF7EE;
            font-size: clamp(0.88rem, 1.55vh, 1.02rem);
            line-height: 1.38;
            margin: 0 0 0.45rem 0;
            max-width: 100%;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.5);
        }
        .hero-resume-langue {
            color: #FCE3D6;
            font-weight: 600;
        }
        .hero-equipe {
            color: #FCE3D6;
            font-size: clamp(0.84rem, 1.45vh, 0.96rem);
            line-height: 1.35;
            margin: 0 0 0.7rem 0;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
        }
        .hero-production {
            color: #CBBFAD;
            font-size: clamp(0.76rem, 1.3vh, 0.86rem);
            line-height: 1.3;
            margin: 0 0 0.35rem 0;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
        }
        .st-key-hero_infos > [data-testid="stElementContainer"]:first-child p:last-child {
            margin-bottom: 0;
        }
        .st-key-hero_actions {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            align-content: flex-start;
            justify-content: flex-start;
            gap: 0.75rem;
            margin-top: 1.25rem;
        }
        .st-key-hero_bandeau_fiche .hero-equipe {
            margin-bottom: 0.22rem;
        }
        .st-key-hero_bandeau_fiche .hero-resume {
            margin-bottom: 0.35rem;
        }
        .st-key-hero_bandeau_fiche .st-key-hero_actions {
            margin-top: 0.55rem;
        }
        .st-key-hero_actions > [data-testid="stElementContainer"],
        .st-key-hero_actions > [class*="st-key-btn_bande_annonce_"] {
            flex: 0 0 auto;
            width: auto;
            height: 44px;
            margin: 0 !important;
            padding: 0 !important;
            display: flex;
            align-items: center;
        }
        .st-key-hero_actions [data-testid="stButton"],
        .st-key-hero_actions [data-testid="stMarkdown"],
        .st-key-hero_actions [data-testid="stMarkdownContainer"],
        .st-key-hero_actions .hero-lien-box {
            width: auto;
            height: 44px;
            min-height: 44px;
            margin: 0 !important;
            padding: 0 !important;
            display: flex;
            align-items: center;
            line-height: 1;
        }
        .st-key-hero_actions p {
            margin: 0 !important;
            line-height: 1;
        }
        .st-key-hero_actions a.hero-bouton,
        .st-key-hero_actions a.hero-bouton:visited,
        .st-key-hero_actions a.hero-bouton-contour,
        .st-key-hero_actions a.hero-bouton-contour:visited,
        .st-key-hero_actions a.hero-bouton-ba,
        .st-key-hero_actions a.hero-bouton-ba:visited,
        .st-key-hero_actions a.hero-bouton-youtube,
        .st-key-hero_actions a.hero-bouton-youtube:visited {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            height: 44px;
            min-height: 44px;
            margin: 0 !important;
            border-radius: 8px;
            font-family: inherit;
            font-size: 0.94rem;
            font-weight: 600;
            line-height: 1;
            white-space: nowrap;
            text-decoration: none;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease, transform 0.15s ease;
        }
        .st-key-hero_actions a.hero-bouton,
        .st-key-hero_actions a.hero-bouton:visited,
        .st-key-hero_actions a.hero-bouton-contour,
        .st-key-hero_actions a.hero-bouton-contour:visited,
        .st-key-hero_actions a.hero-bouton-ba,
        .st-key-hero_actions a.hero-bouton-ba:visited {
            padding: 0 1.25rem;
        }
        .st-key-hero_actions a.hero-bouton,
        .st-key-hero_actions a.hero-bouton:visited,
        .st-key-hero_actions a.hero-bouton-ba-primaire,
        .st-key-hero_actions a.hero-bouton-ba-primaire:visited {
            background-color: #FC7138;
            border: 1.5px solid #FC7138;
            color: #FFFFFF;
        }
        .st-key-hero_actions a.hero-bouton:hover,
        .st-key-hero_actions a.hero-bouton-ba-primaire:hover {
            background-color: #e45e27;
            border-color: #ff824f;
            color: #FFFFFF;
            transform: translateY(-1px);
        }
        .st-key-hero_actions a.hero-bouton-contour,
        .st-key-hero_actions a.hero-bouton-contour:visited,
        .st-key-hero_actions a.hero-bouton-ba-contour,
        .st-key-hero_actions a.hero-bouton-ba-contour:visited,
        .st-key-hero_actions a.hero-bouton-youtube,
        .st-key-hero_actions a.hero-bouton-youtube:visited {
            background-color: transparent;
            border: 1.5px solid #FBF7EE;
            color: #FBF7EE;
        }
        .st-key-hero_actions a.hero-bouton-contour:hover,
        .st-key-hero_actions a.hero-bouton-ba-contour:hover,
        .st-key-hero_actions a.hero-bouton-youtube:hover {
            background-color: rgba(251, 247, 238, 0.14);
            border-color: #FFFFFF;
            color: #FFFFFF;
            transform: translateY(-1px);
        }
        .st-key-hero_actions a.hero-bouton-youtube {
            width: 44px;
            min-width: 44px;
            padding: 0;
            flex-shrink: 0;
        }
        .st-key-hero_actions a.hero-bouton-youtube > span {
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .st-key-hero_actions a.hero-bouton-youtube svg {
            width: 22px;
            height: 16px;
        }
        .st-key-hero_actions a.hero-bouton-ba::before {
            content: "";
            display: inline-block;
            width: 0.95em;
            height: 0.95em;
            flex-shrink: 0;
            background-color: currentColor;
            -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpolygon points='6 4 20 12 6 20 6 4'/%3E%3C/svg%3E") center/contain no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpolygon points='6 4 20 12 6 20 6 4'/%3E%3C/svg%3E") center/contain no-repeat;
        }
        .st-key-hero_actions a.hero-bouton-ba.est-vo::after {
            content: "VO";
            font-size: 0.68em;
            font-weight: 700;
            line-height: 1;
            letter-spacing: 0.03em;
            padding: 0.14rem 0.34rem;
            border-radius: 4px;
            border: 1px solid currentColor;
            opacity: 0.9;
        }
        .st-key-hero_actions a.hero-bouton-ba:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .hero-programme-bandeau {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.35rem 0.65rem;
            margin-top: 0.45rem;
            padding: 0.38rem 0.7rem;
            border-radius: 8px;
            background-color: rgba(20, 16, 14, 0.72);
            border: 1px solid rgba(252, 113, 56, 0.36);
            font-size: clamp(0.75rem, 1.3vh, 0.84rem);
            line-height: 1.25;
        }
        .hero-programme-titre {
            color: #FC7138;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.72rem;
            white-space: nowrap;
        }
        .hero-programme-seances {
            display: inline-flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.32rem;
        }
        .hero-programme-pilule {
            display: inline-flex;
            align-items: center;
            gap: 0.28rem;
            padding: 0.14rem 0.48rem;
            border-radius: 6px;
            background-color: rgba(255, 255, 255, 0.07);
            border: 1px solid #3E342E;
            color: #FBF7EE;
            font-weight: 600;
            white-space: nowrap;
        }
        .hero-programme-version {
            display: inline-block;
            padding: 0.06rem 0.28rem;
            border-radius: 4px;
            font-size: 0.68em;
            font-weight: 700;
            letter-spacing: 0.03em;
            line-height: 1.1;
            text-transform: uppercase;
        }
        .hero-programme-version.est-vf {
            background-color: rgba(43, 179, 163, 0.22);
            border: 1px solid rgba(43, 179, 163, 0.55);
            color: #5CD8C9;
        }
        .hero-programme-version.est-vostfr {
            background-color: rgba(252, 113, 56, 0.2);
            border: 1px solid rgba(252, 113, 56, 0.55);
            color: #FC7138;
        }
        a.hero-programme-lien,
        a.hero-programme-lien:visited {
            margin-left: auto;
            color: #FC7138;
            font-weight: 600;
            text-decoration: none;
            white-space: nowrap;
            transition: color 0.15s ease;
        }
        a.hero-programme-lien:hover {
            color: #FFFFFF;
            text-decoration: underline;
            text-underline-offset: 3px;
        }

        /* Lecteur de bande-annonce plein écran façon streaming */
        @keyframes zesteFonduLecteur {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        .lecteur-ba-calque {
            position: fixed;
            inset: 0;
            z-index: 9999;
            background: rgba(10, 8, 7, 0.9);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: clamp(0.75rem, 2.5vw, 2rem);
            animation: zesteFonduLecteur 0.16s ease-out;
        }
        .lecteur-ba-calque[hidden] {
            display: none !important;
        }
        .lecteur-ba-boite {
            width: min(1100px, 90vw, calc((90vh - 110px) * 16 / 9));
            max-width: 100%;
            display: flex;
            flex-direction: column;
            gap: 0.85rem;
        }
        .lecteur-ba-entete {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }
        .lecteur-ba-titre-bloc {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            min-width: 0;
        }
        .lecteur-ba-titre {
            font-family: 'PT Sans Narrow', sans-serif;
            color: #FFFFFF;
            font-size: clamp(1.35rem, 2.8vh, 1.95rem);
            font-weight: 700;
            line-height: 1.1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .lecteur-ba-badge-vo {
            flex-shrink: 0;
            color: #FBF7EE;
            font-size: 0.78rem;
            font-weight: 700;
            line-height: 1;
            letter-spacing: 0.04em;
            padding: 0.18rem 0.42rem;
            border-radius: 4px;
            border: 1px solid rgba(251, 247, 238, 0.75);
        }
        .lecteur-ba-badge-vo[hidden] {
            display: none !important;
        }
        .lecteur-ba-fermer {
            box-sizing: border-box;
            flex-shrink: 0;
            width: 40px;
            height: 40px;
            min-width: 40px;
            min-height: 40px;
            border-radius: 50%;
            border: 1px solid rgba(255, 255, 255, 0.25);
            background-color: rgba(43, 36, 32, 0.88);
            color: #FFFFFF;
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        .lecteur-ba-fermer:hover {
            background-color: #FC7138;
            border-color: #FC7138;
        }
        .lecteur-ba-fermer:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .lecteur-ba-video {
            position: relative;
            width: 100%;
            aspect-ratio: 16 / 9;
            background-color: #000000;
            border: 1px solid #362D27;
            border-radius: 14px;
            overflow: hidden;
            box-shadow: 0 18px 48px rgba(0, 0, 0, 0.72);
        }
        .lecteur-ba-video iframe {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            border: 0;
            display: block;
        }
        .lecteur-ba-pied {
            display: flex;
            justify-content: center;
        }
        .lecteur-ba-pied[hidden] {
            display: none !important;
        }
        a.lecteur-ba-vf,
        a.lecteur-ba-vf:visited {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            height: 42px;
            min-height: 42px;
            padding: 0 1.2rem;
            border-radius: 8px;
            background-color: rgba(43, 36, 32, 0.75);
            border: 1.5px solid #FBF7EE;
            color: #FBF7EE;
            font-size: 0.92rem;
            font-weight: 600;
            line-height: 1;
            text-decoration: none;
            white-space: nowrap;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }
        a.lecteur-ba-vf:hover {
            background-color: rgba(251, 247, 238, 0.14);
            border-color: #FFFFFF;
            color: #FFFFFF;
        }

        /* Barre des catégories façon streaming (texte souligné à gauche) et pagination ronde à droite */
        [data-testid="stElementContainer"]:has(.ancrage-cat),
        [data-testid="stElementContainer"]:has(.ancrage-nav-page),
        [data-testid="stElementContainer"]:has(.ancrage-cat-programme) {
            display: none;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) {
            gap: 0.5rem;
            align-items: center;
            margin-bottom: 0.5rem;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat),
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) {
            flex: 0 0 auto;
            width: auto;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) {
            margin-right: 1.1rem;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat-programme) {
            flex: 1 1 auto;
            width: auto;
            min-width: 0;
            margin-right: 4px;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat-programme) p {
            justify-content: flex-end;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat):not(:has(a.cat-lien[data-categorie="affiche"].actif)) a.accueil-lien-programme {
            display: none;
        }
        a.accueil-lien-programme,
        a.accueil-lien-programme:visited {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            height: 2.75rem;
            min-height: 2.75rem;
            padding: 0 0.9rem;
            border-radius: 999px;
            border: 1px solid #4a3e36;
            background-color: transparent;
            font-size: 13px;
            font-weight: 700;
            line-height: 1;
            color: #d8c8b6;
            text-decoration: none;
            white-space: nowrap;
            transition: border-color 0.15s ease, color 0.15s ease;
        }
        a.accueil-lien-programme svg {
            display: block;
            width: 15px;
            height: 15px;
            flex-shrink: 0;
        }
        a.accueil-lien-programme:hover {
            border-color: #FC7138;
            color: #FC7138;
            text-decoration: none;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) p {
            margin: 0;
            line-height: 1;
            display: flex;
            align-items: center;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) a.cat-lien,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) a.cat-lien:visited {
            display: inline-flex;
            align-items: center;
            background: transparent;
            border: none;
            border-bottom: 3px solid transparent;
            border-radius: 0;
            box-shadow: none;
            padding: 0.25rem 0.1rem;
            min-height: 2.2rem;
            text-decoration: none;
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1.22rem, 2.3vh, 1.48rem);
            font-weight: 700;
            line-height: 1.15;
            color: #B5ADA2;
            white-space: nowrap;
            cursor: pointer;
            transition: color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) a.cat-lien:hover {
            color: #FBF7EE;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) a.cat-lien.actif,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) a.cat-lien.actif:visited {
            border-bottom-color: #FC7138;
            color: #FFFFFF;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien:visited,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) span.nav-page-lien {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            width: 2.75rem;
            height: 2.75rem;
            min-height: 2.75rem;
            padding: 0;
            background-color: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #FBF7EE;
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1;
            text-decoration: none;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien {
            cursor: pointer;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien:hover {
            background-color: #FC7138;
            border-color: #FC7138;
            color: #FFFFFF;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien.desactive,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) span.nav-page-lien.desactive {
            opacity: 0.3;
            cursor: default;
            pointer-events: none;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) a.nav-page-lien span,
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) span.nav-page-lien span {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            line-height: 1;
            transform: translateY(-0.06em);
        }
        .indicateur-page {
            text-align: center;
            font-size: 0.95rem;
            font-weight: 600;
            color: #CBBFAD;
            padding: 0 0.35rem;
            white-space: nowrap;
        }
        .accueil-categories-conteneur {
            width: 100%;
        }
        [data-testid="stMarkdownContainer"]:has(.accueil-categories-conteneur),
        [data-testid="stMarkdownContainer"]:has(.carte-reco) {
            margin-bottom: 0 !important;
        }
        .groupe-categorie-page[hidden] {
            display: none !important;
        }
        .grille-cartes-accueil {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            width: 100%;
        }

        /* Cartes horizontales d'accueil (~30 % de la hauteur d'écran, alignées en haut) */
        .carte-accueil {
            display: flex;
            align-items: flex-start;
            gap: clamp(0.65rem, 1vw, 0.9rem);
            background-color: #2B2420;
            border: 1px solid #3E342E;
            border-radius: 12px;
            padding: clamp(0.45rem, 0.85vh, 0.65rem);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
            height: clamp(195px, 30vh, 415px);
            overflow: hidden;
        }
        .affiche-enveloppe {
            position: relative;
            flex: 0 0 auto;
            height: 100%;
            aspect-ratio: 2 / 3;
            border-radius: 8px;
            overflow: hidden;
        }
        a.carte-accueil-affiche {
            width: 100%;
            height: 100%;
            display: block;
            overflow: hidden;
            border-radius: 8px;
            cursor: pointer;
            text-decoration: none;
        }
        a.carte-accueil-affiche img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            border-radius: 8px;
            display: block;
            transition: transform 0.2s ease;
        }
        a.carte-accueil-affiche:hover img {
            transform: scale(1.04);
        }
        .carte-accueil-infos {
            flex: 1;
            min-width: 0;
            height: 100%;
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            gap: clamp(0.22rem, 0.55vh, 0.42rem);
            overflow: hidden;
        }
        a.carte-accueil-titre,
        a.carte-accueil-titre:visited {
            flex-shrink: 0;
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1.12rem, 2.05vh, 1.38rem);
            font-weight: 700;
            line-height: 1.14;
            color: #FBF7EE;
            text-decoration: none;
            cursor: pointer;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }
        a.carte-accueil-titre:hover {
            color: #FC7138;
        }
        .carte-accueil-meta,
        .carte-accueil-note,
        .carte-accueil-real {
            flex-shrink: 0;
            font-size: clamp(0.78rem, 1.38vh, 0.88rem);
            line-height: 1.25;
            color: #D8CEBE;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .carte-accueil-note {
            color: #FBF7EE;
        }
        .carte-accueil-seance {
            flex-shrink: 0;
            width: 100%;
            font-size: clamp(0.74rem, 1.28vh, 0.84rem);
            font-weight: 700;
            line-height: 1.2;
            color: #FC7138;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .carte-accueil-genres {
            flex-shrink: 0;
            display: flex;
            flex-wrap: wrap;
            gap: 0.22rem;
            max-height: 1.65rem;
            overflow: hidden;
        }
        .carte-accueil-genres .pastille-genre {
            font-size: clamp(0.7rem, 1.2vh, 0.78rem);
            padding: 0.08rem 0.45rem;
            margin: 0;
        }
        .carte-accueil-resume {
            flex: 1;
            min-height: 0;
            width: 100%;
            font-size: clamp(0.79rem, 1.38vh, 0.9rem);
            line-height: 1.35;
            color: #FBF7EE;
            margin-top: 0.1rem;
            overflow: hidden;
            -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 1.3em), transparent 100%);
            mask-image: linear-gradient(to bottom, #000 calc(100% - 1.3em), transparent 100%);
        }

        /* Variante 5 colonnes pour les recommandations sous le bandeau film */
        .carte-reco {
            height: clamp(210px, 30.5vh, 380px);
        }
        .carte-reco a.carte-accueil-titre {
            font-size: clamp(0.98rem, 1.8vh, 1.2rem);
        }
        .carte-reco .carte-accueil-meta,
        .carte-reco .carte-accueil-note,
        .carte-reco .carte-accueil-real {
            font-size: clamp(0.74rem, 1.28vh, 0.84rem);
        }
        .carte-reco .carte-accueil-real {
            width: 100%;
            max-width: 100%;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .carte-reco .carte-accueil-resume {
            font-size: clamp(0.74rem, 1.28vh, 0.84rem);
            line-height: 1.3;
        }

        /* Affiche maison quand l'affiche TMDB manque : proportions 2:3 et dégradé de la charte */
        .affiche-maison {
            box-sizing: border-box;
            aspect-ratio: 2 / 3;
            background: linear-gradient(155deg, #FC7138 0%, #FCE3D6 100%);
            color: #222222;
            padding: 0.85rem 0.7rem;
            border-radius: 8px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: space-between;
            text-align: center;
            overflow: hidden;
            box-shadow: 0 2px 6px rgba(34, 34, 34, 0.1);
            transition: transform 0.2s ease;
        }
        a.carte-accueil-affiche .affiche-maison {
            width: 100%;
            height: 100%;
        }
        a.carte-accueil-affiche:hover .affiche-maison {
            transform: scale(1.02);
        }
        .affiche-maison-marque {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            font-size: 0.72rem;
            font-weight: 600;
            color: #222222;
            opacity: 0.9;
        }
        .affiche-maison-titre {
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1rem, 2.2vh, 1.45rem);
            font-weight: 700;
            line-height: 1.15;
            color: #222222;
            word-break: break-word;
            overflow: hidden;
            display: -webkit-box;
            -webkit-line-clamp: 5;
            -webkit-box-orient: vertical;
        }
        .affiche-maison-annee {
            font-size: 0.82rem;
            font-weight: 600;
            color: #222222;
        }
        .hero-poster-fiche .affiche-maison {
            padding: clamp(0.95rem, 2.6vh, 2.2rem) clamp(0.85rem, 2vh, 1.8rem);
        }
        .hero-poster-fiche .affiche-maison-marque {
            font-size: clamp(0.76rem, 1.45vh, 1.25rem);
            gap: clamp(0.32rem, 0.7vh, 0.6rem);
            padding: 0 2.1rem;
            max-width: 100%;
        }
        .hero-poster-fiche .affiche-maison-titre {
            font-size: clamp(1.4rem, 4vh, 3.2rem);
            line-height: 1.12;
            overflow-wrap: break-word;
            word-break: normal;
            -webkit-line-clamp: 5;
        }
        .hero-poster-fiche .affiche-maison-annee {
            font-size: clamp(0.9rem, 1.9vh, 1.5rem);
        }

        /* Pastilles arrondies pour les genres (orange transparent et texte crème) */
        .pastille-genre {
            display: inline-block;
            background-color: rgba(252, 113, 56, 0.22);
            color: #FBF7EE;
            border: 1px solid rgba(252, 113, 56, 0.45);
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 0.15rem 0.25rem 0.15rem 0;
        }

        /* Bouton cœur SVG en haut à droite de chaque affiche (sans <div> dans le lien) */
        a.bouton-coeur,
        a.bouton-coeur:visited {
            position: absolute;
            top: 0.45rem;
            right: 0.45rem;
            z-index: 3;
            width: 32px;
            height: 32px;
            border-radius: 999px;
            background-color: rgba(20, 16, 14, 0.72);
            border: 1px solid rgba(251, 247, 238, 0.28);
            backdrop-filter: blur(4px);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            text-decoration: none;
            cursor: pointer;
            transition: transform 0.15s ease, background-color 0.15s ease, border-color 0.15s ease;
        }
        .hero-poster-enveloppe a.bouton-coeur {
            top: 0.6rem;
            right: 0.6rem;
            width: 36px;
            height: 36px;
        }
        a.bouton-coeur:hover {
            transform: scale(1.08);
            background-color: rgba(20, 16, 14, 0.9);
            border-color: #FC7138;
        }
        a.bouton-coeur.est-favori,
        a.bouton-coeur.est-favori:visited {
            border-color: rgba(252, 113, 56, 0.75);
        }
        a.bouton-coeur > span {
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        a.bouton-coeur svg {
            display: block;
            width: 17px;
            height: 17px;
        }
        .hero-poster-enveloppe a.bouton-coeur svg {
            width: 19px;
            height: 19px;
        }

        /* Page « Ma liste » et « Catalogue » : en-tête, filtres, pagination, grille dense et état vide */
        .ma-liste-entete,
        .catalogue-entete {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            box-sizing: border-box;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            margin: 0.25rem 0 0.75rem 0;
        }
        .catalogue-entete-gauche {
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
            min-width: 0;
            max-width: 100%;
        }
        .ma-liste-entete h2,
        .catalogue-entete h2 {
            margin: 0;
        }
        .ma-liste-compteur,
        .catalogue-compteur {
            color: #CBBFAD;
            font-size: 0.95rem;
            font-weight: 600;
            margin: 0;
        }
        .catalogue-label-inline {
            display: inline-block;
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            color: #8f7f70;
            white-space: nowrap;
            line-height: 1;
        }
        a.catalogue-reinit,
        a.catalogue-reinit:visited {
            display: inline-block;
            color: #FC7138;
            font-size: 13px;
            font-weight: 600;
            text-decoration: underline;
            text-underline-offset: 3px;
            white-space: nowrap;
            transition: color 0.15s ease;
        }
        a.catalogue-reinit:hover {
            color: #FBF7EE;
        }
        .st-key-catalogue_filtres {
            box-sizing: border-box;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            background-color: #2B2420;
            border: 1px solid #3a302a;
            border-radius: 16px;
            padding: 0.55rem 0.95rem;
            margin-bottom: 0.65rem;
            display: flex !important;
            flex-wrap: wrap !important;
            justify-content: flex-start !important;
            align-items: center !important;
            column-gap: 0.55rem !important;
            row-gap: 0.55rem !important;
        }
        .st-key-catalogue_ambiance {
            box-sizing: border-box;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            padding: 0.1rem 0.15rem;
            margin-bottom: 0.95rem;
            display: flex !important;
            flex-wrap: wrap !important;
            justify-content: flex-start !important;
            align-items: center !important;
            column-gap: 0.65rem !important;
            row-gap: 0.45rem !important;
        }
        .st-key-catalogue_filtres > *,
        .st-key-catalogue_ambiance > *,
        .st-key-catalogue_filtres > [data-testid="stElementContainer"],
        .st-key-catalogue_ambiance > [data-testid="stElementContainer"],
        .st-key-catalogue_origine,
        .st-key-catalogue_epoques,
        .st-key-catalogue_genres {
            flex: 0 1 auto !important;
            width: auto !important;
            min-width: 0;
            max-width: 100%;
            margin: 0 !important;
        }
        .st-key-catalogue_filtres > :has(.catalogue-origine-info) {
            margin-right: 0.95rem !important;
            overflow: visible !important;
        }
        .st-key-catalogue_filtres > :has(.catalogue-origine-info) [data-testid="stMarkdown"],
        .st-key-catalogue_filtres > :has(.catalogue-origine-info) [data-testid="stMarkdownContainer"] {
            overflow: visible !important;
        }
        .catalogue-origine-info {
            position: relative;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 18px;
            height: 18px;
            border-radius: 999px;
            color: #8f7f70;
            cursor: help;
            outline: none;
            transition: color 0.15s ease;
        }
        .catalogue-origine-info svg {
            display: block;
            width: 13px;
            height: 13px;
            flex-shrink: 0;
        }
        .catalogue-origine-info:hover,
        .catalogue-origine-info:focus-visible {
            color: #d8c8b6;
        }
        .catalogue-origine-info:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .catalogue-origine-infobulle {
            position: absolute;
            top: calc(100% + 8px);
            left: 50%;
            transform: translateX(-50%) translateY(-2px);
            z-index: 120;
            width: max-content;
            max-width: min(290px, 76vw);
            padding: 0.42rem 0.65rem;
            border-radius: 8px;
            background-color: #14100E;
            border: 1px solid #4a3e36;
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.55);
            color: #FBF7EE;
            font-size: 12px;
            font-weight: 500;
            line-height: 1.35;
            text-align: left;
            white-space: normal;
            pointer-events: none;
            opacity: 0;
            visibility: hidden;
            transition: opacity 0.15s ease, transform 0.15s ease, visibility 0s linear 0.15s;
        }
        .catalogue-origine-info:hover .catalogue-origine-infobulle,
        .catalogue-origine-info:focus .catalogue-origine-infobulle,
        .catalogue-origine-info:focus-visible .catalogue-origine-infobulle {
            opacity: 1;
            visibility: visible;
            transform: translateX(-50%) translateY(0);
            transition: opacity 0.15s ease, transform 0.15s ease, visibility 0s;
        }
        .st-key-catalogue_filtres [data-testid="stMarkdown"],
        .st-key-catalogue_filtres [data-testid="stMarkdownContainer"],
        .st-key-catalogue_ambiance [data-testid="stMarkdown"],
        .st-key-catalogue_ambiance [data-testid="stMarkdownContainer"] {
            width: auto !important;
            margin: 0 !important;
        }
        .st-key-catalogue_filtres p,
        .st-key-catalogue_ambiance p {
            margin: 0 !important;
            line-height: 1;
        }
        .st-key-catalogue_origine [data-testid="stButtonGroup"] {
            display: inline-flex !important;
            flex-wrap: wrap;
            align-items: center;
            width: fit-content !important;
            max-width: 100%;
            background-color: #1E1916 !important;
            border: 1px solid #3a302a !important;
            border-radius: 999px !important;
            padding: 4px !important;
            gap: 4px !important;
        }
        .st-key-catalogue_origine [data-testid="stButtonGroup"] > *,
        .st-key-catalogue_origine button,
        .st-key-catalogue_origine button:first-child,
        .st-key-catalogue_origine button:last-child,
        .st-key-catalogue_origine button:not(:first-child):not(:last-child) {
            border: 0 !important;
            border-left: 0 !important;
            border-right: 0 !important;
            border-radius: 999px !important;
            box-shadow: none !important;
            outline: none !important;
        }
        .st-key-catalogue_origine button[kind="segmented_control"],
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_control"] {
            background-color: transparent !important;
            color: #d8c8b6 !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 0.3rem 0.85rem !important;
            min-height: 30px !important;
            height: auto !important;
            transition: color 0.15s ease, background-color 0.15s ease;
        }
        .st-key-catalogue_origine button[kind="segmented_control"] *,
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_control"] * {
            color: #d8c8b6 !important;
        }
        .st-key-catalogue_origine button[kind="segmented_control"]:hover,
        .st-key-catalogue_origine button[kind="segmented_control"]:hover *,
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_control"]:hover,
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_control"]:hover * {
            color: #FBF7EE !important;
        }
        .st-key-catalogue_origine button[kind="segmented_controlActive"],
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_controlActive"],
        .st-key-catalogue_origine [aria-pressed="true"],
        .st-key-catalogue_origine [aria-checked="true"] {
            background-color: #FC7138 !important;
            color: #1E1916 !important;
            font-size: 13px !important;
            font-weight: 700 !important;
            padding: 0.3rem 0.85rem !important;
            min-height: 30px !important;
            height: auto !important;
        }
        .st-key-catalogue_origine button[kind="segmented_controlActive"] *,
        .st-key-catalogue_origine [data-testid="stBaseButton-segmented_controlActive"] *,
        .st-key-catalogue_origine [aria-pressed="true"] *,
        .st-key-catalogue_origine [aria-checked="true"] * {
            color: #1E1916 !important;
            font-weight: 700 !important;
        }
        .st-key-catalogue_epoques [data-testid="stButtonGroup"],
        .st-key-catalogue_genres [data-testid="stButtonGroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            max-width: 100%;
        }
        .st-key-catalogue_epoques button[kind="pills"],
        .st-key-catalogue_epoques [data-testid="stBaseButton-pills"],
        .st-key-catalogue_genres button[kind="pills"],
        .st-key-catalogue_genres [data-testid="stBaseButton-pills"] {
            border-radius: 999px !important;
            border: 1px solid #4a3e36 !important;
            background-color: transparent !important;
            color: #d8c8b6 !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 0.28rem 0.78rem !important;
            min-height: 30px !important;
            height: auto !important;
            box-shadow: none !important;
            transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        }
        .st-key-catalogue_epoques button[kind="pills"] *,
        .st-key-catalogue_epoques [data-testid="stBaseButton-pills"] *,
        .st-key-catalogue_genres button[kind="pills"] *,
        .st-key-catalogue_genres [data-testid="stBaseButton-pills"] * {
            color: #d8c8b6 !important;
        }
        .st-key-catalogue_epoques button[kind="pills"]:hover,
        .st-key-catalogue_epoques [data-testid="stBaseButton-pills"]:hover,
        .st-key-catalogue_genres button[kind="pills"]:hover,
        .st-key-catalogue_genres [data-testid="stBaseButton-pills"]:hover {
            border-color: #7c695c !important;
            color: #FBF7EE !important;
        }
        .st-key-catalogue_epoques button[kind="pills"]:hover *,
        .st-key-catalogue_epoques [data-testid="stBaseButton-pills"]:hover *,
        .st-key-catalogue_genres button[kind="pills"]:hover *,
        .st-key-catalogue_genres [data-testid="stBaseButton-pills"]:hover * {
            color: #FBF7EE !important;
        }
        .st-key-catalogue_epoques button[kind="pillsActive"],
        .st-key-catalogue_epoques [data-testid="stBaseButton-pillsActive"],
        .st-key-catalogue_epoques [aria-pressed="true"],
        .st-key-catalogue_epoques [aria-checked="true"],
        .st-key-catalogue_genres button[kind="pillsActive"],
        .st-key-catalogue_genres [data-testid="stBaseButton-pillsActive"],
        .st-key-catalogue_genres [aria-pressed="true"],
        .st-key-catalogue_genres [aria-checked="true"] {
            border-radius: 999px !important;
            border: 1px solid #FC7138 !important;
            color: #FC7138 !important;
            background-color: rgba(252, 113, 56, 0.12) !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            padding: 0.28rem 0.78rem !important;
            min-height: 30px !important;
            height: auto !important;
            box-shadow: none !important;
        }
        .st-key-catalogue_epoques button[kind="pillsActive"] *,
        .st-key-catalogue_epoques [data-testid="stBaseButton-pillsActive"] *,
        .st-key-catalogue_epoques [aria-pressed="true"] *,
        .st-key-catalogue_epoques [aria-checked="true"] *,
        .st-key-catalogue_genres button[kind="pillsActive"] *,
        .st-key-catalogue_genres [data-testid="stBaseButton-pillsActive"] *,
        .st-key-catalogue_genres [aria-pressed="true"] *,
        .st-key-catalogue_genres [aria-checked="true"] * {
            color: #FC7138 !important;
        }
        .st-key-catalogue_filtres > .st-key-catalogue_tri,
        .st-key-catalogue_filtres > :has(.st-key-catalogue_tri) {
            flex: 0 0 auto !important;
            margin-left: auto !important;
            width: 185px !important;
            max-width: 100%;
        }
        .st-key-catalogue_tri [data-testid="stSelectbox"] {
            margin: 0 !important;
        }
        .st-key-catalogue_tri [data-baseweb="select"] > div {
            min-height: 38px;
            height: 38px;
            background-color: #1E1916;
            border: 1px solid #4a3e36;
            color: #FBF7EE;
            border-radius: 10px;
            font-size: 13px;
            font-weight: 600;
        }
        .st-key-catalogue_tri [data-baseweb="select"] svg {
            fill: #CBBFAD;
        }
        .catalogue-plus-conteneur {
            box-sizing: border-box;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            display: flex;
            justify-content: center;
            margin: 1.35rem 0 0.5rem 0;
        }
        .catalogue-plus-conteneur[hidden] {
            display: none !important;
        }
        .catalogue-bouton-plus {
            box-sizing: border-box;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-height: 42px;
            padding: 0 1.4rem;
            border-radius: 8px;
            background-color: #2B2420;
            border: 1px solid #3E342E;
            color: #FBF7EE;
            font-family: inherit;
            font-size: 0.94rem;
            font-weight: 600;
            line-height: 1;
            white-space: nowrap;
            cursor: pointer;
            transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        }
        .catalogue-bouton-plus:hover {
            border-color: #FC7138;
            color: #FC7138;
        }
        .catalogue-bouton-plus:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .catalogue-sentinelle {
            width: 100%;
            height: 1px;
            pointer-events: none;
        }
        .catalogue-sentinelle[hidden] {
            display: none !important;
        }
        .grille-catalogue {
            box-sizing: border-box;
            display: grid;
            grid-template-columns: repeat(8, minmax(0, 1fr));
            gap: 0.85rem;
            width: 100%;
            max-width: 100%;
            min-width: 0;
            scroll-margin-top: 84px;
        }
        .carte-catalogue {
            position: relative;
            box-sizing: border-box;
            min-width: 0;
            max-width: 100%;
            container-type: inline-size;
            contain: layout style paint;
            aspect-ratio: 2 / 3;
            border-radius: 10px;
            overflow: hidden;
            background-color: #2B2420;
            border: 1px solid #3E342E;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        }
        a.carte-catalogue-lien,
        a.carte-catalogue-lien:visited {
            position: relative;
            display: block;
            width: 100%;
            height: 100%;
            border-radius: 9px;
            text-decoration: none;
            color: #FBF7EE;
            overflow: hidden;
        }
        a.carte-catalogue-lien img,
        a.carte-catalogue-lien .affiche-maison {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            border-radius: 0;
            transition: transform 0.22s ease;
        }
        a.carte-catalogue-lien .affiche-maison {
            display: flex;
            padding: 0.7rem 0.55rem 2.4rem 0.55rem;
        }
        a.carte-catalogue-lien .affiche-maison-marque {
            font-size: 0.65rem;
        }
        a.carte-catalogue-lien .affiche-maison-titre {
            font-size: 0.95rem;
            -webkit-line-clamp: 3;
        }
        a.carte-catalogue-lien .affiche-maison-annee {
            font-size: 0.72rem;
        }
        .carte-catalogue:hover a.carte-catalogue-lien img,
        .carte-catalogue:hover a.carte-catalogue-lien .affiche-maison {
            transform: scale(1.04);
        }
        .carte-catalogue-voile {
            position: absolute;
            inset: 0;
            background: linear-gradient(
                to top,
                rgba(14, 11, 9, 0.95) 0%,
                rgba(14, 11, 9, 0.62) 34%,
                rgba(14, 11, 9, 0) 68%
            );
            pointer-events: none;
        }
        .carte-catalogue-legende {
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            padding: 0.5rem 0.58rem;
            display: flex;
            flex-direction: column;
            gap: 0.14rem;
            pointer-events: none;
        }
        .carte-catalogue-titre {
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: 0.98rem;
            font-weight: 700;
            line-height: 1.12;
            color: #FFFFFF;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.75);
        }
        .carte-catalogue-note {
            display: inline-flex;
            align-items: center;
            gap: 0.22rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: #FBF7EE;
            line-height: 1.1;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.75);
        }
        .carte-catalogue-etoile {
            color: #FC7138;
        }
        .carte-catalogue a.bouton-coeur {
            z-index: 4;
            backdrop-filter: none;
            background-color: rgba(20, 16, 14, 0.84);
        }
        .carte-catalogue-badge-ba {
            position: absolute;
            top: 0.45rem;
            left: 0.45rem;
            z-index: 3;
            width: 24px;
            height: 24px;
            border-radius: 999px;
            background-color: rgba(20, 16, 14, 0.84);
            border: 1px solid rgba(251, 247, 238, 0.22);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            pointer-events: none;
        }
        .carte-catalogue-badge-ba svg {
            display: block;
            width: 10px;
            height: 10px;
            transform: translateX(0.5px);
        }
        .carte-catalogue-voile-apercu,
        .carte-catalogue-apercu {
            display: none;
        }
        @media (hover: hover) {
            .carte-catalogue-legende {
                transition: opacity 0.18s ease 0s;
            }
            .carte-catalogue-voile-apercu {
                display: block;
                position: absolute;
                left: 0;
                right: 0;
                bottom: 0;
                height: 80%;
                background: linear-gradient(
                    to top,
                    rgba(20, 16, 14, 0.92) 0%,
                    rgba(20, 16, 14, 0.92) 84%,
                    rgba(20, 16, 14, 0) 100%
                );
                opacity: 0;
                transform: translateY(14px);
                transition: opacity 0.22s ease 0s, transform 0.22s ease 0s;
                pointer-events: none;
            }
            .carte-catalogue-apercu {
                position: absolute;
                left: 0;
                right: 0;
                bottom: 0;
                max-height: 75%;
                overflow: hidden;
                padding: clamp(0.45rem, 3cqw, 0.75rem) clamp(0.5rem, 3.2cqw, 0.72rem);
                display: flex;
                flex-direction: column;
                align-items: flex-start;
                gap: clamp(0.16rem, 1.1cqw, 0.28rem);
                opacity: 0;
                transform: translateY(12px);
                transition: opacity 0.22s ease 0s, transform 0.22s ease 0s;
                pointer-events: none;
            }
            .carte-catalogue-apercu .carte-catalogue-titre {
                font-size: clamp(13.5px, 6cqw, 18.5px);
                line-height: 1.12;
                -webkit-line-clamp: 2;
                flex-shrink: 0;
            }
            .carte-catalogue-apercu-meta {
                display: block;
                width: 100%;
                font-size: clamp(10.5px, 4.65cqw, 14px);
                font-weight: 600;
                line-height: 1.2;
                color: #D8CEBE;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                flex-shrink: 0;
            }
            .carte-catalogue-apercu-genres {
                display: flex;
                flex-wrap: wrap;
                gap: clamp(0.18rem, 1cqw, 0.28rem);
                flex-shrink: 0;
            }
            .carte-catalogue-apercu-genres .pastille-genre {
                font-size: clamp(9.5px, 4cqw, 12px);
                line-height: 1.15;
                padding: clamp(1px, 0.6cqw, 2.5px) clamp(5px, 2.2cqw, 8px);
                margin: 0;
                white-space: nowrap;
            }
            .carte-catalogue-apercu-resume {
                display: -webkit-box;
                -webkit-line-clamp: 6;
                -webkit-box-orient: vertical;
                overflow: hidden;
                width: 100%;
                flex: 0 1 auto;
                min-height: 0;
                font-size: clamp(10px, 4.65cqw, 14px);
                line-height: 1.45;
                color: #EFE8DC;
            }
            .carte-catalogue-apercu-cta {
                font-size: clamp(10.5px, 4.65cqw, 14px);
                font-weight: 700;
                line-height: 1.2;
                color: #FC7138;
                margin-top: clamp(1px, 0.5cqw, 4px);
                flex-shrink: 0;
            }
            .carte-catalogue:hover .carte-catalogue-legende {
                opacity: 0;
                transition-delay: 0.3s;
            }
            .carte-catalogue:hover .carte-catalogue-voile-apercu,
            .carte-catalogue:hover .carte-catalogue-apercu {
                opacity: 1;
                transform: translateY(0);
                transition-delay: 0.3s;
            }
            a.carte-catalogue-lien:focus-visible {
                outline: 2px solid #FC7138;
                outline-offset: -2px;
            }
            a.carte-catalogue-lien:focus-visible .carte-catalogue-legende {
                opacity: 0;
                transition-delay: 0s;
            }
            a.carte-catalogue-lien:focus-visible .carte-catalogue-voile-apercu,
            a.carte-catalogue-lien:focus-visible .carte-catalogue-apercu {
                opacity: 1;
                transform: translateY(0);
                transition-delay: 0s;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            a.carte-catalogue-lien img,
            a.carte-catalogue-lien .affiche-maison,
            .carte-catalogue-legende,
            .carte-catalogue-voile-apercu,
            .carte-catalogue-apercu {
                transition: none !important;
            }
            .carte-catalogue:hover a.carte-catalogue-lien img,
            .carte-catalogue:hover a.carte-catalogue-lien .affiche-maison,
            .carte-catalogue-voile-apercu,
            .carte-catalogue-apercu {
                transform: none !important;
            }
        }
        @media (max-width: 1500px) {
            .grille-catalogue {
                grid-template-columns: repeat(6, minmax(0, 1fr));
            }
            .ma-liste-panneau-grille {
                grid-template-columns: repeat(auto-fill, calc((100% - 5 * 0.85rem) / 6 * 0.8));
            }
        }
        @media (max-width: 1150px) {
            .grille-catalogue {
                grid-template-columns: repeat(4, minmax(0, 1fr));
            }
            .ma-liste-panneau-grille {
                grid-template-columns: repeat(auto-fill, calc((100% - 3 * 0.85rem) / 4 * 0.8));
            }
        }
        @media (max-width: 768px) {
            .grille-catalogue {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.65rem;
            }
            .ma-liste-panneau-grille {
                grid-template-columns: repeat(2, minmax(0, calc((100% - 0.65rem) / 2 * 0.82)));
                gap: 0.65rem;
            }
            .ma-liste-panneau-reco {
                padding: 0.85rem 0.8rem 0.95rem 0.8rem;
            }
            .st-key-catalogue_filtres {
                padding: 0.6rem 0.75rem;
                row-gap: 0.55rem;
            }
            .st-key-catalogue_filtres > .st-key-catalogue_origine,
            .st-key-catalogue_filtres > :has(.st-key-catalogue_origine) {
                flex: 0 0 100% !important;
                width: 100% !important;
                margin-right: 0 !important;
            }
            .st-key-catalogue_filtres > :has(.catalogue-origine-info) {
                margin-right: 0.45rem !important;
            }
            .catalogue-origine-infobulle {
                left: 0;
                transform: translateY(-2px);
            }
            .catalogue-origine-info:hover .catalogue-origine-infobulle,
            .catalogue-origine-info:focus .catalogue-origine-infobulle,
            .catalogue-origine-info:focus-visible .catalogue-origine-infobulle {
                transform: translateY(0);
            }
            .st-key-catalogue_filtres > .st-key-catalogue_tri,
            .st-key-catalogue_filtres > :has(.st-key-catalogue_tri) {
                margin-left: 0 !important;
                width: min(200px, 100%) !important;
            }
        }
        .carte-accueil.carte-retiree a.carte-accueil-affiche,
        .carte-accueil.carte-retiree .carte-accueil-infos > :not(.carte-retiree-mention) {
            opacity: 0.45;
            filter: grayscale(0.65);
            transition: opacity 0.15s ease, filter 0.15s ease;
        }
        .carte-retiree-mention {
            display: none;
            flex-shrink: 0;
            font-size: clamp(0.74rem, 1.3vh, 0.84rem);
            font-style: italic;
            font-weight: 600;
            line-height: 1.2;
            color: #FC7138;
        }
        .carte-accueil.carte-retiree .carte-retiree-mention {
            display: block;
        }
        .carte-catalogue.carte-retiree a.carte-catalogue-lien {
            opacity: 0.42;
            filter: grayscale(0.75);
            transition: opacity 0.15s ease, filter 0.15s ease;
        }
        .carte-fav-reco-btn {
            position: absolute;
            left: 0.45rem;
            right: 0.45rem;
            bottom: 0.45rem;
            z-index: 4;
            box-sizing: border-box;
            min-height: 28px;
            padding: 0.28rem 0.45rem;
            border-radius: 7px;
            background-color: rgba(43, 36, 32, 0.94);
            border: 1px solid #3E342E;
            color: #FBF7EE;
            font-family: inherit;
            font-size: 0.74rem;
            font-weight: 600;
            line-height: 1.15;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            cursor: pointer;
            text-align: center;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.18s ease, border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        }
        .carte-fav-reco-btn:hover,
        .carte-catalogue.est-ouvert .carte-fav-reco-btn {
            border-color: #FC7138;
            color: #FC7138;
        }
        .carte-fav-reco-btn:focus-visible {
            opacity: 1;
            pointer-events: auto;
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .carte-catalogue.est-ouvert {
            border-color: #FC7138;
        }
        .carte-catalogue.est-ouvert .carte-fav-reco-btn {
            opacity: 1;
            pointer-events: auto;
        }
        @media (hover: hover) {
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn):hover .carte-fav-reco-btn,
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn):focus-within .carte-fav-reco-btn {
                opacity: 1;
                pointer-events: auto;
                transition-delay: 0.3s;
            }
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn):hover .carte-catalogue-legende,
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn):focus-within .carte-catalogue-legende,
            .grille-ma-liste-favoris .carte-catalogue.est-ouvert .carte-catalogue-legende {
                bottom: 2.15rem;
            }
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn) .carte-catalogue-apercu {
                padding-bottom: 2.35rem;
            }
            .grille-ma-liste-favoris .carte-catalogue.est-ouvert .carte-fav-reco-btn,
            .grille-ma-liste-favoris .carte-catalogue .carte-fav-reco-btn:focus-visible {
                transition-delay: 0s;
            }
        }
        .grille-ma-liste-favoris .carte-catalogue.est-ouvert .carte-catalogue-legende {
            bottom: 2.15rem;
        }
        @media (hover: none), (pointer: coarse), (max-width: 768px) {
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn) .carte-fav-reco-btn {
                opacity: 1;
                pointer-events: auto;
            }
            .grille-ma-liste-favoris .carte-catalogue:has(.carte-fav-reco-btn) .carte-catalogue-legende {
                bottom: 2.15rem;
            }
        }
        @keyframes zestePanneauOuverture {
            from {
                opacity: 0;
                transform: translateY(-6px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .ma-liste-panneau-reco {
            position: relative;
            grid-column: 1 / -1;
            box-sizing: border-box;
            width: 100%;
            background-color: #2F2723;
            border: 1px solid rgba(252, 113, 56, 0.35);
            border-radius: 16px;
            padding: 1rem 1.15rem 1.15rem 1.15rem;
            margin: 24px 0;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
            animation: zestePanneauOuverture 0.2s ease-out;
        }
        .ma-liste-panneau-reco[hidden] {
            display: none !important;
        }
        .ma-liste-panneau-reco::before {
            content: "";
            position: absolute;
            top: -8px;
            left: var(--fleche-x, 50%);
            width: 14px;
            height: 14px;
            background-color: #2F2723;
            border-left: 1px solid rgba(252, 113, 56, 0.35);
            border-top: 1px solid rgba(252, 113, 56, 0.35);
            transform: translateX(-50%) rotate(45deg);
            pointer-events: none;
        }
        .ma-liste-panneau-entete {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }
        .ma-liste-panneau-titres {
            min-width: 0;
        }
        .ma-liste-panneau-titre {
            margin: 0;
            min-width: 0;
        }
        .ma-liste-panneau-sous-titre {
            margin: 0.2rem 0 0 0;
            font-size: 0.82rem;
            line-height: 1.3;
            color: #A89D8D;
        }
        .ma-liste-panneau-fermer {
            box-sizing: border-box;
            flex-shrink: 0;
            width: 34px;
            height: 34px;
            min-width: 34px;
            min-height: 34px;
            border-radius: 50%;
            border: 1px solid #3E342E;
            background-color: #1E1916;
            color: #FBF7EE;
            font-size: 0.95rem;
            font-weight: 700;
            line-height: 1;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            transition: border-color 0.15s ease, color 0.15s ease, background-color 0.15s ease;
        }
        .ma-liste-panneau-fermer:hover {
            border-color: #FC7138;
            color: #FC7138;
        }
        .ma-liste-panneau-fermer:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .ma-liste-panneau-grille {
            box-sizing: border-box;
            display: grid;
            grid-template-columns: repeat(auto-fill, calc((100% - 7 * 0.85rem) / 8 * 0.8));
            justify-content: start;
            gap: 0.85rem;
            width: 100%;
            max-width: 100%;
            min-width: 0;
        }
        .ma-liste-recos-caches[hidden] {
            display: none !important;
        }
        .ma-liste-vide {
            background-color: #2B2420;
            border: 1px solid #3E342E;
            border-radius: 14px;
            padding: clamp(2rem, 5vh, 3.2rem) 1.5rem;
            margin: 1rem 0 1.5rem 0;
            text-align: center;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.8rem;
        }
        .ma-liste-vide-icone {
            width: 56px;
            height: 56px;
            border-radius: 999px;
            background-color: rgba(252, 113, 56, 0.14);
            border: 1px solid rgba(252, 113, 56, 0.4);
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .ma-liste-vide-icone svg {
            width: 28px;
            height: 28px;
            stroke: #FC7138;
        }
        .ma-liste-vide-titre {
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1.45rem, 2.8vh, 1.9rem);
            font-weight: 700;
            color: #FFFFFF;
            margin: 0;
        }
        .ma-liste-vide-texte {
            color: #D8CEBE;
            max-width: 52ch;
            line-height: 1.45;
            margin: 0 0 0.4rem 0;
        }
        .ma-liste-vide a.hero-bouton,
        .ma-liste-vide a.hero-bouton:visited {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            height: 44px;
            padding: 0 1.35rem;
            border-radius: 8px;
            background-color: #FC7138;
            border: 1.5px solid #FC7138;
            color: #FFFFFF;
            font-size: 0.94rem;
            font-weight: 600;
            text-decoration: none;
            transition: background-color 0.15s ease, transform 0.15s ease;
        }
        .ma-liste-vide a.hero-bouton:hover {
            background-color: #e45e27;
            transform: translateY(-1px);
        }

        /* Page « Programme » : un seul bloc autonome à hauteur calculée (sans toucher aux conteneurs Streamlit) */
        [data-testid="stMarkdownContainer"]:has(.programme-page) {
            margin-bottom: 0 !important;
        }
        .programme-page {
            --hauteur-haut: 222px;
            width: 100%;
            min-width: 0;
            padding-top: 12px;
        }
        .programme-entete {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px 18px;
            margin: 0 0 18px 0;
        }
        .programme-entete-titres {
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 8px;
            min-width: 0;
        }
        .programme-entete-titres h2 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: clamp(28px, 2.25vw, 36px);
            line-height: 1.04;
        }
        .programme-entete-titres p.programme-sous-titre {
            color: #A89A8B;
            font-size: clamp(13.5px, 0.96vw, 15px);
            font-weight: 600;
            line-height: 1.2;
            margin: 0 !important;
            padding: 0 !important;
        }
        .programme-onglets {
            display: flex;
            flex-wrap: nowrap;
            align-items: stretch;
            gap: 7px;
        }
        .programme-jour-onglet {
            box-sizing: border-box;
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 2px;
            width: clamp(64px, 4.9vw, 78px);
            height: 54px;
            padding: 5px 6px;
            border-radius: 10px;
            background-color: #2B2420;
            border: 1px solid #3E342E;
            color: #D8CEBE;
            font-family: inherit;
            cursor: pointer;
            transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
        }
        .programme-jour-onglet:hover {
            border-color: #FC7138;
            color: #FBF7EE;
        }
        .programme-jour-onglet.actif {
            background-color: #FC7138;
            border-color: #FC7138;
            color: #1E1916;
        }
        .programme-jour-onglet:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: 2px;
        }
        .programme-jour-tag {
            font-size: 10px;
            font-weight: 700;
            color: #9C8E80;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            line-height: 1.05;
        }
        .programme-jour-nom {
            font-size: 19px;
            font-weight: 700;
            line-height: 1.05;
            white-space: nowrap;
        }
        .programme-jour-onglet.est-aujourd-hui .programme-jour-tag {
            color: #FC7138;
        }
        .programme-jour-onglet.est-aujourd-hui .programme-jour-nom {
            font-size: clamp(14px, 1vw, 16px);
        }
        .programme-jour-onglet.actif .programme-jour-tag,
        .programme-jour-onglet.actif .programme-jour-nom {
            color: #1E1916;
        }
        .programme-jour-groupe[hidden] {
            display: none !important;
        }
        @keyframes zesteProgrammeCarteEntree {
            from {
                opacity: 0;
                transform: translateY(8px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        .programme-jour-groupe.est-anime .programme-carte {
            animation: zesteProgrammeCarteEntree 0.24s ease-out both;
            animation-delay: calc(var(--carte-index, 0) * 40ms);
        }
        .programme-grille {
            display: grid;
            grid-template-columns: repeat(var(--nb-cols, 4), minmax(0, 1fr));
            grid-template-rows: repeat(2, 1fr);
            gap: 18px;
            width: 100%;
            height: calc(100vh - var(--hauteur-haut));
        }
        .programme-carte {
            box-sizing: border-box;
            display: flex;
            align-items: stretch;
            gap: clamp(12px, 1.15vw, 18px);
            height: 100%;
            min-width: 0;
            min-height: 0;
            background-color: #2B2420;
            border: 1px solid #3E342E;
            border-radius: 12px;
            padding: clamp(10px, 1.2vh, 14px);
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
        }
        .programme-carte.programme-temps-fort {
            background: linear-gradient(125deg, #2F2621 0%, #261F1C 100%);
            border: 2px solid #FC7138;
        }
        .programme-carte-affiche-wrap {
            position: relative;
            flex: 0 0 auto;
            align-self: flex-start;
            height: var(--affiche-h, 100%);
            width: auto;
            aspect-ratio: 2 / 3;
            border-radius: 8px;
            overflow: hidden;
        }
        a.programme-carte-affiche,
        a.programme-carte-affiche:visited {
            position: relative;
            display: block;
            width: 100%;
            height: 100%;
            text-decoration: none;
            color: #FBF7EE;
            border-radius: 8px;
            overflow: hidden;
        }
        a.programme-carte-affiche img,
        a.programme-carte-affiche .affiche-maison {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
            transition: transform 0.22s ease;
        }
        a.programme-carte-affiche .affiche-maison {
            display: flex;
            padding: 0.55rem 0.45rem;
        }
        a.programme-carte-affiche .affiche-maison-marque {
            font-size: 0.62rem;
        }
        a.programme-carte-affiche .affiche-maison-titre {
            font-size: 0.9rem;
            -webkit-line-clamp: 4;
        }
        a.programme-carte-affiche .affiche-maison-annee {
            font-size: 0.72rem;
        }
        a.programme-carte-affiche:hover img,
        a.programme-carte-affiche:hover .affiche-maison {
            transform: scale(1.04);
        }
        a.programme-carte-affiche:focus-visible {
            outline: 2px solid #FC7138;
            outline-offset: -2px;
        }
        .programme-carte-affiche-wrap a.bouton-coeur {
            z-index: 4;
            top: 0.4rem;
            right: 0.4rem;
            width: 28px;
            height: 28px;
            background-color: rgba(20, 16, 14, 0.84);
            backdrop-filter: none;
        }
        .programme-carte-affiche-wrap a.bouton-coeur svg {
            width: 15px;
            height: 15px;
        }
        .programme-carte-infos {
            flex: 1 1 0%;
            min-width: 0;
            min-height: 0;
            height: 100%;
            display: flex;
            flex-direction: column;
            gap: clamp(3px, 0.45vh, 5px);
        }
        .programme-etiquette {
            flex: none;
            display: inline-block;
            align-self: flex-start;
            width: fit-content;
            max-width: 100%;
            color: #FC7138;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            line-height: 1.15;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        a.programme-carte-titre,
        a.programme-carte-titre:visited {
            flex: none;
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(20px, 1.7vw, 27px);
            font-weight: 700;
            line-height: 1.06;
            color: #FFFFFF;
            text-decoration: none;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }
        a.programme-carte-titre:hover {
            color: #FC7138;
        }
        .programme-carte-meta {
            flex: none;
            color: #CBBFAD;
            font-size: clamp(12.5px, 0.9vw, 14px);
            line-height: 1.25;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .programme-carte-genres {
            flex: none;
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            margin-top: 1px;
        }
        .programme-carte-genres .pastille-genre {
            font-size: 11.5px;
            line-height: 1.15;
            padding: 2px 7px;
            margin: 0;
            white-space: nowrap;
        }
        .programme-carte-resume {
            flex: 1 1 auto;
            min-height: 0;
            overflow: hidden;
            color: #cbbba9;
            font-size: clamp(13.5px, 0.85vw, 16px);
            line-height: 1.5;
            margin-top: 2px;
            -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 2.8em), transparent 100%);
            mask-image: linear-gradient(to bottom, #000 calc(100% - 2.8em), transparent 100%);
        }
        .programme-carte-resume.est-complet {
            -webkit-mask-image: none;
            mask-image: none;
        }
        .programme-carte-bas {
            flex: none;
            margin-top: auto;
            padding-top: 6px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px 12px;
            width: 100%;
            min-width: 0;
        }
        .programme-carte-seances {
            display: flex;
            flex-direction: row;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            min-width: 0;
        }
        .programme-seance-pilule {
            box-sizing: border-box;
            display: inline-flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 4px;
            min-width: clamp(86px, 6.2vw, 96px);
            padding: 6px 9px;
            border-radius: 9px;
            background-color: rgba(252, 113, 56, 0.08);
            border: 1.5px solid #FC7138;
            color: #FBF7EE;
            line-height: 1;
            white-space: nowrap;
        }
        .programme-seance-heure {
            font-size: clamp(18px, 1.38vw, 22px);
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.01em;
        }
        .programme-billet-meta {
            display: inline-flex;
            align-items: center;
            gap: 5px;
        }
        .programme-seance-version {
            display: inline-block;
            padding: 2px 5px;
            border-radius: 4px;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.03em;
            line-height: 1.05;
            text-transform: uppercase;
            color: #FFFFFF;
        }
        .programme-seance-version.est-vf {
            background-color: #1F8C7F;
        }
        .programme-seance-version.est-vostfr {
            background-color: #FC7138;
        }
        .programme-seance-salle {
            font-size: 12px;
            color: #D8CEBE;
        }
        .programme-seance-pilule.est-passee {
            opacity: 0.4;
            background-color: #1E1916;
            border: 1px solid #4A3E36;
        }
        .programme-seance-pilule.est-passee .programme-seance-heure {
            color: #B5A89A;
            text-decoration: line-through;
        }
        .programme-seance-pilule.est-passee .programme-seance-salle {
            color: #9E8F80;
        }
        .programme-prochaine-seance {
            color: #FC7138;
            font-size: 12.5px;
            font-weight: 600;
            line-height: 1.25;
            white-space: nowrap;
        }
        .programme-prochaine-seance[hidden] {
            display: none !important;
        }
        .programme-page p.programme-mention-demo {
            margin: 8px 0 0 0 !important;
            padding: 0 !important;
            color: #8F7F70;
            font-size: 12px;
            line-height: 16px;
        }
        @media (max-height: 759px) {
            .programme-grille {
                height: auto;
                grid-template-rows: none;
            }
            .programme-carte {
                height: auto;
            }
            .programme-carte-infos {
                height: auto;
            }
            .programme-carte-resume {
                flex: 0 0 auto;
                overflow: visible;
                -webkit-mask-image: none;
                mask-image: none;
            }
            .programme-carte-affiche-wrap {
                height: auto;
                width: clamp(104px, 11.8vw, 190px);
                align-self: flex-start;
            }
        }
        @media (max-width: 1100px) {
            .programme-entete {
                align-items: flex-start;
            }
            .programme-onglets {
                flex-wrap: wrap;
            }
            .programme-grille {
                height: auto;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                grid-template-rows: none;
            }
            .programme-carte {
                height: auto;
            }
            .programme-carte-infos {
                height: auto;
            }
            .programme-carte-resume {
                flex: 0 0 auto;
                overflow: visible;
                -webkit-mask-image: none;
                mask-image: none;
            }
            .programme-carte-affiche-wrap {
                height: auto;
                width: clamp(96px, 13vw, 145px);
                align-self: flex-start;
            }
        }

        /* Sous 1 800 px : les 5 recommandations passent en format vertical pour garder le texte lisible */
        @media (max-width: 1800px) {
            .carte-reco {
                flex-direction: column;
                height: clamp(275px, 34.5vh, 385px);
            }
            .carte-reco .affiche-enveloppe {
                height: clamp(120px, 16vh, 175px);
                width: auto;
                max-width: 100%;
                aspect-ratio: 2 / 3;
                align-self: center;
            }
            .carte-reco a.carte-accueil-affiche img {
                object-position: center;
            }
            .carte-reco .carte-accueil-infos {
                width: 100%;
                flex: 1;
                height: auto;
                min-height: 0;
            }
        }
        @media (max-width: 1200px) {
            .carte-accueil:not(.carte-reco) {
                height: clamp(195px, 30vh, 365px);
            }
        }
        @media (max-height: 840px) {
            .st-key-hero_bandeau {
                height: clamp(265px, 40vh, 360px);
            }
            .st-key-hero_bandeau_fiche {
                height: auto;
                min-height: clamp(215px, 34vh, 280px);
            }
            a.hero-poster img {
                height: clamp(220px, 34.5vh, 310px);
            }
            .hero-poster-fiche {
                height: clamp(180px, 29.5vh, 255px);
                width: calc(clamp(180px, 29.5vh, 255px) * 2 / 3);
            }
            .carte-accueil {
                height: clamp(185px, 29vh, 255px);
            }
            .carte-reco {
                height: clamp(200px, 31vh, 270px);
            }
            .st-key-hero_bandeau_fiche:has(.hero-programme-bandeau) .hero-resume {
                display: -webkit-box;
                -webkit-line-clamp: 3;
                -webkit-box-orient: vertical;
                overflow: hidden;
            }
        }
        @media (max-width: 1800px) and (max-height: 840px) {
            .carte-reco {
                height: clamp(255px, 35vh, 315px);
            }
            .carte-reco .affiche-enveloppe {
                height: clamp(115px, 16vh, 155px);
            }
        }
        /* Accueil et fiche film desktop : min-height 100vh + flex pour que le bandeau comble l'espace sans bloquer le défilement */
        @media (min-width: 769px) and (min-height: 760px) {
            .block-container:has(.st-key-hero_bandeau),
            .block-container:has(.st-key-hero_bandeau_fiche) {
                box-sizing: border-box;
                min-height: 100vh;
                padding: 0.75rem clamp(0.75rem, 1.5vw, 1.8rem) 12px clamp(0.75rem, 1.5vw, 1.8rem);
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"],
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] {
                flex: 1 1 auto;
                min-height: 0;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > *,
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > * {
                flex: 0 0 auto;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > :has(.st-key-hero_bandeau),
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > :has(.st-key-hero_bandeau) > :has(.st-key-hero_bandeau),
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > :has(.st-key-hero_bandeau_fiche),
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > :has(.st-key-hero_bandeau_fiche) > :has(.st-key-hero_bandeau_fiche) {
                flex: 1 1 0;
                min-height: 0;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_bandeau,
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_bandeau_fiche {
                flex: 1 1 0;
                height: auto;
                min-height: 0;
                margin-bottom: 0;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_bandeau > :has(.st-key-hero_contenu):not(.st-key-hero_contenu),
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_bandeau > :has(.st-key-hero_contenu) > :has(.st-key-hero_contenu):not(.st-key-hero_contenu),
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_bandeau_fiche > :has(.st-key-hero_contenu):not(.st-key-hero_contenu),
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_bandeau_fiche > :has(.st-key-hero_contenu) > :has(.st-key-hero_contenu):not(.st-key-hero_contenu) {
                flex: 1 1 0;
                min-height: 0;
                display: flex;
                flex-direction: column;
                justify-content: center;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_contenu,
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu {
                flex: 1 1 0;
                min-height: 0;
                align-items: center;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_contenu > :has(.hero-poster-enveloppe),
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > :has(.hero-poster-enveloppe) {
                flex: 0 0 auto;
                width: auto;
                max-width: 38%;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stElementContainer"],
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stMarkdown"],
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stMarkdownContainer"],
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stElementContainer"],
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stMarkdown"],
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > :has(.hero-poster-enveloppe) [data-testid="stMarkdownContainer"] {
                width: auto;
                max-width: 100%;
            }
            .block-container:has(.st-key-hero_bandeau) .hero-poster-enveloppe,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-enveloppe {
                display: block;
                width: calc(var(--hero-poster-h, clamp(150px, 26vh, 340px)) * 2 / 3);
                max-width: 100%;
                aspect-ratio: 2 / 3;
                height: auto;
                flex: 0 0 auto;
            }
            .block-container:has(.st-key-hero_bandeau) a.hero-poster,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche {
                width: 100%;
                height: 100%;
            }
            .block-container:has(.st-key-hero_bandeau) a.hero-poster img,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche img,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche .affiche-maison {
                width: 100%;
                height: 100%;
                max-height: none;
            }
        }
        @media (max-width: 768px) {
            [data-testid="stHorizontalBlock"]:has(.nav-logo) {
                flex-wrap: wrap;
                justify-content: space-between;
                row-gap: 0.55rem;
                column-gap: 0.45rem;
                padding: 0.55rem 0.75rem;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(1) {
                position: relative;
                z-index: 65;
                flex: 0 0 100% !important;
                width: 100% !important;
                min-width: 100% !important;
                max-width: 100% !important;
                height: auto;
                margin-left: 0;
                margin-right: 0;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:nth-child(2) {
                flex: 0 0 100% !important;
                width: 100% !important;
                min-width: 100% !important;
                max-width: 100% !important;
                height: 2.85rem;
                margin: 0.2rem 0 0.5rem 0;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-programme),
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-catalogue),
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste),
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard),
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on),
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) {
                flex: 0 0 auto !important;
                width: auto !important;
                min-width: 0 !important;
                max-width: none !important;
                margin-left: 0 !important;
                margin-right: 0 !important;
                justify-content: center;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-programme,
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-catalogue,
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-ma-liste {
                padding: 0 0.65rem;
                font-size: 0.84rem;
                gap: 0.35rem;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button {
                padding: 0 0.72rem;
                font-size: 0.84rem;
            }
            [data-testid="stHorizontalBlock"]:has(.ancrage-cat) {
                flex-wrap: wrap;
            }
            .carte-accueil,
            .carte-reco {
                height: auto;
                min-height: 220px;
            }
            .st-key-hero_bandeau,
            .st-key-hero_bandeau_fiche {
                height: auto;
                min-height: 0;
            }
            .st-key-hero_contenu {
                flex-direction: column;
                align-items: flex-start;
            }
            .hero-poster-fiche .affiche-maison {
                padding: 0.9rem 0.75rem;
            }
            .hero-poster-fiche .affiche-maison-marque {
                font-size: 0.74rem;
                padding: 0 2.3rem 0 0;
                align-self: flex-start;
            }
            .hero-poster-enveloppe:has(.carte-catalogue-badge-ba) .hero-poster-fiche .affiche-maison-marque {
                padding: 0 2.3rem;
                align-self: center;
            }
            .hero-poster-fiche .affiche-maison-titre {
                font-size: clamp(1.2rem, 5.2vw, 1.75rem);
            }
            .hero-poster-fiche .affiche-maison-annee {
                font-size: 0.85rem;
            }
            .st-key-hero_actions {
                flex-wrap: wrap;
                gap: 0.75rem;
            }
            [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.pied-de-page) {
                display: none;
            }
            .programme-jour-onglet {
                height: 48px;
                width: 64px;
                padding: 4px 6px;
            }
            .programme-jour-nom {
                font-size: 16px;
            }
            .programme-jour-onglet.est-aujourd-hui .programme-jour-nom {
                font-size: 13px;
            }
            .programme-grille {
                height: auto;
                grid-template-columns: 1fr;
                grid-template-rows: none;
                gap: 0.75rem;
            }
            .programme-carte {
                height: auto;
                gap: 0.75rem;
                padding: 0.7rem;
            }
            .programme-carte-affiche-wrap {
                height: auto;
                width: 96px;
                align-self: flex-start;
            }
            .programme-seance-pilule {
                min-width: 88px;
                padding: 5px 9px;
            }
            .programme-seance-heure {
                font-size: 19px;
            }
            .programme-etiquette {
                font-size: 11px;
            }
            a.programme-carte-titre,
            a.programme-carte-titre:visited {
                font-size: 21px;
            }
            .programme-carte-meta,
            .programme-carte-resume {
                font-size: 13.5px;
            }
            .lecteur-ba-calque {
                padding: 0.75rem;
            }
            .lecteur-ba-boite {
                width: 100%;
                gap: 0.65rem;
            }
            .lecteur-ba-titre {
                white-space: normal;
                font-size: 1.25rem;
            }
            a.lecteur-ba-vf {
                width: 100%;
                font-size: 0.86rem;
                white-space: normal;
                text-align: center;
                height: auto;
                min-height: 42px;
                padding: 0.55rem 0.9rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            .lecteur-ba-calque,
            .ma-liste-panneau-reco,
            .programme-jour-groupe.est-anime .programme-carte {
                animation: none !important;
            }
            .carte-fav-reco-btn,
            a.programme-carte-affiche img,
            a.programme-carte-affiche .affiche-maison {
                transition: none !important;
            }
            a.programme-carte-affiche:hover img,
            a.programme-carte-affiche:hover .affiche-maison {
                transform: none !important;
            }
            .hero-projecteur {
                display: none !important;
            }
            .hero-fond,
            a.nav-logo .icone-orange .orange-oeil-ouvert,
            a.nav-logo .icone-orange .orange-sourire {
                animation: none !important;
                will-change: auto;
            }
            .hero-fond {
                transform: scale(1.08);
            }
        }
        @media (max-width: 672px) {
            .grille-cartes-accueil {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 480px) {
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-programme,
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-catalogue,
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-ma-liste {
                padding: 0 0.48rem;
                font-size: 0.78rem;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-programme svg,
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-catalogue svg {
                display: none;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button {
                padding: 0 0.58rem;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button p {
                font-size: 0;
                line-height: 0;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button p::after {
                content: "Hasard";
                font-size: 0.8rem;
                line-height: 1;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if MODE_NOEL_DISPONIBLE:
        st.markdown(
            """
            <span class="ancrage-style-noel"></span>
            <style>
            @keyframes zesteRevelerCategoriesSecours {
                to {
                    visibility: visible;
                    opacity: 1;
                }
            }
            html:not(.zeste-categories-pretes) [data-testid="stHorizontalBlock"]:has(.ancrage-cat),
            html:not(.zeste-categories-pretes) .accueil-categories-conteneur {
                visibility: hidden;
                opacity: 0;
                animation: zesteRevelerCategoriesSecours 0s linear 0.45s forwards;
            }
            html:not(.zeste-noel-actif) .icone-orange-noel,
            html:not(.zeste-noel-actif) .hero-branches-noel,
            html:not(.zeste-noel-actif) .hero-sapins-noel,
            html:not(.zeste-noel-actif) .nav-guirlande-noel,
            html:not(.zeste-noel-actif) .noel-neige-sol,
            html:not(.zeste-noel-actif) .noel-bonhomme,
            html:not(.zeste-noel-actif) [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat-noel),
            html:not(.zeste-noel-actif) .groupe-categorie-page[data-categorie="noel"],
            html.zeste-noel-actif .nav-logo-mascotte .icone-orange:not(.icone-orange-noel) {
                display: none !important;
            }
            .nav-logo-mascotte {
                display: inline-flex;
                align-items: center;
                flex-shrink: 0;
            }
            @keyframes zesteScintillementDoux {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.3; }
            }
            @keyframes zesteBalancement {
                0% { transform: rotate(-2.2deg); }
                100% { transform: rotate(2.2deg); }
            }
            .nav-guirlande-noel {
                position: absolute;
                left: 12px;
                right: 12px;
                bottom: -52px;
                height: 54px;
                pointer-events: none;
                z-index: 55;
                display: flex;
                align-items: flex-start;
            }
            .nav-guirlande-arc {
                position: relative;
                flex: 1 1 0;
                height: 54px;
                min-width: 0;
            }
            .nav-guirlande-fil {
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 38px;
                display: block;
                overflow: visible;
            }
            .nav-ampoule-item {
                position: absolute;
                width: 10px;
                height: 16px;
                transform: translateX(-50%);
                pointer-events: none;
                animation-name: zesteScintillementDoux;
                animation-timing-function: ease-in-out;
                animation-iteration-count: infinite;
            }
            .nav-ampoule-1 {
                left: 14%;
                top: 17px;
            }
            .nav-ampoule-2 {
                left: 32%;
                top: 29.5px;
            }
            .nav-ampoule-3 {
                left: 50%;
                top: 33.5px;
            }
            .nav-ampoule-4 {
                left: 68%;
                top: 29.5px;
            }
            .nav-ampoule-5 {
                left: 86%;
                top: 17px;
            }
            .nav-ampoule-halo {
                position: absolute;
                left: 50%;
                top: 10px;
                width: 26px;
                height: 26px;
                transform: translate(-50%, -50%);
                border-radius: 50%;
                opacity: 0.3;
                filter: blur(6px);
                pointer-events: none;
            }
            .nav-ampoule-svg {
                position: relative;
                z-index: 1;
                width: 10px;
                height: 16px;
                display: block;
            }
            .hero-branches-noel {
                position: absolute;
                top: 0;
                right: 0;
                z-index: 2;
                pointer-events: none;
                line-height: 0;
            }
            .hero-branches-noel svg {
                width: 380px;
                height: 226px;
                display: block;
                overflow: visible;
            }
            .hero-deco-pendule {
                transform-box: view-box;
                animation: zesteBalancement 5.8s ease-in-out infinite alternate;
            }
            .hero-pendule-1 {
                animation-duration: 5.2s;
                animation-delay: -1.1s;
            }
            .hero-pendule-2 {
                animation-duration: 6.4s;
                animation-delay: -2.9s;
            }
            .hero-pendule-3 {
                animation-duration: 5.9s;
                animation-delay: -0.6s;
            }
            .hero-pendule-4 {
                animation-duration: 6.8s;
                animation-delay: -3.7s;
            }
            .hero-sapins-noel {
                position: absolute;
                right: clamp(0.75rem, 2vw, 1.5rem);
                bottom: 0;
                z-index: 2;
                pointer-events: none;
                line-height: 0;
            }
            .hero-sapins-noel svg {
                display: block;
            }
            .zeste-neige-canvas {
                position: fixed;
                inset: 0;
                width: 100%;
                height: 100%;
                pointer-events: none;
                z-index: 40;
            }
            .noel-neige-sol {
                position: fixed;
                left: 0;
                right: 0;
                bottom: 0;
                width: 100%;
                height: 45px;
                z-index: 45;
                pointer-events: none;
                overflow: hidden;
            }
            .noel-neige-sol-svg {
                display: block;
                width: 100%;
                height: 100%;
            }
            .noel-neige-paillette {
                position: absolute;
                border-radius: 50%;
                background-color: #FFFFFF;
                pointer-events: none;
            }
            @keyframes zesteBonhommeBalancement {
                0% { transform: rotate(-1.5deg); }
                100% { transform: rotate(1.5deg); }
            }
            .noel-bonhomme {
                position: fixed;
                left: clamp(14px, 2.2vw, 44px);
                bottom: 8px;
                z-index: 46;
                pointer-events: none;
                line-height: 0;
                transform-origin: 50% 94%;
                animation: zesteBonhommeBalancement 4.8s ease-in-out infinite alternate;
            }
            .noel-bonhomme-svg {
                display: block;
                width: 97px;
                height: 140px;
                overflow: visible;
            }
            html.zeste-noel-actif .bandeau-noel-ee {
                bottom: 3.5rem;
            }
            .bandeau-noel-ee {
                position: fixed;
                left: 50%;
                bottom: 1.25rem;
                transform: translateX(-50%) translateY(8px);
                z-index: 9500;
                background-color: rgba(20, 16, 14, 0.94);
                border: 1px solid #FC7138;
                border-radius: 999px;
                padding: 0.55rem 1.25rem;
                color: #FBF7EE;
                font-size: 0.92rem;
                font-weight: 600;
                line-height: 1.3;
                white-space: nowrap;
                box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
                opacity: 0;
                pointer-events: none;
                transition: opacity 0.35s ease, transform 0.35s ease;
            }
            .bandeau-noel-ee.visible {
                opacity: 1;
                transform: translateX(-50%) translateY(0);
            }
            @media (max-width: 768px) {
                .noel-neige-sol {
                    height: 32px;
                }
                .noel-bonhomme {
                    display: none !important;
                }
                .nav-guirlande-noel {
                    left: 10px;
                    right: 10px;
                    bottom: -21px;
                    height: 24px;
                }
                .nav-guirlande-arc {
                    height: 24px;
                }
                .nav-guirlande-fil {
                    height: 18px;
                }
                .nav-ampoule-item {
                    width: 8px;
                    height: 13px;
                }
                .nav-ampoule-1,
                .nav-ampoule-5 {
                    top: 7.5px;
                }
                .nav-ampoule-2,
                .nav-ampoule-4 {
                    top: 13.5px;
                }
                .nav-ampoule-3 {
                    top: 15.5px;
                }
                .nav-ampoule-halo {
                    top: 8px;
                    width: 14px;
                    height: 14px;
                    opacity: 0.24;
                    filter: blur(3px);
                }
                .nav-ampoule-svg {
                    width: 8px;
                    height: 13px;
                }
                .nav-guirlande-arc:nth-child(n+5),
                .hero-sapins-noel,
                .hero-deco-desktop-only {
                    display: none !important;
                }
                .hero-branches-noel svg {
                    width: 215px;
                    height: 128px;
                }
            }
            @media (max-width: 480px) {
                .bandeau-noel-ee {
                    max-width: calc(100vw - 1.5rem);
                    white-space: normal;
                    text-align: center;
                    font-size: 0.85rem;
                }
            }
            @media (prefers-reduced-motion: reduce) {
                .zeste-neige-canvas {
                    display: none !important;
                }
                .nav-ampoule-item,
                .hero-deco-pendule,
                .noel-bonhomme {
                    animation: none !important;
                }
                .noel-bonhomme {
                    transform: none !important;
                }
                .bandeau-noel-ee {
                    transition: none;
                    transform: translateX(-50%);
                }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )


# Configuration générale de la page Streamlit (sans barre latérale, favicon SVG avec secours emoji)
try:
    st.set_page_config(
        page_title=NOM_CINEMA,
        page_icon=ICONE_ONGLET,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
except Exception:
    st.set_page_config(
        page_title=NOM_CINEMA,
        page_icon="🍊",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

# Application du style CSS regroupé en haut de page
appliquer_style()

# Chargement des données et du modèle (mis en cache)
data = charger_donnees()
X, neighbors = entrainer_modele(data)

# Si les résumés revus existent, on les joint au catalogue pour l'affichage uniquement
# (la date de modification force Streamlit à relire le fichier s'il a été mis à jour)
if FICHIER_RESUMES_FR_REVUS.exists():
    resumes_fr_revus = (
        charger_resumes_fr(
            FICHIER_RESUMES_FR_REVUS,
            FICHIER_RESUMES_FR_REVUS.stat().st_mtime,
        )
        .drop_duplicates(subset="id_imdb")
        .rename(columns={"resume_fr": "resume_fr_revu"})
    )
    data = data.merge(resumes_fr_revus[["id_imdb", "resume_fr_revu"]], on="id_imdb", how="left")

# Si les résumés traduits existent, on les joint au catalogue pour l'affichage uniquement
# (la date de modification force Streamlit à relire le fichier s'il a été mis à jour)
if FICHIER_RESUMES_FR.exists():
    resumes_fr = charger_resumes_fr(
        FICHIER_RESUMES_FR,
        FICHIER_RESUMES_FR.stat().st_mtime,
    ).drop_duplicates(subset="id_imdb")
    data = data.merge(resumes_fr[["id_imdb", "resume_fr"]], on="id_imdb", how="left")

# Si le fichier d'équipe existe, on le joint au catalogue pour l'affichage uniquement
# (la date de modification force Streamlit à relire le fichier s'il a été mis à jour)
if FICHIER_EQUIPE.exists():
    equipe = charger_equipe(
        FICHIER_EQUIPE,
        FICHIER_EQUIPE.stat().st_mtime,
    ).drop_duplicates(subset="id_imdb")
    data = data.merge(
        equipe[["id_imdb", "realisateur", "acteurs", "scenaristes"]],
        on="id_imdb",
        how="left",
    )

# Si le fichier des bandes-annonces existe, on le joint au catalogue pour l'affichage uniquement
if FICHIER_BANDES_ANNONCES.exists():
    bandes_annonces = charger_bandes_annonces(
        FICHIER_BANDES_ANNONCES,
        FICHIER_BANDES_ANNONCES.stat().st_mtime,
    ).drop_duplicates(subset="id_imdb")
    data = data.merge(
        bandes_annonces[["id_imdb", "youtube_id"]],
        on="id_imdb",
        how="left",
    )

# Mémoire du film choisi, recherche, sons et navigation dans les catégories d'accueil
if "position_choisie" not in st.session_state:
    st.session_state["position_choisie"] = None
if "compteur_recherche" not in st.session_state:
    st.session_state["compteur_recherche"] = 0
if "compteur_recherche_catalogue" not in st.session_state:
    st.session_state["compteur_recherche_catalogue"] = 0
if "sons_actifs" not in st.session_state:
    st.session_state["sons_actifs"] = True
if "categorie_accueil" not in st.session_state:
    st.session_state["categorie_accueil"] = CATEGORIE_ACCUEIL_DEFAUT
if "page_categorie" not in st.session_state:
    st.session_state["page_categorie"] = 0

def analyser_favoris(valeur_url, ids_valides):
    """Extrait jusqu'à MAX_FAVORIS id_imdb valides et sans doublon depuis ?favoris=."""
    if not valeur_url:
        return []
    vus = set()
    liste = []
    for morceau in str(valeur_url).split(","):
        identifiant = morceau.strip()
        if identifiant and identifiant in ids_valides and identifiant not in vus:
            vus.add(identifiant)
            liste.append(identifiant)
            if len(liste) >= MAX_FAVORIS:
                break
    return liste


# Lecture des paramètres ?film=, ?page=, ?favoris=, ?categorie= et ?page_cat= dans l'URL
ids_catalogue = set(data["id_imdb"].astype(str))
favoris_actifs = analyser_favoris(st.query_params.get("favoris", ""), ids_catalogue)
page_url = str(st.query_params.get("page", "")).strip()

categorie_url = str(st.query_params.get("categorie", "")).strip()
categorie_active = (
    categorie_url if categorie_url in CATEGORIES_ACCUEIL_VALIDES else CATEGORIE_ACCUEIL_DEFAUT
)
st.session_state["categorie_accueil"] = categorie_active

page_cat_url = str(st.query_params.get("page_cat", "")).strip()
try:
    page_cat_num = int(page_cat_url) if page_cat_url else 1
except ValueError:
    page_cat_num = 1
page_courante_url = max(0, page_cat_num - 1)
st.session_state["page_categorie"] = page_courante_url

film_url = st.query_params.get("film")
if film_url:
    correspondance_url = data[data["id_imdb"] == str(film_url)]
    if not correspondance_url.empty:
        st.session_state["position_choisie"] = int(correspondance_url.index[0])
    else:
        st.session_state["position_choisie"] = None
else:
    st.session_state["position_choisie"] = None

if st.session_state["position_choisie"] is not None:
    page_active = "film"
elif page_url == "programme":
    page_active = "programme"
elif page_url == "ma-liste":
    page_active = "ma-liste"
elif page_url == "catalogue":
    page_active = "catalogue"
else:
    page_active = "accueil"


def lien_interne(film=None, page=None, favoris=None, categorie=None, page_cat=None):
    """Construit une URL relative interne en conservant favoris, catégorie et page d'accueil."""
    liste_favoris = favoris_actifs if favoris is None else favoris
    cat = categorie_active if categorie is None else categorie
    p_cat = page_courante_url if page_cat is None else page_cat
    parametres = []
    if film is not None and str(film).strip() != "":
        parametres.append(f"film={urllib.parse.quote(str(film).strip())}")
    elif page is not None and str(page).strip() != "":
        parametres.append(f"page={urllib.parse.quote(str(page).strip())}")
    if liste_favoris:
        valeur_fav = ",".join(urllib.parse.quote(fid) for fid in liste_favoris[:MAX_FAVORIS])
        parametres.append(f"favoris={valeur_fav}")
    if cat and cat != CATEGORIE_ACCUEIL_DEFAUT:
        parametres.append(f"categorie={urllib.parse.quote(str(cat))}")
    if p_cat and int(p_cat) > 0:
        parametres.append(f"page_cat={int(p_cat) + 1}")
    return "?" + "&".join(parametres) if parametres else "?"


def _dernier_dimanche(annee, mois):
    """Retourne le dernier dimanche d'un mois donné (repli si zoneinfo Europe/Paris indisponible)."""
    if mois == 12:
        dernier_jour = date(annee, 12, 31)
    else:
        dernier_jour = date(annee, mois + 1, 1) - timedelta(days=1)
    decalage = (dernier_jour.weekday() - 6) % 7
    return dernier_jour - timedelta(days=decalage)


def obtenir_maintenant_paris():
    """Retourne la date et l'heure actuelles à Paris (Europe/Paris)."""
    if FUSEAU_PARIS is not None:
        return datetime.now(FUSEAU_PARIS)
    maintenant_utc = datetime.now(timezone.utc)
    annee = maintenant_utc.year
    debut_ete = datetime.combine(
        _dernier_dimanche(annee, 3),
        datetime.min.time(),
        tzinfo=timezone.utc,
    ) + timedelta(hours=1)
    fin_ete = datetime.combine(
        _dernier_dimanche(annee, 10),
        datetime.min.time(),
        tzinfo=timezone.utc,
    ) + timedelta(hours=1)
    decalage = timedelta(hours=2) if debut_ete <= maintenant_utc < fin_ete else timedelta(hours=1)
    return maintenant_utc.astimezone(timezone(decalage))


def obtenir_semaine_cinema(date_ref=None):
    """Retourne (date_mercredi, date_mardi, aujourd_hui) de la semaine cinéma courante."""
    aujourd_hui = date_ref or obtenir_maintenant_paris().date()
    date_mercredi = aujourd_hui - timedelta(days=(aujourd_hui.weekday() - 2) % 7)
    date_mardi = date_mercredi + timedelta(days=6)
    return date_mercredi, date_mardi, aujourd_hui


def formater_date_fr(d):
    """Formate une date en français complet, ex. 'mercredi 2 décembre'."""
    nom_jour = JOURS_SEMAINE_FR[d.weekday()].lower()
    nom_mois = MOIS_FR[d.month]
    return f"{nom_jour} {d.day} {nom_mois}"


def _duree_seance_minutes(duree_brute):
    """Retourne la durée entière en minutes, ou 100 par défaut si absente ou invalide."""
    try:
        val = float(duree_brute)
    except (TypeError, ValueError):
        return 100
    if pd.isna(val) or val <= 0:
        return 100
    return max(1, int(round(val)))


@st.cache_data
def generer_programme_semaine(_catalogue, date_mercredi):
    """Sélectionne de façon déterministe les 10 films programmés pour la semaine mercredi → mardi."""
    avec_affiche = _catalogue["affiche"].notna() & (
        _catalogue["affiche"].astype(str).str.strip() != ""
    )
    tous_avec_affiche = (
        _catalogue[avec_affiche]
        .drop_duplicates(subset="id_imdb")
        .sort_values(by=["nb_votes_imdb", "note_imdb"], ascending=[False, False])
        .copy()
    )
    vivier_150 = tous_avec_affiche.head(150)
    vivier_250 = tous_avec_affiche.head(250)
    vivier_300 = tous_avec_affiche.head(300)

    iso = date_mercredi.isocalendar()
    rng = random.Random(iso.year * 100 + iso.week)
    choisis_ids = set()
    selection = []

    def piocher(df_source, masque, nombre, etiquette):
        candidats = [
            str(fid)
            for fid in df_source.loc[masque, "id_imdb"].astype(str)
            if str(fid) not in choisis_ids
        ]
        if not candidats or nombre <= 0:
            return 0
        pris = rng.sample(candidats, min(nombre, len(candidats)))
        for fid in pris:
            choisis_ids.add(fid)
            selection.append({"id_imdb": fid, "etiquette": etiquette})
        return len(pris)

    def piocher_avec_repli(etapes, nombre, etiquette):
        restant = nombre
        for df_source, constructeur_masque in etapes:
            if restant <= 0:
                break
            masque = constructeur_masque(df_source)
            restant -= piocher(df_source, masque, restant, etiquette)

    # 3 comédies françaises cultes
    piocher_avec_repli(
        [
            (vivier_300, lambda d: d["langue_originale"] == "fr"),
            (tous_avec_affiche, lambda d: d["langue_originale"] == "fr"),
        ],
        3,
        "Comédie française culte",
    )
    # 3 films récents (top 150 puis repli top 250, langue fr ou en)
    piocher_avec_repli(
        [
            (vivier_150, lambda d: d["annee"].notna() & (d["annee"] >= 2015) & d["langue_originale"].isin(["fr", "en"])),
            (vivier_250, lambda d: d["annee"].notna() & (d["annee"] >= 2015) & d["langue_originale"].isin(["fr", "en"])),
            (vivier_300, lambda d: d["annee"].notna() & (d["annee"] >= 2015) & d["langue_originale"].isin(["fr", "en"])),
        ],
        3,
        "Coup de cœur",
    )
    # 1 film famille
    piocher_avec_repli(
        [
            (vivier_300, lambda d: d["genres"].fillna("").str.contains("Family|Animation", regex=True)),
            (tous_avec_affiche, lambda d: d["genres"].fillna("").str.contains("Family|Animation", regex=True)),
        ],
        1,
        "Séance famille",
    )
    # 1 Ciné-club (< 1980, top 150 puis repli top 250, langue fr ou en)
    masque_cine_club = lambda d: (
        d["annee"].notna() & (d["annee"] < 1980) & d["langue_originale"].isin(["fr", "en"])
    )
    piocher_avec_repli(
        [
            (vivier_150, masque_cine_club),
            (vivier_250, masque_cine_club),
            (vivier_300, masque_cine_club),
            (tous_avec_affiche, masque_cine_club),
        ],
        1,
        "Ciné-club",
    )
    # 2 Incontournables (top 150 puis repli top 250, langue fr ou en, anglais en priorité)
    piocher_avec_repli(
        [
            (vivier_150, lambda d: d["langue_originale"] == "en"),
            (vivier_150, lambda d: d["langue_originale"].isin(["fr", "en"])),
            (vivier_250, lambda d: d["langue_originale"].isin(["fr", "en"])),
            (vivier_300, lambda d: d["langue_originale"].isin(["fr", "en"])),
        ],
        2,
        "Incontournable",
    )

    while len(selection) < 10:
        ajoutes = piocher(
            vivier_300,
            pd.Series(True, index=vivier_300.index),
            10 - len(selection),
            "Incontournable",
        )
        if ajoutes == 0:
            break

    # En décembre : remplacement d'un film par un film de FILMS_NOEL
    if date_mercredi.month == 12:
        deja_noel = [
            item
            for item in selection
            if item["id_imdb"] in FILMS_NOEL
            and item["etiquette"] not in ("Ciné-club", "Séance famille")
        ]
        if deja_noel:
            deja_noel[0]["etiquette"] = "Sélection de Noël"
        else:
            candidats_noel = [
                str(fid)
                for fid in tous_avec_affiche.loc[
                    tous_avec_affiche["id_imdb"].astype(str).isin(FILMS_NOEL),
                    "id_imdb",
                ].astype(str)
                if str(fid) not in choisis_ids
            ]
            if candidats_noel and selection:
                film_noel_id = rng.choice(candidats_noel)
                idx_remplace = next(
                    (
                        i
                        for i in range(len(selection) - 1, -1, -1)
                        if selection[i]["etiquette"] == "Incontournable"
                    ),
                    next(
                        (
                            i
                            for i in range(len(selection) - 1, -1, -1)
                            if selection[i]["etiquette"] not in ("Ciné-club", "Séance famille")
                        ),
                        len(selection) - 1,
                    ),
                )
                choisis_ids.discard(selection[idx_remplace]["id_imdb"])
                choisis_ids.add(film_noel_id)
                selection[idx_remplace] = {
                    "id_imdb": film_noel_id,
                    "etiquette": "Sélection de Noël",
                }

    rng.shuffle(selection)
    tous_par_id = _catalogue.drop_duplicates(subset="id_imdb").set_index("id_imdb")
    programme_films = []
    for item in selection:
        fid = item["id_imdb"]
        if fid not in tous_par_id.index:
            continue
        ligne = tous_par_id.loc[fid]
        langue_orig = (
            str(ligne.get("langue_originale")).strip().lower()
            if pd.notna(ligne.get("langue_originale"))
            else ""
        )
        genres_str = "" if pd.isna(ligne.get("genres")) else str(ligne.get("genres"))
        est_famille = item["etiquette"] == "Séance famille" or any(
            g in genres_str for g in ("Animation", "Family")
        )
        version = "VF" if langue_orig == "fr" else "VOSTFR"
        programme_films.append(
            {
                "id_imdb": fid,
                "etiquette": item["etiquette"],
                "version": version,
                "langue_originale": langue_orig,
                "est_famille": est_famille,
                "duree_seance": _duree_seance_minutes(ligne.get("duree_min")),
            }
        )
    return programme_films


def _creneaux_chevauchent(deb_a, fin_a, deb_b, fin_b):
    """Indique si deux intervalles [deb, fin) se chevauchent."""
    return deb_a < fin_b and deb_b < fin_a


def _arrondir_quart_heure(minutes):
    """Arrondit `minutes` au quart d'heure supérieur (:00, :15, :30, :45)."""
    return ((int(minutes) + 14) // 15) * 15


def _calculer_presences_semaine(programme_films, date_mercredi):
    """Répartit les 10 films sur les 7 jours (6–8 films/jour, réguliers >= 4 jours)."""
    iso = date_mercredi.isocalendar()
    rng_semaine = random.Random(iso.year * 100 + iso.week + 17)
    jours_dates = [date_mercredi + timedelta(days=offset) for offset in range(7)]

    cine_club = [f for f in programme_films if f["etiquette"] == "Ciné-club"]
    famille = [f for f in programme_films if f["etiquette"] == "Séance famille"]
    reguliers = [
        f
        for f in programme_films
        if f["etiquette"] not in ("Ciné-club", "Séance famille")
    ]

    presences = {d: [] for d in jours_dates}
    for d in jours_dates:
        if d.weekday() in (1, 3):
            presences[d].extend(cine_club)
        if d.weekday() in (2, 5, 6):
            presences[d].extend(famille)

    # Cible de films par jour : 6 à 8 films (un peu plus léger en semaine qu'en week-end)
    cibles_jour = {}
    for d in jours_dates:
        rng_j = random.Random(int(d.strftime("%Y%m%d")))
        if d.weekday() in (2, 5, 6):
            cibles_jour[d] = rng_j.randint(6, 8)
        else:
            cibles_jour[d] = rng_j.randint(6, 7)

    comptes_reg = {f["id_imdb"]: 0 for f in reguliers}
    jours_ordre = list(jours_dates)
    rng_semaine.shuffle(jours_ordre)

    for d in jours_ordre:
        rng_j = random.Random(int(d.strftime("%Y%m%d")))
        nb_reg_voulu = max(0, min(len(reguliers), cibles_jour[d] - len(presences[d])))
        presents_ids = {f["id_imdb"] for f in presences[d]}
        candidats = [f for f in reguliers if f["id_imdb"] not in presents_ids]
        candidats.sort(key=lambda f: (comptes_reg[f["id_imdb"]], rng_j.random()))
        for f in candidats[:nb_reg_voulu]:
            presences[d].append(f)
            comptes_reg[f["id_imdb"]] += 1

    # Garantit au moins 4 jours par semaine pour chaque film régulier
    for f in reguliers:
        fid = f["id_imdb"]
        while comptes_reg[fid] < 4:
            jours_dispos = [
                d
                for d in jours_dates
                if all(item["id_imdb"] != fid for item in presences[d])
                and len(presences[d]) < 8
            ]
            if not jours_dispos:
                break
            d_cible = min(jours_dispos, key=lambda d: len(presences[d]))
            presences[d_cible].append(f)
            comptes_reg[fid] += 1

    # Garantit la présence d'un film VOSTFR le vendredi pour le temps fort VOSTFR
    vendredi = next((d for d in jours_dates if d.weekday() == 4), None)
    if vendredi is not None and not any(f["version"] == "VOSTFR" for f in presences[vendredi]):
        vostfr_reg = [f for f in reguliers if f["version"] == "VOSTFR"]
        if vostfr_reg:
            ajout = vostfr_reg[0]
            if len(presences[vendredi]) < 8:
                presences[vendredi].append(ajout)
            else:
                echangeable = next(
                    (f for f in reversed(presences[vendredi]) if comptes_reg.get(f["id_imdb"], 0) > 4),
                    None,
                )
                if echangeable is not None:
                    presences[vendredi].remove(echangeable)
                    presences[vendredi].append(ajout)

    return presences


def generer_seances_jour(films_du_jour, date_jour):
    """Remplit les 2 salles de 10:30/13:45 à ~22:30 (2–3 séances/film, zéro chevauchement)."""
    rng = random.Random(int(date_jour.strftime("%Y%m%d")))
    occupation = {1: [], 2: []}
    seances = {item["id_imdb"]: [] for item in films_du_jour}
    if not films_du_jour:
        return seances

    est_jour_matin = date_jour.weekday() in (2, 5, 6)
    ouverture = 10 * 60 + 30 if est_jour_matin else 13 * 60 + 45
    dernier_debut = 22 * 60 + 30

    def peut_placer(film_info, debut_min, salle):
        fid = film_info["id_imdb"]
        if debut_min > dernier_debut:
            return False
        if any(s["heure_min"] == debut_min for s in seances[fid]):
            return False
        fin_min = debut_min + film_info["duree_seance"] + 20
        return all(
            not _creneaux_chevauchent(debut_min, fin_min, occ_deb, occ_fin)
            for occ_deb, occ_fin in occupation[salle]
        )

    def placer_seance(film_info, debut_min, salle):
        fid = film_info["id_imdb"]
        fin_min = debut_min + film_info["duree_seance"] + 20
        occupation[salle].append((debut_min, fin_min))
        seances[fid].append(
            {
                "heure": f"{debut_min // 60:02d}:{debut_min % 60:02d}",
                "heure_min": debut_min,
                "salle": salle,
                "version": film_info["version"],
            }
        )

    def premier_creneau_libre(film_info, salle, min_debut, max_debut=dernier_debut):
        t = _arrondir_quart_heure(min_debut)
        while t <= max_debut:
            if peut_placer(film_info, t, salle):
                return t
            t += 15
        return None

    # 1. Séance famille (mercredi, samedi, dimanche) : 10:30 + 1 séance l'après-midi
    familles = [f for f in films_du_jour if f["etiquette"] == "Séance famille"]
    for f_fam in familles:
        salle_matin = rng.choice((1, 2))
        if peut_placer(f_fam, 10 * 60 + 30, salle_matin):
            placer_seance(f_fam, 10 * 60 + 30, salle_matin)
        salle_aprem = 2 if salle_matin == 1 else 1
        t_aprem = premier_creneau_libre(f_fam, salle_aprem, 14 * 60, 17 * 60)
        if t_aprem is None:
            t_aprem = premier_creneau_libre(f_fam, salle_matin, 13 * 60 + 30, 17 * 60 + 30)
        if t_aprem is not None:
            placer_seance(f_fam, t_aprem, salle_aprem if peut_placer(f_fam, t_aprem, salle_aprem) else salle_matin)

    # 2. Ciné-club (mardi, jeudi) : 1 à 2 séances en soirée uniquement (>= 18:30)
    cine_clubs = [f for f in films_du_jour if f["etiquette"] == "Ciné-club"]
    for f_cc in cine_clubs:
        salle_soir = rng.choice((1, 2))
        autre_salle = 2 if salle_soir == 1 else 1
        t_soir1 = premier_creneau_libre(f_cc, salle_soir, 19 * 60, 21 * 60)
        if t_soir1 is None:
            t_soir1 = premier_creneau_libre(f_cc, salle_soir, 18 * 60 + 30, dernier_debut)
        if t_soir1 is not None:
            placer_seance(f_cc, t_soir1, salle_soir)
        t_soir2 = premier_creneau_libre(f_cc, autre_salle, 20 * 60 + 30, dernier_debut)
        if t_soir2 is not None:
            placer_seance(f_cc, t_soir2, autre_salle)

    # 3. Remplissage optimisé des 2 salles au quart d'heure (cible ~10 à 14 séances au total)
    curseurs = {
        1: ouverture,
        2: ouverture + 15,
    }
    max_seances_jour = 14 if est_jour_matin else 12
    total_seances = lambda: sum(len(v) for v in seances.values())

    def film_eligible(film_info, t_debut):
        fid = film_info["id_imdb"]
        etiq = film_info["etiquette"]
        if len(seances[fid]) >= 3:
            return False
        if etiq == "Ciné-club" and t_debut < 18 * 60 + 30:
            return False
        if etiq == "Séance famille" and t_debut >= 18 * 60:
            return False
        return True

    while total_seances() < max_seances_jour:
        salle = 1 if curseurs[1] <= curseurs[2] else 2
        if curseurs[salle] > dernier_debut:
            autre = 2 if salle == 1 else 1
            if curseurs[autre] > dernier_debut:
                break
            salle = autre

        t_debut = _arrondir_quart_heure(curseurs[salle])
        if t_debut > dernier_debut:
            curseurs[salle] = dernier_debut + 15
            continue

        # Si le curseur tombe sur une séance déjà pré-placée (famille/ciné-club), avancer après elle
        conflits = [
            occ_fin
            for occ_deb, occ_fin in occupation[salle]
            if _creneaux_chevauchent(t_debut, t_debut + 60, occ_deb, occ_fin)
        ]
        if conflits:
            curseurs[salle] = _arrondir_quart_heure(max(conflits))
            continue

        eligibles = [
            f
            for f in films_du_jour
            if film_eligible(f, t_debut) and peut_placer(f, t_debut, salle)
        ]
        if not eligibles:
            curseurs[salle] = t_debut + 15
            continue

        # Priorité aux films ayant le moins de séances aujourd'hui (0 → 1 → 2)
        eligibles.sort(key=lambda f: (len(seances[f["id_imdb"]]), rng.random()))
        choisi = eligibles[0]
        placer_seance(choisi, t_debut, salle)
        curseurs[salle] = _arrondir_quart_heure(t_debut + choisi["duree_seance"] + 20)

    # Passe de secours si un film régulier du jour avait encore 0 séance
    for film_info in films_du_jour:
        fid = film_info["id_imdb"]
        if seances[fid]:
            continue
        min_h = 18 * 60 + 30 if film_info["etiquette"] == "Ciné-club" else ouverture
        for salle in (1, 2):
            t_libre = premier_creneau_libre(film_info, salle, min_h, dernier_debut)
            if t_libre is not None:
                placer_seance(film_info, t_libre, salle)
                break

    for film_info in films_du_jour:
        fid = film_info["id_imdb"]
        seances_film = seances[fid]
        seances_film.sort(key=lambda s: (s["heure_min"], s["salle"]))
        langue_orig = film_info.get("langue_originale", "")
        est_famille = bool(film_info.get("est_famille"))
        if langue_orig == "fr" or est_famille:
            for seance in seances_film:
                seance["version"] = "VF"
        elif langue_orig == "en":
            idx_vostfr = None
            for idx, seance in enumerate(seances_film):
                if seance["heure_min"] >= 20 * 60 + 30:
                    idx_vostfr = idx
            for idx, seance in enumerate(seances_film):
                seance["version"] = "VOSTFR" if idx == idx_vostfr else "VF"
        else:
            for seance in seances_film:
                seance["version"] = "VOSTFR"
    return seances


def choisir_temps_fort_jour(films_du_jour, seances_jour, date_jour):
    """Choisit le film mis en avant en haut de la journée et son libellé événement."""
    if not films_du_jour:
        return None, ""

    if date_jour.month == 12:
        noel = next((f for f in films_du_jour if f["etiquette"] == "Sélection de Noël"), None)
        if noel is not None:
            return noel["id_imdb"], "Séance de Noël"

    if date_jour.weekday() in (1, 3):
        cc = next((f for f in films_du_jour if f["etiquette"] == "Ciné-club"), None)
        if cc is not None:
            nom_jour = JOURS_SEMAINE_FR[date_jour.weekday()].lower()
            return cc["id_imdb"], f"Ciné-club du {nom_jour}"

    if date_jour.weekday() in (2, 5, 6):
        fam = next((f for f in films_du_jour if f["etiquette"] == "Séance famille"), None)
        if fam is not None:
            return fam["id_imdb"], "Matinée famille"

    if date_jour.weekday() == 4:
        vostfr_soir = next(
            (
                f
                for f in films_du_jour
                if any(
                    s["version"] == "VOSTFR" and s["heure_min"] >= 18 * 60
                    for s in seances_jour.get(f["id_imdb"], [])
                )
            ),
            None,
        )
        vostfr = vostfr_soir or next(
            (
                f
                for f in films_du_jour
                if any(s["version"] == "VOSTFR" for s in seances_jour.get(f["id_imdb"], []))
            ),
            None,
        )
        if vostfr is not None:
            return vostfr["id_imdb"], "Soirée VOSTFR du vendredi"

    coup_coeur = next((f for f in films_du_jour if f["etiquette"] == "Coup de cœur"), None)
    if coup_coeur is not None:
        return coup_coeur["id_imdb"], "Coup de cœur du jour"

    comedie_fr = next(
        (f for f in films_du_jour if f["etiquette"] == "Comédie française culte"),
        None,
    )
    if comedie_fr is not None:
        return comedie_fr["id_imdb"], "Soirée comédie française"

    return films_du_jour[0]["id_imdb"], "À ne pas manquer"


def calculer_programme_complet(catalogue):
    """Assemble la semaine mercredi → mardi et les séances des 7 jours en heure de Paris."""
    maintenant_paris = obtenir_maintenant_paris()
    date_mercredi, date_mardi, aujourd_hui = obtenir_semaine_cinema(maintenant_paris.date())
    programme_films = generer_programme_semaine(catalogue, date_mercredi)
    presences = _calculer_presences_semaine(programme_films, date_mercredi)

    jours = []
    for offset in range(7):
        jour = date_mercredi + timedelta(days=offset)
        films_du_jour = presences.get(jour, list(programme_films))
        seances_jour = generer_seances_jour(films_du_jour, jour)
        films_ordonnes = [
            f for f in films_du_jour if seances_jour.get(f["id_imdb"])
        ][:8]
        films_ordonnes.sort(
            key=lambda f: (
                seances_jour[f["id_imdb"]][0]["heure_min"],
                f["id_imdb"],
            )
        )
        temps_fort_id, temps_fort_label = choisir_temps_fort_jour(
            films_ordonnes, seances_jour, jour
        )
        jours.append(
            {
                "date": jour,
                "iso": jour.isoformat(),
                "label_court": f"{JOURS_COURTS_FR[jour.weekday()]} {jour.day}",
                "est_aujourdhui": jour == aujourd_hui,
                "films_du_jour": films_ordonnes,
                "seances_par_film": seances_jour,
                "temps_fort_id": temps_fort_id,
                "temps_fort_label": temps_fort_label,
                "nb_seances": sum(len(seances_jour[f["id_imdb"]]) for f in films_ordonnes),
            }
        )
    return {
        "date_mercredi": date_mercredi,
        "date_mardi": date_mardi,
        "aujourd_hui": aujourd_hui,
        "maintenant_paris": maintenant_paris,
        "films": programme_films,
        "par_id": {item["id_imdb"]: item for item in programme_films},
        "ids_programme": [item["id_imdb"] for item in programme_films],
        "jours": jours,
    }


def obtenir_prochaines_seances_film(programme, id_imdb, limite=3):
    """Retourne jusqu'à `limite` prochaines séances (à venir) cette semaine pour un film."""
    fid = str(id_imdb)
    if fid not in programme["par_id"]:
        return []
    aujourd_hui = programme["aujourd_hui"]
    now_dt = programme["maintenant_paris"]
    now_min = now_dt.hour * 60 + now_dt.minute
    prochaines = []
    for jour_info in programme["jours"]:
        d_jour = jour_info["date"]
        if d_jour < aujourd_hui:
            continue
        for seance in jour_info["seances_par_film"].get(fid, []):
            if d_jour == aujourd_hui and seance["heure_min"] <= now_min:
                continue
            jour_txt = (
                "Aujourd'hui"
                if d_jour == aujourd_hui
                else JOURS_COURTS_FR[d_jour.weekday()]
            )
            prochaines.append(
                {
                    "date": d_jour,
                    "jour_court": jour_txt,
                    "heure": seance["heure"],
                    "heure_min": seance["heure_min"],
                    "salle": seance["salle"],
                    "version": seance["version"],
                }
            )
            if len(prochaines) >= limite:
                return prochaines
    return prochaines


def _formater_prochaine_seance_accueil(seance_info, aujourd_hui):
    """Formate la prochaine séance pour les cartes de l'onglet 'À l'affiche'."""
    d_jour = seance_info["date"]
    if d_jour == aujourd_hui:
        lib_jour = "Ce soir" if seance_info["heure_min"] >= 18 * 60 else "Aujourd'hui"
    elif d_jour == aujourd_hui + timedelta(days=1):
        lib_jour = "Demain"
    else:
        lib_jour = f"{JOURS_COURTS_FR[d_jour.weekday()]}. {d_jour.day}"
    return f"{lib_jour} · {seance_info['heure']} · {seance_info['version']}"


def obtenir_films_a_la_affiche_accueil(catalogue, programme, id_exclu=None):
    """Retourne (df_films, mentions_par_id) des films de la semaine triés par prochaine séance."""
    par_id = catalogue.drop_duplicates(subset="id_imdb").set_index("id_imdb")
    aujourd_hui = programme["aujourd_hui"]
    id_exclu_str = str(id_exclu) if id_exclu is not None else None

    entrees = []
    for idx_ordre, fid in enumerate(programme["ids_programme"]):
        fid_str = str(fid)
        if id_exclu_str is not None and fid_str == id_exclu_str:
            continue
        if fid_str not in par_id.index:
            continue
        prochaines = obtenir_prochaines_seances_film(programme, fid_str, limite=1)
        if prochaines:
            premiere = prochaines[0]
            cle_tri = (0, premiere["date"].toordinal(), premiere["heure_min"], idx_ordre)
            mention = _formater_prochaine_seance_accueil(premiere, aujourd_hui)
        else:
            cle_tri = (1, 9999999, 0, idx_ordre)
            mention = None
        entrees.append((cle_tri, fid_str, mention))

    entrees.sort(key=lambda item: item[0])
    ids_ordonnes = [fid for _, fid, _ in entrees]
    mentions = {fid: mention for _, fid, mention in entrees if mention}
    if not ids_ordonnes:
        return catalogue.iloc[0:0].copy(), {}
    return par_id.loc[ids_ordonnes].reset_index(), mentions


def obtenir_prochaine_seance_apres_jour(programme, id_imdb, date_ref):
    """Retourne 'Prochaine : sam. 5 · 10:30' après `date_ref`, ou None si aucune séance."""
    fid = str(id_imdb)
    if fid not in programme["par_id"]:
        return None
    aujourd_hui = programme["aujourd_hui"]
    now_dt = programme["maintenant_paris"]
    now_min = now_dt.hour * 60 + now_dt.minute
    for jour_info in programme["jours"]:
        d_jour = jour_info["date"]
        if d_jour <= date_ref or d_jour < aujourd_hui:
            continue
        for seance in jour_info["seances_par_film"].get(fid, []):
            if d_jour == aujourd_hui and seance["heure_min"] <= now_min:
                continue
            jour_abr = JOURS_COURTS_FR[d_jour.weekday()].lower()
            return f"Prochaine : {jour_abr}. {d_jour.day} · {seance['heure']}"
    return None


@st.cache_data
def obtenir_top_genres_catalogue(_catalogue, limite=8):
    """Retourne les `limite` genres les plus fréquents hors Comédie sous forme (code_en, libelle_fr)."""
    comptes = {}
    for brut in _catalogue["genres"].dropna():
        for morceau in str(brut).split(","):
            genre = morceau.strip()
            if genre and genre != "Comedy":
                comptes[genre] = comptes.get(genre, 0) + 1
    top = sorted(comptes.items(), key=lambda item: (-item[1], item[0]))[:limite]
    return [(code, GENRES_FR.get(code, code)) for code, _ in top]


def formater_compteur_catalogue(nb_affiches, nb_total):
    """Formate le compteur du Catalogue (« 96 films affichés sur 3 508 » ou « 3 508 films »)."""
    if nb_total <= 0:
        return "0 film"
    tot_str = f"{nb_total:,}".replace(",", " ")
    if nb_affiches >= nb_total:
        return f"{tot_str} film" if nb_total <= 1 else f"{tot_str} films"
    aff_str = f"{nb_affiches:,}".replace(",", " ")
    verbe = "film affiché sur" if nb_affiches <= 1 else "films affichés sur"
    return f"{aff_str} {verbe} {tot_str}"


def _extraire_infos_carte_catalogue(film):
    """Extrait et normalise les champs affichés sur une carte du Catalogue (rendu Python ou lot JS)."""
    affiche_brute = film.get("affiche")
    affiche = (
        str(affiche_brute).strip()
        if pd.notna(affiche_brute) and str(affiche_brute).strip() != ""
        else ""
    )
    titre_brut = film.get("titre")
    titre = "" if pd.isna(titre_brut) else str(titre_brut)
    note_brute = film.get("note_imdb")
    note = f"{float(note_brute):.1f}" if pd.notna(note_brute) else "-"
    annee_brute = film.get("annee")
    annee = str(int(annee_brute)) if pd.notna(annee_brute) else ""
    duree_brute = film.get("duree_min")
    duree = formater_duree(duree_brute) if pd.notna(duree_brute) else ""
    genres = _extraire_genres_fr(film.get("genres"), limite=3)
    resume, _ = obtenir_resume(film)
    youtube_brut = film.get("youtube_id")
    a_ba = 1 if (pd.notna(youtube_brut) and str(youtube_brut).strip() != "") else 0
    return {
        "id_imdb": str(film.get("id_imdb")),
        "affiche": affiche,
        "titre": titre,
        "note": note,
        "annee": annee,
        "duree": duree,
        "genres": genres,
        "resume": resume,
        "a_ba": a_ba,
    }


def serialiser_lot_catalogue(films):
    """Sérialise les films restants sous forme compacte pour le défilement continu côté navigateur."""
    lots = []
    for film in films.to_dict("records"):
        infos = _extraire_infos_carte_catalogue(film)
        lots.append(
            [
                infos["id_imdb"],
                infos["titre"],
                infos["affiche"],
                infos["note"],
                infos["annee"],
                infos["duree"],
                infos["genres"],
                infos["resume"],
                infos["a_ba"],
            ]
        )
    return lots


def normaliser_texte_recherche(texte):
    """Passe en minuscules et retire accents et ligatures pour la recherche du Catalogue."""
    if pd.isna(texte):
        return ""
    texte_str = str(texte).lower().replace("œ", "oe").replace("æ", "ae")
    decomp = unicodedata.normalize("NFD", texte_str)
    sans_accents = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
    return " ".join(sans_accents.split())


@st.cache_data
def construire_index_recherche_catalogue(_catalogue):
    """Prépare un index texte normalisé sur titre, titre original, réalisateur et acteurs."""
    colonnes_texte = []
    for col in ("titre", "titre_original", "realisateur", "acteurs"):
        if col in _catalogue.columns:
            serie = _catalogue[col].fillna("").astype(str)
        else:
            serie = pd.Series("", index=_catalogue.index, dtype=str)
        colonnes_texte.append(serie)
    combine = (
        colonnes_texte[0]
        + " | "
        + colonnes_texte[1]
        + " | "
        + colonnes_texte[2]
        + " | "
        + colonnes_texte[3]
    )
    return combine.map(normaliser_texte_recherche)


def filtrer_et_trier_catalogue(catalogue, origine, epoques, genres, tri, recherche=""):
    """Filtre tout le catalogue selon l'origine (pays de production), les décennies, les ambiances et la recherche."""
    masque = pd.Series(True, index=catalogue.index)
    if origine == "fr":
        masque &= _masque_production_francaise(catalogue)
    elif origine == "intl":
        masque &= ~_masque_production_francaise(catalogue)

    if epoques:
        bornes = {nom: (debut, fin) for nom, debut, fin in EPOQUES_CATALOGUE}
        masque_epoque = pd.Series(False, index=catalogue.index)
        annees = catalogue["annee"]
        for nom in epoques:
            if nom in bornes:
                d_ep, f_ep = bornes[nom]
                masque_epoque |= annees.notna() & (annees >= d_ep) & (annees <= f_ep)
        masque &= masque_epoque

    if genres:
        ensemble_genres = set(genres)
        masque &= catalogue["genres"].fillna("").apply(
            lambda val: any(g.strip() in ensemble_genres for g in str(val).split(","))
        )

    terme_norm = normaliser_texte_recherche(recherche)
    if terme_norm:
        index_recherche = construire_index_recherche_catalogue(catalogue)
        masque &= index_recherche.str.contains(terme_norm, regex=False, na=False)

    filtre = catalogue[masque].copy()
    if filtre.empty:
        return filtre

    if tri == "note":
        filtre["_plus_1000_votes"] = filtre["nb_votes_imdb"].fillna(0) >= 1000
        return filtre.sort_values(
            by=["_plus_1000_votes", "note_imdb", "nb_votes_imdb"],
            ascending=[False, False, False],
            na_position="last",
        ).drop(columns=["_plus_1000_votes"])
    if tri == "annee":
        return filtre.sort_values(
            by=["annee", "nb_votes_imdb"],
            ascending=[False, False],
            na_position="last",
        )
    return filtre.sort_values(
        by=["nb_votes_imdb", "note_imdb"],
        ascending=[False, False],
        na_position="last",
    )


def construire_carte_catalogue_html(film, page_contexte="catalogue", bouton_recos=False):
    """Construit une tuile affiche 2:3 du Catalogue (avec <span> uniquement dans les <a>)."""
    infos = _extraire_infos_carte_catalogue(film)
    lien = html.escape(lien_interne(film=infos["id_imdb"]), quote=True)
    bouton_coeur = creer_bouton_coeur(infos["id_imdb"], page_contexte=page_contexte)
    if infos["affiche"]:
        url_image = html.escape(f"{URL_BASE_AFFICHE}{infos['affiche']}")
        poster_html = f'<img src="{url_image}" alt="Affiche du film" loading="lazy" decoding="async">'
    else:
        poster_html = creer_affiche_maison(infos["titre"], film.get("annee"))

    titre_html = html.escape(infos["titre"])
    note_txt = infos["note"]

    morceaux_meta = [m for m in (infos["annee"], infos["duree"]) if m]
    prefixe_meta = f"{html.escape(' · '.join(morceaux_meta))} · " if morceaux_meta else ""
    meta_apercu_html = (
        f'{prefixe_meta}<span class="carte-catalogue-etoile">★</span> <span>{note_txt}</span>'
    )

    pastilles_html = "".join(
        f'<span class="pastille-genre">{html.escape(genre)}</span>'
        for genre in infos["genres"]
    )
    genres_apercu_html = (
        f'<span class="carte-catalogue-apercu-genres">{pastilles_html}</span>'
        if pastilles_html
        else ""
    )

    resume_html = html.escape(infos["resume"])
    badge_ba_html = creer_badge_bande_annonce(film.get("youtube_id"))

    bouton_recos_html = (
        f'<button type="button" class="carte-fav-reco-btn" '
        f'data-fav-reco-id="{html.escape(infos["id_imdb"], quote=True)}" aria-expanded="false">'
        "<span>Voir les 5 recommandations</span></button>"
        if bouton_recos
        else ""
    )

    return (
        '<div class="carte-catalogue">'
        f'<a class="carte-catalogue-lien" href="{lien}" target="_self">'
        f"{poster_html}"
        f"{badge_ba_html}"
        '<span class="carte-catalogue-voile"></span>'
        '<span class="carte-catalogue-voile-apercu" aria-hidden="true"></span>'
        '<span class="carte-catalogue-legende">'
        f'<span class="carte-catalogue-titre">{titre_html}</span>'
        f'<span class="carte-catalogue-note"><span class="carte-catalogue-etoile">★</span><span>{note_txt}</span></span>'
        "</span>"
        '<span class="carte-catalogue-apercu" aria-hidden="true">'
        f'<span class="carte-catalogue-titre">{titre_html}</span>'
        f'<span class="carte-catalogue-apercu-meta">{meta_apercu_html}</span>'
        f"{genres_apercu_html}"
        f'<span class="carte-catalogue-apercu-resume">{resume_html}</span>'
        '<span class="carte-catalogue-apercu-cta">Voir la fiche →</span>'
        "</span>"
        "</a>"
        f"{bouton_coeur}"
        f"{bouton_recos_html}"
        "</div>"
    )


def creer_badge_bande_annonce(youtube_id):
    """Retourne le badge HTML '▶' si `youtube_id` est renseigné, sinon une chaîne vide."""
    if pd.isna(youtube_id) or str(youtube_id).strip() == "":
        return ""
    return (
        '<span class="carte-catalogue-badge-ba" title="Bande-annonce disponible" '
        'aria-label="Bande-annonce disponible">'
        '<svg viewBox="0 0 24 24" width="10" height="10" aria-hidden="true">'
        '<polygon points="7 5 19 12 7 19 7 5" fill="#FC7138"/>'
        "</svg>"
        "</span>"
    )


def creer_bouton_coeur(id_imdb, film_contexte=None, page_contexte=None):
    """Construit le lien rond cœur SVG (sans <div> dans <a>) pour ajouter ou retirer un film."""
    id_str = str(id_imdb)
    if id_str in favoris_actifs:
        nouveaux_favoris = [fid for fid in favoris_actifs if fid != id_str]
        infobulle = "Retirer de ma liste"
        classe_etat = "bouton-coeur est-favori"
        icone = SVG_COEUR_PLEIN
    else:
        nouveaux_favoris = list(favoris_actifs)
        if len(nouveaux_favoris) < MAX_FAVORIS:
            nouveaux_favoris.append(id_str)
        infobulle = "Ajouter à ma liste"
        classe_etat = "bouton-coeur"
        icone = SVG_COEUR_VIDE

    url_coeur = html.escape(
        lien_interne(film=film_contexte, page=page_contexte, favoris=nouveaux_favoris),
        quote=True,
    )
    return (
        f'<a class="{classe_etat}" href="{url_coeur}" target="_self" '
        f'data-id-imdb="{html.escape(id_str, quote=True)}" '
        f'title="{infobulle}" aria-label="{infobulle}">'
        f"<span>{icone}</span>"
        "</a>"
    )


def rechercher_films(texte):
    """Cherche en direct jusqu'à 10 films (dès le 1er caractère) dans 3 colonnes de titres."""
    texte = texte.strip()
    if not texte:
        return []

    correspondance = (
        data["titre"].str.contains(texte, case=False, na=False, regex=False)
        | data["titre_original"].str.contains(texte, case=False, na=False, regex=False)
        | data["titre_principal"].str.contains(texte, case=False, na=False, regex=False)
    )
    filtre = data[correspondance]
    if filtre.empty:
        return []

    texte_min = texte.lower()
    commence_par_texte = (
        filtre["titre"].str.lower().str.startswith(texte_min, na=False)
        | filtre["titre_original"].str.lower().str.startswith(texte_min, na=False)
    )
    ordre = (
        pd.DataFrame(
            {
                "debut": commence_par_texte,
                "note_imdb": filtre["note_imdb"],
                "nb_votes_imdb": filtre["nb_votes_imdb"],
            },
            index=filtre.index,
        )
        .sort_values(by=["debut", "note_imdb", "nb_votes_imdb"], ascending=[False, False, False])
        .head(10)
        .index
    )
    resultats = filtre.loc[ordre]

    suggestions = []
    for idx, film in resultats.iterrows():
        libelle = (
            f"{film['titre']} ({int(film['annee'])})"
            if pd.notna(film["annee"])
            else str(film["titre"])
        )
        suggestions.append((libelle, int(idx)))

    return suggestions


def selectionner_film(position):
    """Enregistre un film choisi (ou efface le choix) et met à jour l'adresse URL."""
    st.session_state["position_choisie"] = position
    st.session_state["compteur_recherche"] += 1

    for cle_catalogue in ("page", "origine", "epoques", "genres", "tri", "p", "n", "q"):
        if cle_catalogue in st.query_params:
            del st.query_params[cle_catalogue]
    if categorie_active != CATEGORIE_ACCUEIL_DEFAUT:
        st.query_params["categorie"] = categorie_active
    elif "categorie" in st.query_params:
        del st.query_params["categorie"]
    if page_courante_url > 0:
        st.query_params["page_cat"] = str(page_courante_url + 1)
    elif "page_cat" in st.query_params:
        del st.query_params["page_cat"]

    if position is None:
        if "film" in st.query_params:
            del st.query_params["film"]
    else:
        st.query_params["film"] = str(data.iloc[position]["id_imdb"])


def tirer_film_affiche(catalogue, ids_programme=None):
    """Tire un film parmi la programmation de la semaine (ou top 50), stable 2 min."""
    avec_affiche = catalogue["affiche"].notna() & (
        catalogue["affiche"].astype(str).str.strip() != ""
    )
    if ids_programme:
        sous_ensemble = catalogue[
            avec_affiche & catalogue["id_imdb"].astype(str).isin(ids_programme)
        ]
    else:
        sous_ensemble = pd.DataFrame()
    if sous_ensemble.empty:
        sous_ensemble = catalogue[avec_affiche].sort_values(by="nb_votes_imdb", ascending=False).head(50)
    if sous_ensemble.empty:
        return None
    graine = int(time.time() // DUREE_A_L_AFFICHE_SECONDES)
    return int(random.Random(graine).choice(sous_ensemble.index.tolist()))


def lien_bande_annonce(film):
    """Construit le lien YouTube de recherche de bande-annonce VF pour un film.

    Fonction dédiée pour pouvoir remplacer plus tard la recherche YouTube
    par un lien direct vers la vidéo intégrée dès qu'elle sera connue.
    """
    titre = "" if pd.isna(film.get("titre")) else str(film.get("titre")).strip()
    annee = str(int(film["annee"])) if pd.notna(film.get("annee")) else ""
    requete = " ".join(morceau for morceau in [titre, annee, "bande annonce VF"] if morceau)
    return f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(requete)}"


def afficher_hero_affiche(
    film,
    mode_fiche=False,
    film_contexte=None,
    page_contexte=None,
    prochaines_seances=None,
    est_programme=False,
):
    """Affiche le grand bandeau sombre à fond flouté (accueil « À l'affiche » ou fiche du film choisi)."""
    affiche_valide = pd.notna(film["affiche"]) and str(film["affiche"]).strip() != ""
    url_image = html.escape(f"{URL_BASE_AFFICHE}{film['affiche']}") if affiche_valide else ""
    lien = html.escape(lien_interne(film=film["id_imdb"]), quote=True)
    bouton_coeur = creer_bouton_coeur(
        film["id_imdb"],
        film_contexte=(str(film["id_imdb"]) if mode_fiche else film_contexte),
        page_contexte=page_contexte,
    )
    titre_html = html.escape(str(film["titre"]))
    etoiles = formater_etoiles(film["note_imdb"])
    annee_texte = f"{int(film['annee'])} · " if pd.notna(film["annee"]) else ""

    realisateur = limiter_noms(film.get("realisateur"))
    acteurs = limiter_noms(film.get("acteurs"), limite=3)
    lignes_equipe = []
    if realisateur:
        lignes_equipe.append(f"<strong>Réalisé par</strong> {html.escape(realisateur)}")
    if acteurs:
        lignes_equipe.append(f"<strong>Avec</strong> {html.escape(acteurs)}")

    resume_texte, est_anglais = obtenir_resume(film)
    youtube_id = (
        str(film.get("youtube_id")).strip() if pd.notna(film.get("youtube_id")) else ""
    )

    cle_bandeau = "hero_bandeau_fiche" if mode_fiche else "hero_bandeau"
    with st.container(key=cle_bandeau):
        fond_html = (
            f'<div class="hero-fond" style="background-image: url({url_image});"></div>'
            if affiche_valide
            else '<div class="hero-fond-sans-affiche"></div>'
        )
        projecteur_html = (
            '<div class="hero-projecteur" aria-hidden="true">'
            '<div class="hero-projecteur-faisceau"></div>'
            '<div class="hero-projecteur-halo"></div>'
            '<canvas class="hero-poussiere-canvas"></canvas>'
            "</div>"
        )
        deco_html = f"{SVG_HERO_BRANCHES_NOEL}{SVG_HERO_SAPINS_NOEL}" if MODE_NOEL_DISPONIBLE else ""
        st.markdown(
            f'{fond_html}<div class="hero-voile"></div>{projecteur_html}{deco_html}',
            unsafe_allow_html=True,
        )

        with st.container(horizontal=True, vertical_alignment="center", key="hero_contenu"):
            badge_ba_html = creer_badge_bande_annonce(youtube_id)
            if mode_fiche:
                poster_interne = (
                    f'<img src="{url_image}" alt="Affiche du film">'
                    if affiche_valide
                    else creer_affiche_maison(film["titre"], film["annee"])
                )
                st.markdown(
                    '<div class="hero-poster-enveloppe">'
                    f'<div class="hero-poster-fiche">{poster_interne}</div>'
                    f"{badge_ba_html}"
                    f"{bouton_coeur}"
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="hero-poster-enveloppe">'
                    f'<a class="hero-poster" href="{lien}" target="_self">'
                    f'<img src="{url_image}" alt="Affiche du film">'
                    "</a>"
                    f"{badge_ba_html}"
                    f"{bouton_coeur}"
                    "</div>",
                    unsafe_allow_html=True,
                )

            with st.container(key="hero_infos"):
                lignes_infos = []
                if not mode_fiche:
                    lignes_infos.append('<span class="hero-badge">COUP DE PROJECTEUR</span>')
                lignes_infos.append(f'<div class="hero-titre">{titre_html}</div>')

                if mode_fiche:
                    titre_original = film.get("titre_original")
                    if pd.notna(titre_original):
                        norm_original = " ".join(str(titre_original).split()).lower()
                        norm_titre = " ".join(str(film["titre"]).split()).lower()
                        if norm_original and norm_original != norm_titre:
                            lignes_infos.append(
                                f'<div class="hero-titre-original">Titre original : {html.escape(str(titre_original).strip())}</div>'
                            )

                    duree_formatee = formater_duree(film["duree_min"])
                    meta_fiche_html = (
                        f"{html.escape(annee_texte)}{html.escape(duree_formatee)}"
                        f" · {etoiles} {film['note_imdb']} / 10"
                    )
                    lignes_infos.append(f'<p class="hero-meta">{meta_fiche_html}</p>')

                    pastilles = generer_pastilles_html(film["genres"])
                    if pastilles:
                        lignes_infos.append(f'<div class="hero-genres">{pastilles}</div>')

                    if lignes_equipe:
                        lignes_infos.append(f'<p class="hero-equipe">{"<br>".join(lignes_equipe)}</p>')

                    pays_prod = formater_pays_production_fr(film.get("pays_production"), limite=3)
                    if pays_prod:
                        lignes_infos.append(
                            f'<p class="hero-production">Production : {html.escape(pays_prod)}</p>'
                        )

                    prefixe_langue = (
                        '<span class="hero-resume-langue">Résumé (en anglais) : </span>'
                        if est_anglais
                        else ""
                    )
                    lignes_infos.append(
                        f'<p class="hero-resume">{prefixe_langue}{html.escape(resume_texte)}</p>'
                    )
                else:
                    genres_fr = traduire_genres(film["genres"])
                    meta_html = (
                        f"{html.escape(annee_texte)}{etoiles} {film['note_imdb']} · {html.escape(genres_fr)}"
                    )
                    lignes_infos.append(f'<p class="hero-meta">{meta_html}</p>')
                    lignes_infos.append(f'<p class="hero-resume">{html.escape(resume_texte)}</p>')
                    if lignes_equipe:
                        lignes_infos.append(f'<p class="hero-equipe">{"<br>".join(lignes_equipe)}</p>')

                st.markdown("\n".join(lignes_infos), unsafe_allow_html=True)

                url_vf = lien_bande_annonce(film)
                url_vf_html = html.escape(url_vf, quote=True)

                with st.container(
                    horizontal=True,
                    vertical_alignment="center",
                    gap="small",
                    key="hero_actions",
                ):
                    if not mode_fiche:
                        st.markdown(
                            f'<div class="hero-lien-box">'
                            f'<a class="hero-bouton" href="{lien}" target="_self">'
                            "<span>Voir les films similaires</span>"
                            "</a></div>",
                            unsafe_allow_html=True,
                        )

                    if youtube_id:
                        est_vo = film.get("langue_originale") != "fr"
                        url_youtube_html = html.escape(
                            f"https://www.youtube.com/watch?v={urllib.parse.quote(youtube_id)}",
                            quote=True,
                        )
                        classe_ba = (
                            "hero-bouton-ba hero-bouton-ba-primaire"
                            if mode_fiche
                            else "hero-bouton-ba hero-bouton-ba-contour"
                        )
                        if est_vo:
                            classe_ba += " est-vo"
                        st.markdown(
                            '<div class="hero-lien-box">'
                            f'<a class="{classe_ba}" href="{url_youtube_html}" '
                            'target="_blank" rel="noopener" '
                            f'data-youtube-id="{html.escape(youtube_id, quote=True)}" '
                            f'data-titre="{titre_html}" '
                            f'data-url-vf="{url_vf_html}" '
                            f'data-est-vo="{"1" if est_vo else "0"}">'
                            "<span>Bande-annonce</span>"
                            "</a></div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            '<div class="hero-lien-box">'
                            f'<a class="hero-bouton-youtube" href="{url_vf_html}" '
                            'target="_blank" rel="noopener" '
                            'title="Version française sur YouTube" '
                            'aria-label="Version française sur YouTube">'
                            f"<span>{SVG_YOUTUBE}</span>"
                            "</a></div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="hero-lien-box">'
                            f'<a class="hero-bouton-contour" href="{url_vf_html}" '
                            'target="_blank" rel="noopener">'
                            f"{SVG_YOUTUBE}<span>Bande-annonce</span>{SVG_FLECHE_EXTERNE}"
                            "</a></div>",
                            unsafe_allow_html=True,
                        )

                if mode_fiche and est_programme:
                    url_prog = html.escape(lien_interne(page="programme"), quote=True)
                    if prochaines_seances:
                        pilules_html = "".join(
                            '<span class="hero-programme-pilule">'
                            f'{html.escape(s["jour_court"])} {html.escape(s["heure"])} '
                            f'<span class="hero-programme-version {"est-vf" if s["version"] == "VF" else "est-vostfr"}">{html.escape(s["version"])}</span> '
                            f'Salle {s["salle"]}'
                            "</span>"
                            for s in prochaines_seances
                        )
                    else:
                        pilules_html = (
                            '<span class="hero-programme-pilule">'
                            "Séances de la semaine terminées"
                            "</span>"
                        )
                    st.markdown(
                        '<div class="hero-programme-bandeau">'
                        '<span class="hero-programme-titre">À l\'affiche cette semaine</span>'
                        f'<span class="hero-programme-seances">{pilules_html}</span>'
                        f'<a class="hero-programme-lien" href="{url_prog}" target="_self">'
                        "<span>Voir le programme →</span>"
                        "</a>"
                        "</div>",
                        unsafe_allow_html=True,
                    )


def obtenir_films_categorie(sous_ensemble, id_exclu=None, limite=20):
    """Retourne jusqu'à `limite` films avec affiche triés par votes, sans le film à l'affiche."""
    avec_affiche = sous_ensemble["affiche"].notna() & (
        sous_ensemble["affiche"].astype(str).str.strip() != ""
    )
    filtre = avec_affiche
    if id_exclu is not None:
        filtre = filtre & (sous_ensemble["id_imdb"].astype(str) != str(id_exclu))

    return (
        sous_ensemble[filtre]
        .sort_values(by="nb_votes_imdb", ascending=False)
        .head(limite)
    )


def construire_carte_film_html(
    film,
    mode_reco=False,
    film_contexte=None,
    page_contexte=None,
    lazy_image=False,
    mention_seance=None,
):
    """Construit le HTML d'une carte de film (accueil, Ma liste et recommandations)."""
    classe_carte = "carte-accueil carte-reco" if mode_reco else "carte-accueil"
    lien = html.escape(lien_interne(film=film["id_imdb"]), quote=True)
    bouton_coeur = creer_bouton_coeur(
        film["id_imdb"],
        film_contexte=film_contexte,
        page_contexte=page_contexte,
    )
    affiche_valide = pd.notna(film["affiche"]) and str(film["affiche"]).strip() != ""
    if affiche_valide:
        url_image = html.escape(f"{URL_BASE_AFFICHE}{film['affiche']}")
        attribut_lazy = ' loading="lazy"' if lazy_image else ""
        poster_html = f'<img src="{url_image}" alt="Affiche du film"{attribut_lazy}>'
    else:
        poster_html = creer_affiche_maison(film["titre"], film["annee"])

    titre_html = html.escape(str(film["titre"]))
    etoiles = formater_etoiles(film["note_imdb"])
    realisateur = limiter_noms(film.get("realisateur"), limite=1)
    resume_texte, _ = obtenir_resume(film)
    badge_ba_html = creer_badge_bande_annonce(film.get("youtube_id"))

    lignes_carte = [
        f'<div class="{classe_carte}">',
        '<div class="affiche-enveloppe">',
        f'<a class="carte-accueil-affiche" href="{lien}" target="_self">'
        f"{poster_html}"
        "</a>",
        badge_ba_html,
        bouton_coeur,
        "</div>",
        '<div class="carte-accueil-infos">',
        f'<a class="carte-accueil-titre" href="{lien}" target="_self">'
        f"<span>{titre_html}</span>"
        "</a>",
    ]
    if page_contexte == "ma-liste":
        lignes_carte.append('<div class="carte-retiree-mention">Retiré de votre liste</div>')

    if mode_reco:
        annee_texte = f"{int(film['annee'])} · " if pd.notna(film["annee"]) else ""
        lignes_carte.append(
            f'<div class="carte-accueil-note">{html.escape(annee_texte)}{etoiles} <strong>{film["note_imdb"]}</strong></div>'
        )
        if realisateur:
            lignes_carte.append(
                f'<div class="carte-accueil-real">de {html.escape(realisateur)}</div>'
            )
        acteurs = limiter_noms(film.get("acteurs"), limite=2)
        if acteurs:
            lignes_carte.append(
                f'<div class="carte-accueil-real">avec {html.escape(acteurs)}</div>'
            )
    else:
        duree_formatee = formater_duree(film["duree_min"])
        if pd.notna(film["annee"]):
            meta_duree = f"{int(film['annee'])} · {duree_formatee}"
        else:
            meta_duree = duree_formatee
        lignes_carte.extend(
            [
                f'<div class="carte-accueil-meta">{html.escape(meta_duree)}</div>',
                f'<div class="carte-accueil-note">{etoiles} <strong>{film["note_imdb"]}</strong></div>',
            ]
        )
        pastilles = generer_pastilles_html(film["genres"])
        if pastilles:
            lignes_carte.append(f'<div class="carte-accueil-genres">{pastilles}</div>')
        if realisateur:
            lignes_carte.append(
                f'<div class="carte-accueil-real">de {html.escape(realisateur)}</div>'
            )

    if mention_seance:
        lignes_carte.append(
            f'<div class="carte-accueil-seance">{html.escape(mention_seance)}</div>'
        )

    lignes_carte.extend(
        [
            f'<div class="carte-accueil-resume">{html.escape(resume_texte)}</div>',
            "</div>",
            "</div>",
        ]
    )
    return "\n".join(lignes_carte)


def construire_carte_programme_html(
    film,
    prog_info,
    seances,
    jour_iso,
    est_aujourdhui=False,
    est_jour_passe=False,
    now_min=0,
    index_carte=0,
    est_temps_fort=False,
    prochaine_seance_txt=None,
):
    """Construit une carte film du Programme (avec <span> uniquement dans les <a>)."""
    fid = prog_info["id_imdb"]
    lien_film = html.escape(lien_interne(film=fid), quote=True)
    bouton_coeur = creer_bouton_coeur(fid, page_contexte="programme")
    badge_ba_html = creer_badge_bande_annonce(film.get("youtube_id"))

    affiche_valide = pd.notna(film.get("affiche")) and str(film.get("affiche")).strip() != ""
    if affiche_valide:
        url_image = html.escape(f"{URL_BASE_AFFICHE}{film['affiche']}")
        poster_html = f'<img src="{url_image}" alt="Affiche du film">'
    else:
        poster_html = creer_affiche_maison(film.get("titre"), film.get("annee"))

    titre_html = html.escape("" if pd.isna(film.get("titre")) else str(film.get("titre")))
    annee_txt = str(int(film["annee"])) if pd.notna(film.get("annee")) else ""
    duree_txt = (
        formater_duree(film["duree_min"])
        if pd.notna(film.get("duree_min"))
        else f"{prog_info['duree_seance']} min"
    )
    realisateur = limiter_noms(film.get("realisateur"), limite=1)
    real_morceau = f"de {realisateur}" if realisateur else ""
    meta_txt = " · ".join(m for m in (annee_txt, duree_txt, real_morceau) if m)

    pastilles_genres = generer_pastilles_html(film.get("genres"), limite=2)
    genres_html = (
        f'<div class="programme-carte-genres">{pastilles_genres}</div>'
        if pastilles_genres
        else ""
    )
    resume_texte, _ = obtenir_resume(film)
    resume_html = (
        f'<div class="programme-carte-resume">{html.escape(resume_texte)}</div>'
        if resume_texte
        else ""
    )

    etiquette_txt = f'{prog_info["etiquette"]} ★' if est_temps_fort else prog_info["etiquette"]
    classe_carte = (
        "programme-carte programme-temps-fort"
        if est_temps_fort
        else "programme-carte"
    )

    pilules = []
    toutes_passees = True
    for seance in seances:
        est_passee = est_jour_passe or (est_aujourdhui and seance["heure_min"] <= now_min)
        if not est_passee:
            toutes_passees = False
        classe_seance = (
            "programme-seance-pilule est-passee"
            if est_passee
            else "programme-seance-pilule"
        )
        version_seance = seance["version"]
        classe_version = (
            "programme-seance-version est-vf"
            if version_seance == "VF"
            else "programme-seance-version est-vostfr"
        )
        pilules.append(
            f'<span class="{classe_seance}" data-jour="{html.escape(jour_iso, quote=True)}" '
            f'data-heure-min="{seance["heure_min"]}">'
            f'<span class="programme-seance-heure">{html.escape(seance["heure"])}</span>'
            '<span class="programme-billet-meta">'
            f'<span class="{classe_version}">{html.escape(version_seance)}</span>'
            f'<span class="programme-seance-salle">Salle {seance["salle"]}</span>'
            "</span>"
            "</span>"
        )

    prochaine_html = ""
    if prochaine_seance_txt:
        attr_prochaine = "" if toutes_passees else " hidden"
        prochaine_html = (
            f'<div class="programme-prochaine-seance"{attr_prochaine}>'
            f"{html.escape(prochaine_seance_txt)}"
            "</div>"
        )

    return (
        f'<div class="{classe_carte}" style="--carte-index: {int(index_carte)};">'
        '<div class="programme-carte-affiche-wrap">'
        f'<a class="programme-carte-affiche" href="{lien_film}" target="_self">'
        f"{poster_html}"
        "</a>"
        f"{badge_ba_html}"
        f"{bouton_coeur}"
        "</div>"
        '<div class="programme-carte-infos">'
        f'<span class="programme-etiquette">{html.escape(etiquette_txt)}</span>'
        f'<a class="programme-carte-titre" href="{lien_film}" target="_self">'
        f"<span>{titre_html}</span>"
        "</a>"
        f'<div class="programme-carte-meta">{html.escape(meta_txt)}</div>'
        f"{genres_html}"
        f"{resume_html}"
        '<div class="programme-carte-bas">'
        f'<div class="programme-carte-seances">{"".join(pilules)}</div>'
        f"{prochaine_html}"
        "</div>"
        "</div>"
        "</div>"
    )


def afficher_grille_films(films, mode_reco=False, film_contexte=None, page_contexte=None):
    """Affiche une ligne de cartes horizontales (4 sur l'accueil, 5 pour les recommandations)."""
    if films.empty:
        return

    nb_colonnes = 5 if mode_reco else 4
    colonnes = st.columns(nb_colonnes)

    for col, (_, film) in zip(colonnes, films.iterrows()):
        with col:
            carte_html = construire_carte_film_html(
                film,
                mode_reco=mode_reco,
                film_contexte=film_contexte,
                page_contexte=page_contexte,
            )
            st.markdown(carte_html, unsafe_allow_html=True)


def injecter_sons(sons_actifs):
    """Injecte la chaîne audio Web Audio API et les sons discrets au survol et au clic."""
    etat_js = "true" if sons_actifs else "false"
    components.html(
        f"""
        <script>
        (function () {{
            const parentWin = window.parent;
            if (!parentWin) return;

            // Met à jour l'état activé/coupé à chaque rendu Streamlit
            parentWin.__zesteSonsActifs = {etat_js};

            // Nettoie d'éventuels anciens écouteurs lors d'un rechargement à chaud Streamlit
            if (parentWin.__zesteAudioNettoyage) {{
                parentWin.__zesteAudioNettoyage();
            }}

            const doc = parentWin.document;
            const AudioCtx = parentWin.AudioContext || parentWin.webkitAudioContext;
            if (!AudioCtx) return;

            let dernierSurvolMs = 0;
            let dernierElementSurvol = null;

            const SELECTEUR_SURVOL = [
                "a.bouton-coeur",
                "a.nav-programme",
                "a.nav-catalogue",
                "a.nav-ma-liste",
                ".carte-accueil",
                ".carte-catalogue",
                ".programme-carte",
                "a.hero-poster",
                "a.lien-affiche"
            ].join(", ");

            const SELECTEUR_CLIC = [
                "a.bouton-coeur",
                "a.nav-programme",
                "a.nav-catalogue",
                "a.nav-ma-liste",
                "a.cat-lien",
                "a.nav-page-lien",
                "a.catalogue-reinit",
                "a.hero-programme-lien",
                ".carte-accueil",
                "a.carte-accueil-affiche",
                "a.carte-accueil-titre",
                "a.carte-catalogue-lien",
                "a.programme-carte-affiche",
                "a.programme-carte-titre",
                "a.lien-affiche",
                "a.hero-poster",
                "a.hero-bouton",
                "a.nav-logo",
                "button"
            ].join(", ");

            const SELECTEUR_SWISH = [
                '[data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat)',
                '[data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page)',
                ".programme-jour-onglet"
            ].join(", ");

            const SELECTEUR_SURPRISE = '[data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard)';

            // Initialise (une seule fois par onglet) ou réactive la chaîne commune :
            // gain général (0.6) -> compresseur dynamique -> sortie
            function obtenirChaineAudio() {{
                if (!parentWin.__zesteContexteAudio) {{
                    const ctx = new AudioCtx();

                    const gainGeneral = ctx.createGain();
                    gainGeneral.gain.value = 0.6;

                    const compresseur = ctx.createDynamicsCompressor();
                    compresseur.threshold.value = -18;
                    compresseur.ratio.value = 4;
                    compresseur.knee.value = 12;
                    compresseur.attack.value = 0.003;
                    compresseur.release.value = 0.15;

                    gainGeneral.connect(compresseur);
                    compresseur.connect(ctx.destination);
                    parentWin.__zesteContexteAudio = ctx;
                    parentWin.__zesteEntreeAudio = gainGeneral;
                }}
                if (parentWin.__zesteContexteAudio.state === "suspended") {{
                    parentWin.__zesteContexteAudio.resume().catch(function () {{}});
                }}
                return {{ ctx: parentWin.__zesteContexteAudio, sortie: parentWin.__zesteEntreeAudio }};
            }}
            parentWin.__zesteObtenirChaineAudio = obtenirChaineAudio;

            // Génère un tampon de bruit blanc mono de durée choisie (en secondes)
            function creerSourceBruit(ctx, dureeSecondes) {{
                const nbEchantillons = Math.max(1, Math.floor(ctx.sampleRate * dureeSecondes));
                const tampon = ctx.createBuffer(1, nbEchantillons, ctx.sampleRate);
                const canal = tampon.getChannelData(0);
                for (let i = 0; i < nbEchantillons; i++) {{
                    canal[i] = Math.random() * 2 - 1;
                }}
                const source = ctx.createBufferSource();
                source.buffer = tampon;
                return source;
            }}

            // « Tic » : évoque un léger effleurement mat et discret sur une jaquette.
            // Construit avec un bruit blanc très court (18 ms) filtré passe-bande autour de 2 000 Hz,
            // attaque immédiate et extinction exponentielle rapide.
            function jouerTic(frequence, decalage, volume, verifierActif) {{
                if (!parentWin.__zesteSonsActifs) return;
                const chaine = obtenirChaineAudio();
                const ctx = chaine.ctx;
                if (verifierActif && ctx.state !== "running") return;

                const debut = ctx.currentTime + decalage;
                const source = creerSourceBruit(ctx, 0.018);

                const filtre = ctx.createBiquadFilter();
                filtre.type = "bandpass";
                filtre.frequency.setValueAtTime(frequence, debut);
                filtre.Q.setValueAtTime(1.1, debut);

                const gain = ctx.createGain();
                gain.gain.setValueAtTime(volume, debut);
                gain.gain.exponentialRampToValueAtTime(0.0001, debut + 0.018);

                source.connect(filtre);
                filtre.connect(gain);
                gain.connect(chaine.sortie);
                source.start(debut);
                source.stop(debut + 0.018);
            }}

            // « Toc » : évoque un clic grave, mat et boisé de télécommande cinéma.
            // Construit en mélangeant un bruit blanc filtré bas (850 Hz, 30 ms)
            // avec une courte sinusoïde grave (125 Hz -> 68 Hz sur 45 ms) pour donner du poids.
            function jouerToc() {{
                if (!parentWin.__zesteSonsActifs) return;
                const chaine = obtenirChaineAudio();
                const ctx = chaine.ctx;
                const debut = ctx.currentTime;

                const bruit = creerSourceBruit(ctx, 0.03);
                const filtre = ctx.createBiquadFilter();
                filtre.type = "bandpass";
                filtre.frequency.setValueAtTime(850, debut);
                filtre.Q.setValueAtTime(1.2, debut);

                const gainBruit = ctx.createGain();
                gainBruit.gain.setValueAtTime(0.34, debut);
                gainBruit.gain.exponentialRampToValueAtTime(0.0001, debut + 0.028);

                bruit.connect(filtre);
                filtre.connect(gainBruit);
                gainBruit.connect(chaine.sortie);
                bruit.start(debut);
                bruit.stop(debut + 0.03);

                const osc = ctx.createOscillator();
                osc.type = "sine";
                osc.frequency.setValueAtTime(125, debut);
                osc.frequency.exponentialRampToValueAtTime(68, debut + 0.045);

                const gainCorps = ctx.createGain();
                gainCorps.gain.setValueAtTime(0.45, debut);
                gainCorps.gain.exponentialRampToValueAtTime(0.0001, debut + 0.045);

                osc.connect(gainCorps);
                gainCorps.connect(chaine.sortie);
                osc.start(debut);
                osc.stop(debut + 0.048);
            }}

            // « Tap » amorti de navigation : remplace tout effet sifflant pour catégories et flèches ‹ ›.
            // Construit avec un bruit blanc feutré autour de 650 Hz (35 ms) et une onde douce
            // très brève (105 Hz -> 75 Hz) pour marquer sobrement le changement d'onglet ou de page.
            function jouerTapNavigation() {{
                if (!parentWin.__zesteSonsActifs) return;
                const chaine = obtenirChaineAudio();
                const ctx = chaine.ctx;
                const debut = ctx.currentTime;

                const bruit = creerSourceBruit(ctx, 0.035);
                const filtre = ctx.createBiquadFilter();
                filtre.type = "bandpass";
                filtre.frequency.setValueAtTime(650, debut);
                filtre.Q.setValueAtTime(1.0, debut);

                const gainBruit = ctx.createGain();
                gainBruit.gain.setValueAtTime(0.28, debut);
                gainBruit.gain.exponentialRampToValueAtTime(0.0001, debut + 0.035);

                bruit.connect(filtre);
                filtre.connect(gainBruit);
                gainBruit.connect(chaine.sortie);
                bruit.start(debut);
                bruit.stop(debut + 0.036);

                const osc = ctx.createOscillator();
                osc.type = "sine";
                osc.frequency.setValueAtTime(105, debut);
                osc.frequency.exponentialRampToValueAtTime(75, debut + 0.035);

                const gainCorps = ctx.createGain();
                gainCorps.gain.setValueAtTime(0.26, debut);
                gainCorps.gain.exponentialRampToValueAtTime(0.0001, debut + 0.035);

                osc.connect(gainCorps);
                gainCorps.connect(chaine.sortie);
                osc.start(debut);
                osc.stop(debut + 0.038);
            }}

            // Triple « tic » feutré : évoque un tirage discret pour « Un zeste de hasard ».
            // Construit avec trois « tic » médiums espacés de 60 ms.
            function jouerTroisTic() {{
                jouerTic(1100, 0.0, 0.24, false);
                jouerTic(1400, 0.06, 0.27, false);
                jouerTic(1750, 0.12, 0.3, false);
            }}

            // Survol d'une affiche ou carte : au plus un « tic » toutes les 150 ms, sans répétition sur la même carte
            function surSurvol(e) {{
                if (doc.querySelector(".lecteur-ba-calque:not([hidden])")) return;
                const cible = e.target && e.target.closest ? e.target.closest(SELECTEUR_SURVOL) : null;
                if (!cible) {{
                    dernierElementSurvol = null;
                    return;
                }}
                if (cible !== dernierElementSurvol) {{
                    dernierElementSurvol = cible;
                    const maintenant = performance.now();
                    if (maintenant - dernierSurvolMs < 150) return;
                    dernierSurvolMs = maintenant;
                    jouerTic(2000, 0, 0.2, true);
                }}
            }}

            function surSortie(e) {{
                if (dernierElementSurvol && (!e.relatedTarget || !dernierElementSurvol.contains(e.relatedTarget))) {{
                    dernierElementSurvol = null;
                }}
            }}

            // Clic sans limite de 150 ms : distingue catégories/flèches, Un zeste de hasard et clics standard
            function surClic(e) {{
                if (doc.querySelector(".lecteur-ba-calque:not([hidden])")) return;
                const cible = e.target && e.target.closest ? e.target.closest(SELECTEUR_CLIC) : null;
                if (!cible) return;
                if (
                    cible.matches
                    && (cible.matches("button:disabled") || cible.classList.contains("desactive"))
                ) return;

                if (cible.closest(SELECTEUR_SWISH)) {{
                    jouerTapNavigation();
                }} else if (cible.closest(SELECTEUR_SURPRISE)) {{
                    jouerTroisTic();
                }} else {{
                    jouerToc();
                }}
            }}

            doc.addEventListener("mouseover", surSurvol, true);
            doc.addEventListener("mouseout", surSortie, true);
            doc.addEventListener("click", surClic, true);

            parentWin.__zesteAudioNettoyage = function () {{
                doc.removeEventListener("mouseover", surSurvol, true);
                doc.removeEventListener("mouseout", surSortie, true);
                doc.removeEventListener("click", surClic, true);
            }};
        }})();
        </script>
        """,
        height=0,
    )


def injecter_gestion_favoris():
    """Gère les clics sur les cœurs et synchronise l'état URL/DOM sans rechargement."""
    script_html = """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;

            const MAX_FAVORIS = __MAX_FAVORIS__;
            const SVG_COEUR_PLEIN = __SVG_COEUR_PLEIN__;
            const SVG_COEUR_VIDE = __SVG_COEUR_VIDE__;
            const CATEGORIES_VALIDES = __CATEGORIES_VALIDES__;
            const CATEGORIE_DEFAUT = __CATEGORIE_DEFAUT__;
            const MODE_NOEL_DISPONIBLE = __MODE_NOEL_DISPONIBLE__;

            function lireModeNoelActif() {
                if (!MODE_NOEL_DISPONIBLE) return false;
                try {
                    return parentWin.localStorage.getItem("zeste_mode_noel") === "1";
                } catch (err) {
                    return false;
                }
            }

            function categorieParDefautActive() {
                return lireModeNoelActif() ? "noel" : CATEGORIE_DEFAUT;
            }

            function lireFavorisDepuisSearch(searchStr) {
                const params = new URLSearchParams(searchStr || "");
                const brut = params.get("favoris") || "";
                const vus = new Set();
                const liste = [];
                for (const morceau of brut.split(",")) {
                    const id = morceau.trim();
                    if (id && !vus.has(id)) {
                        vus.add(id);
                        liste.push(id);
                        if (liste.length >= MAX_FAVORIS) break;
                    }
                }
                return liste;
            }

            function lireEtatDepuisUrl(searchStr) {
                const params = new URLSearchParams(searchStr || parentWin.location.search || "");
                const catBrute = (params.get("categorie") || "").trim();
                const catAutorisee =
                    CATEGORIES_VALIDES.includes(catBrute) &&
                    (catBrute !== "noel" || lireModeNoelActif());
                const categorie = catAutorisee ? catBrute : categorieParDefautActive();
                const pageNum = parseInt(params.get("page_cat") || "1", 10);
                const page_cat = Number.isFinite(pageNum) && pageNum >= 1 ? pageNum : 1;
                return {
                    favoris: lireFavorisDepuisSearch(params.toString()),
                    categorie: categorie,
                    page_cat: page_cat,
                };
            }

            function construireSearchAvecEtat(searchStr, favoris, categorie, pageCat) {
                const params = new URLSearchParams(searchStr || "");
                const catDefaut = categorieParDefautActive();
                if (favoris.length > 0) {
                    params.set("favoris", favoris.join(","));
                } else {
                    params.delete("favoris");
                }
                if (categorie && categorie !== catDefaut) {
                    params.set("categorie", categorie);
                } else {
                    params.delete("categorie");
                }
                if (pageCat && pageCat > 1) {
                    params.set("page_cat", String(pageCat));
                } else {
                    params.delete("page_cat");
                }
                const qs = params.toString().replace(/%2C/gi, ",");
                return qs ? "?" + qs : "?";
            }

            function basculerDansListe(favoris, idImdb) {
                if (favoris.includes(idImdb)) {
                    return favoris.filter(function (fid) { return fid !== idImdb; });
                }
                if (favoris.length >= MAX_FAVORIS) {
                    return favoris.slice();
                }
                return favoris.concat([idImdb]);
            }

            function totalPagesPourCategorie(categorie) {
                const groupes = doc.querySelectorAll('.groupe-categorie-page[data-categorie]');
                let total = 0;
                for (const groupe of groupes) {
                    if (groupe.getAttribute("data-categorie") === categorie) {
                        total += 1;
                    }
                }
                return Math.max(1, total);
            }

            function mettreAJourCoeurDom(coeur, estFavori) {
                if (estFavori) {
                    coeur.classList.add("est-favori");
                    coeur.title = "Retirer de ma liste";
                    coeur.setAttribute("aria-label", "Retirer de ma liste");
                } else {
                    coeur.classList.remove("est-favori");
                    coeur.title = "Ajouter à ma liste";
                    coeur.setAttribute("aria-label", "Ajouter à ma liste");
                }
                const conteneurSpan = coeur.querySelector("span");
                if (conteneurSpan) {
                    conteneurSpan.innerHTML = estFavori ? SVG_COEUR_PLEIN : SVG_COEUR_VIDE;
                }
            }

            function mettreAJourCompteurNav(nbFavoris) {
                const lienListe = doc.querySelector("a.nav-ma-liste");
                if (lienListe) {
                    const spanTexte = lienListe.querySelector("span");
                    if (spanTexte) {
                        spanTexte.textContent = "Ma liste (" + nbFavoris + ")";
                    }
                    const svgActuel = lienListe.querySelector("svg");
                    if (svgActuel) {
                        const gabarit = doc.createElement("div");
                        gabarit.innerHTML = nbFavoris > 0 ? SVG_COEUR_PLEIN : SVG_COEUR_VIDE;
                        const nouveauSvg = gabarit.firstElementChild;
                        if (nouveauSvg) {
                            svgActuel.replaceWith(nouveauSvg);
                        }
                    }
                }
                const compteurPage = doc.querySelector(".ma-liste-compteur");
                if (compteurPage) {
                    compteurPage.textContent =
                        nbFavoris <= 1
                            ? nbFavoris + " film"
                            : nbFavoris + " films";
                }
            }

            function mettreAJourBoutonFleche(lien, estDesactive) {
                if (!lien) return;
                if (estDesactive) {
                    lien.classList.add("desactive");
                    lien.setAttribute("aria-disabled", "true");
                    lien.setAttribute("tabindex", "-1");
                } else {
                    lien.classList.remove("desactive");
                    lien.removeAttribute("aria-disabled");
                    lien.removeAttribute("tabindex");
                }
            }

            function appliquerVueCategoriesDom(etat) {
                const conteneur = doc.querySelector(".accueil-categories-conteneur");
                if (!conteneur) return;

                const totalPages = totalPagesPourCategorie(etat.categorie);
                const pageBornee = Math.min(Math.max(1, etat.page_cat || 1), totalPages);
                etat.page_cat = pageBornee;

                const groupes = conteneur.querySelectorAll(".groupe-categorie-page[data-categorie]");
                for (const groupe of groupes) {
                    const correspond =
                        groupe.getAttribute("data-categorie") === etat.categorie &&
                        Number(groupe.getAttribute("data-page")) === pageBornee;
                    groupe.hidden = !correspond;
                }

                const liensCat = doc.querySelectorAll("a.cat-lien[data-categorie]");
                for (const lienCat of liensCat) {
                    const actif = lienCat.getAttribute("data-categorie") === etat.categorie;
                    lienCat.classList.toggle("actif", actif);
                }

                const indicateur = doc.querySelector(".indicateur-page");
                if (indicateur) {
                    indicateur.textContent = pageBornee + " / " + totalPages;
                }

                mettreAJourBoutonFleche(
                    doc.querySelector('a.nav-page-lien[data-nav-page="prec"]'),
                    pageBornee <= 1
                );
                mettreAJourBoutonFleche(
                    doc.querySelector('a.nav-page-lien[data-nav-page="suiv"]'),
                    pageBornee >= totalPages
                );
            }

            function appliquerEtatAuxLiensInternes(etat) {
                const origine = parentWin.location.origin;
                const chemin = parentWin.location.pathname;
                const totalPages = doc.querySelector(".accueil-categories-conteneur")
                    ? totalPagesPourCategorie(etat.categorie)
                    : Math.max(1, etat.page_cat || 1);

                const liens = doc.querySelectorAll('a[target="_self"][href]');
                for (const lien of liens) {
                    let urlLien;
                    try {
                        urlLien = new URL(lien.getAttribute("href"), parentWin.location.href);
                    } catch (err) {
                        continue;
                    }
                    if (urlLien.origin !== origine || urlLien.pathname !== chemin) continue;

                    let favCible = etat.favoris;
                    let catCible = etat.categorie;
                    let pageCible = etat.page_cat;

                    if (lien.classList.contains("cat-lien") && lien.hasAttribute("data-categorie")) {
                        catCible = lien.getAttribute("data-categorie");
                        pageCible = 1;
                    } else if (
                        lien.classList.contains("nav-page-lien") &&
                        lien.hasAttribute("data-nav-page")
                    ) {
                        const direction = lien.getAttribute("data-nav-page");
                        pageCible =
                            direction === "prec"
                                ? Math.max(1, etat.page_cat - 1)
                                : Math.min(totalPages, etat.page_cat + 1);
                    } else if (
                        lien.classList.contains("bouton-coeur") &&
                        lien.hasAttribute("data-id-imdb")
                    ) {
                        favCible = basculerDansListe(
                            etat.favoris,
                            lien.getAttribute("data-id-imdb")
                        );
                    } else if (lien.classList.contains("nav-logo")) {
                        catCible = categorieParDefautActive();
                        pageCible = 1;
                    }

                    const nouveauSearch = construireSearchAvecEtat(
                        urlLien.search,
                        favCible,
                        catCible,
                        pageCible
                    );
                    lien.setAttribute("href", nouveauSearch === "?" ? "?" : nouveauSearch);
                }
            }

            function appliquerEtatAuDom(etat) {
                if (!etat) return;
                if (etat.categorie === "noel" && !lireModeNoelActif()) {
                    etat.categorie = CATEGORIE_DEFAUT;
                    etat.page_cat = 1;
                }
                appliquerVueCategoriesDom(etat);

                const nouveauSearch = construireSearchAvecEtat(
                    parentWin.location.search,
                    etat.favoris,
                    etat.categorie,
                    etat.page_cat
                );
                const searchActuel = parentWin.location.search || "?";
                if (nouveauSearch !== searchActuel) {
                    const nouvelleUrl =
                        parentWin.location.pathname +
                        (nouveauSearch === "?" ? "" : nouveauSearch) +
                        parentWin.location.hash;
                    parentWin.history.replaceState(null, "", nouvelleUrl);
                }

                const paramsCourants = new URLSearchParams(parentWin.location.search);
                const surMaListe = paramsCourants.get("page") === "ma-liste";
                const ensembleFavoris = new Set(etat.favoris);

                const tousLesCoeurs = doc.querySelectorAll("a.bouton-coeur[data-id-imdb]");
                for (const item of tousLesCoeurs) {
                    const idImdb = item.getAttribute("data-id-imdb");
                    const estFavori = ensembleFavoris.has(idImdb);
                    mettreAJourCoeurDom(item, estFavori);
                    if (surMaListe) {
                        const carte = item.closest(
                            ".carte-accueil, .grille-ma-liste-favoris > .carte-catalogue"
                        );
                        if (carte) {
                            carte.classList.toggle("carte-retiree", !estFavori);
                        }
                    }
                }
                mettreAJourCompteurNav(etat.favoris.length);
                appliquerEtatAuxLiensInternes(etat);
            }

            if (!parentWin.__zesteEtatNavigation) {
                parentWin.__zesteEtatNavigation = lireEtatDepuisUrl();
            }
            parentWin.__zesteSyncNavigation = {
                lireEtatDepuisUrl: lireEtatDepuisUrl,
                appliquerEtatAuDom: appliquerEtatAuDom,
                totalPagesPourCategorie: totalPagesPourCategorie,
                categorieParDefautActive: categorieParDefautActive,
            };

            function surPopstate() {
                if (parentWin.__zesteTimerSync) {
                    parentWin.clearTimeout(parentWin.__zesteTimerSync);
                }
                parentWin.__zesteEtatNavigation = lireEtatDepuisUrl();
                appliquerEtatAuDom(parentWin.__zesteEtatNavigation);
            }

            function surClicCoeur(e) {
                const coeur = e.target && e.target.closest ? e.target.closest("a.bouton-coeur") : null;
                if (!coeur) return;
                const idImdb = coeur.getAttribute("data-id-imdb");
                if (!idImdb) return;

                e.preventDefault();

                const etat = parentWin.__zesteEtatNavigation || lireEtatDepuisUrl();
                etat.favoris = basculerDansListe(etat.favoris, idImdb);
                parentWin.__zesteEtatNavigation = etat;
                appliquerEtatAuDom(etat);
            }

            if (parentWin.__zesteFavorisNettoyage) {
                parentWin.__zesteFavorisNettoyage();
            }

            const zonePrincipale =
                doc.querySelector('[data-testid="stMainBlockContainer"]') ||
                doc.querySelector('[data-testid="stMain"]');
            let observerDom = null;
            let timerSyncDom = null;
            let enCoursDeSyncDom = false;

            function executerSyncSecurisee() {
                if (enCoursDeSyncDom) return;
                enCoursDeSyncDom = true;
                if (observerDom) observerDom.disconnect();
                try {
                    if (MODE_NOEL_DISPONIBLE) {
                        doc.documentElement.classList.toggle("zeste-noel-actif", lireModeNoelActif());
                    }
                    const etatCourant = parentWin.__zesteEtatNavigation || lireEtatDepuisUrl();
                    appliquerEtatAuDom(etatCourant);
                    doc.documentElement.classList.add("zeste-categories-pretes");
                } finally {
                    enCoursDeSyncDom = false;
                    if (observerDom && zonePrincipale && zonePrincipale.isConnected) {
                        observerDom.observe(zonePrincipale, { childList: true, subtree: true });
                    }
                }
            }

            function planifierSyncDom() {
                if (enCoursDeSyncDom || timerSyncDom) return;
                timerSyncDom = parentWin.setTimeout(function () {
                    timerSyncDom = null;
                    executerSyncSecurisee();
                }, 150);
            }

            if (zonePrincipale && typeof MutationObserver !== "undefined") {
                observerDom = new MutationObserver(planifierSyncDom);
                observerDom.observe(zonePrincipale, { childList: true, subtree: true });
            }

            doc.addEventListener("click", surClicCoeur, false);
            parentWin.addEventListener("popstate", surPopstate);
            parentWin.__zesteFavorisNettoyage = function () {
                if (timerSyncDom) {
                    parentWin.clearTimeout(timerSyncDom);
                    timerSyncDom = null;
                }
                if (observerDom) observerDom.disconnect();
                doc.removeEventListener("click", surClicCoeur, false);
                parentWin.removeEventListener("popstate", surPopstate);
            };

            executerSyncSecurisee();
        })();
        </script>
    """
    script_html = (
        script_html.replace("__MAX_FAVORIS__", str(MAX_FAVORIS))
        .replace("__SVG_COEUR_PLEIN__", json.dumps(SVG_COEUR_PLEIN))
        .replace("__SVG_COEUR_VIDE__", json.dumps(SVG_COEUR_VIDE))
        .replace("__CATEGORIES_VALIDES__", json.dumps(sorted(CATEGORIES_ACCUEIL_VALIDES)))
        .replace("__CATEGORIE_DEFAUT__", json.dumps(CATEGORIE_ACCUEIL_DEFAUT))
        .replace("__MODE_NOEL_DISPONIBLE__", "true" if MODE_NOEL_DISPONIBLE else "false")
    )
    components.html(script_html, height=0)


def injecter_navigation_categories():
    """Gère le changement de catégorie et de page d'accueil sans recharger ni perdre l'état."""
    script_html = """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;
            const CATEGORIE_DEFAUT = __CATEGORIE_DEFAUT__;

            function surClicNavigation(e) {
                const lienCat =
                    e.target && e.target.closest
                        ? e.target.closest("a.cat-lien[data-categorie]")
                        : null;
                const lienPage =
                    e.target && e.target.closest
                        ? e.target.closest("a.nav-page-lien[data-nav-page]")
                        : null;
                const cible = lienCat || lienPage;
                if (!cible) return;
                if (
                    cible.classList.contains("desactive") ||
                    cible.getAttribute("aria-disabled") === "true"
                ) {
                    e.preventDefault();
                    return;
                }

                const sync = parentWin.__zesteSyncNavigation;
                if (!sync) return;

                e.preventDefault();

                const etat = parentWin.__zesteEtatNavigation || sync.lireEtatDepuisUrl();
                if (lienCat) {
                    const defautActif =
                        sync.categorieParDefautActive
                            ? sync.categorieParDefautActive()
                            : CATEGORIE_DEFAUT;
                    etat.categorie = lienCat.getAttribute("data-categorie") || defautActif;
                    etat.page_cat = 1;
                } else {
                    const direction = lienPage.getAttribute("data-nav-page");
                    const total = sync.totalPagesPourCategorie(etat.categorie);
                    const delta = direction === "prec" ? -1 : 1;
                    etat.page_cat = Math.min(Math.max(1, (etat.page_cat || 1) + delta), total);
                }
                parentWin.__zesteEtatNavigation = etat;
                sync.appliquerEtatAuDom(etat);
            }

            function synchroniserApresRerun() {
                const sync = parentWin.__zesteSyncNavigation;
                if (!sync || !parentWin.__zesteEtatNavigation) return;
                sync.appliquerEtatAuDom(parentWin.__zesteEtatNavigation);
            }

            if (parentWin.__zesteCategoriesNettoyage) {
                parentWin.__zesteCategoriesNettoyage();
            }
            doc.addEventListener("click", surClicNavigation, false);
            parentWin.__zesteCategoriesNettoyage = function () {
                doc.removeEventListener("click", surClicNavigation, false);
            };

            synchroniserApresRerun();
            if (parentWin.__zesteTimerSync) {
                parentWin.clearTimeout(parentWin.__zesteTimerSync);
            }
            parentWin.__zesteTimerSync = parentWin.setTimeout(synchroniserApresRerun, 60);
        })();
        </script>
        """.replace("__CATEGORIE_DEFAUT__", json.dumps(CATEGORIE_ACCUEIL_DEFAUT))
    components.html(script_html, height=0)


def injecter_defilement_catalogue(
    films_restants,
    nb_affiches,
    nb_total,
    scroll_haut=False,
    ignorer_retour=False,
):
    """Gère le défilement continu du Catalogue (?n=), le bouton de secours et le retour depuis une fiche."""
    script_html = """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;

            const RESTANTS = __RESTANTS__;
            const BASE_AFFICHE = __BASE_AFFICHE__;
            const LOT_TAILLE = __LOT_TAILLE__;
            const NB_TOTAL = __NB_TOTAL__;
            const SVG_ORANGE = __SVG_ORANGE__;
            const SVG_COEUR_VIDE = __SVG_COEUR_VIDE__;
            const SVG_COEUR_PLEIN = __SVG_COEUR_PLEIN__;
            const BADGE_BA_HTML = __BADGE_BA_HTML__;
            const CATEGORIE_DEFAUT = __CATEGORIE_DEFAUT__;
            const MAX_FAVORIS = __MAX_FAVORIS__;
            const SCROLL_HAUT_PYTHON = __SCROLL_HAUT__;
            const IGNORER_RETOUR_PYTHON = __IGNORER_RETOUR__;

            const CLE_RETOUR = "zeste_catalogue_scroll_retour";
            const CLE_HAUT = "zeste_catalogue_scroll_haut";

            let nbAffiches = __NB_AFFICHES__;
            let curseur = 0;
            let enCoursDeChargement = false;
            let observer = null;

            function echappHtml(val) {
                return String(val == null ? "" : val)
                    .replace(/&/g, "&amp;")
                    .replace(/</g, "&lt;")
                    .replace(/>/g, "&gt;")
                    .replace(/"/g, "&quot;")
                    .replace(/'/g, "&#x27;");
            }

            function formaterNombre(val) {
                return String(val).replace(/\\B(?=(\\d{3})+(?!\\d))/g, " ");
            }

            function lireSignatureCatalogue(searchStr) {
                const p = new URLSearchParams(searchStr || parentWin.location.search || "");
                return [
                    p.get("origine") || "tous",
                    p.get("epoques") || "",
                    p.get("genres") || "",
                    p.get("tri") || "pop",
                    p.get("q") || "",
                    p.get("n") || "",
                ].join("|");
            }

            function lireScrollY() {
                const candidats = [
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.scrollingElement,
                    doc.documentElement,
                ];
                for (const el of candidats) {
                    if (el && el.scrollTop > 0) return el.scrollTop;
                }
                return parentWin.scrollY || 0;
            }

            function appliquerScrollY(y) {
                const cible = Math.max(0, y);
                const mainEl = doc.querySelector('[data-testid="stMain"]');
                const appEl = doc.querySelector('[data-testid="stAppViewContainer"]');
                if (mainEl && mainEl.scrollHeight > mainEl.clientHeight + 4) {
                    mainEl.scrollTop = cible;
                }
                if (appEl && appEl.scrollHeight > appEl.clientHeight + 4) {
                    appEl.scrollTop = cible;
                }
                parentWin.scrollTo(0, cible);
            }

            function peutDefilerVersY(y) {
                const candidats = [
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.scrollingElement,
                    doc.documentElement,
                ];
                for (const el of candidats) {
                    if (el && el.scrollHeight - el.clientHeight >= y - 20) return true;
                }
                return false;
            }

            function lireCategorieParDefaut() {
                const sync = parentWin.__zesteSyncNavigation;
                if (sync && sync.categorieParDefautActive) {
                    return sync.categorieParDefautActive();
                }
                return CATEGORIE_DEFAUT;
            }

            function lireEtatCourant() {
                const sync = parentWin.__zesteSyncNavigation;
                if (parentWin.__zesteEtatNavigation) return parentWin.__zesteEtatNavigation;
                if (sync && sync.lireEtatDepuisUrl) return sync.lireEtatDepuisUrl();
                const params = new URLSearchParams(parentWin.location.search || "");
                const favs = (params.get("favoris") || "")
                    .split(",")
                    .map(function (s) { return s.trim(); })
                    .filter(Boolean)
                    .slice(0, MAX_FAVORIS);
                return {
                    favoris: favs,
                    categorie: params.get("categorie") || lireCategorieParDefaut(),
                    page_cat: parseInt(params.get("page_cat") || "1", 10) || 1,
                };
            }

            function construireLienInterne(filmId, favorisList, etat) {
                const parts = [];
                const catDefaut = lireCategorieParDefaut();
                if (filmId) {
                    parts.push("film=" + encodeURIComponent(filmId));
                }
                if (favorisList && favorisList.length > 0) {
                    parts.push(
                        "favoris=" +
                        favorisList.slice(0, MAX_FAVORIS).map(encodeURIComponent).join(",")
                    );
                }
                if (etat.categorie && etat.categorie !== catDefaut) {
                    parts.push("categorie=" + encodeURIComponent(etat.categorie));
                }
                if (etat.page_cat && etat.page_cat > 1) {
                    parts.push("page_cat=" + String(etat.page_cat));
                }
                return parts.length > 0 ? "?" + parts.join("&") : "?";
            }

            function creerCarteElement(item, etat, ensembleFavoris) {
                const idImdb = item[0];
                const titre = item[1];
                const affiche = item[2];
                const note = item[3];
                const annee = item[4];
                const duree = item[5];
                const genres = item[6] || [];
                const resume = item[7] || "";
                const aBa = item[8] === 1;

                const lienFilm = echappHtml(construireLienInterne(idImdb, etat.favoris, etat));
                const titreHtml = echappHtml(titre);
                const noteHtml = echappHtml(note);

                const posterHtml = affiche
                    ? '<img src="' + echappHtml(BASE_AFFICHE + affiche) +
                      '" alt="Affiche du film" loading="lazy" decoding="async">'
                    : '<span class="affiche-maison">' +
                      '<span class="affiche-maison-marque">' + SVG_ORANGE +
                      '<span>Zeste d&#x27;humour</span></span>' +
                      '<span class="affiche-maison-titre">' + titreHtml + '</span>' +
                      '<span class="affiche-maison-annee">' + echappHtml(annee) + '</span>' +
                      '</span>';

                const badgeBaHtml = aBa ? BADGE_BA_HTML : "";

                const morceauxMeta = [];
                if (annee) morceauxMeta.push(annee);
                if (duree) morceauxMeta.push(duree);
                const prefixeMeta = morceauxMeta.length > 0
                    ? echappHtml(morceauxMeta.join(" · ")) + " · "
                    : "";
                const metaApercuHtml =
                    prefixeMeta + '<span class="carte-catalogue-etoile">★</span> <span>' + noteHtml + '</span>';

                const pastillesHtml = genres
                    .map(function (g) { return '<span class="pastille-genre">' + echappHtml(g) + '</span>'; })
                    .join("");
                const genresHtml = pastillesHtml
                    ? '<span class="carte-catalogue-apercu-genres">' + pastillesHtml + '</span>'
                    : '';

                const estFavori = ensembleFavoris.has(idImdb);
                const nouveauxFavoris = estFavori
                    ? etat.favoris.filter(function (fid) { return fid !== idImdb; })
                    : (etat.favoris.length < MAX_FAVORIS ? etat.favoris.concat([idImdb]) : etat.favoris.slice());
                const urlCoeur = echappHtml(construireLienInterne(null, nouveauxFavoris, etat));
                const infobulle = estFavori ? "Retirer de ma liste" : "Ajouter à ma liste";
                const classeCoeur = estFavori ? "bouton-coeur est-favori" : "bouton-coeur";
                const iconeCoeur = estFavori ? SVG_COEUR_PLEIN : SVG_COEUR_VIDE;

                const carte = doc.createElement("div");
                carte.className = "carte-catalogue";
                carte.innerHTML =
                    '<a class="carte-catalogue-lien" href="' + lienFilm + '" target="_self">' +
                    posterHtml +
                    badgeBaHtml +
                    '<span class="carte-catalogue-voile"></span>' +
                    '<span class="carte-catalogue-voile-apercu" aria-hidden="true"></span>' +
                    '<span class="carte-catalogue-legende">' +
                    '<span class="carte-catalogue-titre">' + titreHtml + '</span>' +
                    '<span class="carte-catalogue-note"><span class="carte-catalogue-etoile">★</span><span>' + noteHtml + '</span></span>' +
                    '</span>' +
                    '<span class="carte-catalogue-apercu" aria-hidden="true">' +
                    '<span class="carte-catalogue-titre">' + titreHtml + '</span>' +
                    '<span class="carte-catalogue-apercu-meta">' + metaApercuHtml + '</span>' +
                    genresHtml +
                    '<span class="carte-catalogue-apercu-resume">' + echappHtml(resume) + '</span>' +
                    '<span class="carte-catalogue-apercu-cta">Voir la fiche →</span>' +
                    '</span>' +
                    '</a>' +
                    '<a class="' + classeCoeur + '" href="' + urlCoeur + '" target="_self" ' +
                    'data-id-imdb="' + echappHtml(idImdb) + '" title="' + infobulle + '" aria-label="' + infobulle + '">' +
                    '<span>' + iconeCoeur + '</span></a>';
                return carte;
            }

            function mettreAJourCompteurDom() {
                const compteur = doc.querySelector(".catalogue-compteur");
                if (!compteur) return;
                if (NB_TOTAL <= 0) {
                    compteur.textContent = "0 film";
                    return;
                }
                const totStr = formaterNombre(NB_TOTAL);
                if (nbAffiches >= NB_TOTAL) {
                    compteur.textContent = NB_TOTAL <= 1 ? totStr + " film" : totStr + " films";
                    return;
                }
                const affStr = formaterNombre(nbAffiches);
                compteur.textContent =
                    nbAffiches <= 1
                        ? affStr + " film affiché sur " + totStr
                        : affStr + " films affichés sur " + totStr;
            }

            function mettreAJourUrlNombre() {
                const params = new URLSearchParams(parentWin.location.search || "");
                if (nbAffiches > LOT_TAILLE) {
                    params.set("n", String(nbAffiches));
                } else {
                    params.delete("n");
                }
                const qs = params.toString().replace(/%2C/gi, ",");
                const nouveauSearch = qs ? "?" + qs : "?";
                const searchActuel = parentWin.location.search || "?";
                if (nouveauSearch !== searchActuel) {
                    const nouvelleUrl =
                        parentWin.location.pathname +
                        (nouveauSearch === "?" ? "" : nouveauSearch) +
                        parentWin.location.hash;
                    parentWin.history.replaceState(null, "", nouvelleUrl);
                }
            }

            function mettreAJourControlesFin() {
                const reste = curseur < RESTANTS.length;
                const blocPlus = doc.querySelector(".catalogue-plus-conteneur");
                if (blocPlus) blocPlus.hidden = !reste;
                const sentinelle = doc.querySelector(".catalogue-sentinelle");
                if (sentinelle) sentinelle.hidden = !reste;
                if (!reste && observer) {
                    observer.disconnect();
                }
            }

            function chargerLotSuivant() {
                if (enCoursDeChargement || curseur >= RESTANTS.length) return;
                const grille = doc.querySelector(".grille-catalogue");
                if (!grille) return;

                enCoursDeChargement = true;
                const debut = curseur;
                const fin = Math.min(curseur + LOT_TAILLE, RESTANTS.length);
                const etat = lireEtatCourant();
                const ensembleFavoris = new Set(etat.favoris);

                const fragment = doc.createDocumentFragment();
                for (let i = debut; i < fin; i++) {
                    fragment.appendChild(creerCarteElement(RESTANTS[i], etat, ensembleFavoris));
                }

                curseur = fin;
                nbAffiches += (fin - debut);
                grille.appendChild(fragment);
                mettreAJourCompteurDom();
                mettreAJourUrlNombre();
                mettreAJourControlesFin();

                parentWin.requestAnimationFrame(function () {
                    enCoursDeChargement = false;
                });
            }

            function demarrerObserver() {
                if (curseur >= RESTANTS.length) return;
                const sentinelle = doc.querySelector(".catalogue-sentinelle");
                if (!sentinelle || typeof IntersectionObserver === "undefined") return;
                if (observer) observer.disconnect();
                observer = new IntersectionObserver(
                    function (entrees) {
                        for (const entree of entrees) {
                            if (entree.isIntersecting) {
                                chargerLotSuivant();
                                break;
                            }
                        }
                    },
                    { root: null, rootMargin: "0px 0px 600px 0px", threshold: 0 }
                );
                observer.observe(sentinelle);
            }

            function obtenirConteneurScroll() {
                const candidats = [
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.scrollingElement,
                    doc.documentElement,
                ];
                for (const el of candidats) {
                    if (el && el.scrollTop > 0) return el;
                }
                for (const el of candidats) {
                    if (el && el.scrollHeight > el.clientHeight + 4) return el;
                }
                return null;
            }

            function obtenirInfoBarreFiltres() {
                const filtresEl = doc.querySelector(".st-key-catalogue_filtres");
                if (!filtresEl || !filtresEl.isConnected) return null;
                const navSticky = doc.querySelector(
                    '[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > :has(.nav-logo)'
                );
                const navbar = doc.querySelector('[data-testid="stHorizontalBlock"]:has(.nav-logo)');
                const stickyRect = navSticky ? navSticky.getBoundingClientRect() : null;
                const navRect = navbar ? navbar.getBoundingClientRect() : null;
                const navBottom = Math.max(
                    stickyRect ? Math.max(0, stickyRect.bottom) : 0,
                    navRect ? Math.max(0, navRect.bottom) : 0
                );
                const stickyH = stickyRect ? Math.max(0, stickyRect.height) : 0;
                const navH = navRect ? Math.max(0, navRect.height) : 0;
                const padTopSticky = navSticky
                    ? (parseFloat(parentWin.getComputedStyle(navSticky).paddingTop) || 0)
                    : 0;
                const filtresRect = filtresEl.getBoundingClientRect();
                const viewportH = parentWin.innerHeight || doc.documentElement.clientHeight || 720;
                const visible = filtresRect.bottom > navBottom + 4 && filtresRect.top < viewportH;
                const margeSousNav = Math.max(stickyH, navH + padTopSticky) + 12;
                return {
                    filtresEl: filtresEl,
                    filtresRect: filtresRect,
                    margeSousNav: margeSousNav,
                    visible: visible,
                };
            }

            function surClicDocument(e) {
                if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
                const cible = e.target && e.target.closest ? e.target : null;
                if (!cible) return;

                const btnPlus = cible.closest(".catalogue-bouton-plus");
                if (btnPlus) {
                    chargerLotSuivant();
                    return;
                }

                const lienReinit = cible.closest("a.catalogue-reinit");
                if (lienReinit) {
                    try {
                        const info = obtenirInfoBarreFiltres();
                        if (info && info.visible) {
                            parentWin.sessionStorage.removeItem(CLE_HAUT);
                            parentWin.sessionStorage.setItem(
                                CLE_RETOUR,
                                JSON.stringify({
                                    sig: lireSignatureCatalogue(lienReinit.search || ""),
                                    y: lireScrollY(),
                                })
                            );
                        } else {
                            parentWin.sessionStorage.setItem(CLE_HAUT, "1");
                            parentWin.sessionStorage.removeItem(CLE_RETOUR);
                        }
                    } catch (err) {}
                    return;
                }

                const lienCarte = cible.closest("a.carte-catalogue-lien");
                if (lienCarte) {
                    try {
                        parentWin.sessionStorage.setItem(
                            CLE_RETOUR,
                            JSON.stringify({ sig: lireSignatureCatalogue(), y: lireScrollY() })
                        );
                    } catch (err) {}
                }
            }

            if (parentWin.__zesteCatalogueDefilementNettoyage) {
                parentWin.__zesteCatalogueDefilementNettoyage();
            }
            doc.addEventListener("click", surClicDocument, false);
            parentWin.__zesteCatalogueDefilementNettoyage = function () {
                if (observer) observer.disconnect();
                doc.removeEventListener("click", surClicDocument, false);
            };

            let doitScrollHaut = SCROLL_HAUT_PYTHON;
            try {
                if (parentWin.sessionStorage.getItem(CLE_HAUT) === "1") {
                    doitScrollHaut = true;
                    parentWin.sessionStorage.removeItem(CLE_HAUT);
                }
            } catch (err) {}

            const mediaReduit = parentWin.matchMedia("(prefers-reduced-motion: reduce)");

            if (doitScrollHaut) {
                try {
                    parentWin.sessionStorage.removeItem(CLE_RETOUR);
                } catch (err) {}
                let essaisHaut = 0;
                function defilerVersFiltresSiMasques() {
                    const info = obtenirInfoBarreFiltres();
                    if (info) {
                        if (!info.visible) {
                            const conteneur = obtenirConteneurScroll();
                            const curY = conteneur
                                ? conteneur.scrollTop
                                : (parentWin.scrollY || doc.documentElement.scrollTop || 0);
                            const cibleY = Math.max(
                                0,
                                Math.round(curY + info.filtresRect.top - info.margeSousNav)
                            );
                            if (Math.abs(cibleY - curY) > 2) {
                                const comportement = mediaReduit.matches ? "auto" : "smooth";
                                if (conteneur) {
                                    conteneur.scrollTo({ top: cibleY, behavior: comportement });
                                } else {
                                    parentWin.scrollTo({ top: cibleY, behavior: comportement });
                                }
                            }
                        }
                        demarrerObserver();
                        return;
                    }
                    essaisHaut += 1;
                    if (essaisHaut < 20) {
                        parentWin.requestAnimationFrame(defilerVersFiltresSiMasques);
                    } else {
                        demarrerObserver();
                    }
                }
                parentWin.requestAnimationFrame(defilerVersFiltresSiMasques);
                return;
            }

            if (IGNORER_RETOUR_PYTHON) {
                try {
                    parentWin.sessionStorage.removeItem(CLE_RETOUR);
                } catch (err) {}
                parentWin.requestAnimationFrame(demarrerObserver);
                return;
            }

            let retourSauve = null;
            try {
                const brut = parentWin.sessionStorage.getItem(CLE_RETOUR);
                if (brut) {
                    const parse = JSON.parse(brut);
                    if (
                        parse &&
                        parse.sig === lireSignatureCatalogue() &&
                        Number.isFinite(parse.y) &&
                        parse.y > 0
                    ) {
                        retourSauve = parse.y;
                    }
                    parentWin.sessionStorage.removeItem(CLE_RETOUR);
                }
            } catch (err) {}

            if (retourSauve !== null) {
                let essaisRetour = 0;
                function restaurerPosition() {
                    const grille = doc.querySelector(".grille-catalogue");
                    if (grille && grille.isConnected && peutDefilerVersY(retourSauve)) {
                        appliquerScrollY(retourSauve);
                        parentWin.requestAnimationFrame(demarrerObserver);
                        return;
                    }
                    essaisRetour += 1;
                    if (essaisRetour < 25) {
                        parentWin.requestAnimationFrame(restaurerPosition);
                    } else {
                        if (grille && grille.isConnected) {
                            appliquerScrollY(retourSauve);
                        }
                        demarrerObserver();
                    }
                }
                parentWin.requestAnimationFrame(restaurerPosition);
                return;
            }

            parentWin.requestAnimationFrame(demarrerObserver);
        })();
        </script>
        """
    script_html = (
        script_html.replace(
            "__RESTANTS__",
            json.dumps(films_restants, ensure_ascii=False).replace("</", "<\\/"),
        )
        .replace("__BASE_AFFICHE__", json.dumps(URL_BASE_AFFICHE))
        .replace("__LOT_TAILLE__", str(FILMS_PAR_LOT_CATALOGUE))
        .replace("__NB_AFFICHES__", str(int(nb_affiches)))
        .replace("__NB_TOTAL__", str(int(nb_total)))
        .replace("__SVG_ORANGE__", json.dumps(SVG_ORANGE).replace("</", "<\\/"))
        .replace("__SVG_COEUR_VIDE__", json.dumps(SVG_COEUR_VIDE).replace("</", "<\\/"))
        .replace("__SVG_COEUR_PLEIN__", json.dumps(SVG_COEUR_PLEIN).replace("</", "<\\/"))
        .replace("__BADGE_BA_HTML__", json.dumps(creer_badge_bande_annonce("1")).replace("</", "<\\/"))
        .replace("__CATEGORIE_DEFAUT__", json.dumps(CATEGORIE_ACCUEIL_DEFAUT))
        .replace("__MAX_FAVORIS__", str(MAX_FAVORIS))
        .replace("__SCROLL_HAUT__", "true" if scroll_haut else "false")
        .replace("__IGNORER_RETOUR__", "true" if ignorer_retour else "false")
    )
    components.html(script_html, height=0)


def injecter_lecteur_bande_annonce():
    """Ouvre un lecteur plein écran sans rechargement au clic sur un bouton bande-annonce."""
    script_html = """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;
            const SVG_FLECHE_EXTERNE = __SVG_FLECHE_EXTERNE__;

            let dernierDeclencheur = null;

            function obtenirOuCreerCalque() {
                let calque = doc.getElementById("zeste-lecteur-ba");
                if (calque) return calque;

                calque = doc.createElement("div");
                calque.id = "zeste-lecteur-ba";
                calque.className = "lecteur-ba-calque";
                calque.setAttribute("role", "dialog");
                calque.setAttribute("aria-modal", "true");
                calque.setAttribute("aria-labelledby", "zeste-lecteur-ba-titre");
                calque.hidden = true;

                const boite = doc.createElement("div");
                boite.className = "lecteur-ba-boite";

                const entete = doc.createElement("div");
                entete.className = "lecteur-ba-entete";

                const titreBloc = doc.createElement("div");
                titreBloc.className = "lecteur-ba-titre-bloc";

                const titreEl = doc.createElement("span");
                titreEl.id = "zeste-lecteur-ba-titre";
                titreEl.className = "lecteur-ba-titre";

                const badgeVo = doc.createElement("span");
                badgeVo.className = "lecteur-ba-badge-vo";
                badgeVo.textContent = "VO";
                badgeVo.hidden = true;

                titreBloc.appendChild(titreEl);
                titreBloc.appendChild(badgeVo);

                const boutonFermer = doc.createElement("button");
                boutonFermer.type = "button";
                boutonFermer.className = "lecteur-ba-fermer";
                boutonFermer.setAttribute("aria-label", "Fermer la bande-annonce");
                boutonFermer.textContent = "✕";

                entete.appendChild(titreBloc);
                entete.appendChild(boutonFermer);

                const conteneurVideo = doc.createElement("div");
                conteneurVideo.className = "lecteur-ba-video";

                const pied = doc.createElement("div");
                pied.className = "lecteur-ba-pied";

                const lienVf = doc.createElement("a");
                lienVf.className = "lecteur-ba-vf";
                lienVf.target = "_blank";
                lienVf.rel = "noopener";
                lienVf.innerHTML =
                    "<span>Chercher la version française sur YouTube</span>" + SVG_FLECHE_EXTERNE;

                pied.appendChild(lienVf);

                boite.appendChild(entete);
                boite.appendChild(conteneurVideo);
                boite.appendChild(pied);
                calque.appendChild(boite);
                doc.body.appendChild(calque);

                return calque;
            }

            function fermerLecteur() {
                const calque = doc.getElementById("zeste-lecteur-ba");
                if (!calque || calque.hidden) return;

                const conteneurVideo = calque.querySelector(".lecteur-ba-video");
                if (conteneurVideo) {
                    conteneurVideo.innerHTML = "";
                }
                calque.hidden = true;

                doc.body.style.overflow = parentWin.__zesteOverflowBodyAvantBa || "";
                doc.documentElement.style.overflow = parentWin.__zesteOverflowHtmlAvantBa || "";

                if (dernierDeclencheur && dernierDeclencheur.isConnected) {
                    dernierDeclencheur.focus();
                }
                dernierDeclencheur = null;
            }

            function ouvrirLecteur(bouton) {
                const youtubeId = (bouton.getAttribute("data-youtube-id") || "").trim();
                if (!youtubeId) return;

                const titre = bouton.getAttribute("data-titre") || "Bande-annonce";
                const urlVf = bouton.getAttribute("data-url-vf") || "";
                const estVo = bouton.getAttribute("data-est-vo") === "1";

                const calque = obtenirOuCreerCalque();
                const titreEl = calque.querySelector(".lecteur-ba-titre");
                const badgeVo = calque.querySelector(".lecteur-ba-badge-vo");
                const conteneurVideo = calque.querySelector(".lecteur-ba-video");
                const pied = calque.querySelector(".lecteur-ba-pied");
                const lienVf = calque.querySelector("a.lecteur-ba-vf");
                const boutonFermer = calque.querySelector(".lecteur-ba-fermer");

                if (titreEl) titreEl.textContent = titre;
                if (badgeVo) badgeVo.hidden = !estVo;
                if (pied && lienVf) {
                    if (urlVf) {
                        lienVf.setAttribute("href", urlVf);
                        pied.hidden = false;
                    } else {
                        pied.hidden = true;
                    }
                }

                if (conteneurVideo) {
                    conteneurVideo.innerHTML = "";
                    const iframe = doc.createElement("iframe");
                    iframe.src =
                        "https://www.youtube-nocookie.com/embed/" +
                        encodeURIComponent(youtubeId) +
                        "?autoplay=1&rel=0&playsinline=1";
                    iframe.title = titre;
                    iframe.allow = "autoplay; fullscreen; encrypted-media";
                    iframe.setAttribute("allowfullscreen", "");
                    iframe.setAttribute("referrerpolicy", "strict-origin-when-cross-origin");
                    conteneurVideo.appendChild(iframe);
                }

                if (calque.hidden) {
                    parentWin.__zesteOverflowBodyAvantBa = doc.body.style.overflow;
                    parentWin.__zesteOverflowHtmlAvantBa = doc.documentElement.style.overflow;
                }
                doc.body.style.overflow = "hidden";
                doc.documentElement.style.overflow = "hidden";

                dernierDeclencheur = bouton;
                calque.hidden = false;
                if (boutonFermer) {
                    boutonFermer.focus();
                }
            }

            function surClicLecteur(e) {
                const boutonBa =
                    e.target && e.target.closest
                        ? e.target.closest("a.hero-bouton-ba[data-youtube-id]")
                        : null;
                if (boutonBa) {
                    e.preventDefault();
                    ouvrirLecteur(boutonBa);
                    return;
                }

                const calque = doc.getElementById("zeste-lecteur-ba");
                if (!calque || calque.hidden) return;

                if (
                    e.target === calque ||
                    (e.target && e.target.closest && e.target.closest(".lecteur-ba-fermer"))
                ) {
                    fermerLecteur();
                }
            }

            function surToucheLecteur(e) {
                if (e.key === "Escape") {
                    fermerLecteur();
                }
            }

            if (parentWin.__zesteLecteurBaNettoyage) {
                parentWin.__zesteLecteurBaNettoyage();
            }
            doc.addEventListener("click", surClicLecteur, false);
            doc.addEventListener("keydown", surToucheLecteur, false);
            parentWin.__zesteLecteurBaNettoyage = function () {
                doc.removeEventListener("click", surClicLecteur, false);
                doc.removeEventListener("keydown", surToucheLecteur, false);
            };
        })();
        </script>
    """
    script_html = script_html.replace("__SVG_FLECHE_EXTERNE__", json.dumps(SVG_FLECHE_EXTERNE))
    components.html(script_html, height=0)


def injecter_animations_cinema():
    """Anime les poussières dans le faisceau du bandeau et met en pause les effets si besoin."""
    components.html(
        """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;
            const MEDIA_REDUIT = parentWin.matchMedia("(prefers-reduced-motion: reduce)");
            const NB_GRAINS = 40;

            let animationId = null;
            let observer = null;
            let canvasActif = null;
            let largeur = 0;
            let hauteur = 0;
            let grains = [];

            function creerGrains() {
                grains = [];
                for (let i = 0; i < NB_GRAINS; i++) {
                    grains.push({
                        t: 0.04 + Math.random() * 0.94,
                        u: (Math.random() * 2 - 1) * 0.86,
                        vt: (Math.random() - 0.35) * 0.00042,
                        vu: (Math.random() - 0.5) * 0.00065,
                        phase: Math.random() * Math.PI * 2,
                        freq: 0.008 + Math.random() * 0.014,
                        ampU: 0.0004 + Math.random() * 0.0006,
                        r: 0.55 + Math.random() * 0.7,
                        opacite: 0.25 + Math.random() * 0.55,
                    });
                }
            }

            function obtenirCanvas() {
                return doc.querySelector(".hero-poussiere-canvas");
            }

            function redimensionnerCanvas(canvas) {
                if (!canvas || !canvas.parentElement) return false;
                const rect = canvas.parentElement.getBoundingClientRect();
                const w = Math.max(1, Math.floor(rect.width));
                const h = Math.max(1, Math.floor(rect.height));
                if (w === largeur && h === hauteur && canvasActif === canvas) {
                    return true;
                }
                const dpr = Math.min(parentWin.devicePixelRatio || 1, 2);
                largeur = w;
                hauteur = h;
                canvas.width = Math.floor(w * dpr);
                canvas.height = Math.floor(h * dpr);
                const ctx = canvas.getContext("2d");
                if (ctx) {
                    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                }
                canvasActif = canvas;
                return true;
            }

            function synchroniserEtatsCss() {
                const videoOuverte = Boolean(doc.querySelector(".lecteur-ba-calque:not([hidden])"));
                doc.documentElement.classList.toggle("zeste-video-ouverte", videoOuverte);
                doc.documentElement.classList.toggle("zeste-onglet-cache", Boolean(doc.hidden));
                return videoOuverte;
            }

            function doitAnimer() {
                const videoOuverte = synchroniserEtatsCss();
                if (doc.documentElement.classList.contains("zeste-noel-actif")) return false;
                if (MEDIA_REDUIT.matches) return false;
                if (doc.hidden || videoOuverte) return false;
                return Boolean(obtenirCanvas());
            }

            function arreterBoucle(effacer) {
                if (animationId !== null) {
                    parentWin.cancelAnimationFrame(animationId);
                    animationId = null;
                }
                if (effacer) {
                    const canvas = canvasActif || obtenirCanvas();
                    if (canvas) {
                        const ctx = canvas.getContext("2d");
                        if (ctx) ctx.clearRect(0, 0, largeur || canvas.width, hauteur || canvas.height);
                    }
                }
            }

            function bouclePoussiere() {
                if (!doitAnimer()) {
                    arreterBoucle(doc.documentElement.classList.contains("zeste-noel-actif") || MEDIA_REDUIT.matches);
                    return;
                }
                const canvas = obtenirCanvas();
                if (!canvas || !redimensionnerCanvas(canvas)) {
                    arreterBoucle(false);
                    return;
                }
                const ctx = canvas.getContext("2d");
                if (!ctx) return;

                ctx.clearRect(0, 0, largeur, hauteur);

                for (let i = 0; i < grains.length; i++) {
                    const g = grains[i];
                    g.phase += g.freq;
                    g.t += g.vt;
                    g.u += g.vu + Math.sin(g.phase) * g.ampU;

                    if (g.t < 0.03) g.t = 0.96;
                    if (g.t > 0.97) g.t = 0.04;
                    if (g.u < -0.88) {
                        g.u = -0.88;
                        g.vu = Math.abs(g.vu);
                    } else if (g.u > 0.88) {
                        g.u = 0.88;
                        g.vu = -Math.abs(g.vu);
                    }

                    const xGauche = (0.815 + (0.31 - 0.815) * g.t) * largeur;
                    const xDroite = (0.885 + (0.67 - 0.885) * g.t) * largeur;
                    const x = 0.5 * (xGauche + xDroite) + 0.5 * (xDroite - xGauche) * g.u;
                    const y = g.t * hauteur;

                    const facteurBord = Math.max(0, 1 - Math.pow(Math.abs(g.u), 2.3));
                    const facteurBas = Math.min(1, (1 - g.t) * 3.4 + 0.25);
                    const alpha = g.opacite * facteurBord * facteurBas;
                    if (alpha <= 0.02) continue;

                    ctx.beginPath();
                    ctx.arc(x, y, g.r, 0, Math.PI * 2);
                    ctx.fillStyle = "rgba(255, 245, 228, " + alpha.toFixed(2) + ")";
                    ctx.fill();
                }

                animationId = parentWin.requestAnimationFrame(bouclePoussiere);
            }

            const MEDIA_DESKTOP_PLEIN = parentWin.matchMedia("(min-width: 769px) and (min-height: 760px)");
            let resizeObserver = null;

            function synchroniserTaillePosterHero() {
                const hero = doc.querySelector(".st-key-hero_bandeau, .st-key-hero_bandeau_fiche");
                if (!hero) return;
                if (!MEDIA_DESKTOP_PLEIN.matches) {
                    hero.style.removeProperty("--hero-poster-h");
                    return;
                }
                const stHero = parentWin.getComputedStyle(hero);
                const padV = (parseFloat(stHero.paddingTop) || 0) + (parseFloat(stHero.paddingBottom) || 0);
                const hDispo = Math.max(0, hero.clientHeight - padV);
                if (hDispo <= 0) return;
                const cible = Math.round(hDispo * 0.9);
                const actuelle = parseFloat(hero.style.getPropertyValue("--hero-poster-h")) || 0;
                if (Math.abs(cible - actuelle) >= 2) {
                    hero.style.setProperty("--hero-poster-h", cible + "px");
                }
            }

            function synchroniserAnimation() {
                synchroniserTaillePosterHero();
                if (doitAnimer()) {
                    const canvas = obtenirCanvas();
                    if (canvas) redimensionnerCanvas(canvas);
                    if (grains.length === 0) creerGrains();
                    if (animationId === null) {
                        animationId = parentWin.requestAnimationFrame(bouclePoussiere);
                    }
                } else {
                    arreterBoucle(doc.documentElement.classList.contains("zeste-noel-actif") || MEDIA_REDUIT.matches);
                }
            }

            function surResize() {
                synchroniserTaillePosterHero();
                const canvas = obtenirCanvas();
                if (canvas) {
                    canvasActif = null;
                    redimensionnerCanvas(canvas);
                }
            }

            function surChangementDesktopPlein() {
                synchroniserTaillePosterHero();
            }

            if (parentWin.__zesteAnimationsCinemaNettoyage) {
                parentWin.__zesteAnimationsCinemaNettoyage();
            }

            doc.addEventListener("visibilitychange", synchroniserAnimation);
            parentWin.addEventListener("resize", surResize);
            if (MEDIA_REDUIT.addEventListener) {
                MEDIA_REDUIT.addEventListener("change", synchroniserAnimation);
            }
            if (MEDIA_DESKTOP_PLEIN.addEventListener) {
                MEDIA_DESKTOP_PLEIN.addEventListener("change", surChangementDesktopPlein);
            }

            if (typeof ResizeObserver !== "undefined") {
                const heroObserve = doc.querySelector(".st-key-hero_bandeau, .st-key-hero_bandeau_fiche");
                const zoneContenu = doc.querySelector('[data-testid="stMainBlockContainer"]');
                if (heroObserve || zoneContenu) {
                    resizeObserver = new ResizeObserver(function () {
                        synchroniserTaillePosterHero();
                    });
                    if (heroObserve) resizeObserver.observe(heroObserve);
                    if (zoneContenu) resizeObserver.observe(zoneContenu);
                }
            }

            if (typeof MutationObserver !== "undefined") {
                observer = new MutationObserver(synchroniserAnimation);
                observer.observe(doc.documentElement, {
                    attributes: true,
                    attributeFilter: ["class"],
                });
                observer.observe(doc.body, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ["hidden"],
                });
            }

            parentWin.__zesteAnimationsCinemaNettoyage = function () {
                arreterBoucle(true);
                if (observer) observer.disconnect();
                if (resizeObserver) resizeObserver.disconnect();
                doc.removeEventListener("visibilitychange", synchroniserAnimation);
                parentWin.removeEventListener("resize", surResize);
                if (MEDIA_REDUIT.removeEventListener) {
                    MEDIA_REDUIT.removeEventListener("change", synchroniserAnimation);
                }
                if (MEDIA_DESKTOP_PLEIN.removeEventListener) {
                    MEDIA_DESKTOP_PLEIN.removeEventListener("change", surChangementDesktopPlein);
                }
            };

            synchroniserAnimation();
        })();
        </script>
        """,
        height=0,
    )


def injecter_navigation_programme():
    """Pilote les onglets des 7 jours sans rechargement et grise les séances passées (Europe/Paris)."""
    components.html(
        """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;

            function obtenirHeureParis() {
                try {
                    const fmt = new Intl.DateTimeFormat("en-GB", {
                        timeZone: "Europe/Paris",
                        year: "numeric",
                        month: "2-digit",
                        day: "2-digit",
                        hour: "2-digit",
                        minute: "2-digit",
                        hour12: false,
                    });
                    const parts = {};
                    for (const p of fmt.formatToParts(new Date())) {
                        parts[p.type] = p.value;
                    }
                    const hh = parts.hour === "24" ? 0 : parseInt(parts.hour, 10);
                    const mm = parseInt(parts.minute, 10);
                    return {
                        dateIso: parts.year + "-" + parts.month + "-" + parts.day,
                        minutes: (Number.isFinite(hh) ? hh : 0) * 60 + (Number.isFinite(mm) ? mm : 0),
                    };
                } catch (err) {
                    const d = new Date();
                    const yyyy = d.getFullYear();
                    const mo = String(d.getMonth() + 1).padStart(2, "0");
                    const dd = String(d.getDate()).padStart(2, "0");
                    return {
                        dateIso: yyyy + "-" + mo + "-" + dd,
                        minutes: d.getHours() * 60 + d.getMinutes(),
                    };
                }
            }

            function actualiserSeancesPassees() {
                const paris = obtenirHeureParis();
                const pilules = doc.querySelectorAll(
                    ".programme-page .programme-seance-pilule[data-jour][data-heure-min]"
                );
                for (const pilule of pilules) {
                    const jour = pilule.getAttribute("data-jour") || "";
                    const hMin = parseInt(pilule.getAttribute("data-heure-min") || "-1", 10);
                    if (!jour || !Number.isFinite(hMin)) continue;
                    const passee = jour < paris.dateIso || (jour === paris.dateIso && hMin <= paris.minutes);
                    pilule.classList.toggle("est-passee", passee);
                }
                const cartes = doc.querySelectorAll(".programme-page .programme-carte");
                for (const carte of cartes) {
                    const pilulesCarte = carte.querySelectorAll(".programme-seance-pilule");
                    const toutesPassees =
                        pilulesCarte.length === 0 ||
                        Array.from(pilulesCarte).every(function (p) {
                            return p.classList.contains("est-passee");
                        });
                    const prochaine = carte.querySelector(".programme-prochaine-seance");
                    if (prochaine) {
                        prochaine.hidden = !toutesPassees;
                    }
                }
            }

            function ajusterResumesProgramme() {
                const cartesVisibles = doc.querySelectorAll(
                    ".programme-page .programme-jour-groupe:not([hidden]) .programme-carte"
                );
                for (const carte of cartesVisibles) {
                    const resume = carte.querySelector(".programme-carte-resume");
                    const afficheWrap = carte.querySelector(".programme-carte-affiche-wrap");
                    const blocBas = carte.querySelector(".programme-carte-bas");
                    const depasse = function () {
                        if (carte.clientHeight <= 0) return false;
                        if (carte.scrollHeight > carte.clientHeight + 1) return true;
                        if (blocBas) {
                            return blocBas.getBoundingClientRect().bottom > carte.getBoundingClientRect().bottom - 8;
                        }
                        return false;
                    };
                    if (afficheWrap) {
                        afficheWrap.style.removeProperty("--affiche-h");
                    }
                    if (depasse() && afficheWrap) {
                        for (const pct of ["90%", "82%", "74%", "66%"]) {
                            afficheWrap.style.setProperty("--affiche-h", pct);
                            if (!depasse()) break;
                        }
                    }
                    if (resume) {
                        resume.classList.toggle(
                            "est-complet",
                            resume.scrollHeight <= resume.clientHeight + 2
                        );
                    }
                }
            }

            function activerJour(jourIso) {
                if (!jourIso) return;
                const onglets = doc.querySelectorAll(".programme-page .programme-jour-onglet[data-jour]");
                for (const onglet of onglets) {
                    const actif = onglet.getAttribute("data-jour") === jourIso;
                    onglet.classList.toggle("actif", actif);
                    onglet.setAttribute("aria-pressed", actif ? "true" : "false");
                }
                const groupes = doc.querySelectorAll(".programme-page .programme-jour-groupe[data-jour]");
                for (const groupe of groupes) {
                    const estCible = groupe.getAttribute("data-jour") === jourIso;
                    groupe.classList.remove("est-anime");
                    groupe.hidden = !estCible;
                    if (estCible) {
                        void groupe.offsetWidth;
                        groupe.classList.add("est-anime");
                    }
                }
                actualiserSeancesPassees();
                ajusterResumesProgramme();
            }

            function surClicProgramme(e) {
                if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
                const cible = e.target && e.target.closest ? e.target : null;
                if (!cible) return;
                const onglet = cible.closest(".programme-page .programme-jour-onglet[data-jour]");
                if (!onglet) return;
                e.preventDefault();
                activerJour(onglet.getAttribute("data-jour"));
            }

            if (parentWin.__zesteProgrammeNettoyage) {
                parentWin.__zesteProgrammeNettoyage();
            }
            doc.addEventListener("click", surClicProgramme, false);
            parentWin.addEventListener("resize", ajusterResumesProgramme);
            const intervalId = parentWin.setInterval(function () {
                actualiserSeancesPassees();
                ajusterResumesProgramme();
            }, 60000);
            parentWin.__zesteProgrammeNettoyage = function () {
                doc.removeEventListener("click", surClicProgramme, false);
                parentWin.removeEventListener("resize", ajusterResumesProgramme);
                parentWin.clearInterval(intervalId);
            };

            actualiserSeancesPassees();
            ajusterResumesProgramme();
        })();
        </script>
        """,
        height=0,
    )


def injecter_panneau_ma_liste():
    """Gère l'ouverture/fermeture sans rechargement du panneau de recommandations par favori."""
    components.html(
        """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;

            let favOuvertId = null;
            let lotActif = null;
            let cacheOrigineId = null;
            let resizeRaf = null;

            function obtenirGrille() {
                return doc.querySelector(".grille-ma-liste-favoris");
            }

            function obtenirPanneau() {
                return doc.getElementById("zeste-ma-liste-panneau-reco");
            }

            function trouverParAttribut(selecteur, attr, valeur) {
                const liste = doc.querySelectorAll(selecteur);
                for (const el of liste) {
                    if (el.getAttribute(attr) === valeur) return el;
                }
                return null;
            }

            function remettreLotDansCache() {
                if (lotActif && cacheOrigineId) {
                    const cache = trouverParAttribut(
                        ".ma-liste-recos-cache",
                        "data-fav-id",
                        cacheOrigineId
                    );
                    if (cache) {
                        cache.appendChild(lotActif);
                    }
                }
                lotActif = null;
                cacheOrigineId = null;
            }

            function nettoyerEtatBoutons() {
                const ouverts = doc.querySelectorAll(".grille-ma-liste-favoris .carte-catalogue.est-ouvert");
                for (const carte of ouverts) {
                    carte.classList.remove("est-ouvert");
                }
                const btns = doc.querySelectorAll(".carte-fav-reco-btn[aria-expanded='true']");
                for (const btn of btns) {
                    btn.setAttribute("aria-expanded", "false");
                }
            }

            function calculerNbColonnes(grille) {
                const style = parentWin.getComputedStyle(grille);
                const pistes = (style.gridTemplateColumns || "").trim().split(/\\s+/).filter(Boolean);
                return Math.max(1, pistes.length || 1);
            }

            function positionnerPanneauPourCarte(carte) {
                const grille = obtenirGrille();
                const panneau = obtenirPanneau();
                if (!grille || !panneau || !carte || !carte.isConnected) return;

                const cartes = Array.from(grille.querySelectorAll(":scope > .carte-catalogue"));
                const idx = cartes.indexOf(carte);
                if (idx < 0) return;

                const cols = calculerNbColonnes(grille);
                const finIdx = Math.min(cartes.length - 1, (Math.floor(idx / cols) + 1) * cols - 1);
                const carteFin = cartes[finIdx];
                if (carteFin && carteFin.nextElementSibling !== panneau) {
                    carteFin.after(panneau);
                }

                const grilleRect = grille.getBoundingClientRect();
                const carteRect = carte.getBoundingClientRect();
                const maxFleche = Math.max(28, grilleRect.width - 28);
                const centreX = carteRect.left + carteRect.width / 2 - grilleRect.left;
                const flecheX = Math.min(Math.max(28, centreX), maxFleche);
                panneau.style.setProperty("--fleche-x", Math.round(flecheX) + "px");
            }

            function fermerPanneau(rendreFocus) {
                const idPrecedent = favOuvertId;
                const panneau = obtenirPanneau();
                if (panneau) {
                    panneau.hidden = true;
                }
                remettreLotDansCache();
                nettoyerEtatBoutons();
                favOuvertId = null;

                if (rendreFocus && idPrecedent) {
                    const btn = trouverParAttribut(
                        ".carte-fav-reco-btn",
                        "data-fav-reco-id",
                        idPrecedent
                    );
                    if (btn && btn.isConnected) {
                        btn.focus();
                    }
                }
            }

            function ouvrirPanneau(favId) {
                const grille = obtenirGrille();
                const panneau = obtenirPanneau();
                if (!grille || !panneau || !favId) return;

                if (favOuvertId === favId && !panneau.hidden) {
                    fermerPanneau(true);
                    return;
                }

                const btn = trouverParAttribut(".carte-fav-reco-btn", "data-fav-reco-id", favId);
                const carte = btn ? btn.closest(".carte-catalogue") : null;
                const cache = trouverParAttribut(".ma-liste-recos-cache", "data-fav-id", favId);
                const lot = cache ? cache.querySelector(".ma-liste-panneau-grille") : null;
                const corps = panneau.querySelector(".ma-liste-panneau-corps");
                const nomEl = panneau.querySelector(".ma-liste-panneau-nom");
                if (!carte || !lot || !corps) return;

                panneau.hidden = true;
                remettreLotDansCache();
                nettoyerEtatBoutons();

                if (nomEl) {
                    nomEl.textContent = cache.getAttribute("data-fav-titre") || "";
                }
                corps.innerHTML = "";
                corps.appendChild(lot);
                lotActif = lot;
                cacheOrigineId = favId;
                favOuvertId = favId;

                carte.classList.add("est-ouvert");
                btn.setAttribute("aria-expanded", "true");

                positionnerPanneauPourCarte(carte);
                void panneau.offsetWidth;
                panneau.hidden = false;
                positionnerPanneauPourCarte(carte);
            }

            function surClicPanneau(e) {
                if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
                const cible = e.target && e.target.closest ? e.target : null;
                if (!cible) return;

                const btnReco = cible.closest(".carte-fav-reco-btn");
                if (btnReco) {
                    e.preventDefault();
                    e.stopPropagation();
                    ouvrirPanneau(btnReco.getAttribute("data-fav-reco-id"));
                    return;
                }

                const btnFermer = cible.closest(".ma-liste-panneau-fermer");
                if (btnFermer) {
                    e.preventDefault();
                    fermerPanneau(true);
                }
            }

            function surResizePanneau() {
                if (!favOuvertId) return;
                if (resizeRaf !== null) {
                    parentWin.cancelAnimationFrame(resizeRaf);
                }
                resizeRaf = parentWin.requestAnimationFrame(function () {
                    resizeRaf = null;
                    const panneau = obtenirPanneau();
                    if (!panneau || panneau.hidden || !favOuvertId) return;
                    const btn = trouverParAttribut(
                        ".carte-fav-reco-btn",
                        "data-fav-reco-id",
                        favOuvertId
                    );
                    const carte = btn ? btn.closest(".carte-catalogue") : null;
                    if (carte) {
                        positionnerPanneauPourCarte(carte);
                    }
                });
            }

            if (parentWin.__zesteMaListePanneauNettoyage) {
                parentWin.__zesteMaListePanneauNettoyage();
            }
            doc.addEventListener("click", surClicPanneau, false);
            parentWin.addEventListener("resize", surResizePanneau);
            parentWin.__zesteMaListePanneauNettoyage = function () {
                if (resizeRaf !== null) {
                    parentWin.cancelAnimationFrame(resizeRaf);
                    resizeRaf = null;
                }
                doc.removeEventListener("click", surClicPanneau, false);
                parentWin.removeEventListener("resize", surResizePanneau);
            };
        })();
        </script>
        """,
        height=0,
    )


def injecter_mode_noel():
    """Injecte le déclencheur secret et la neige du mode Noël côté navigateur."""
    components.html(
        """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;
            const CLE_MODE_NOEL = "zeste_mode_noel";
            const CLASSE_NOEL = "zeste-noel-actif";
            const MEDIA_REDUIT = parentWin.matchMedia("(prefers-reduced-motion: reduce)");

            let animationId = null;
            let observer = null;
            let timerBandeau = null;
            let clicsSecret = [];

            function lireBoolStorage(cle, defaut) {
                try {
                    const val = parentWin.localStorage.getItem(cle);
                    if (val === null) return defaut;
                    return val === "1";
                } catch (err) {
                    return defaut;
                }
            }

            function ecrireBoolStorage(cle, actif) {
                try {
                    parentWin.localStorage.setItem(cle, actif ? "1" : "0");
                } catch (err) {}
            }

            let modeNoelActif = lireBoolStorage(CLE_MODE_NOEL, false);

            function appliquerClasseModeNoel() {
                doc.documentElement.classList.toggle(CLASSE_NOEL, modeNoelActif);
            }

            function cibleFloconsNormal() {
                const largeur = parentWin.innerWidth || doc.documentElement.clientWidth || 1280;
                return largeur <= 768 ? 70 : 140;
            }

            function creerSvgNoel(balise, attrs) {
                const el = doc.createElementNS("http://www.w3.org/2000/svg", balise);
                for (const cle in attrs) {
                    el.setAttribute(cle, attrs[cle]);
                }
                return el;
            }

            function assurerGuirlandeNavbar() {
                const navbar = doc.querySelector('[data-testid="stHorizontalBlock"]:has(.nav-logo)');
                if (!navbar) return;
                if (navbar.querySelector(":scope > #zeste-guirlande-noel")) return;

                const ancien = doc.getElementById("zeste-guirlande-noel");
                if (ancien) ancien.remove();

                const guirlande = doc.createElement("div");
                guirlande.id = "zeste-guirlande-noel";
                guirlande.className = "nav-guirlande-noel";
                guirlande.setAttribute("aria-hidden", "true");

                const couleurs = ["#FFC979", "#FC7138", "#FBF1E3", "#4FB8A8"];
                const nbArcs = 7;

                for (let a = 0; a < nbArcs; a++) {
                    const arc = doc.createElement("div");
                    arc.className = "nav-guirlande-arc";

                    const filSvg = creerSvgNoel("svg", {
                        class: "nav-guirlande-fil",
                        viewBox: "0 0 100 38",
                        preserveAspectRatio: "none",
                    });
                    filSvg.appendChild(
                        creerSvgNoel("path", {
                            d: "M 0 2 Q 50 66 100 2",
                            fill: "none",
                            stroke: "#5C493C",
                            "stroke-width": "1.5",
                            "vector-effect": "non-scaling-stroke",
                        })
                    );
                    arc.appendChild(filSvg);

                    for (let b = 0; b < 5; b++) {
                        const couleur = couleurs[(a * 5 + b) % couleurs.length];
                        const item = doc.createElement("div");
                        item.className = "nav-ampoule-item nav-ampoule-" + (b + 1);

                        const duree = (2.0 + Math.random() * 1.5).toFixed(2) + "s";
                        const delai = (-(Math.random() * 3.5)).toFixed(2) + "s";
                        item.style.animationDuration = duree;
                        item.style.animationDelay = delai;

                        const halo = doc.createElement("span");
                        halo.className = "nav-ampoule-halo";
                        halo.style.backgroundColor = couleur;
                        item.appendChild(halo);

                        const ampoule = creerSvgNoel("svg", {
                            class: "nav-ampoule-svg",
                            viewBox: "0 0 10 16",
                            width: "10",
                            height: "16",
                        });
                        ampoule.appendChild(
                            creerSvgNoel("rect", {
                                x: "3",
                                y: "0.3",
                                width: "4",
                                height: "3.1",
                                rx: "0.8",
                                fill: "#7A6A5C",
                            })
                        );
                        ampoule.appendChild(
                            creerSvgNoel("rect", {
                                x: "2.6",
                                y: "2.8",
                                width: "4.8",
                                height: "0.9",
                                rx: "0.4",
                                fill: "#9B8A7A",
                            })
                        );
                        ampoule.appendChild(
                            creerSvgNoel("path", {
                                d: "M5 3.4 C7.7 6.3 9.2 9.0 9.2 11.4 C9.2 13.8 7.3 15.6 5 15.6 C2.7 15.6 0.8 13.8 0.8 11.4 C0.8 9.0 2.3 6.3 5 3.4 Z",
                                fill: couleur,
                            })
                        );
                        ampoule.appendChild(
                            creerSvgNoel("ellipse", {
                                cx: "3.7",
                                cy: "9.8",
                                rx: "0.95",
                                ry: "2.0",
                                transform: "rotate(-12 3.7 9.8)",
                                fill: "#FFFFFF",
                                opacity: "0.45",
                            })
                        );
                        item.appendChild(ampoule);
                        arc.appendChild(item);
                    }

                    guirlande.appendChild(arc);
                }

                navbar.appendChild(guirlande);
            }

            function assurerNeigeSol() {
                if (doc.getElementById("zeste-noel-sol")) return;

                const sol = doc.createElement("div");
                sol.id = "zeste-noel-sol";
                sol.className = "noel-neige-sol";
                sol.setAttribute("aria-hidden", "true");

                const svgSol = creerSvgNoel("svg", {
                    class: "noel-neige-sol-svg",
                    viewBox: "0 0 1440 50",
                    preserveAspectRatio: "none",
                });
                svgSol.appendChild(
                    creerSvgNoel("path", {
                        d: "M0,18 C160,6 320,24 540,14 C750,5 940,23 1160,12 C1310,6 1390,17 1440,11 L1440,50 L0,50 Z",
                        fill: "#EDE7DE",
                    })
                );
                svgSol.appendChild(
                    creerSvgNoel("path", {
                        d: "M0,33 C220,26 420,39 690,30 C930,23 1170,38 1440,29 L1440,50 L0,50 Z",
                        fill: "#D9D1C6",
                    })
                );
                svgSol.appendChild(
                    creerSvgNoel("path", {
                        d: "M0,18 C160,6 320,24 540,14 C750,5 940,23 1160,12 C1310,6 1390,17 1440,11",
                        fill: "none",
                        stroke: "#FFFFFF",
                        "stroke-width": "2.2",
                        "stroke-opacity": "0.92",
                        "vector-effect": "non-scaling-stroke",
                    })
                );
                sol.appendChild(svgSol);

                const paillettes = [
                    [6, 36, 2.5, 0.75], [14, 22, 3, 0.65], [22, 46, 2, 0.85], [31, 28, 2.5, 0.7],
                    [39, 48, 3, 0.8], [48, 24, 2, 0.65], [56, 44, 2.5, 0.85], [64, 30, 3, 0.7],
                    [73, 47, 2, 0.8], [81, 20, 2.5, 0.65], [89, 42, 3, 0.85], [95, 28, 2, 0.75],
                ];
                for (let i = 0; i < paillettes.length; i++) {
                    const p = doc.createElement("span");
                    p.className = "noel-neige-paillette";
                    p.style.left = paillettes[i][0] + "%";
                    p.style.bottom = paillettes[i][1] + "%";
                    p.style.width = paillettes[i][2] + "px";
                    p.style.height = paillettes[i][2] + "px";
                    p.style.opacity = String(paillettes[i][3]);
                    sol.appendChild(p);
                }

                doc.body.appendChild(sol);
            }

            function assurerBonhommeNoel() {
                if (doc.getElementById("zeste-noel-bonhomme")) return;

                const enveloppe = doc.createElement("div");
                enveloppe.id = "zeste-noel-bonhomme";
                enveloppe.className = "noel-bonhomme";
                enveloppe.setAttribute("aria-hidden", "true");

                const svg = creerSvgNoel("svg", {
                    class: "noel-bonhomme-svg",
                    viewBox: "0 0 110 158",
                    width: "97",
                    height: "140",
                });

                const defs = creerSvgNoel("defs", {});
                const grad = creerSvgNoel("radialGradient", {
                    id: "zeste-bonhomme-boule",
                    cx: "62%",
                    cy: "32%",
                    r: "68%",
                });
                const stops = [
                    ["0%", "#FAF7F1"],
                    ["65%", "#EDE7DE"],
                    ["100%", "#D6CEC2"],
                ];
                for (let s = 0; s < stops.length; s++) {
                    grad.appendChild(
                        creerSvgNoel("stop", { offset: stops[s][0], "stop-color": stops[s][1] })
                    );
                }
                defs.appendChild(grad);
                svg.appendChild(defs);

                // Ombre douce au sol
                svg.appendChild(
                    creerSvgNoel("ellipse", {
                        cx: "55", cy: "149", rx: "28", ry: "5",
                        fill: "#B5ABA0", opacity: "0.55",
                    })
                );

                // Bras en branches
                const branches = [
                    ["M38 83 L16 68", "2.5"],
                    ["M25 74 L19 64", "1.7"],
                    ["M22 72 L13 74", "1.6"],
                    ["M72 82 L94 69", "2.5"],
                    ["M84 75 L91 65", "1.7"],
                    ["M87 73 L96 76", "1.6"],
                ];
                for (let b = 0; b < branches.length; b++) {
                    svg.appendChild(
                        creerSvgNoel("path", {
                            d: branches[b][0],
                            fill: "none",
                            stroke: "#5C4030",
                            "stroke-width": branches[b][1],
                            "stroke-linecap": "round",
                        })
                    );
                }

                // 3 boules crème avec ombre douce
                const boules = [
                    ["55", "122", "27"],
                    ["55", "83", "19"],
                    ["56", "52", "13.5"],
                ];
                for (let k = 0; k < boules.length; k++) {
                    svg.appendChild(
                        creerSvgNoel("circle", {
                            cx: boules[k][0],
                            cy: boules[k][1],
                            r: boules[k][2],
                            fill: "url(#zeste-bonhomme-boule)",
                            stroke: "#CFC6B8",
                            "stroke-width": "0.6",
                        })
                    );
                }

                // 3 boutons brun foncé (légèrement tournés vers le centre)
                const boutonsY = ["77", "85", "93"];
                for (let btn = 0; btn < boutonsY.length; btn++) {
                    svg.appendChild(
                        creerSvgNoel("circle", {
                            cx: "58",
                            cy: boutonsY[btn],
                            r: "1.9",
                            fill: "#3D2D23",
                        })
                    );
                }

                // Écharpe rouge #B8322A
                svg.appendChild(
                    creerSvgNoel("path", {
                        d: "M56 67 L62 67 L63 79 L57 79 Z",
                        fill: "#92251F",
                    })
                );
                svg.appendChild(
                    creerSvgNoel("path", {
                        d: "M43 62 Q56 66 69 62 L69 68 Q56 72 43 68 Z",
                        fill: "#B8322A",
                    })
                );
                svg.appendChild(
                    creerSvgNoel("path", {
                        d: "M59 66 L67 66 L70 84 L63 85 L60 72 Z",
                        fill: "#B8322A",
                    })
                );

                // Yeux, sourire brun foncé et nez carotte #FC7138
                const yeuxX = ["53", "61.5"];
                for (let y = 0; y < yeuxX.length; y++) {
                    svg.appendChild(
                        creerSvgNoel("circle", {
                            cx: yeuxX[y], cy: "48.5", r: "1.45", fill: "#3D2D23",
                        })
                    );
                }
                const sourire = [
                    ["52", "56.5"], ["55.2", "57.8"], ["58.8", "57.8"], ["62", "56.5"],
                ];
                for (let sm = 0; sm < sourire.length; sm++) {
                    svg.appendChild(
                        creerSvgNoel("circle", {
                            cx: sourire[sm][0], cy: sourire[sm][1], r: "0.95", fill: "#3D2D23",
                        })
                    );
                }
                svg.appendChild(
                    creerSvgNoel("polygon", {
                        points: "57.5,51 73,53.5 57.5,55.5",
                        fill: "#FC7138",
                    })
                );

                // Bonnet vert canard #008575 avec bordure et pompon crème
                svg.appendChild(
                    creerSvgNoel("path", {
                        d: "M42 42 C42 29 50 25 56 25 C63 25 70 29 70 42 Z",
                        fill: "#008575",
                    })
                );
                svg.appendChild(
                    creerSvgNoel("path", {
                        d: "M42 42 C42 29 50 25 56 25 C51 28 48 34 48 42 Z",
                        fill: "#006B5E",
                        opacity: "0.45",
                    })
                );
                svg.appendChild(
                    creerSvgNoel("rect", {
                        x: "40.5", y: "38.5", width: "30.5", height: "6.2", rx: "3.1",
                        fill: "#F6F2EA", stroke: "#D5CDC0", "stroke-width": "0.6",
                    })
                );
                svg.appendChild(
                    creerSvgNoel("circle", {
                        cx: "56", cy: "23.5", r: "4.8",
                        fill: "#F6F2EA", stroke: "#D5CDC0", "stroke-width": "0.6",
                    })
                );

                enveloppe.appendChild(svg);
                doc.body.appendChild(enveloppe);
            }

            function assurerDecorationsNoel() {
                if (!modeNoelActif) return;
                const anciensSapins = doc.getElementById("zeste-sapins-noel");
                if (anciensSapins) anciensSapins.remove();
                assurerGuirlandeNavbar();
                assurerNeigeSol();
                assurerBonhommeNoel();
            }

            function obtenirOuCreerCanvas() {
                let canvas = doc.getElementById("zeste-neige-canvas");
                if (!canvas) {
                    canvas = doc.createElement("canvas");
                    canvas.id = "zeste-neige-canvas";
                    canvas.className = "zeste-neige-canvas";
                    canvas.setAttribute("aria-hidden", "true");
                    doc.body.appendChild(canvas);
                }
                return canvas;
            }

            function redimensionnerCanvas(canvas) {
                const dpr = Math.min(parentWin.devicePixelRatio || 1, 2);
                const w = parentWin.innerWidth || doc.documentElement.clientWidth || 1280;
                const h = parentWin.innerHeight || doc.documentElement.clientHeight || 720;
                canvas.width = Math.floor(w * dpr);
                canvas.height = Math.floor(h * dpr);
                const ctx = canvas.getContext("2d");
                if (ctx) {
                    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                }
                return { w: w, h: h };
            }

            function creerFlocon(w, h, enHaut) {
                // ~18 % de flocons au premier plan : plus gros (3,1–4 px), plus opaques et plus lents
                const premierPlan = Math.random() < 0.18;
                return {
                    x: Math.random() * w,
                    y: enHaut ? -12 - Math.random() * 40 : Math.random() * h,
                    r: premierPlan ? 3.1 + Math.random() * 0.9 : 1.5 + Math.random() * 1.4,
                    vy: premierPlan ? 0.25 + Math.random() * 0.18 : 0.45 + Math.random() * 0.5,
                    vxBase: (Math.random() - 0.5) * (premierPlan ? 0.14 : 0.22),
                    phase: Math.random() * Math.PI * 2,
                    freq: 0.01 + Math.random() * 0.014,
                    amp: premierPlan ? 0.18 + Math.random() * 0.28 : 0.28 + Math.random() * 0.45,
                    opacite: premierPlan ? 0.65 + Math.random() * 0.2 : 0.35 + Math.random() * 0.32,
                };
            }

            let flocons = [];
            let dims = { w: 1280, h: 720 };

            function peuplerFlocons(cibleFlocons) {
                const canvas = obtenirOuCreerCanvas();
                dims = redimensionnerCanvas(canvas);
                const dejaPeuple = flocons.length > 0;
                while (flocons.length < cibleFlocons) {
                    flocons.push(creerFlocon(dims.w, dims.h, dejaPeuple));
                }
                if (flocons.length > cibleFlocons) {
                    flocons.length = cibleFlocons;
                }
            }

            function lecteurVideoOuvert() {
                return Boolean(doc.querySelector(".lecteur-ba-calque:not([hidden])"));
            }

            function doitAnimer() {
                if (!modeNoelActif) return false;
                if (MEDIA_REDUIT.matches) return false;
                if (doc.hidden || lecteurVideoOuvert()) return false;
                return true;
            }

            function arreterBoucle(effacerCanvas) {
                if (animationId !== null) {
                    parentWin.cancelAnimationFrame(animationId);
                    animationId = null;
                }
                if (effacerCanvas) {
                    const canvas = doc.getElementById("zeste-neige-canvas");
                    if (canvas) {
                        const ctx = canvas.getContext("2d");
                        if (ctx) {
                            ctx.clearRect(0, 0, dims.w, dims.h);
                        }
                    }
                }
            }

            function boucleNeige() {
                if (!doitAnimer()) {
                    arreterBoucle(!modeNoelActif);
                    return;
                }
                const canvas = obtenirOuCreerCanvas();
                const ctx = canvas.getContext("2d");
                if (!ctx) return;

                ctx.clearRect(0, 0, dims.w, dims.h);

                for (let i = 0; i < flocons.length; i++) {
                    const p = flocons[i];
                    p.phase += p.freq;
                    p.x += p.vxBase + Math.sin(p.phase) * p.amp;
                    p.y += p.vy;

                    ctx.beginPath();
                    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                    ctx.fillStyle = "rgba(255, 255, 255, " + p.opacite.toFixed(2) + ")";
                    ctx.fill();

                    if (p.y > dims.h + 24) {
                        p.y = -14;
                        p.x = Math.random() * dims.w;
                    }
                    if (p.x > dims.w + 20) p.x = -20;
                    if (p.x < -20) p.x = dims.w + 20;
                }

                animationId = parentWin.requestAnimationFrame(boucleNeige);
            }

            function synchroniserAnimation() {
                if (modeNoelActif) {
                    assurerDecorationsNoel();
                }
                if (doitAnimer()) {
                    if (flocons.length === 0) {
                        peuplerFlocons(cibleFloconsNormal());
                    }
                    if (animationId === null) {
                        animationId = parentWin.requestAnimationFrame(boucleNeige);
                    }
                } else {
                    arreterBoucle(!modeNoelActif);
                }
            }

            function afficherBandeauMessage(texte, dureeMs) {
                let bandeau = doc.getElementById("zeste-bandeau-noel-ee");
                if (!bandeau) {
                    bandeau = doc.createElement("div");
                    bandeau.id = "zeste-bandeau-noel-ee";
                    bandeau.className = "bandeau-noel-ee";
                    bandeau.setAttribute("role", "status");
                    bandeau.setAttribute("aria-live", "polite");
                    doc.body.appendChild(bandeau);
                }
                bandeau.textContent = texte;
                bandeau.classList.add("visible");
                if (timerBandeau) parentWin.clearTimeout(timerBandeau);
                timerBandeau = parentWin.setTimeout(function () {
                    bandeau.classList.remove("visible");
                }, dureeMs);
            }

            function mesurerEspaceNavbar() {
                const navbar = doc.querySelector('[data-testid="stHorizontalBlock"]:has(.nav-logo)');
                if (!navbar) return null;
                const logoWrap = navbar.querySelector(".nav-logo-wrap") || navbar.querySelector("a.nav-logo");
                const logoLien = navbar.querySelector("a.nav-logo") || logoWrap;
                const colRecherche = navbar.querySelector(":scope > div:nth-child(2)");
                if (!logoWrap || !colRecherche) return null;
                const navRect = navbar.getBoundingClientRect();
                const logoRect = logoWrap.getBoundingClientRect();
                const lienRect = logoLien ? logoLien.getBoundingClientRect() : logoRect;
                const searchRect = colRecherche.getBoundingClientRect();
                return {
                    navbar: navbar,
                    navRect: navRect,
                    logoRect: logoRect,
                    lienRect: lienRect,
                    searchRect: searchRect,
                    largeurEspace: searchRect.left - logoRect.right,
                };
            }

            function estDansZoneSecrete(e) {
                const cible = e.target;
                if (cible && cible.closest && cible.closest("a, button, input, iframe")) {
                    return false;
                }
                const mesures = mesurerEspaceNavbar();
                const largeurFenetre = parentWin.innerWidth || doc.documentElement.clientWidth || 1280;
                const espaceSuffisant =
                    largeurFenetre > 768 &&
                    mesures &&
                    Math.abs(mesures.logoRect.top - mesures.searchRect.top) < 30 &&
                    mesures.largeurEspace >= 24;

                if (espaceSuffisant) {
                    return (
                        e.clientX > mesures.logoRect.right + 4 &&
                        e.clientX < mesures.searchRect.left - 4 &&
                        e.clientY >= mesures.navRect.top &&
                        e.clientY <= mesures.navRect.bottom
                    );
                }
                if (cible && cible.closest && cible.closest(".pied-marque-secret")) {
                    return true;
                }
                if (largeurFenetre <= 768 && mesures) {
                    return (
                        e.clientX > mesures.lienRect.right + 4 &&
                        e.clientX <= mesures.navRect.right &&
                        e.clientY >= mesures.navRect.top &&
                        e.clientY <= mesures.lienRect.bottom + 6
                    );
                }
                return false;
            }

            function jouerCarillonBasculeNoel(active) {
                if (!parentWin.__zesteSonsActifs) return;
                if (typeof parentWin.__zesteObtenirChaineAudio !== "function") return;
                const chaine = parentWin.__zesteObtenirChaineAudio();
                if (!chaine || !chaine.ctx || !chaine.sortie) return;

                const ctx = chaine.ctx;
                const sortie = chaine.sortie;
                // « Jingle Bells » (1857, domaine public), octave aiguë
                const DO6 = 1046.5;
                const RE6 = 1174.66;
                const MI6 = 1318.51;
                const SOL6 = 1567.98;
                const NOIRE = 0.165;

                const sequence = active
                    ? [
                        [0, MI6, 1], [1, MI6, 1], [2, MI6, 2],
                        [4, MI6, 1], [5, SOL6, 1], [6, DO6, 1.5], [7.5, RE6, 0.5], [8, MI6, 3.6],
                    ]
                    : [
                        [0, MI6, 1], [1, MI6, 1], [2, MI6, 2],
                    ];

                const gainNote = active ? 0.115 : 0.065;
                const volGrelot = active ? 0.04 : 0.02;
                const nbTemps = active ? 9 : 4;
                const t0 = ctx.currentTime + 0.02;

                // Tampon unique de grelot (bruit blanc court filtré aigu) rejoué sur chaque temps
                const dureeGrelot = 0.045;
                const nbEchantillons = Math.max(1, Math.floor(ctx.sampleRate * dureeGrelot));
                const tamponGrelot = ctx.createBuffer(1, nbEchantillons, ctx.sampleRate);
                const canal = tamponGrelot.getChannelData(0);
                for (let i = 0; i < nbEchantillons; i++) {
                    canal[i] = Math.random() * 2 - 1;
                }

                for (let k = 0; k < nbTemps; k++) {
                    const tBeat = t0 + k * NOIRE;
                    const src = ctx.createBufferSource();
                    src.buffer = tamponGrelot;

                    const filtre = ctx.createBiquadFilter();
                    filtre.type = "bandpass";
                    filtre.frequency.setValueAtTime(6500, tBeat);
                    filtre.Q.setValueAtTime(3.2, tBeat);

                    const gainGrelot = ctx.createGain();
                    gainGrelot.gain.setValueAtTime(0.0001, tBeat);
                    gainGrelot.gain.linearRampToValueAtTime(volGrelot, tBeat + 0.004);
                    gainGrelot.gain.exponentialRampToValueAtTime(0.0001, tBeat + dureeGrelot);

                    src.connect(filtre);
                    filtre.connect(gainGrelot);
                    gainGrelot.connect(sortie);
                    src.start(tBeat);
                    src.stop(tBeat + dureeGrelot);
                }

                for (let i = 0; i < sequence.length; i++) {
                    const debut = t0 + sequence[i][0] * NOIRE;
                    const freq = sequence[i][1];
                    const duree = Math.max(0.2, sequence[i][2] * NOIRE * 1.15);

                    const porteur = ctx.createOscillator();
                    const modulateur = ctx.createOscillator();
                    const gainMod = ctx.createGain();
                    const gainEnv = ctx.createGain();

                    porteur.type = "sine";
                    porteur.frequency.setValueAtTime(freq, debut);

                    modulateur.type = "sine";
                    modulateur.frequency.setValueAtTime(freq * 2.0, debut);
                    gainMod.gain.setValueAtTime(freq * (active ? 0.42 : 0.25), debut);
                    gainMod.gain.exponentialRampToValueAtTime(0.001, debut + 0.11);

                    modulateur.connect(gainMod);
                    gainMod.connect(porteur.frequency);

                    gainEnv.gain.setValueAtTime(0.0001, debut);
                    gainEnv.gain.linearRampToValueAtTime(gainNote, debut + 0.008);
                    gainEnv.gain.exponentialRampToValueAtTime(0.0001, debut + duree);

                    porteur.connect(gainEnv);
                    gainEnv.connect(sortie);

                    modulateur.start(debut);
                    modulateur.stop(debut + 0.13);
                    porteur.start(debut);
                    porteur.stop(debut + duree + 0.02);
                }
            }

            function basculerModeNoel() {
                modeNoelActif = !modeNoelActif;
                ecrireBoolStorage(CLE_MODE_NOEL, modeNoelActif);
                appliquerClasseModeNoel();
                if (!modeNoelActif) {
                    flocons = [];
                } else {
                    peuplerFlocons(cibleFloconsNormal());
                }
                synchroniserAnimation();

                const sync = parentWin.__zesteSyncNavigation;
                if (sync) {
                    const params = new URLSearchParams(parentWin.location.search);
                    const surAccueil =
                        !params.get("film") &&
                        params.get("page") !== "ma-liste" &&
                        Boolean(doc.querySelector(".accueil-categories-conteneur"));
                    const etat = parentWin.__zesteEtatNavigation || sync.lireEtatDepuisUrl();
                    if (modeNoelActif) {
                        if (surAccueil) {
                            etat.categorie = "noel";
                            etat.page_cat = 1;
                        }
                    } else if (etat.categorie === "noel") {
                        etat.categorie = sync.categorieParDefautActive
                            ? sync.categorieParDefautActive()
                            : "affiche";
                        etat.page_cat = 1;
                    }
                    parentWin.__zesteEtatNavigation = etat;
                    sync.appliquerEtatAuDom(etat);
                }

                jouerCarillonBasculeNoel(modeNoelActif);
                afficherBandeauMessage(
                    modeNoelActif ? "Mode Noël activé" : "Mode Noël désactivé",
                    2500
                );
            }

            function surMouseDownSecret(e) {
                if (estDansZoneSecrete(e)) {
                    e.preventDefault();
                }
            }

            function surClicNoel(e) {
                if (!estDansZoneSecrete(e)) return;
                const sel = parentWin.getSelection ? parentWin.getSelection() : null;
                if (sel && sel.removeAllRanges) sel.removeAllRanges();
                const maintenantSecret = performance.now();
                clicsSecret = clicsSecret.filter(function (t) {
                    return maintenantSecret - t <= 1500;
                });
                clicsSecret.push(maintenantSecret);
                if (clicsSecret.length >= 3) {
                    clicsSecret = [];
                    basculerModeNoel();
                }
            }

            function surResize() {
                const canvas = doc.getElementById("zeste-neige-canvas");
                if (canvas) {
                    dims = redimensionnerCanvas(canvas);
                }
                if (modeNoelActif) {
                    peuplerFlocons(cibleFloconsNormal());
                }
            }

            if (parentWin.__zesteNoelNettoyage) {
                parentWin.__zesteNoelNettoyage();
            }

            doc.addEventListener("mousedown", surMouseDownSecret, false);
            doc.addEventListener("click", surClicNoel, false);
            doc.addEventListener("visibilitychange", synchroniserAnimation);
            parentWin.addEventListener("resize", surResize);
            if (MEDIA_REDUIT.addEventListener) {
                MEDIA_REDUIT.addEventListener("change", synchroniserAnimation);
            }

            if (typeof MutationObserver !== "undefined") {
                observer = new MutationObserver(synchroniserAnimation);
                observer.observe(doc.body, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ["hidden"],
                });
            }

            parentWin.__zesteNoelNettoyage = function () {
                arreterBoucle(true);
                if (timerBandeau) parentWin.clearTimeout(timerBandeau);
                if (observer) observer.disconnect();
                doc.removeEventListener("mousedown", surMouseDownSecret, false);
                doc.removeEventListener("click", surClicNoel, false);
                doc.removeEventListener("visibilitychange", synchroniserAnimation);
                parentWin.removeEventListener("resize", surResize);
                if (MEDIA_REDUIT.removeEventListener) {
                    MEDIA_REDUIT.removeEventListener("change", synchroniserAnimation);
                }
            };

            appliquerClasseModeNoel();
            synchroniserAnimation();
        })();
        </script>
        """,
        height=0,
    )


programme_semaine = calculer_programme_complet(data)

# 1. Barre de navigation sombre commune à toutes les pages
col_logo, col_recherche, col_programme, col_catalogue, col_ma_liste, col_hasard, col_son = st.columns(
    [1.9, 2.85, 1.05, 1.0, 1.15, 1.35, 0.45],
    vertical_alignment="center",
)

with col_logo:
    url_logo = html.escape(lien_interne(categorie=CATEGORIE_ACCUEIL_DEFAUT, page_cat=0), quote=True)
    if MODE_NOEL_DISPONIBLE:
        mascotte_html = f'<span class="nav-logo-mascotte">{SVG_ORANGE}{SVG_ORANGE_NOEL}</span>'
    else:
        mascotte_html = SVG_ORANGE
    texte_logo_html = f"<span>{html.escape(NOM_CINEMA)}</span>"
    st.markdown(
        '<div class="nav-logo-wrap">'
        f'<a class="nav-logo" href="{url_logo}" target="_self">'
        f'<span class="nav-logo-contenu">{mascotte_html}{texte_logo_html}</span>'
        "</a></div>",
        unsafe_allow_html=True,
    )

with col_recherche:
    if page_active == "catalogue":
        q_url_nav = str(st.query_params.get("q", "")).strip()
        if "cat_q_url_sync" not in st.session_state:
            st.session_state["cat_q_url_sync"] = q_url_nav
        elif st.session_state["cat_q_url_sync"] != q_url_nav:
            st.session_state["cat_q_url_sync"] = q_url_nav
            st.session_state["compteur_recherche_catalogue"] += 1

        cle_init_cat = f"cat_q_init_{st.session_state['compteur_recherche_catalogue']}"
        if cle_init_cat not in st.session_state:
            st.session_state[cle_init_cat] = q_url_nav

        def rechercher_catalogue_en_direct(texte):
            """Met à jour ?q= en direct (et remet à 48 films) sans faire défiler la page."""
            q_propre = str(texte).strip()
            if q_propre:
                st.query_params["q"] = q_propre
            elif "q" in st.query_params:
                del st.query_params["q"]
            for cle_obs in ("n", "p"):
                if cle_obs in st.query_params:
                    del st.query_params[cle_obs]
            st.session_state["cat_q_url_sync"] = q_propre
            st.session_state["cat_ignorer_retour_scroll"] = True
            return []

        def reinitialiser_recherche_catalogue():
            """Efface ?q= au clic sur ✕ et réinitialise le champ sans faire défiler la page."""
            for cle_obs in ("q", "n", "p"):
                if cle_obs in st.query_params:
                    del st.query_params[cle_obs]
            st.session_state["cat_q_url_sync"] = ""
            st.session_state["cat_ignorer_retour_scroll"] = True
            st.session_state["compteur_recherche_catalogue"] += 1
            st.session_state[f"cat_q_init_{st.session_state['compteur_recherche_catalogue']}"] = ""

        st_searchbox(
            rechercher_catalogue_en_direct,
            placeholder="Rechercher dans le catalogue…",
            default_searchterm=st.session_state[cle_init_cat],
            debounce=300,
            rerun_on_update=True,
            edit_after_submit="current",
            reset_function=reinitialiser_recherche_catalogue,
            style_overrides={
                "clear": {"clearable": "always"},
                "dropdown": {"width": 0, "height": 0},
                "searchbox": {
                    "control": {"minHeight": "40px", "height": "40px"},
                    "optionEmpty": "hidden",
                    "menuList": {
                        "display": "none",
                        "padding": 0,
                        "margin": 0,
                        "maxHeight": 0,
                        "border": "none",
                    },
                },
            },
            key=f"recherche_catalogue_{st.session_state['compteur_recherche_catalogue']}",
        )
    else:
        resultat_recherche = st_searchbox(
            rechercher_films,
            placeholder="Tapez le titre d'un film que vous avez aimé…",
            style_overrides={
                "searchbox": {
                    "control": {"minHeight": "40px", "height": "40px"},
                    "optionEmpty": "hidden",
                    "menuList": {"padding": 0, "maxHeight": "280px"},
                }
            },
            key=f"recherche_film_{st.session_state['compteur_recherche']}",
        )
        if resultat_recherche is not None:
            selectionner_film(int(resultat_recherche))
            st.rerun()

with col_programme:
    url_programme = html.escape(lien_interne(page="programme"), quote=True)
    classe_nav_prog = "nav-programme actif" if page_active == "programme" else "nav-programme"
    st.markdown(
        '<div class="nav-programme-wrap">'
        f'<a class="{classe_nav_prog}" href="{url_programme}" target="_self">'
        f"{SVG_PROGRAMME}<span>Programme</span>"
        "</a></div>",
        unsafe_allow_html=True,
    )

with col_catalogue:
    url_catalogue = html.escape(lien_interne(page="catalogue"), quote=True)
    classe_nav_cat = "nav-catalogue actif" if page_active == "catalogue" else "nav-catalogue"
    st.markdown(
        '<div class="nav-catalogue-wrap">'
        f'<a class="{classe_nav_cat}" href="{url_catalogue}" target="_self">'
        f"{SVG_CATALOGUE}<span>Catalogue</span>"
        "</a></div>",
        unsafe_allow_html=True,
    )

with col_ma_liste:
    url_ma_liste = html.escape(lien_interne(page="ma-liste"), quote=True)
    classe_nav_liste = "nav-ma-liste actif" if page_active == "ma-liste" else "nav-ma-liste"
    icone_nav_liste = SVG_COEUR_PLEIN if favoris_actifs else SVG_COEUR_VIDE
    st.markdown(
        '<div class="nav-ma-liste-wrap">'
        f'<a class="{classe_nav_liste}" href="{url_ma_liste}" target="_self">'
        f"{icone_nav_liste}<span>Ma liste ({len(favoris_actifs)})</span>"
        "</a></div>",
        unsafe_allow_html=True,
    )

with col_hasard:
    st.markdown('<span class="ancrage-hasard"></span>', unsafe_allow_html=True)
    if st.button("Un zeste de hasard", type="primary"):
        bons_films = data[data["note_imdb"] >= 7].index.tolist()
        if bons_films:
            selectionner_film(int(random.choice(bons_films)))
            st.rerun()

with col_son:
    classe_son = "ancrage-son-on" if st.session_state["sons_actifs"] else "ancrage-son-off"
    st.markdown(f'<span class="{classe_son}"></span>', unsafe_allow_html=True)
    if st.button("\u200b", key="bouton_son", help="Activer ou couper les sons discrets"):
        st.session_state["sons_actifs"] = not st.session_state["sons_actifs"]
        st.rerun()

# Page « Programme » (?page=programme)
if page_active == "programme":
    mer_str = formater_date_fr(programme_semaine["date_mercredi"])
    mar_str = formater_date_fr(programme_semaine["date_mardi"])
    nb_films_prog = len(programme_semaine["films"])

    onglets_html = ['<div class="programme-onglets" aria-label="Jours de la semaine">']
    for jour_info in programme_semaine["jours"]:
        est_auj = jour_info["est_aujourdhui"]
        classe_onglet = "programme-jour-onglet"
        if est_auj:
            classe_onglet += " actif est-aujourd-hui"
            tag_haut = "AUJ."
            nom_bas = jour_info["label_court"]
        else:
            d_jour = jour_info["date"]
            tag_haut = JOURS_COURTS_FR[d_jour.weekday()].upper()
            nom_bas = str(d_jour.day)
        onglets_html.append(
            f'<button type="button" class="{classe_onglet}" '
            f'data-jour="{html.escape(jour_info["iso"], quote=True)}" '
            f'aria-pressed="{"true" if est_auj else "false"}">'
            f'<span class="programme-jour-tag">{html.escape(tag_haut)}</span>'
            f'<span class="programme-jour-nom">{html.escape(nom_bas)}</span>'
            "</button>"
        )
    onglets_html.append("</div>")

    entete_html = (
        '<div class="programme-entete">'
        '<div class="programme-entete-titres">'
        "<h2>Cette semaine au Zeste</h2>"
        f'<p class="programme-sous-titre">Du {html.escape(mer_str)} au {html.escape(mar_str)} · {nb_films_prog} films · 2 salles</p>'
        "</div>"
        + "".join(onglets_html)
        + "</div>"
    )

    films_par_id_prog = data.drop_duplicates(subset="id_imdb").set_index("id_imdb")
    now_paris = programme_semaine["maintenant_paris"]
    now_min_paris = now_paris.hour * 60 + now_paris.minute

    groupes_html = []
    for jour_info in programme_semaine["jours"]:
        est_auj = jour_info["est_aujourdhui"]
        est_passe = jour_info["date"] < programme_semaine["aujourd_hui"]
        attr_hidden = "" if est_auj else " hidden"
        temps_fort_id = jour_info.get("temps_fort_id")
        films_jour = jour_info["films_du_jour"][:8]
        films_ordonnes_grille = sorted(
            films_jour,
            key=lambda f: 0 if f["id_imdb"] == temps_fort_id else 1,
        )
        cartes_grille = []
        for idx_carte, prog_info in enumerate(films_ordonnes_grille):
            fid = prog_info["id_imdb"]
            if fid not in films_par_id_prog.index:
                continue
            film_row = films_par_id_prog.loc[fid]
            seances_jour = jour_info["seances_par_film"].get(fid, [])
            prochaine_txt = obtenir_prochaine_seance_apres_jour(
                programme_semaine, fid, jour_info["date"]
            )
            cartes_grille.append(
                construire_carte_programme_html(
                    film_row,
                    prog_info,
                    seances_jour,
                    jour_info["iso"],
                    est_aujourdhui=est_auj,
                    est_jour_passe=est_passe,
                    now_min=now_min_paris,
                    index_carte=idx_carte,
                    est_temps_fort=(fid == temps_fort_id),
                    prochaine_seance_txt=prochaine_txt,
                )
            )

        nb_cols_jour = 3 if len(cartes_grille) <= 6 else 4
        groupes_html.append(
            f'<div class="programme-jour-groupe" data-jour="{html.escape(jour_info["iso"], quote=True)}"{attr_hidden}>'
            f'<div class="programme-grille" style="--nb-cols: {nb_cols_jour};">'
            + "".join(cartes_grille)
            + "</div></div>"
        )

    st.markdown(
        '<div class="programme-page">'
        + entete_html
        + "".join(groupes_html)
        + '<p class="programme-mention-demo">Programmation fictive — projet de démonstration.</p>'
        + "</div>",
        unsafe_allow_html=True,
    )
# Page « Catalogue » (?page=catalogue)
elif page_active == "catalogue":
    top_genres = obtenir_top_genres_catalogue(data, limite=8)
    codes_epoques_valides = [nom for nom, _, _ in EPOQUES_CATALOGUE]
    code_vers_genre_fr = dict(top_genres)
    genre_fr_vers_code = {lib: code for code, lib in top_genres}

    origine_url = str(st.query_params.get("origine", "tous")).strip()
    if origine_url not in ORIGINES_CATALOGUE:
        origine_url = "tous"

    tri_url = str(st.query_params.get("tri", "pop")).strip()
    if tri_url not in TRIS_CATALOGUE:
        tri_url = "pop"

    epoques_brut = str(st.query_params.get("epoques", "")).strip()
    epoques_url = []
    for morceau in epoques_brut.split(","):
        val = morceau.strip()
        if val in codes_epoques_valides and val not in epoques_url:
            epoques_url.append(val)

    genres_brut = str(st.query_params.get("genres", "")).strip()
    genres_url = []
    for morceau in genres_brut.split(","):
        val = morceau.strip()
        if val in code_vers_genre_fr and val not in genres_url:
            genres_url.append(val)
        elif val in genre_fr_vers_code and genre_fr_vers_code[val] not in genres_url:
            genres_url.append(genre_fr_vers_code[val])

    try:
        n_url = int(st.query_params.get("n", FILMS_PAR_LOT_CATALOGUE))
    except (TypeError, ValueError):
        n_url = FILMS_PAR_LOT_CATALOGUE
    n_url = max(FILMS_PAR_LOT_CATALOGUE, n_url)

    signature_url = (origine_url, tuple(epoques_url), tuple(genres_url), tri_url)
    if (
        "cat_origine" not in st.session_state
        or "cat_epoques" not in st.session_state
        or "cat_genres" not in st.session_state
        or "cat_tri" not in st.session_state
        or st.session_state.get("cat_filtres_sync") != signature_url
    ):
        st.session_state["cat_origine"] = ORIGINES_CATALOGUE[origine_url]
        st.session_state["cat_epoques"] = list(epoques_url)
        st.session_state["cat_genres"] = [code_vers_genre_fr[c] for c in genres_url]
        st.session_state["cat_tri"] = TRIS_CATALOGUE[tri_url]
        st.session_state["cat_filtres_sync"] = signature_url

    libelle_vers_origine = {v: k for k, v in ORIGINES_CATALOGUE.items()}
    libelle_vers_tri = {v: k for k, v in TRIS_CATALOGUE.items()}

    def appliquer_filtres_catalogue():
        """Met à jour uniquement les filtres, réinitialise ?n= et recadre si la barre est hors écran."""
        orig_lib = st.session_state.get("cat_origine") or ORIGINES_CATALOGUE["tous"]
        st.session_state["cat_origine"] = orig_lib
        orig_code = libelle_vers_origine.get(orig_lib, "tous")

        ep_sel = [e for e in (st.session_state.get("cat_epoques") or []) if e in codes_epoques_valides]
        gen_sel = [
            genre_fr_vers_code[lib]
            for lib in (st.session_state.get("cat_genres") or [])
            if lib in genre_fr_vers_code
        ]
        tri_code = libelle_vers_tri.get(st.session_state.get("cat_tri"), "pop")

        if orig_code != "tous":
            st.query_params["origine"] = orig_code
        elif "origine" in st.query_params:
            del st.query_params["origine"]

        if ep_sel:
            st.query_params["epoques"] = ",".join(ep_sel)
        elif "epoques" in st.query_params:
            del st.query_params["epoques"]

        if gen_sel:
            st.query_params["genres"] = ",".join(gen_sel)
        elif "genres" in st.query_params:
            del st.query_params["genres"]

        if tri_code != "pop":
            st.query_params["tri"] = tri_code
        elif "tri" in st.query_params:
            del st.query_params["tri"]

        for cle_obs in ("n", "p"):
            if cle_obs in st.query_params:
                del st.query_params[cle_obs]

        st.session_state["cat_scroll_haut"] = True
        st.session_state["cat_filtres_sync"] = (orig_code, tuple(ep_sel), tuple(gen_sel), tri_code)

    origine_active = libelle_vers_origine.get(
        st.session_state["cat_origine"] or ORIGINES_CATALOGUE["tous"],
        "tous",
    )
    epoques_actives = [e for e in (st.session_state["cat_epoques"] or []) if e in codes_epoques_valides]
    genres_actifs = [
        genre_fr_vers_code[lib]
        for lib in (st.session_state["cat_genres"] or [])
        if lib in genre_fr_vers_code
    ]
    tri_actif = libelle_vers_tri.get(st.session_state["cat_tri"], "pop")

    q_url = str(st.query_params.get("q", "")).strip()

    films_catalogue = filtrer_et_trier_catalogue(
        data,
        origine_active,
        epoques_actives,
        genres_actifs,
        tri_actif,
        recherche=q_url,
    )
    nb_trouves = len(films_catalogue)
    n_affiches = min(nb_trouves, n_url) if nb_trouves > 0 else 0
    libelle_trouves = formater_compteur_catalogue(n_affiches, nb_trouves)
    filtres_actifs = (
        origine_active != "tous"
        or bool(epoques_actives)
        or bool(genres_actifs)
        or tri_actif != "pop"
        or bool(q_url)
    )
    lien_reinit_html = (
        f'<a class="catalogue-reinit" href="{html.escape(lien_interne(page="catalogue"), quote=True)}" target="_self">'
        "<span>Réinitialiser</span></a>"
        if filtres_actifs
        else ""
    )

    st.markdown(
        '<div class="catalogue-entete">'
        '<div class="catalogue-entete-gauche">'
        "<h2>Catalogue</h2>"
        f'<p class="catalogue-compteur">{libelle_trouves}</p>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    with st.container(horizontal=True, vertical_alignment="center", key="catalogue_filtres"):
        st.markdown('<span class="catalogue-label-inline">ORIGINE</span>', unsafe_allow_html=True)
        with st.container(key="catalogue_origine"):
            st.segmented_control(
                "Origine",
                list(ORIGINES_CATALOGUE.values()),
                selection_mode="single",
                label_visibility="collapsed",
                key="cat_origine",
                on_change=appliquer_filtres_catalogue,
            )
        masque_prod_fr = _masque_production_francaise(data)
        nb_prod_fr = int(masque_prod_fr.sum())
        nb_prod_intl = int(len(data) - nb_prod_fr)
        nb_prod_fr_txt = f"{nb_prod_fr:,}".replace(",", " ")
        nb_prod_intl_txt = f"{nb_prod_intl:,}".replace(",", " ")
        ligne_info_fr = (
            "Productions françaises : films dont la France fait partie des pays de production, "
            f"coproductions incluses ({nb_prod_fr_txt} films)."
        )
        ligne_info_intl = f"Internationales : {nb_prod_intl_txt} films."
        aria_info_origine = html.escape(f"{ligne_info_fr} {ligne_info_intl}", quote=True)
        st.markdown(
            '<span class="catalogue-origine-info" tabindex="0" '
            f'aria-label="{aria_info_origine}">'
            '<svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" '
            'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="8" cy="8" r="6.5"/>'
            '<line x1="8" y1="7.2" x2="8" y2="11.2"/>'
            '<circle cx="8" cy="4.8" r="0.6" fill="currentColor" stroke="none"/>'
            "</svg>"
            '<span class="catalogue-origine-infobulle" role="tooltip">'
            f"{html.escape(ligne_info_fr)}<br>{html.escape(ligne_info_intl)}"
            "</span>"
            "</span>",
            unsafe_allow_html=True,
        )
        st.markdown('<span class="catalogue-label-inline">ÉPOQUE</span>', unsafe_allow_html=True)
        with st.container(key="catalogue_epoques"):
            st.pills(
                "Époque",
                codes_epoques_valides,
                selection_mode="multi",
                label_visibility="collapsed",
                key="cat_epoques",
                on_change=appliquer_filtres_catalogue,
            )
        with st.container(key="catalogue_tri"):
            st.selectbox(
                "Trier",
                list(TRIS_CATALOGUE.values()),
                key="cat_tri",
                label_visibility="collapsed",
                format_func=lambda val: f"Trier : {val}",
                on_change=appliquer_filtres_catalogue,
            )

    with st.container(horizontal=True, vertical_alignment="center", key="catalogue_ambiance"):
        st.markdown('<span class="catalogue-label-inline">AMBIANCE</span>', unsafe_allow_html=True)
        with st.container(key="catalogue_genres"):
            st.pills(
                "Ambiance",
                [lib for _, lib in top_genres],
                selection_mode="multi",
                label_visibility="collapsed",
                key="cat_genres",
                on_change=appliquer_filtres_catalogue,
            )
        if lien_reinit_html:
            st.markdown(lien_reinit_html, unsafe_allow_html=True)

    films_restants_cat = []
    if films_catalogue.empty:
        if q_url:
            titre_vide = f"Aucun film ne correspond à « {html.escape(q_url)} »"
            texte_vide = (
                "Essayez un autre titre, réalisateur, acteur, ou élargissez vos filtres."
            )
        else:
            titre_vide = "Aucun film ne correspond à ces filtres"
            texte_vide = "Retirez une décennie ou un genre pour élargir votre sélection."
        st.markdown(
            '<div class="ma-liste-vide">'
            f'<p class="ma-liste-vide-titre">{titre_vide}</p>'
            f'<p class="ma-liste-vide-texte">{texte_vide}</p>'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        films_initiaux = films_catalogue.iloc[:n_affiches]
        films_restants_cat = serialiser_lot_catalogue(films_catalogue.iloc[n_affiches:])
        cartes_catalogue = [
            construire_carte_catalogue_html(film)
            for film in films_initiaux.to_dict("records")
        ]
        attr_masque = "" if films_restants_cat else " hidden"
        st.markdown(
            '<div class="grille-catalogue">' + "".join(cartes_catalogue) + "</div>"
            f'<div class="catalogue-sentinelle" aria-hidden="true"{attr_masque}></div>'
            f'<div class="catalogue-plus-conteneur"{attr_masque}>'
            '<button type="button" class="catalogue-bouton-plus">Afficher plus de films</button>'
            "</div>",
            unsafe_allow_html=True,
        )
# Page « Ma liste » (?page=ma-liste)
elif page_active == "ma-liste":
    nb_favoris = len(favoris_actifs)
    libelle_compteur = f"{nb_favoris} film" if nb_favoris <= 1 else f"{nb_favoris} films"
    st.markdown(
        '<div class="ma-liste-entete">'
        '<div class="catalogue-entete-gauche">'
        "<h2>Ma liste</h2>"
        f'<p class="ma-liste-compteur">{libelle_compteur}</p>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if not favoris_actifs:
        url_accueil = html.escape(lien_interne(), quote=True)
        st.markdown(
            '<div class="ma-liste-vide">'
            f'<div class="ma-liste-vide-icone">{SVG_COEUR_PLEIN}</div>'
            '<p class="ma-liste-vide-titre">Votre liste est encore vide</p>'
            '<p class="ma-liste-vide-texte">'
            "Cliquez sur le cœur en haut à droite d'une affiche pour retrouver ici vos comédies préférées."
            "</p>"
            f'<a class="hero-bouton" href="{url_accueil}" target="_self">'
            "<span>Découvrir des films</span>"
            "</a>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        films_par_id = data.drop_duplicates(subset="id_imdb").set_index("id_imdb")
        films_favoris = films_par_id.loc[favoris_actifs].reset_index()
        positions_par_id = {}
        for pos_idx, fid in zip(data.index, data["id_imdb"]):
            if pd.notna(fid):
                positions_par_id.setdefault(str(fid), int(pos_idx))

        cartes_favoris = [
            construire_carte_catalogue_html(film, page_contexte="ma-liste", bouton_recos=True)
            for film in films_favoris.to_dict("records")
        ]

        caches_recos = []
        for film_fav in films_favoris.to_dict("records"):
            fav_id = str(film_fav.get("id_imdb"))
            pos_fav = positions_par_id.get(fav_id)
            if pos_fav is None:
                continue
            recos_fav = recommander(pos_fav, data, X, neighbors)
            cartes_recos = [
                construire_carte_catalogue_html(rec_film, page_contexte="ma-liste")
                for rec_film in recos_fav.to_dict("records")
            ]
            titre_fav = "" if pd.isna(film_fav.get("titre")) else str(film_fav.get("titre"))
            caches_recos.append(
                f'<div class="ma-liste-recos-cache" '
                f'data-fav-id="{html.escape(fav_id, quote=True)}" '
                f'data-fav-titre="{html.escape(titre_fav, quote=True)}" hidden>'
                '<div class="ma-liste-panneau-grille">'
                + "".join(cartes_recos)
                + "</div></div>"
            )

        panneau_html = (
            '<div id="zeste-ma-liste-panneau-reco" class="ma-liste-panneau-reco" hidden>'
            '<div class="ma-liste-panneau-entete">'
            '<div class="ma-liste-panneau-titres">'
            '<h3 class="ma-liste-panneau-titre">Parce que vous avez aimé '
            '<span class="ma-liste-panneau-nom"></span></h3>'
            '<p class="ma-liste-panneau-sous-titre">'
            "Recommandations calculées par notre modèle à partir de ce film"
            "</p>"
            "</div>"
            '<button type="button" class="ma-liste-panneau-fermer" '
            'aria-label="Fermer les recommandations">✕</button>'
            "</div>"
            '<div class="ma-liste-panneau-corps"></div>'
            "</div>"
        )

        st.markdown(
            '<div class="grille-catalogue grille-ma-liste-favoris">'
            + "".join(cartes_favoris)
            + panneau_html
            + "</div>"
            '<div class="ma-liste-recos-caches" hidden>'
            + "".join(caches_recos)
            + "</div>",
            unsafe_allow_html=True,
        )
# Page d'accueil façon streaming lorsqu'aucun film n'est sélectionné
elif page_active == "accueil":
    pos_affiche = tirer_film_affiche(data, ids_programme=programme_semaine["ids_programme"])
    id_hero = None
    if pos_affiche is not None:
        id_hero = str(data.iloc[pos_affiche]["id_imdb"])
        afficher_hero_affiche(data.iloc[pos_affiche])

    # Sous-ensembles des catégories (jusqu'à 20 films chacun, sans le film à l'affiche)
    df_a_la_affiche, mentions_seances_accueil = obtenir_films_a_la_affiche_accueil(
        data, programme_semaine, id_exclu=id_hero
    )
    masque_famille = data["genres"].str.contains("Family", na=False) | data[
        "genres"
    ].str.contains("Animation", na=False)
    categories = [
        ("affiche", "À l'affiche", None),
        ("fr", "Comédies françaises cultes", data[data["langue_originale"] == "fr"]),
        ("incontournables", "Incontournables", data),
        ("famille", "Pour toute la famille", data[masque_famille]),
    ]
    if MODE_NOEL_DISPONIBLE:
        df_noel = data[data["id_imdb"].astype(str).isin(FILMS_NOEL)]
        categories = [("noel", "Sélection de Noël", df_noel)] + categories

    films_par_categorie = {}
    for cle, _, df_cat in categories:
        if cle == "affiche":
            films_par_categorie[cle] = df_a_la_affiche
        else:
            films_par_categorie[cle] = obtenir_films_categorie(df_cat, id_exclu=id_hero, limite=20)
    films_categorie = films_par_categorie.get(categorie_active, pd.DataFrame())
    nb_pages = max(1, (len(films_categorie) + 3) // 4)
    page_courante = min(max(0, page_courante_url), nb_pages - 1)
    page_courante_url = page_courante
    st.session_state["page_categorie"] = page_courante

    # Barre des pastilles de catégorie à gauche + lien programme + pagination ‹ 1 / 5 › à droite
    if MODE_NOEL_DISPONIBLE:
        cols_cat = st.columns([1.65, 1.15, 2.05, 1.5, 1.75, 1.5, 0.38, 0.52, 0.38], vertical_alignment="center")
        nb_cols_cat = 5
        idx_lien_prog, idx_prec, idx_ind, idx_suiv = 5, 6, 7, 8
    else:
        cols_cat = st.columns([1.2, 2.1, 1.55, 1.8, 2.1, 0.4, 0.55, 0.4], vertical_alignment="center")
        nb_cols_cat = 4
        idx_lien_prog, idx_prec, idx_ind, idx_suiv = 4, 5, 6, 7

    for col_cat, (cle, libelle, _) in zip(cols_cat[:nb_cols_cat], categories):
        with col_cat:
            classe_ancrage = "ancrage-cat ancrage-cat-noel" if cle == "noel" else "ancrage-cat"
            st.markdown(f'<span class="{classe_ancrage}"></span>', unsafe_allow_html=True)
            url_cat = html.escape(lien_interne(categorie=cle, page_cat=0), quote=True)
            classe_cat = "cat-lien actif" if cle == categorie_active else "cat-lien"
            st.markdown(
                f'<a class="{classe_cat}" href="{url_cat}" target="_self" data-categorie="{html.escape(cle, quote=True)}">'
                f"<span>{html.escape(libelle)}</span>"
                "</a>",
                unsafe_allow_html=True,
            )

    with cols_cat[idx_lien_prog]:
        st.markdown('<span class="ancrage-cat-programme"></span>', unsafe_allow_html=True)
        url_prog_accueil = html.escape(lien_interne(page="programme"), quote=True)
        st.markdown(
            f'<a class="accueil-lien-programme" href="{url_prog_accueil}" target="_self">'
            f"{SVG_PROGRAMME}<span>Programme complet</span>"
            "</a>",
            unsafe_allow_html=True,
        )

    with cols_cat[idx_prec]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        prec_desactive = page_courante <= 0
        url_prec = html.escape(lien_interne(page_cat=max(0, page_courante - 1)), quote=True)
        classe_prec = "nav-page-lien desactive" if prec_desactive else "nav-page-lien"
        attrs_prec = ' aria-disabled="true" tabindex="-1"' if prec_desactive else ""
        st.markdown(
            f'<a class="{classe_prec}" href="{url_prec}" target="_self" data-nav-page="prec" '
            f'aria-label="Page précédente"{attrs_prec}>'
            "<span>‹</span>"
            "</a>",
            unsafe_allow_html=True,
        )

    with cols_cat[idx_ind]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="indicateur-page">{page_courante + 1} / {nb_pages}</div>',
            unsafe_allow_html=True,
        )

    with cols_cat[idx_suiv]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        suiv_desactive = page_courante >= nb_pages - 1
        url_suiv = html.escape(
            lien_interne(page_cat=min(nb_pages - 1, page_courante + 1)),
            quote=True,
        )
        classe_suiv = "nav-page-lien desactive" if suiv_desactive else "nav-page-lien"
        attrs_suiv = ' aria-disabled="true" tabindex="-1"' if suiv_desactive else ""
        st.markdown(
            f'<a class="{classe_suiv}" href="{url_suiv}" target="_self" data-nav-page="suiv" '
            f'aria-label="Page suivante"{attrs_suiv}>'
            "<span>›</span>"
            "</a>",
            unsafe_allow_html=True,
        )

    # Rendu unique des 3 catégories découpées en pages de 4 cartes (seule la page active est visible)
    blocs_categories = ['<div class="accueil-categories-conteneur">']
    for cle, _, _ in categories:
        df_cat = films_par_categorie[cle]
        if df_cat.empty:
            blocs_categories.append(
                f'<div class="groupe-categorie-page" data-categorie="{html.escape(cle, quote=True)}" '
                'data-page="1" hidden><div class="grille-cartes-accueil"></div></div>'
            )
            continue
        for indice_page, debut in enumerate(range(0, len(df_cat), 4)):
            est_actif = cle == categorie_active and indice_page == page_courante
            attr_hidden = "" if est_actif else " hidden"
            cartes_page = [
                construire_carte_film_html(
                    film,
                    lazy_image=(not est_actif),
                    mention_seance=(
                        mentions_seances_accueil.get(str(film["id_imdb"]))
                        if cle == "affiche"
                        else None
                    ),
                )
                for _, film in df_cat.iloc[debut : debut + 4].iterrows()
            ]
            blocs_categories.append(
                f'<div class="groupe-categorie-page" data-categorie="{html.escape(cle, quote=True)}" '
                f'data-page="{indice_page + 1}"{attr_hidden}>'
                '<div class="grille-cartes-accueil">'
                + "".join(cartes_page)
                + "</div></div>"
            )
    blocs_categories.append("</div>")
    st.markdown("\n".join(blocs_categories), unsafe_allow_html=True)
else:
    position_choisie = st.session_state["position_choisie"]
    film_choisi = data.iloc[position_choisie]

    recommandations = recommander(position_choisie, data, X, neighbors)

    # Grand bandeau sombre du film choisi sur toute la largeur (même style que l'accueil)
    id_film_choisi = str(film_choisi["id_imdb"])
    est_film_programme = id_film_choisi in programme_semaine["par_id"]
    prochaines_film = (
        obtenir_prochaines_seances_film(programme_semaine, id_film_choisi, limite=3)
        if est_film_programme
        else []
    )
    afficher_hero_affiche(
        film_choisi,
        mode_fiche=True,
        prochaines_seances=prochaines_film,
        est_programme=est_film_programme,
    )

    # 5 recommandations en dessous sur une ligne avec le même modèle de carte que l'accueil
    st.subheader(f"Vous avez aimé {film_choisi['titre']} ? Vous allez adorer…")
    st.caption("Cliquez sur une affiche pour explorer ce film")
    afficher_grille_films(
        recommandations,
        mode_reco=True,
        film_contexte=str(film_choisi["id_imdb"]),
    )

# Pied de page discret tout en bas à droite
texte_pied = (
    '<span class="pied-marque-secret">Données : IMDb · TMDB</span>'
    if MODE_NOEL_DISPONIBLE
    else "Données : IMDb · TMDB"
)
st.markdown(
    f'<div class="pied-de-page">{texte_pied}</div>',
    unsafe_allow_html=True,
)

# Activation des sons discrets, favoris, navigation des catégories et lecteur vidéo sans rechargement
injecter_sons(st.session_state["sons_actifs"])
injecter_gestion_favoris()
injecter_navigation_categories()
if page_active == "programme":
    injecter_navigation_programme()
elif page_active == "catalogue":
    injecter_defilement_catalogue(
        films_restants_cat,
        n_affiches,
        nb_trouves,
        scroll_haut=bool(st.session_state.pop("cat_scroll_haut", False)),
        ignorer_retour=bool(st.session_state.pop("cat_ignorer_retour_scroll", False)),
    )
elif page_active == "ma-liste" and favoris_actifs:
    injecter_panneau_ma_liste()
injecter_lecteur_bande_annonce()
injecter_animations_cinema()
if MODE_NOEL_DISPONIBLE:
    injecter_mode_noel()
