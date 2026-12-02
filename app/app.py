import base64
import html
import json
import math
import random
import time
import urllib.parse
from pathlib import Path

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
    '<ellipse cx="37.5" cy="51.5" rx="4.2" ry="5.6" fill="#5C4D3C"/>'
    '<path d="M55.5 53 Q63 42.5 70.5 52.5" fill="none" stroke="#5C4D3C" stroke-width="4.6" stroke-linecap="round"/>'
    '<path d="M31 67.5 Q50.5 83.5 70 66.5" fill="none" stroke="#5C4D3C" stroke-width="5" stroke-linecap="round"/>'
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
MAX_FAVORIS = 50
# Durée pendant laquelle le même film « À l'affiche » reste affiché à l'accueil (en secondes)
DUREE_A_L_AFFICHE_SECONDES = 120
# Mode Noël secret : True = activable par 3 clics rapides dans la zone secrète (éteint par défaut) ;
# False = aucun élément ni script de Noël n'est injecté (site strictement identique à la version sans Noël)
MODE_NOEL_DISPONIBLE = True
CATEGORIES_ACCUEIL_VALIDES = (
    {"noel", "incontournables", "fr", "famille"}
    if MODE_NOEL_DISPONIBLE
    else {"incontournables", "fr", "famille"}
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


def generer_pastilles_html(genres_texte):
    """Retourne les genres traduits sous forme de pastilles HTML <span>."""
    genres_fr = traduire_genres(genres_texte)
    if not genres_fr:
        return ""
    return "".join(
        f'<span class="pastille-genre">{html.escape(genre)}</span>'
        for genre in genres_fr.split(" · ")
        if genre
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
            padding: 0.9rem clamp(0.75rem, 1.5vw, 1.8rem) 0.15rem clamp(0.75rem, 1.5vw, 1.8rem);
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

        /* Retire le bloc invisible des sons et le conteneur CSS global du flux vertical */
        [data-testid="stElementContainer"]:has(iframe[height="0"]) {
            position: fixed;
            width: 0;
            height: 0;
            overflow: hidden;
            pointer-events: none;
        }
        [data-testid="stElementContainer"]:has(.ancrage-style-global) {
            display: none;
        }

        /* Disclaimer en bas à droite de la page, juste sous les cartes */
        [data-testid="stElementContainer"]:has(.pied-de-page) {
            margin-top: 0.35rem;
        }
        .pied-de-page {
            width: 100%;
            font-size: 0.78rem;
            color: #A89D8D;
            text-align: right;
            white-space: nowrap;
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
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.nav-ma-liste) [data-testid="stElementContainer"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) [data-testid="stElementContainer"]:has(button),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) [data-testid="stButton"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) [data-testid="stButton"],
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) [data-testid="stButton"],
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
        a.nav-ma-liste:hover,
        a.nav-ma-liste.actif,
        a.nav-ma-liste.actif:visited {
            background-color: rgba(252, 113, 56, 0.18);
            border-color: #FC7138;
            color: #FC7138;
        }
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
            inset: 0;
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
            font-size: clamp(0.78rem, 1.3vh, 0.9rem);
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .hero-titre {
            font-size: clamp(1.75rem, 4vh, 2.75rem);
            font-weight: 700;
            line-height: 1.06;
            color: #FFFFFF;
            margin: 0.2rem 0 0.3rem 0;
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
            margin-bottom: 0.45rem;
        }
        .st-key-hero_bandeau_fiche .st-key-hero_actions {
            margin-top: 0.7rem;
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
        [data-testid="stElementContainer"]:has(.ancrage-nav-page) {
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

        /* Page « Ma liste » : en-tête et état vide */
        .ma-liste-entete {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin: 0.25rem 0 0.75rem 0;
        }
        .ma-liste-entete h2 {
            margin: 0;
        }
        .ma-liste-compteur {
            color: #CBBFAD;
            font-size: 0.95rem;
            font-weight: 600;
            margin: 0;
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
        }
        @media (max-width: 1800px) and (max-height: 840px) {
            .carte-reco {
                height: clamp(255px, 35vh, 315px);
            }
            .carte-reco .affiche-enveloppe {
                height: clamp(115px, 16vh, 155px);
            }
        }
        /* Accueil desktop : colonne plein écran (100vh) pour que le bandeau remplisse tout l'espace libre */
        @media (min-width: 769px) and (min-height: 760px) {
            .block-container:has(.st-key-hero_bandeau) {
                box-sizing: border-box;
                height: 100vh;
                max-height: 100vh;
                padding: 0.75rem clamp(0.75rem, 1.5vw, 1.8rem) 0.35rem clamp(0.75rem, 1.5vw, 1.8rem);
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] {
                flex: 1 1 auto;
                min-height: 0;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.ancrage-style-global) {
                display: none;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > * {
                flex: 0 0 auto;
            }
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > .st-key-hero_bandeau,
            .block-container:has(.st-key-hero_bandeau) > [data-testid="stVerticalBlock"] > div:has(> .st-key-hero_bandeau) {
                flex: 1 1 0%;
                min-height: 300px;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau) .st-key-hero_bandeau {
                flex: 1 1 0%;
                height: 100%;
                min-height: 300px;
                margin-bottom: 0.25rem;
            }
            .block-container:has(.st-key-hero_bandeau) [data-testid="stElementContainer"]:has(.pied-de-page) {
                margin-top: 0;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) {
                box-sizing: border-box;
                height: 100vh;
                max-height: 100vh;
                padding: 0.75rem clamp(0.75rem, 1.5vw, 1.8rem) 0.35rem clamp(0.75rem, 1.5vw, 1.8rem);
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] {
                flex: 1 1 auto;
                min-height: 0;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.ancrage-style-global) {
                display: none;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > * {
                flex: 0 0 auto;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > .st-key-hero_bandeau_fiche,
            .block-container:has(.st-key-hero_bandeau_fiche) > [data-testid="stVerticalBlock"] > div:has(> .st-key-hero_bandeau_fiche) {
                flex: 1 1 0%;
                min-height: 235px;
                display: flex;
                flex-direction: column;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_bandeau_fiche {
                flex: 1 1 0%;
                height: 100%;
                min-height: 235px;
                margin-bottom: 0.25rem;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu,
            .block-container:has(.st-key-hero_bandeau_fiche) div:has(> .st-key-hero_contenu) {
                flex: 1 1 0%;
                min-height: 0;
                height: 100%;
                display: flex;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > [data-testid="stElementContainer"]:first-child {
                flex: 0 0 auto;
                height: 100%;
                aspect-ratio: 2 / 3;
                width: auto;
                min-height: 0;
                min-width: 0;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > [data-testid="stElementContainer"]:first-child > [data-testid="stMarkdown"],
            .block-container:has(.st-key-hero_bandeau_fiche) .st-key-hero_contenu > [data-testid="stElementContainer"]:first-child [data-testid="stMarkdownContainer"],
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-enveloppe,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche {
                width: 100%;
                height: 100%;
                min-height: 0;
                display: block;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche img,
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche .affiche-maison {
                width: 100%;
                height: 100%;
                max-height: 100%;
                aspect-ratio: 2 / 3;
                object-fit: cover;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) .hero-poster-fiche .affiche-maison {
                display: flex;
            }
            .block-container:has(.st-key-hero_bandeau_fiche) [data-testid="stElementContainer"]:has(.pied-de-page) {
                margin-top: 0;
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
            [data-testid="stHorizontalBlock"]:has(.nav-logo) a.nav-ma-liste {
                padding: 0 0.72rem;
                font-size: 0.86rem;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button {
                padding: 0 0.78rem;
                font-size: 0.86rem;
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
            .pied-de-page {
                white-space: normal;
                text-align: center;
                line-height: 1.4;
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
            .lecteur-ba-calque {
                animation: none;
            }
        }
        @media (max-width: 672px) {
            .grille-cartes-accueil {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 480px) {
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button p {
                font-size: 0;
                line-height: 0;
            }
            [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button p::after {
                content: "Hasard";
                font-size: 0.86rem;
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
            <style>
            html:not(.zeste-noel-actif) .icone-orange-noel,
            html:not(.zeste-noel-actif) .hero-branches-noel,
            html:not(.zeste-noel-actif) .hero-sapins-noel,
            html:not(.zeste-noel-actif) .nav-guirlande-noel,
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
            html.zeste-noel-actif [data-testid="stHorizontalBlock"]:has(.nav-logo) {
                margin-bottom: 1.75rem;
            }
            @media (min-width: 769px) {
                html.zeste-noel-actif .st-key-hero_bandeau,
                html.zeste-noel-actif .st-key-hero_bandeau_fiche {
                    padding-top: clamp(1.35rem, 2.2vh, 1.85rem);
                }
                html.zeste-noel-actif a.hero-poster img {
                    height: clamp(235px, 38vh, 460px);
                }
                html.zeste-noel-actif .ma-liste-entete {
                    padding-top: 0.9rem;
                }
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
                html.zeste-noel-actif [data-testid="stHorizontalBlock"]:has(.nav-logo) {
                    margin-bottom: 0.65rem;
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
                .hero-deco-pendule {
                    animation: none !important;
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
if "sons_actifs" not in st.session_state:
    st.session_state["sons_actifs"] = True
if "categorie_accueil" not in st.session_state:
    st.session_state["categorie_accueil"] = "incontournables"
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
categorie_active = categorie_url if categorie_url in CATEGORIES_ACCUEIL_VALIDES else "incontournables"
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
elif page_url == "ma-liste":
    page_active = "ma-liste"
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
    if cat and cat != "incontournables":
        parametres.append(f"categorie={urllib.parse.quote(str(cat))}")
    if p_cat and int(p_cat) > 0:
        parametres.append(f"page_cat={int(p_cat) + 1}")
    return "?" + "&".join(parametres) if parametres else "?"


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

    if "page" in st.query_params:
        del st.query_params["page"]
    if favoris_actifs:
        st.query_params["favoris"] = ",".join(favoris_actifs)
    elif "favoris" in st.query_params:
        del st.query_params["favoris"]
    if categorie_active != "incontournables":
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


def tirer_film_affiche(catalogue):
    """Tire un film parmi les 50 plus votés avec affiche, stable pendant DUREE_A_L_AFFICHE_SECONDES."""
    avec_affiche = catalogue["affiche"].notna() & (
        catalogue["affiche"].astype(str).str.strip() != ""
    )
    top_50 = catalogue[avec_affiche].sort_values(by="nb_votes_imdb", ascending=False).head(50)
    if top_50.empty:
        return None
    graine = int(time.time() // DUREE_A_L_AFFICHE_SECONDES)
    return int(random.Random(graine).choice(top_50.index.tolist()))


def lien_bande_annonce(film):
    """Construit le lien YouTube de recherche de bande-annonce VF pour un film.

    Fonction dédiée pour pouvoir remplacer plus tard la recherche YouTube
    par un lien direct vers la vidéo intégrée dès qu'elle sera connue.
    """
    titre = "" if pd.isna(film.get("titre")) else str(film.get("titre")).strip()
    annee = str(int(film["annee"])) if pd.notna(film.get("annee")) else ""
    requete = " ".join(morceau for morceau in [titre, annee, "bande annonce VF"] if morceau)
    return f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(requete)}"


def afficher_hero_affiche(film, mode_fiche=False, film_contexte=None, page_contexte=None):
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
        deco_html = f"{SVG_HERO_BRANCHES_NOEL}{SVG_HERO_SAPINS_NOEL}" if MODE_NOEL_DISPONIBLE else ""
        st.markdown(f'{fond_html}<div class="hero-voile"></div>{deco_html}', unsafe_allow_html=True)

        with st.container(horizontal=True, vertical_alignment="center", key="hero_contenu"):
            if mode_fiche:
                poster_interne = (
                    f'<img src="{url_image}" alt="Affiche du film">'
                    if affiche_valide
                    else creer_affiche_maison(film["titre"], film["annee"])
                )
                st.markdown(
                    '<div class="hero-poster-enveloppe">'
                    f'<div class="hero-poster-fiche">{poster_interne}</div>'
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
                    f"{bouton_coeur}"
                    "</div>",
                    unsafe_allow_html=True,
                )

            with st.container(key="hero_infos"):
                lignes_infos = []
                if not mode_fiche:
                    lignes_infos.append('<span class="hero-badge">À L\'AFFICHE</span>')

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

    lignes_carte = [
        f'<div class="{classe_carte}">',
        '<div class="affiche-enveloppe">',
        f'<a class="carte-accueil-affiche" href="{lien}" target="_self">'
        f"{poster_html}"
        "</a>",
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

    lignes_carte.extend(
        [
            f'<div class="carte-accueil-resume">{html.escape(resume_texte)}</div>',
            "</div>",
            "</div>",
        ]
    )
    return "\n".join(lignes_carte)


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
                "a.nav-ma-liste",
                ".carte-accueil",
                "a.hero-poster",
                "a.lien-affiche"
            ].join(", ");

            const SELECTEUR_CLIC = [
                "a.bouton-coeur",
                "a.nav-ma-liste",
                "a.cat-lien",
                "a.nav-page-lien",
                ".carte-accueil",
                "a.carte-accueil-affiche",
                "a.carte-accueil-titre",
                "a.lien-affiche",
                "a.hero-poster",
                "a.hero-bouton",
                "a.nav-logo",
                "button"
            ].join(", ");

            const SELECTEUR_SWISH = [
                '[data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat)',
                '[data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page)'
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
            const MODE_NOEL_DISPONIBLE = __MODE_NOEL_DISPONIBLE__;

            function lireModeNoelActif() {
                if (!MODE_NOEL_DISPONIBLE) return false;
                try {
                    return parentWin.localStorage.getItem("zeste_mode_noel") === "1";
                } catch (err) {
                    return false;
                }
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
                const categorie = catAutorisee ? catBrute : "incontournables";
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
                if (favoris.length > 0) {
                    params.set("favoris", favoris.join(","));
                } else {
                    params.delete("favoris");
                }
                if (categorie && categorie !== "incontournables") {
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
                            ? nbFavoris + " film enregistré"
                            : nbFavoris + " films enregistrés";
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
                    etat.categorie = "incontournables";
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
                        const carte = item.closest(".carte-accueil");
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
            doc.addEventListener("click", surClicCoeur, false);
            parentWin.addEventListener("popstate", surPopstate);
            parentWin.__zesteFavorisNettoyage = function () {
                doc.removeEventListener("click", surClicCoeur, false);
                parentWin.removeEventListener("popstate", surPopstate);
            };

            appliquerEtatAuDom(parentWin.__zesteEtatNavigation);
        })();
        </script>
    """
    script_html = (
        script_html.replace("__MAX_FAVORIS__", str(MAX_FAVORIS))
        .replace("__SVG_COEUR_PLEIN__", json.dumps(SVG_COEUR_PLEIN))
        .replace("__SVG_COEUR_VIDE__", json.dumps(SVG_COEUR_VIDE))
        .replace("__CATEGORIES_VALIDES__", json.dumps(sorted(CATEGORIES_ACCUEIL_VALIDES)))
        .replace("__MODE_NOEL_DISPONIBLE__", "true" if MODE_NOEL_DISPONIBLE else "false")
    )
    components.html(script_html, height=0)


def injecter_navigation_categories():
    """Gère le changement de catégorie et de page d'accueil sans recharger ni perdre l'état."""
    components.html(
        """
        <script>
        (function () {
            const parentWin = window.parent;
            if (!parentWin) return;
            const doc = parentWin.document;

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
                    etat.categorie = lienCat.getAttribute("data-categorie") || "incontournables";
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
        """,
        height=0,
    )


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

            function assurerDecorationsNoel() {
                if (!modeNoelActif) return;
                const anciensSapins = doc.getElementById("zeste-sapins-noel");
                if (anciensSapins) anciensSapins.remove();
                assurerGuirlandeNavbar();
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
                const colRecherche = navbar.querySelector(":scope > div:nth-child(2)");
                if (!logoWrap || !colRecherche) return null;
                const navRect = navbar.getBoundingClientRect();
                const logoRect = logoWrap.getBoundingClientRect();
                const searchRect = colRecherche.getBoundingClientRect();
                return {
                    navbar: navbar,
                    navRect: navRect,
                    logoRect: logoRect,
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
                return Boolean(cible && cible.closest && cible.closest(".pied-marque-secret"));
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
                        etat.categorie = "incontournables";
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


# 1. Barre de navigation sombre commune à toutes les pages
col_logo, col_recherche, col_ma_liste, col_hasard, col_son = st.columns(
    [2.05, 3.85, 1.25, 1.4, 0.45],
    vertical_alignment="center",
)

with col_logo:
    url_logo = html.escape(lien_interne(), quote=True)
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

# Page « Ma liste » (?page=ma-liste)
if page_active == "ma-liste":
    nb_favoris = len(favoris_actifs)
    libelle_compteur = (
        f"{nb_favoris} film enregistré" if nb_favoris <= 1 else f"{nb_favoris} films enregistrés"
    )
    st.markdown(
        '<div class="ma-liste-entete">'
        "<h2>Ma liste</h2>"
        f'<p class="ma-liste-compteur">{libelle_compteur}</p>'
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
        for debut in range(0, len(films_favoris), 4):
            afficher_grille_films(
                films_favoris.iloc[debut : debut + 4],
                page_contexte="ma-liste",
            )
# Page d'accueil façon streaming lorsqu'aucun film n'est sélectionné
elif page_active == "accueil":
    pos_affiche = tirer_film_affiche(data)
    id_hero = None
    if pos_affiche is not None:
        id_hero = str(data.iloc[pos_affiche]["id_imdb"])
        afficher_hero_affiche(data.iloc[pos_affiche])

    # Sous-ensembles des catégories (jusqu'à 20 films chacun, sans le film à l'affiche)
    masque_famille = data["genres"].str.contains("Family", na=False) | data[
        "genres"
    ].str.contains("Animation", na=False)
    categories = [
        ("incontournables", "Incontournables", data),
        ("fr", "Comédies françaises cultes", data[data["langue_originale"] == "fr"]),
        ("famille", "Pour toute la famille", data[masque_famille]),
    ]
    if MODE_NOEL_DISPONIBLE:
        df_noel = data[data["id_imdb"].astype(str).isin(FILMS_NOEL)]
        categories = [("noel", "Sélection de Noël", df_noel)] + categories

    films_par_categorie = {
        cle: obtenir_films_categorie(df_cat, id_exclu=id_hero, limite=20)
        for cle, _, df_cat in categories
    }
    films_categorie = films_par_categorie.get(categorie_active, pd.DataFrame())
    nb_pages = max(1, (len(films_categorie) + 3) // 4)
    page_courante = min(max(0, page_courante_url), nb_pages - 1)
    page_courante_url = page_courante
    st.session_state["page_categorie"] = page_courante

    # Barre des pastilles de catégorie à gauche + pagination ‹ 1 / 5 › à droite (liens internes)
    if MODE_NOEL_DISPONIBLE:
        cols_cat = st.columns([1.85, 1.7, 2.25, 1.9, 1.5, 0.4, 0.55, 0.4], vertical_alignment="center")
        nb_cols_cat = 4
        idx_prec, idx_ind, idx_suiv = 5, 6, 7
    else:
        cols_cat = st.columns([1.7, 2.25, 1.9, 2.9, 0.4, 0.55, 0.4], vertical_alignment="center")
        nb_cols_cat = 3
        idx_prec, idx_ind, idx_suiv = 4, 5, 6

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
                construire_carte_film_html(film, lazy_image=(not est_actif))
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
    afficher_hero_affiche(film_choisi, mode_fiche=True)

    # 5 recommandations en dessous sur une ligne avec le même modèle de carte que l'accueil
    st.subheader(f"Vous avez aimé {film_choisi['titre']} ? Vous allez adorer…")
    st.caption("Cliquez sur une affiche pour explorer ce film")
    afficher_grille_films(
        recommandations,
        mode_reco=True,
        film_contexte=str(film_choisi["id_imdb"]),
    )

# Pied de page discret tout en bas à droite
marque_pied = (
    '<span class="pied-marque-secret">Zeste d\'humour</span>'
    if MODE_NOEL_DISPONIBLE
    else "Zeste d'humour"
)
st.markdown(
    '<div class="pied-de-page">'
    f"{marque_pied} · 123 Rue de la Comédie, 76000 Rouen · Données : IMDb et TMDB · Projet Wild Code School"
    "</div>",
    unsafe_allow_html=True,
)

# Activation des sons discrets, favoris, navigation des catégories et lecteur vidéo sans rechargement
injecter_sons(st.session_state["sons_actifs"])
injecter_gestion_favoris()
injecter_navigation_categories()
injecter_lecteur_bande_annonce()
if MODE_NOEL_DISPONIBLE:
    injecter_mode_noel()
