import html
import random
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

# Logo vectoriel intégré : cercle orange avec feuille vert canard (aucun emoji)
SVG_ORANGE = (
    '<svg class="icone-orange" viewBox="0 0 24 24" width="1em" height="1em" aria-hidden="true">'
    '<circle cx="12" cy="13.5" r="8.2" fill="#FC7138"/>'
    '<path d="M12 5.3 C12.4 2.4, 15.2 1.6, 17.6 2.6 C16.6 4.8, 14.3 5.7, 12 5.3 Z" fill="#008575"/>'
    '<path d="M12 5.4 L11.7 3.1" stroke="#008575" stroke-width="1.6" stroke-linecap="round"/>'
    "</svg>"
)

# Chemin vers le dossier des données propres (fonctionne quel que soit le dossier de lancement)
DOSSIER = Path(__file__).parent.parent / "data" / "propre"
FICHIER_RESUMES_FR = Path(__file__).parent / "resumes_fr.csv"
FICHIER_EQUIPE = Path(__file__).parent / "equipe_films.csv"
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


def afficher_affiche(affiche, titre="", annee=None, id_imdb=None):
    """Affiche l'affiche TMDB (ou une affiche maison si absente), cliquable si id_imdb est fourni."""
    affiche_valide = pd.notna(affiche) and str(affiche).strip() != ""

    if id_imdb is None:
        if affiche_valide:
            url_image = html.escape(f"{URL_BASE_AFFICHE}{affiche}")
            st.markdown(
                f'<div class="affiche-fiche"><img src="{url_image}" alt="Affiche du film"></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="affiche-fiche">{creer_affiche_maison(titre, annee)}</div>',
                unsafe_allow_html=True,
            )
        return

    # Lien vers le film sélectionné dans la même page (?film=id_imdb)
    lien = f"?film={urllib.parse.quote(str(id_imdb))}"
    if affiche_valide:
        url_image = html.escape(f"{URL_BASE_AFFICHE}{affiche}")
        st.markdown(
            f'<a class="lien-affiche" href="{lien}" target="_self">'
            f'<img src="{url_image}" alt="Affiche du film">'
            f"</a>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<a class="lien-affiche" href="{lien}" target="_self">'
            f"{creer_affiche_maison(titre, annee)}"
            f"</a>",
            unsafe_allow_html=True,
        )


def obtenir_resume(film):
    """Retourne (texte_resume, est_en_anglais) en privilégiant le résumé français."""
    resume_en = "" if pd.isna(film.get("resume")) else str(film.get("resume")).strip()
    resume_fr = "" if pd.isna(film.get("resume_fr")) else str(film.get("resume_fr")).strip()

    # On utilise le résumé français s'il existe et diffère du texte anglais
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
        <style>
        /* Importation des polices Google Fonts : PT Sans Narrow (titres) et Open Sans (texte) */
        @import url('https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&family=PT+Sans+Narrow:wght@700&display=swap');

        /* En-tête technique Streamlit réduit et transparent pour libérer le haut de page */
        [data-testid="stHeader"] {
            height: 2.2rem;
            background: transparent;
        }

        /* Marges de la page réduites et adaptées à tous les écrans */
        .block-container {
            padding: 1.15rem clamp(0.75rem, 1.5vw, 1.8rem) 0.15rem clamp(0.75rem, 1.5vw, 1.8rem);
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

        /* Retire le bloc invisible des sons du flux vertical pour éviter tout vide */
        [data-testid="stElementContainer"]:has(iframe[height="0"]) {
            position: fixed;
            width: 0;
            height: 0;
            overflow: hidden;
            pointer-events: none;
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
        [data-testid="stHorizontalBlock"]:has(.nav-logo) {
            background-color: #14100E;
            border: 1px solid #362D27;
            padding: 0.35rem 1.2rem;
            border-radius: 12px;
            margin-bottom: -0.35rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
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

        /* Icônes au trait fines en SVG intégré pour les boutons son et Surprenez-moi */
        [data-testid="stElementContainer"]:has(.ancrage-son-on),
        [data-testid="stElementContainer"]:has(.ancrage-son-off),
        [data-testid="stElementContainer"]:has(.ancrage-hasard) {
            display: none;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on),
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) {
            flex: 0 0 auto;
            width: auto;
            display: flex;
            align-items: center;
            justify-content: flex-end;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-on) button,
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-son-off) button {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.5rem;
            height: 2.5rem;
            min-width: 2.5rem;
            min-height: 2.5rem;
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
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
        }
        [data-testid="stHorizontalBlock"]:has(.nav-logo) > div:has(.ancrage-hasard) button::before {
            content: "";
            display: inline-block;
            width: 1.05rem;
            height: 1.05rem;
            flex-shrink: 0;
            background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23FBF7EE' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='18' height='18' rx='4'/%3E%3Ccircle cx='8.5' cy='8.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='15.5' cy='8.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='12' cy='12' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='8.5' cy='15.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3Ccircle cx='15.5' cy='15.5' r='1.1' fill='%23FBF7EE' stroke='none'/%3E%3C/svg%3E") center/contain no-repeat;
        }

        /* Section « À l'affiche » (~37,5 % de la hauteur d'écran) avec fond flouté et voile sombre */
        .hero-affiche {
            position: relative;
            overflow: hidden;
            display: flex;
            align-items: center;
            height: clamp(250px, 37.5vh, 520px);
            background-color: #14100E;
            border: 1px solid #362D27;
            border-radius: 14px;
            padding: clamp(0.85rem, 1.8vh, 1.5rem) clamp(1.4rem, 2.8vw, 2.4rem);
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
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
        .hero-contenu {
            position: relative;
            z-index: 2;
            width: 100%;
            display: flex;
            align-items: center;
            gap: clamp(1.2rem, 2.6vw, 2.4rem);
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
            height: clamp(205px, 32vh, 450px);
            width: auto;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            display: block;
            transition: transform 0.2s ease;
        }
        a.hero-poster:hover img {
            transform: scale(1.03);
        }
        .hero-affiche-fiche {
            height: auto;
            min-height: clamp(255px, 40vh, 500px);
            margin-bottom: 0.75rem;
        }
        .hero-poster-fiche img,
        .hero-poster-fiche .affiche-maison {
            height: clamp(225px, 36.5vh, 480px);
            width: auto;
            aspect-ratio: 2 / 3;
            object-fit: cover;
            display: block;
        }
        .hero-poster-fiche .affiche-maison {
            display: flex;
        }
        .hero-infos {
            flex: 1;
            min-width: 0;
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
            line-height: 1.42;
            margin: 0 0 0.5rem 0;
            max-width: 72ch;
            display: -webkit-box;
            -webkit-line-clamp: 3;
            -webkit-box-orient: vertical;
            overflow: hidden;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.5);
        }
        .hero-resume-fiche {
            -webkit-line-clamp: 4;
            margin-bottom: 0.3rem;
        }
        .hero-resume-langue {
            color: #FCE3D6;
            font-weight: 600;
        }
        .hero-lire-suite {
            margin-top: 0.15rem;
            max-width: 72ch;
        }
        .hero-lire-suite summary {
            color: #FC7138;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            list-style: none;
            display: inline-block;
        }
        .hero-lire-suite summary::-webkit-details-marker {
            display: none;
        }
        .hero-lire-suite summary:hover {
            text-decoration: underline;
        }
        .hero-affiche-fiche:has(.hero-lire-suite[open]) .hero-resume-fiche {
            display: none;
        }
        .hero-resume-complet {
            color: #FBF7EE;
            font-size: clamp(0.88rem, 1.55vh, 1.02rem);
            line-height: 1.42;
            margin: 0.35rem 0 0 0;
            text-shadow: 0 1px 3px rgba(0, 0, 0, 0.5);
        }
        .hero-equipe {
            color: #FCE3D6;
            font-size: clamp(0.84rem, 1.45vh, 0.96rem);
            line-height: 1.35;
            margin: 0 0 0.7rem 0;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
        }
        a.hero-bouton,
        a.hero-bouton:hover,
        a.hero-bouton:visited {
            display: inline-block;
            background-color: #FC7138;
            color: #FFFFFF;
            padding: clamp(0.42rem, 0.9vh, 0.6rem) clamp(1rem, 1.5vw, 1.35rem);
            border-radius: 8px;
            font-size: clamp(0.88rem, 1.5vh, 0.98rem);
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            transition: background-color 0.15s ease, transform 0.15s ease;
        }
        a.hero-bouton:hover {
            background-color: #e45e27;
            transform: translateY(-1px);
        }

        /* Barre des catégories façon streaming (texte souligné à gauche) et pagination ronde à droite */
        [data-testid="stElementContainer"]:has(.ancrage-cat),
        [data-testid="stElementContainer"]:has(.ancrage-nav-page) {
            display: none;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) {
            gap: 0.5rem;
            align-items: center;
            margin-bottom: -0.25rem;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat),
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) {
            flex: 0 0 auto;
            width: auto;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) {
            margin-right: 1.1rem;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-primary"],
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-secondary"] {
            background: transparent;
            border: none;
            border-radius: 0;
            box-shadow: none;
            padding: 0.25rem 0.1rem;
            min-height: 2.2rem;
            transition: border-color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-primary"] {
            border-bottom: 3px solid #FC7138;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-primary"] p {
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1.22rem, 2.3vh, 1.48rem);
            font-weight: 700;
            line-height: 1.15;
            color: #FFFFFF;
            white-space: nowrap;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-secondary"] {
            border-bottom: 3px solid transparent;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-secondary"] p {
            font-family: 'PT Sans Narrow', sans-serif;
            font-size: clamp(1.22rem, 2.3vh, 1.48rem);
            font-weight: 700;
            line-height: 1.15;
            color: #B5ADA2;
            white-space: nowrap;
            transition: color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-secondary"]:hover {
            background: transparent;
            border-color: transparent;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-cat) [data-testid="stBaseButton-secondary"]:hover p {
            color: #FBF7EE;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) [data-testid="stBaseButton-secondary"] {
            border-radius: 50%;
            width: 2.75rem;
            height: 2.75rem;
            min-height: 2.75rem;
            padding: 0;
            background-color: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #FBF7EE;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) [data-testid="stBaseButton-secondary"] p {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) [data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
            background-color: #FC7138;
            border-color: #FC7138;
            color: #FFFFFF;
        }
        [data-testid="stHorizontalBlock"]:has(.ancrage-cat) > div:has(.ancrage-nav-page) [data-testid="stBaseButton-secondary"]:disabled {
            opacity: 0.3;
        }
        .indicateur-page {
            text-align: center;
            font-size: 0.95rem;
            font-weight: 600;
            color: #CBBFAD;
            padding: 0 0.35rem;
            white-space: nowrap;
        }

        /* Cartes horizontales d'accueil (~38,5 % de la hauteur d'écran, alignées en haut) */
        .carte-accueil {
            display: flex;
            align-items: flex-start;
            gap: clamp(0.65rem, 1vw, 0.9rem);
            background-color: #2B2420;
            border: 1px solid #3E342E;
            border-radius: 12px;
            padding: clamp(0.45rem, 0.85vh, 0.65rem);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
            height: clamp(240px, 38.5vh, 520px);
            overflow: hidden;
        }
        a.carte-accueil-affiche {
            flex: 0 0 auto;
            height: 100%;
            aspect-ratio: 2 / 3;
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
            font-size: clamp(0.79rem, 1.38vh, 0.9rem);
            line-height: 1.35;
            color: #FBF7EE;
            margin-top: 0.1rem;
            display: -webkit-box;
            -webkit-line-clamp: 4;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        /* Cartes de la fiche et des recommandations : fond sombre #2B2420 et bordure discrète */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #2B2420;
            border-color: #3E342E;
            border-radius: 12px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        }

        /* Affiche de la fiche : s'adapte à la largeur de la colonne tout en gardant ses proportions */
        .affiche-fiche {
            display: flex;
            justify-content: center;
        }
        .affiche-fiche img {
            width: 100%;
            max-height: clamp(180px, 34vh, 320px);
            height: auto;
            object-fit: contain;
            border-radius: 8px;
        }

        /* Zone fixe pour le titre des cartes afin de garder toutes les colonnes alignées */
        .titre-carte {
            height: 2.55em;
            line-height: 1.28;
            font-size: 0.94rem;
            color: #FBF7EE;
            overflow: hidden;
            margin-bottom: 0.2rem;
        }
        .note-carte {
            font-size: clamp(0.84rem, 1.35vh, 0.95rem);
            color: #FBF7EE;
            margin-bottom: 0.22rem;
            white-space: nowrap;
        }

        /* Zone discrète et à hauteur fixe pour réalisateur et acteurs sur chaque carte */
        .equipe-carte {
            height: 3.4em;
            line-height: 1.25;
            overflow: hidden;
            font-size: 0.79rem;
            color: #D8CEBE;
            margin-top: 0.15rem;
        }

        /* Cadre d'affiche des 5 recommandations (nettement plus petit que l'affiche du bandeau) */
        a.lien-affiche {
            height: clamp(135px, 18vh, 210px);
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            border-radius: 8px;
            cursor: pointer;
            text-decoration: none;
            margin-bottom: 0.35rem;
        }

        /* Affiche : garde ses proportions exactes et s'agrandit légèrement au survol */
        a.lien-affiche img {
            max-width: 100%;
            max-height: 100%;
            width: auto;
            height: auto;
            object-fit: contain;
            border-radius: 6px;
            transition: transform 0.2s ease;
        }
        a.lien-affiche:hover img {
            transform: scale(1.04);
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
        .affiche-fiche .affiche-maison {
            width: 100%;
            max-height: clamp(180px, 34vh, 320px);
        }
        a.lien-affiche .affiche-maison {
            height: 100%;
            width: auto;
            max-width: 100%;
        }
        a.lien-affiche:hover .affiche-maison {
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
        .affiche-fiche .affiche-maison-titre {
            font-size: clamp(0.88rem, 1.8vh, 1.2rem);
        }
        .affiche-maison-annee {
            font-size: 0.82rem;
            font-weight: 600;
            color: #222222;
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

        /* Ajustement pour écrans plus compacts (ex. petits ordinateurs portables et 1600 × 900) */
        @media (max-width: 1200px) {
            a.lien-affiche {
                height: clamp(125px, 17vh, 190px);
            }
            .carte-accueil {
                height: clamp(235px, 38vh, 420px);
            }
        }
        @media (max-height: 840px) {
            .hero-affiche {
                height: clamp(235px, 35.5vh, 315px);
            }
            .hero-affiche-fiche {
                height: auto;
                min-height: clamp(240px, 39.5vh, 325px);
            }
            a.hero-poster img,
            .hero-poster-fiche img,
            .hero-poster-fiche .affiche-maison {
                height: clamp(190px, 31vh, 275px);
            }
            .carte-accueil {
                height: clamp(225px, 36.5vh, 315px);
            }
            a.lien-affiche {
                height: clamp(115px, 15.5vh, 165px);
            }
        }
        @media (max-width: 768px) {
            .hero-contenu {
                flex-direction: column;
                align-items: flex-start;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# Configuration générale de la page Streamlit (sans barre latérale)
st.set_page_config(
    page_title=NOM_CINEMA,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Application du style CSS regroupé en haut de page
appliquer_style()

# Chargement des données et du modèle (mis en cache)
data = charger_donnees()
X, neighbors = entrainer_modele(data)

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

# Lecture du paramètre ?film=... dans l'URL (navigation via les affiches cliquables)
film_url = st.query_params.get("film")
if film_url:
    correspondance_url = data[data["id_imdb"] == str(film_url)]
    if not correspondance_url.empty:
        st.session_state["position_choisie"] = int(correspondance_url.index[0])
else:
    st.session_state["position_choisie"] = None


def rechercher_films(texte):
    """Cherche en direct jusqu'à 10 films (à partir de 2 caractères) dans 3 colonnes de titres."""
    texte = texte.strip()
    if len(texte) < 2:
        return []

    correspondance = (
        data["titre"].str.contains(texte, case=False, na=False, regex=False)
        | data["titre_original"].str.contains(texte, case=False, na=False, regex=False)
        | data["titre_principal"].str.contains(texte, case=False, na=False, regex=False)
    )
    resultats = data[correspondance].sort_values(by="note_imdb", ascending=False).head(10)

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

    if position is None:
        if "film" in st.query_params:
            del st.query_params["film"]
    else:
        st.query_params["film"] = str(data.iloc[position]["id_imdb"])


def tirer_film_affiche(catalogue):
    """Tire au hasard un film parmi les 50 films ayant le plus de votes IMDb et une affiche."""
    avec_affiche = catalogue["affiche"].notna() & (
        catalogue["affiche"].astype(str).str.strip() != ""
    )
    top_50 = catalogue[avec_affiche].sort_values(by="nb_votes_imdb", ascending=False).head(50)
    if top_50.empty:
        return None
    return int(random.choice(top_50.index.tolist()))


def afficher_hero_affiche(film, mode_fiche=False):
    """Affiche le grand bandeau sombre à fond flouté (accueil « À l'affiche » ou fiche du film choisi)."""
    affiche_valide = pd.notna(film["affiche"]) and str(film["affiche"]).strip() != ""
    url_image = html.escape(f"{URL_BASE_AFFICHE}{film['affiche']}") if affiche_valide else ""
    lien = f"?film={urllib.parse.quote(str(film['id_imdb']))}"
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
    classe_bandeau = "hero-affiche hero-affiche-fiche" if mode_fiche else "hero-affiche"
    lignes_hero = [f'<div class="{classe_bandeau}">']
    if affiche_valide:
        lignes_hero.append(
            f'<div class="hero-fond" style="background-image: url({url_image});"></div>'
        )
    lignes_hero.extend(['<div class="hero-voile"></div>', '<div class="hero-contenu">'])

    if mode_fiche:
        poster_interne = (
            f'<img src="{url_image}" alt="Affiche du film">'
            if affiche_valide
            else creer_affiche_maison(film["titre"], film["annee"])
        )
        lignes_hero.append(f'<div class="hero-poster-fiche">{poster_interne}</div>')
    else:
        lignes_hero.append(
            f'<a class="hero-poster" href="{lien}" target="_self">'
            f'<img src="{url_image}" alt="Affiche du film">'
            "</a>"
        )

    lignes_hero.append('<div class="hero-infos">')
    if not mode_fiche:
        lignes_hero.append('<span class="hero-badge">À L\'AFFICHE</span>')

    lignes_hero.append(f'<div class="hero-titre">{titre_html}</div>')

    if mode_fiche:
        titre_original = film.get("titre_original")
        if pd.notna(titre_original):
            norm_original = " ".join(str(titre_original).split()).lower()
            norm_titre = " ".join(str(film["titre"]).split()).lower()
            if norm_original and norm_original != norm_titre:
                lignes_hero.append(
                    f'<div class="hero-titre-original">Titre original : {html.escape(str(titre_original).strip())}</div>'
                )

        duree_formatee = formater_duree(film["duree_min"])
        meta_fiche_html = (
            f"{html.escape(annee_texte)}{html.escape(duree_formatee)}"
            f" · {etoiles} {film['note_imdb']} / 10"
        )
        lignes_hero.append(f'<p class="hero-meta">{meta_fiche_html}</p>')

        pastilles = generer_pastilles_html(film["genres"])
        if pastilles:
            lignes_hero.append(f'<div class="hero-genres">{pastilles}</div>')

        if lignes_equipe:
            lignes_hero.append(f'<p class="hero-equipe">{"<br>".join(lignes_equipe)}</p>')

        prefixe_langue = (
            '<span class="hero-resume-langue">Résumé (en anglais) : </span>'
            if est_anglais
            else ""
        )
        lignes_hero.append(
            f'<p class="hero-resume hero-resume-fiche">{prefixe_langue}{html.escape(resume_texte)}</p>'
        )
        if len(resume_texte) > 320:
            lignes_hero.append(
                '<details class="hero-lire-suite">'
                "<summary>Lire la suite</summary>"
                f'<p class="hero-resume-complet">{prefixe_langue}{html.escape(resume_texte)}</p>'
                "</details>"
            )
    else:
        genres_fr = traduire_genres(film["genres"])
        meta_html = (
            f"{html.escape(annee_texte)}{etoiles} {film['note_imdb']} · {html.escape(genres_fr)}"
        )
        lignes_hero.append(f'<p class="hero-meta">{meta_html}</p>')
        lignes_hero.append(f'<p class="hero-resume">{html.escape(resume_texte)}</p>')
        if lignes_equipe:
            lignes_hero.append(f'<p class="hero-equipe">{"<br>".join(lignes_equipe)}</p>')
        lignes_hero.append(
            f'<a class="hero-bouton" href="{lien}" target="_self">'
            "<span>Voir les films similaires</span>"
            "</a>"
        )

    lignes_hero.extend(["</div>", "</div>", "</div>"])
    st.markdown("\n".join(lignes_hero), unsafe_allow_html=True)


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


def afficher_grille_accueil(films):
    """Affiche jusqu'à 4 cartes horizontales sur une ligne."""
    if films.empty:
        return

    colonnes = st.columns(4)
    for col, (_, film) in zip(colonnes, films.iterrows()):
        with col:
            lien = f"?film={urllib.parse.quote(str(film['id_imdb']))}"
            url_image = html.escape(f"{URL_BASE_AFFICHE}{film['affiche']}")
            titre_html = html.escape(str(film["titre"]))

            duree_formatee = formater_duree(film["duree_min"])
            if pd.notna(film["annee"]):
                meta_duree = f"{int(film['annee'])} · {duree_formatee}"
            else:
                meta_duree = duree_formatee

            etoiles = formater_etoiles(film["note_imdb"])
            pastilles = generer_pastilles_html(film["genres"])
            realisateur = limiter_noms(film.get("realisateur"), limite=1)
            resume_texte, _ = obtenir_resume(film)

            lignes_carte = [
                '<div class="carte-accueil">',
                f'<a class="carte-accueil-affiche" href="{lien}" target="_self">'
                f'<img src="{url_image}" alt="Affiche du film">'
                "</a>",
                '<div class="carte-accueil-infos">',
                f'<a class="carte-accueil-titre" href="{lien}" target="_self">'
                f"<span>{titre_html}</span>"
                "</a>",
                f'<div class="carte-accueil-meta">{html.escape(meta_duree)}</div>',
                f'<div class="carte-accueil-note">{etoiles} <strong>{film["note_imdb"]}</strong></div>',
            ]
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
            st.markdown("\n".join(lignes_carte), unsafe_allow_html=True)


def afficher_base_carte(film):
    """Affiche l'affiche cliquable, le titre et la ligne année · étoiles · note d'une carte."""
    afficher_affiche(
        film["affiche"],
        titre=film["titre"],
        annee=film["annee"],
        id_imdb=film["id_imdb"],
    )

    titre_securise = html.escape(str(film["titre"]))
    st.markdown(
        f'<div class="titre-carte"><strong>{titre_securise}</strong></div>',
        unsafe_allow_html=True,
    )

    etoiles = formater_etoiles(film["note_imdb"])
    if pd.notna(film["annee"]):
        ligne_note = f"{int(film['annee'])} · {etoiles} {film['note_imdb']}"
    else:
        ligne_note = f"{etoiles} {film['note_imdb']}"
    st.markdown(f'<div class="note-carte">{ligne_note}</div>', unsafe_allow_html=True)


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
                ".carte-accueil",
                "a.hero-poster",
                "a.lien-affiche"
            ].join(", ");

            const SELECTEUR_CLIC = [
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

            // Triple « tic » feutré : évoque un tirage discret pour « Surprenez-moi ! ».
            // Construit avec trois « tic » médiums espacés de 60 ms.
            function jouerTroisTic() {{
                jouerTic(1100, 0.0, 0.24, false);
                jouerTic(1400, 0.06, 0.27, false);
                jouerTic(1750, 0.12, 0.3, false);
            }}

            // Survol d'une affiche ou carte : au plus un « tic » toutes les 150 ms, sans répétition sur la même carte
            function surSurvol(e) {{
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

            // Clic sans limite de 150 ms : distingue catégories/flèches, Surprenez-moi et clics standard
            function surClic(e) {{
                const cible = e.target && e.target.closest ? e.target.closest(SELECTEUR_CLIC) : null;
                if (!cible) return;
                if (cible.matches && cible.matches("button:disabled")) return;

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


# 1. Barre de navigation sombre commune à toutes les pages
col_logo, col_recherche, col_hasard, col_son = st.columns(
    [2.1, 4.5, 1.4, 0.45],
    vertical_alignment="center",
)

with col_logo:
    st.markdown(
        f'<a class="nav-logo" href="?" target="_self">'
        f'<span class="nav-logo-contenu">{SVG_ORANGE}<span>{html.escape(NOM_CINEMA)}</span></span>'
        "</a>",
        unsafe_allow_html=True,
    )

with col_recherche:
    resultat_recherche = st_searchbox(
        rechercher_films,
        placeholder="Tapez le titre d'un film que vous avez aimé…",
        key=f"recherche_film_{st.session_state['compteur_recherche']}",
    )
    if resultat_recherche is not None:
        selectionner_film(int(resultat_recherche))
        st.rerun()

with col_hasard:
    st.markdown('<span class="ancrage-hasard"></span>', unsafe_allow_html=True)
    if st.button("Surprenez-moi !", type="primary"):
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

# Page d'accueil façon streaming lorsqu'aucun film n'est sélectionné
if st.session_state["position_choisie"] is None:
    if "film_affiche" not in st.session_state:
        st.session_state["film_affiche"] = tirer_film_affiche(data)

    pos_affiche = st.session_state["film_affiche"]
    id_hero = None
    if pos_affiche is not None:
        id_hero = str(data.iloc[pos_affiche]["id_imdb"])
        afficher_hero_affiche(data.iloc[pos_affiche])

    # Sous-ensembles des 3 catégories (jusqu'à 20 films chacun, sans le film à l'affiche)
    masque_famille = data["genres"].str.contains("Family", na=False) | data[
        "genres"
    ].str.contains("Animation", na=False)
    categories = [
        ("incontournables", "Incontournables", data),
        ("fr", "Comédies françaises cultes", data[data["langue_originale"] == "fr"]),
        ("famille", "Pour toute la famille", data[masque_famille]),
    ]

    categorie_active = st.session_state["categorie_accueil"]
    sous_ensemble_actif = next(
        (df for cle, _, df in categories if cle == categorie_active),
        data,
    )
    films_categorie = obtenir_films_categorie(sous_ensemble_actif, id_exclu=id_hero, limite=20)
    nb_pages = max(1, (len(films_categorie) + 3) // 4)
    page_courante = min(max(0, st.session_state["page_categorie"]), nb_pages - 1)
    st.session_state["page_categorie"] = page_courante

    # Barre des pastilles de catégorie à gauche + pagination ‹ 1 / 5 › à droite
    cols_cat = st.columns([1.7, 2.25, 1.9, 2.9, 0.4, 0.55, 0.4], vertical_alignment="center")
    for col_cat, (cle, libelle, _) in zip(cols_cat[:3], categories):
        with col_cat:
            st.markdown('<span class="ancrage-cat"></span>', unsafe_allow_html=True)
            type_bouton = "primary" if cle == categorie_active else "secondary"
            if st.button(libelle, key=f"cat_{cle}", type=type_bouton):
                if st.session_state["categorie_accueil"] != cle:
                    st.session_state["categorie_accueil"] = cle
                    st.session_state["page_categorie"] = 0
                    st.rerun()

    with cols_cat[4]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        if st.button("‹", key="page_prec", disabled=(page_courante <= 0)):
            st.session_state["page_categorie"] = page_courante - 1
            st.rerun()

    with cols_cat[5]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="indicateur-page">{page_courante + 1} / {nb_pages}</div>',
            unsafe_allow_html=True,
        )

    with cols_cat[6]:
        st.markdown('<span class="ancrage-nav-page"></span>', unsafe_allow_html=True)
        if st.button("›", key="page_suiv", disabled=(page_courante >= nb_pages - 1)):
            st.session_state["page_categorie"] = page_courante + 1
            st.rerun()

    # Affichage des 4 films de la page courante
    debut = page_courante * 4
    afficher_grille_accueil(films_categorie.iloc[debut : debut + 4])
else:
    position_choisie = st.session_state["position_choisie"]
    film_choisi = data.iloc[position_choisie]

    recommandations = recommander(position_choisie, data, X, neighbors)

    # Grand bandeau sombre du film choisi sur toute la largeur (même style que l'accueil)
    afficher_hero_affiche(film_choisi, mode_fiche=True)

    # 5 recommandations en dessous sur toute la largeur avec affiches plus petites
    st.subheader(f"Vous avez aimé {film_choisi['titre']} ? Vous allez adorer…")
    st.caption("Cliquez sur une affiche pour explorer ce film")

    colonnes = st.columns(5)

    for col, (_, film) in zip(colonnes, recommandations.iterrows()):
        with col:
            with st.container(border=True):
                afficher_base_carte(film)

                # Réalisateur (1er) et 2 premiers acteurs en texte discret à hauteur fixe
                lignes_equipe = []
                realisateur_reco = limiter_noms(film.get("realisateur"), limite=1)
                if realisateur_reco:
                    lignes_equipe.append(f"de {html.escape(realisateur_reco)}")
                acteurs_reco = limiter_noms(film.get("acteurs"), limite=2)
                if acteurs_reco:
                    lignes_equipe.append(f"avec {html.escape(acteurs_reco)}")
                st.markdown(
                    f'<div class="equipe-carte">{"<br>".join(lignes_equipe)}</div>',
                    unsafe_allow_html=True,
                )

            # Résumé dépliable sous chaque carte de recommandation
            with st.expander("Résumé"):
                resume_reco, est_anglais_reco = obtenir_resume(film)
                if est_anglais_reco:
                    st.caption("(en anglais)")
                st.write(resume_reco)

# Pied de page discret tout en bas à droite
st.markdown(
    '<div class="pied-de-page">'
    "Zeste d'humour · 123 Rue de la Comédie, 76000 Rouen · Données : IMDb et TMDB · Projet Wild Code School"
    "</div>",
    unsafe_allow_html=True,
)

# Activation des sons discrets au survol et au clic dans la page parente
injecter_sons(st.session_state["sons_actifs"])
