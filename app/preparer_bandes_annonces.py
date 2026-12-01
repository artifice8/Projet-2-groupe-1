import re
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

# Chemins relatifs au script (fonctionnent quel que soit le dossier de lancement)
DOSSIER_APP = Path(__file__).parent
FICHIER_CATALOGUE = DOSSIER_APP.parent / "data" / "propre" / "film_complet.csv"
FICHIER_SORTIE = DOSSIER_APP / "bandes_annonces.csv"

URL_SPARQL_WIKIDATA = "https://query.wikidata.org/sparql"
URL_OEMBED_YOUTUBE = "https://www.youtube.com/oembed"
EN_TETES = {
    "User-Agent": "ZesteDHumour-ProjetEtudiant/1.0 (https://www.wikidata.org)",
    "Accept": "application/sparql-results+json",
}
TAILLE_PAQUET = 200
MAX_TENTATIVES = 3
PAUSE_ENTRE_PAQUETS = 1.0
PAUSE_REESSAI = 2.0
PAUSE_VERIFICATION = 0.3


def interroger_wikidata(paquet_imdb):
    """Interroge Wikidata SPARQL pour récupérer les identifiants YouTube (P1651) d'un paquet IMDb (P345)."""
    # Filtrage strict des identifiants IMDb avant insertion dans la clause VALUES
    valeurs = " ".join(f'"{id_imdb}"' for id_imdb in paquet_imdb if re.fullmatch(r"tt\d+", id_imdb))
    if not valeurs:
        return []

    requete = f"""
    SELECT ?imdb ?youtube WHERE {{
      VALUES ?imdb {{ {valeurs} }}
      ?film wdt:P345 ?imdb ;
            wdt:P1651 ?youtube .
    }}
    """

    for tentative in range(1, MAX_TENTATIVES + 1):
        try:
            reponse = requests.post(
                URL_SPARQL_WIKIDATA,
                data={"query": requete},
                headers=EN_TETES,
                timeout=30,
            )
            reponse.raise_for_status()
            donnees = reponse.json()
            return donnees.get("results", {}).get("bindings", [])
        except (requests.RequestException, ValueError) as erreur:
            print(
                f"  Erreur réseau/SPARQL (tentative {tentative}/{MAX_TENTATIVES}) : {erreur}"
            )
            if tentative < MAX_TENTATIVES:
                time.sleep(PAUSE_REESSAI)

    print("  Paquet ignoré après 3 tentatives infructueuses.")
    return []


def verifier_video_integrable(youtube_id):
    """Vérifie via oEmbed YouTube (code 200) si la vidéo est disponible et intégrable."""
    url_video = f"https://www.youtube.com/watch?v={urllib.parse.quote(youtube_id)}"
    try:
        reponse = requests.get(
            URL_OEMBED_YOUTUBE,
            params={"url": url_video, "format": "json"},
            headers={"User-Agent": EN_TETES["User-Agent"]},
            timeout=15,
        )
        return reponse.status_code == 200
    except requests.RequestException:
        return False


def main():
    """Lit les id_imdb du catalogue, interroge Wikidata et enregistre app/bandes_annonces.csv."""
    if not FICHIER_CATALOGUE.exists():
        raise FileNotFoundError(f"Catalogue introuvable : {FICHIER_CATALOGUE}")

    catalogue = pd.read_csv(
        FICHIER_CATALOGUE,
        usecols=["id_imdb"],
        dtype={"id_imdb": str},
    )
    ids_imdb = (
        catalogue["id_imdb"]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    total_films = len(ids_imdb)
    nb_paquets = (total_films + TAILLE_PAQUET - 1) // TAILLE_PAQUET
    print(f"{total_films} films à interroger sur Wikidata en {nb_paquets} paquets de {TAILLE_PAQUET}...")

    # Dictionnaire {id_imdb: youtube_id} en ne gardant que la première vidéo trouvée par film
    correspondances = {}

    for index_paquet in range(nb_paquets):
        debut = index_paquet * TAILLE_PAQUET
        fin = min(debut + TAILLE_PAQUET, total_films)
        paquet = ids_imdb[debut:fin]

        lignes = interroger_wikidata(paquet)
        for ligne in lignes:
            id_imdb = ligne.get("imdb", {}).get("value", "").strip()
            youtube_id = ligne.get("youtube", {}).get("value", "").strip()
            if id_imdb and youtube_id and id_imdb not in correspondances:
                correspondances[id_imdb] = youtube_id

        print(
            f"Paquet {index_paquet + 1}/{nb_paquets} ({debut + 1}-{fin}/{total_films}) · "
            f"{len(correspondances)} bandes-annonces trouvées"
        )

        if index_paquet < nb_paquets - 1:
            time.sleep(PAUSE_ENTRE_PAQUETS)

    total_trouvees = len(correspondances)
    print(f"\nVérification oEmbed des {total_trouvees} vidéos trouvées...")

    correspondances_valides = {}
    items = list(correspondances.items())
    for index, (id_imdb, youtube_id) in enumerate(items, start=1):
        if verifier_video_integrable(youtube_id):
            correspondances_valides[id_imdb] = youtube_id

        if index % 50 == 0 or index == total_trouvees:
            print(
                f"  Vérification {index}/{total_trouvees} · "
                f"{len(correspondances_valides)} valides"
            )

        if index < total_trouvees:
            time.sleep(PAUSE_VERIFICATION)

    nb_valides = len(correspondances_valides)
    nb_retirees = total_trouvees - nb_valides

    resultat = pd.DataFrame(
        list(correspondances_valides.items()),
        columns=["id_imdb", "youtube_id"],
    )
    resultat.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8")
    print(
        f"Terminé : {total_trouvees} vidéos trouvées, {nb_valides} vidéos valides, "
        f"{nb_retirees} vidéos retirées -> {FICHIER_SORTIE}"
    )


if __name__ == "__main__":
    main()
