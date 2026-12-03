import csv
import time
from pathlib import Path

import pandas as pd

# Chemins relatifs au script (fonctionnent quel que soit le dossier de lancement)
DOSSIER_APP = Path(__file__).parent
FICHIER_CATALOGUE = DOSSIER_APP.parent / "data" / "propre" / "film_complet.csv"
FICHIER_SORTIE = DOSSIER_APP / "equipe_films.csv"

# Dossier local contenant les fichiers IMDb bruts, à côté du projet
DOSSIER_IMDB = Path(__file__).parent.parent.parent / "imdb_brut"
FICHIER_PRINCIPALS = DOSSIER_IMDB / "title.principals.tsv.gz"
FICHIER_NAMES = DOSSIER_IMDB / "name.basics.tsv.gz"

CATEGORIES_UTILES = {"director", "actor", "actress", "writer"}
TAILLE_MORCEAU = 1_000_000


def lire_principals(nos_films):
    """Lit title.principals.tsv.gz par morceaux et ne garde que nos films et rôles utiles."""
    print("1/2 Lecture de title.principals.tsv.gz...")
    morceaux_filtres = []

    lecteur = pd.read_csv(
        FICHIER_PRINCIPALS,
        sep="\t",
        compression="gzip",
        chunksize=TAILLE_MORCEAU,
        usecols=["tconst", "ordering", "nconst", "category"],
        dtype={"tconst": str, "nconst": str, "category": str},
        na_values="\\N",
        quoting=csv.QUOTE_NONE,
    )

    for numero, morceau in enumerate(lecteur, start=1):
        filtre = morceau[
            morceau["tconst"].isin(nos_films) & morceau["category"].isin(CATEGORIES_UTILES)
        ]
        if not filtre.empty:
            morceaux_filtres.append(filtre)
        print(f"  Morceau {numero} lu ({numero * TAILLE_MORCEAU:,} lignes)".replace(",", " "))

    if not morceaux_filtres:
        return pd.DataFrame(columns=["tconst", "ordering", "nconst", "category"])

    principals = pd.concat(morceaux_filtres, ignore_index=True)
    principals["ordering"] = pd.to_numeric(principals["ordering"], errors="coerce")
    return principals.sort_values(["tconst", "ordering"])


def lire_noms(personnes_utiles):
    """Lit name.basics.tsv.gz par morceaux et retourne un dictionnaire {nconst: nom}."""
    print("2/2 Lecture de name.basics.tsv.gz...")
    morceaux_filtres = []

    lecteur = pd.read_csv(
        FICHIER_NAMES,
        sep="\t",
        compression="gzip",
        chunksize=TAILLE_MORCEAU,
        usecols=["nconst", "primaryName"],
        dtype={"nconst": str, "primaryName": str},
        na_values="\\N",
        quoting=csv.QUOTE_NONE,
    )

    for numero, morceau in enumerate(lecteur, start=1):
        filtre = morceau[morceau["nconst"].isin(personnes_utiles)]
        if not filtre.empty:
            morceaux_filtres.append(filtre)
        print(f"  Morceau {numero} lu ({numero * TAILLE_MORCEAU:,} lignes)".replace(",", " "))

    if not morceaux_filtres:
        return {}

    noms_df = pd.concat(morceaux_filtres, ignore_index=True).dropna(subset=["primaryName"])
    return dict(zip(noms_df["nconst"], noms_df["primaryName"]))


def assembler_equipe(catalogue, principals, noms):
    """Construit les colonnes realisateur, acteurs (5 max) et scenaristes (2 max) par film."""
    principals = principals.copy()
    principals["nom"] = principals["nconst"].map(noms)
    principals = principals.dropna(subset=["nom"])

    equipe_par_film = {}
    for tconst, groupe in principals.groupby("tconst", sort=False):
        realisateurs = list(dict.fromkeys(groupe[groupe["category"] == "director"]["nom"]))
        acteurs = list(
            dict.fromkeys(groupe[groupe["category"].isin(["actor", "actress"])]["nom"])
        )[:5]
        scenaristes = list(dict.fromkeys(groupe[groupe["category"] == "writer"]["nom"]))[:2]

        equipe_par_film[tconst] = {
            "realisateur": ", ".join(realisateurs),
            "acteurs": ", ".join(acteurs),
            "scenaristes": ", ".join(scenaristes),
        }

    lignes = []
    for id_imdb in catalogue["id_imdb"]:
        infos = equipe_par_film.get(id_imdb, {})
        lignes.append(
            {
                "id_imdb": id_imdb,
                "realisateur": infos.get("realisateur", ""),
                "acteurs": infos.get("acteurs", ""),
                "scenaristes": infos.get("scenaristes", ""),
            }
        )

    return pd.DataFrame(lignes)


def main():
    debut = time.time()

    # Vérification de la présence des deux fichiers IMDb locaux
    for fichier in (FICHIER_PRINCIPALS, FICHIER_NAMES):
        if not fichier.exists():
            print(f"Fichier introuvable : {fichier.name}")
            print(f"Veuillez placer le fichier dans : {DOSSIER_IMDB.resolve()}")
            return

    # Lecture seule des identifiants IMDb du catalogue
    catalogue = pd.read_csv(FICHIER_CATALOGUE, usecols=["id_imdb"], dtype={"id_imdb": str})
    nos_films = set(catalogue["id_imdb"])
    print(f"Catalogue chargé : {len(nos_films)} films.")

    principals = lire_principals(nos_films)
    personnes_utiles = set(principals["nconst"].dropna())
    print(f"Personnes à retrouver : {len(personnes_utiles)}")

    noms = lire_noms(personnes_utiles)
    resultat = assembler_equipe(catalogue, principals, noms)

    resultat.to_csv(FICHIER_SORTIE, index=False, encoding="utf-8-sig")

    duree = time.time() - debut
    print(f"Terminé en {duree:.1f} secondes -> {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
