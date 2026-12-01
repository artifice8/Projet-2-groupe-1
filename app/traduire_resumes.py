from pathlib import Path

import argostranslate.package
import argostranslate.translate
import pandas as pd

# Chemins relatifs au script (fonctionnent quel que soit le dossier de lancement)
DOSSIER_APP = Path(__file__).parent
FICHIER_ENTREE = DOSSIER_APP.parent / "data" / "propre" / "film_complet.csv"
FICHIER_SORTIE = DOSSIER_APP / "resumes_fr.csv"

LANGUE_SOURCE = "en"
LANGUE_CIBLE = "fr"
FREQUENCE_SAUVEGARDE = 100
MAX_ECHECS_CONSECUTIFS = 20


def preparer_modele():
    """Télécharge et installe le modèle Argos Translate anglais -> français si absent."""
    installes = argostranslate.package.get_installed_packages()
    deja_installe = any(
        p.from_code == LANGUE_SOURCE and p.to_code == LANGUE_CIBLE for p in installes
    )
    if deja_installe:
        print("Modèle Argos Translate anglais -> français prêt (déjà installé).")
        return

    print("Premier lancement : téléchargement et installation du modèle anglais -> français...")
    argostranslate.package.update_package_index()
    disponibles = argostranslate.package.get_available_packages()
    paquet = next(
        (p for p in disponibles if p.from_code == LANGUE_SOURCE and p.to_code == LANGUE_CIBLE),
        None,
    )
    if paquet is None:
        raise RuntimeError("Modèle anglais -> français introuvable dans Argos Translate.")

    chemin_paquet = paquet.download()
    argostranslate.package.install_from_path(chemin_paquet)
    print("Modèle anglais -> français installé avec succès.")


def sauvegarder(resultats, chemin_sortie):
    """Enregistre les résumés dans app/resumes_fr.csv."""
    df_sortie = pd.DataFrame(
        list(resultats.items()),
        columns=["id_imdb", "resume_fr"],
    )
    df_sortie.to_csv(chemin_sortie, index=False)


def main():
    preparer_modele()

    # Lecture seule du catalogue (identifiant et résumé anglais)
    films = pd.read_csv(
        FICHIER_ENTREE,
        usecols=["id_imdb", "resume"],
        dtype={"id_imdb": str},
    )
    total = len(films)

    # Chargement de l'existant pour reprendre sans retraduire ce qui est déjà en français
    resultats = {}
    if FICHIER_SORTIE.exists():
        df_existant = pd.read_csv(
            FICHIER_SORTIE,
            dtype={"id_imdb": str, "resume_fr": str},
            keep_default_na=False,
        )
        resultats = dict(zip(df_existant["id_imdb"], df_existant["resume_fr"]))
        print(f"Reprise détectée : {len(resultats)} lignes chargées depuis resumes_fr.csv.")

    traduits = 0
    echecs = 0
    echecs_consecutifs = 0
    nouveaux = 0

    try:
        for i, (_, ligne) in enumerate(films.iterrows(), start=1):
            id_imdb = str(ligne["id_imdb"])
            texte = "" if pd.isna(ligne["resume"]) else str(ligne["resume"]).strip()

            if texte == "":
                if id_imdb not in resultats:
                    resultats[id_imdb] = ""
                    nouveaux += 1
            else:
                existant = resultats.get(id_imdb, "")
                # On ne retraduit pas les résumés déjà traduits (non vides et différents de l'anglais)
                deja_en_francais = existant != "" and existant != texte

                if not deja_en_francais:
                    try:
                        traduction = argostranslate.translate.translate(
                            texte, LANGUE_SOURCE, LANGUE_CIBLE
                        )
                        traduction = (traduction or "").strip()
                        if traduction == "" or traduction == texte:
                            raise ValueError("Traduction vide ou identique au texte source.")
                        resultats[id_imdb] = traduction
                        traduits += 1
                        echecs_consecutifs = 0
                    except Exception as err:
                        resultats[id_imdb] = texte
                        echecs += 1
                        echecs_consecutifs += 1
                        if echecs <= 5:
                            print(f"  Échec ({id_imdb}) : {type(err).__name__}: {err}")
                        if echecs_consecutifs >= MAX_ECHECS_CONSECUTIFS:
                            sauvegarder(resultats, FICHIER_SORTIE)
                            print(
                                f"Arrêt : {MAX_ECHECS_CONSECUTIFS} échecs consécutifs. "
                                "Progression sauvegardée."
                            )
                            return

                    nouveaux += 1

            # Sauvegarde et affichage de la progression tous les 100 films
            if i % FREQUENCE_SAUVEGARDE == 0 or i == total:
                if nouveaux > 0:
                    sauvegarder(resultats, FICHIER_SORTIE)
                    nouveaux = 0
                print(f"{i} / {total} | traduits : {traduits} | échecs : {echecs}")

    except KeyboardInterrupt:
        if nouveaux > 0:
            sauvegarder(resultats, FICHIER_SORTIE)
        print("\nScript interrompu : l'avancement a bien été sauvegardé.")


if __name__ == "__main__":
    main()
