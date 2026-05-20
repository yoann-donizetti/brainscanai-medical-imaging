"""
io_utils.py

Module utilitaire pour la gestion des fichiers images du projet.

Objectif dans le projet
-----------------------
Fournir des fonctions simples pour explorer les dossiers d’images
et vérifier la cohérence du dataset avant tout traitement.

Fonctions disponibles
---------------------
- list_images(folder, recursive=False) :
    Liste toutes les images valides (.jpg, .jpeg, .png) d’un dossier.

- count_extensions(paths) :
    Compte le nombre de fichiers par extension afin de vérifier l’homogénéité
    des formats.

Utilité concrète
----------------
- Vérifier que les dossiers cancer / normal / unlabeled sont complets.
- Contrôler les formats d’images.
- Garantir la reproductibilité (tri des fichiers).

Dépendances principales
-----------------------
- pathlib : gestion des chemins de fichiers
- collections.Counter : comptage des extensions
"""

from __future__ import annotations

from pathlib import Path
from collections import Counter
from typing import Iterable, List, Union

VALID_EXTS = {".jpg", ".jpeg", ".png"}
PathLike = Union[Path, str]


def list_images(folder: PathLike, recursive: bool = False) -> List[Path]:
    """
    Liste toutes les images valides d’un dossier.

    Objectif (dans le projet)
    -------------------------
    - Récupérer automatiquement les images d’un dossier (cancer / normal / unlabeled).
    - Compter combien d’images on a par catégorie.
    - Vérifier que le dataset est complet avant traitement.

    Fonctionnement
    --------------
    - Parcourt le dossier (option récursive ou non).
    - Garde uniquement les fichiers avec extension image autorisée.
    - Ignore la casse (.JPG = .jpg).
    - Trie la liste pour avoir toujours le même ordre (reproductibilité).

    Paramètres
    ----------
    folder : Path | str
        Dossier contenant les images.

    recursive : bool, default=False
        Si True, cherche aussi dans les sous-dossiers.

    Retour
    ------
    list[Path]
        Liste triée des chemins d’images trouvées.
    """
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Ce chemin n'est pas un dossier : {folder}")

    iterator = folder.rglob("*") if recursive else folder.iterdir()

    paths: List[Path] = []
    for p in iterator:
        if p.is_file() and p.suffix.lower() in VALID_EXTS:
            paths.append(p)

    return sorted(paths)


def count_extensions(paths: Iterable[PathLike]) -> Counter[str]:
    """
    Compte le nombre de fichiers par extension.

    Objectif (dans le projet)
    -------------------------
    - Vérifier que toutes les images sont bien au même format.
    - Détecter des formats inattendus (.bmp, .tiff…).
    - S’assurer que le dataset est propre avant preprocessing.

    Fonctionnement
    --------------
    - Récupère l’extension de chaque fichier.
    - Met tout en minuscules (.JPG -> .jpg).
    - Compte les occurrences avec Counter.

    Paramètres
    ----------
    paths : iterable de Path | str
        Liste de chemins de fichiers.

    Retour
    ------
    Counter[str]
        Exemple : Counter({'.jpg': 1506})
    """
    exts = [Path(p).suffix.lower() for p in paths]
    return Counter(exts)