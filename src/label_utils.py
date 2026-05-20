"""
label_utils.py

Module utilitaire pour la déduction automatique des labels d’images
à partir de leur chemin de fichier.

Objectif dans le projet
-----------------------
Attribuer un label ("cancer", "normal" ou "unlabeled") sans avoir
besoin d’un fichier CSV externe, en se basant uniquement sur
l’arborescence des dossiers.

Fonctions disponibles
---------------------
- label_from_path_str(path_str) :
  Déduit le label d’une image à partir du nom de son dossier parent.

Utilité concrète
----------------
- Création rapide de DataFrames d’images.
- Cohérence unique de la logique de labellisation.
- Réduction des dépendances à des fichiers externes.

Dépendances principales
-----------------------
- pathlib : manipulation des chemins de fichiers
"""

from __future__ import annotations

from pathlib import Path


# Labels reconnus automatiquement via l’arborescence
KNOWN_LABELS = {"cancer", "normal"}


def label_from_path_str(path_str: str) -> str:
    """
    Déduit le label d’une image à partir de son chemin fichier.

    Objectif (dans le projet)
    -------------------------
    Associer automatiquement un label aux images sans lire de fichier CSV.
    On se base uniquement sur l’arborescence des dossiers.

    Règle utilisée
    --------------
    - Si l’image est dans un dossier "cancer"  -> label = "cancer"
    - Si l’image est dans un dossier "normal"  -> label = "normal"
    - Sinon                                   -> label = "unlabeled"

    Exemple de chemins
    ------------------
    .../avec_labels/cancer/img1.jpg   -> "cancer"
    .../avec_labels/normal/img2.jpg   -> "normal"
    .../sans_label/img3.jpg           -> "unlabeled"

    Paramètres
    ----------
    path_str : str
        Chemin complet vers l’image.

    Retour
    ------
    str
        "cancer", "normal" ou "unlabeled".

    Intérêt
    -------
    - Évite de maintenir un fichier de labels séparé.
    - Garantit une logique unique de labellisation dans tout le code.
    - Utile pour créer rapidement des DataFrames d’images.
    """

    if not path_str:
        return "unlabeled"

    p = Path(path_str)
    parent_name = p.parent.name.lower()

    if parent_name in KNOWN_LABELS:
        return parent_name

    return "unlabeled"