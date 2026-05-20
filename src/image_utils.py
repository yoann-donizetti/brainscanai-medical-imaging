"""
image_utils.py

Module utilitaire pour l’analyse et le contrôle qualité des images du projet.

Objectif dans le projet
-----------------------
Fournir des fonctions simples pour inspecter et vérifier les images
avant les étapes de machine learning (embeddings, clustering, CNN).

Fonctions disponibles
---------------------
- image_info(path) :
  Analyse une image et retourne ses caractéristiques techniques
  (dimensions, mode couleur, type de pixels, min/max…).

- check_corrupted_images(paths) :
  Détecte les images corrompues ou illisibles afin d’éviter
  des erreurs lors du chargement par PyTorch.

Utilité concrète
----------------
- Vérifier la cohérence du dataset image.
- Détecter des fichiers endommagés.
- Contrôler les formats (RGB, niveaux de gris…).
- Sécuriser le pipeline avant entraînement.

Dépendances principales
-----------------------
- Pillow (PIL) : ouverture et vérification des images
- NumPy : analyse des pixels
- pathlib : gestion des chemins de fichiers
"""

from pathlib import Path
from typing import Iterable, List, Tuple, Dict

import numpy as np
from PIL import Image


def image_info(path: Path) -> Dict:
    """
    Retourne les infos techniques d'une image (EDA / contrôle qualité).

    Objectif (dans le projet)
    -------------------------
    Vérifier rapidement que les images du dataset sont cohérentes avant :
    - preprocessing (Resize/Normalize)
    - extraction d'embeddings
    - entraînement du CNN

    Ce que la fonction récupère
    ---------------------------
    - mode couleur (RGB, L...)
    - largeur / hauteur
    - forme du tableau numpy (H,W) ou (H,W,C)
    - dtype (souvent uint8)
    - min / max des pixels

    Paramètres
    ----------
    path : Path
        Chemin vers l'image.

    Retour
    ------
    dict
        Dictionnaire avec les infos techniques.
        Si l'image est illisible, retourne {"error": "..."}.
    """

    path = Path(path)

    try:
            # Taille du fichier sur le disque (en octets)
            file_size_bytes = path.stat().st_size

            with Image.open(path) as im:
                arr = np.array(im)

                return {
                    "file": path.name,
                    "path": str(path),

                    # Infos image
                    "mode": im.mode,
                    "size_w": im.size[0],
                    "size_h": im.size[1],
                    "ndim": arr.ndim,
                    "shape": str(arr.shape),
                    "dtype": str(arr.dtype),
                    "min": float(arr.min()),
                    "max": float(arr.max()),

                    "file_size_bytes": file_size_bytes,
                    "file_size_mb": round(file_size_bytes / (1024 ** 2), 3),
                }

    except Exception as e:
        # En cas d’erreur (image corrompue, format invalide…)
        return {
            "file": path.name,
            "path": str(path),
            "error": str(e),
        }


def check_corrupted_images(
    paths: Iterable[Path | str],
) -> List[Tuple[str, str]]:
    """
    Détecte les images corrompues ou illisibles dans une liste de fichiers.

    Objectif (dans le projet)
    -------------------------
    Éviter de planter plus tard pendant :
    - le DataLoader PyTorch
    - l'extraction d'embeddings
    - l'entraînement du modèle

    Méthode
    -------
    - Ouvre l'image avec PIL
    - `im.verify()` vérifie l'intégrité du fichier sans charger tous les pixels
      (rapide et peu coûteux)

    Paramètres
    ----------
    paths : iterable de Path ou str
        Liste des chemins vers les images.

    Retour
    ------
    bad : list[tuple[str, str]]
        Liste des images problématiques :
        (chemin, message_erreur)
        -> liste vide si tout est OK.
    """

    bad: List[Tuple[str, str]] = []

    # Parcours de toutes les images
    for p in paths:
        p = Path(p)

        try:
            with Image.open(p) as im:
                # Vérification interne du fichier
                im.verify()

        except Exception as e:
            bad.append((str(p), str(e)))

    return bad