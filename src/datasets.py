"""
datasets.py

Module de datasets PyTorch pour le projet BrainScanAI.

Objectif dans le projet
-----------------------
Centraliser les classes Dataset utilisées dans tout le pipeline image :
- chargement d’images non labellisées (embeddings, clustering, pseudo-labels)
- chargement d’images labellisées (strong/pseudo) pour entraîner un CNN

Utilité
--------------------
- Avoir un format unique (x, y) compatible avec DataLoader
- Sécuriser le chargement (conversion RGB, erreurs de label)
- Rendre le code d’entraînement plus lisible (notebooks plus propres)

Datasets disponibles
--------------------
- ImagePathDataset :
    Dataset minimal pour images *sans labels* à partir d’une liste de chemins.
    Retourne (x, path).

- ImageClassificationDataset :
    Dataset pour images *avec labels* (strong ou pseudo).
    Retourne (x, y) avec y en int (0/1).

Dépendances principales
-----------------------
- Pillow (PIL) : ouverture des images
- torch.utils.data.Dataset : interface PyTorch Dataset
- pandas : gestion des DataFrames (paths + labels)
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple, Union

from PIL import Image
import pandas as pd
from torch.utils.data import Dataset


# Mapping commun à tout le projet
# - normal -> 0
# - cancer -> 1
LABEL_TO_ID = {"normal": 0, "cancer": 1}


# ============================================================
# Images non labellisées à partir d'une liste de chemins
# ============================================================

class ImagePathDataset(Dataset):
    """
    Dataset PyTorch pour images non labellisées.

    Objectif (dans le projet)
    -------------------------
    Charger des images à partir d’une liste de chemins, typiquement pour :
    - extraction d’embeddings
    - clustering
    - génération de pseudo-labels

    Entrée
    ------
    paths : iterable[str | Path]
        Liste de chemins vers des images.
    transform : callable, optionnel
        Transform torchvision (Resize/ToTensor/Normalize, etc.)

    Sortie (__getitem__)
    --------------------
    x : Tensor (si transform) ou Image PIL (si transform=None)
    path : str
        Chemin de l’image (utile pour tracer / sauvegarder des résultats).
    """

    def __init__(self, paths: Iterable[Union[str, "Path"]], transform=None):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        """Retourne le nombre d’images."""
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[object, str]:
        """
        Charge une image et applique les transformations.

        Notes
        -----
        - On force en RGB pour homogénéiser le dataset.
        - On renvoie aussi le path (très pratique pour relier résultats ↔ fichiers).
        """
        path = self.paths[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            x = self.transform(im) if self.transform else im
        return x, str(path)


# ============================================================
# Images labellisées (strong ou pseudo)
# ============================================================

class ImageClassificationDataset(Dataset):
    """
    Dataset PyTorch pour classification binaire (normal vs cancer).

    Objectif 
    -------------------------
    Alimenter le CNN (ResNet18) avec des images et leurs labels, pour :
    - entraînement supervisé sur données strong
    - entraînement sur pseudo-labels
    - fine-tuning dans le pipeline semi-supervisé

    Entrée
    ------
    df : pd.DataFrame
        Doit contenir :
        - "path" : chemin vers l’image
        - label_col : colonne label ("label" ou "pseudo_label" typiquement)
    transform : callable, optionnel
        Transform torchvision
    label_col : str
        Nom de la colonne contenant le label.

    Sortie (__getitem__)
    --------------------
    x : Tensor (si transform) ou Image PIL
    y : int
        0 = normal, 1 = cancer (via LABEL_TO_ID)
    """

    def __init__(self, df: pd.DataFrame, transform=None, label_col: str = "label"):
        self.df = df.reset_index(drop=True).copy()
        self.transform = transform
        self.label_col = label_col

        # Sécurités : on fail fast si le DataFrame n’a pas les colonnes attendues
        if "path" not in self.df.columns:
            raise ValueError("df doit contenir une colonne 'path'")
        if self.label_col not in self.df.columns:
            raise ValueError(f"df doit contenir la colonne '{self.label_col}'")

    def __len__(self) -> int:
        """Retourne le nombre d’images."""
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[object, int]:
        """
        Charge une image et retourne (x, y).

        Détails
        -------
        - label_str est converti en lowercase pour tolérer 'Cancer'/'cancer', etc.
        - si label inconnu -> erreur explicite (évite d’entraîner sur du bruit silencieux)
        """
        path = self.df.loc[idx, "path"]
        label_str = str(self.df.loc[idx, self.label_col]).lower()

        if label_str not in LABEL_TO_ID:
            raise ValueError(f"Label inconnu : {label_str} (attendu: {list(LABEL_TO_ID.keys())})")

        y = LABEL_TO_ID[label_str]

        with Image.open(path) as im:
            im = im.convert("RGB")
            x = self.transform(im) if self.transform else im

        return x, y
