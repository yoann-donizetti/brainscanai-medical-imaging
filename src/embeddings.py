"""
embedding.py

Module utilitaire pour l’extraction d’embeddings (features visuelles)
à partir d’images via un modèle deep learning.

Objectif dans le projet
-----------------------
Transformer des images médicales en vecteurs numériques afin de pouvoir appliquer
des méthodes d’analyse non supervisée comme :

- PCA (réduction de dimension)
- clustering (KMeans, GMM…)
- génération de pseudo-labels

Principe général
----------------
image -> CNN (extracteur de features) -> vecteur numérique -> analyse non supervisée

Le modèle CNN n’est pas utilisé ici pour classifier directement,
mais comme extracteur de représentation visuelle.

Fonctions disponibles
---------------------
- extract_embeddings :
    Passe un lot d’images dans un modèle et retourne :
    - embeddings (np.ndarray)
    - paths associés

Utilisation typique
-------------------
- Embeddings strong/unlabeled
- PCA sur embeddings
- Clustering GMM/KMeans
- Attribution pseudo-labels

Dépendances principales
-----------------------
- PyTorch : inférence sur batches d’images
- NumPy : stockage et concaténation des vecteurs
- DataLoader : gestion efficace des lots

Ce module est utilisé avant l’apprentissage supervisé/semi-supervisé.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, List[str]]:
    """
    Extrait les embeddings (vecteurs de caractéristiques) des images.

    Objectif (dans le projet)
    -------------------------
    Transformer chaque image en un vecteur numérique (ex : 512 valeurs)
    pour pouvoir ensuite faire :

    - PCA / réduction de dimension
    - clustering (KMeans, GMM…)
    - génération de pseudo-labels

    Autrement dit :
    image -> CNN -> vecteur de features -> analyse non supervisée.

    Paramètres
    ----------
    model : torch.nn.Module
        Modèle utilisé comme extracteur de features
        (ex : ResNet18 sans la couche finale de classification).

    loader : DataLoader
        Fournit des batches (images, paths).

    device : torch.device
        CPU ou GPU ("cpu" ou "cuda").

    Retour
    ------
    embeddings : np.ndarray (N, D)
        Tableau des embeddings pour N images.
        D dépend du modèle (512 pour ResNet18).

    paths : list[str]
        Chemins des images, dans le même ordre que les embeddings.

    Notes
    -----
    - model.eval() active le mode inference (dropout/bn fixes).
    - torch.no_grad() désactive les gradients (plus rapide, moins mémoire).
    - Conversion en NumPy pour compatibilité avec sklearn.
    """

    model.eval()

    all_embs: List[np.ndarray] = []
    all_paths: List[str] = []

    for xb, pb in loader:
        xb = xb.to(device)

        emb = model(xb)  # (B, D)
        emb = emb.cpu().numpy()

        all_embs.append(emb)
        all_paths.extend(pb)

    embeddings = np.vstack(all_embs)

    return embeddings, all_paths