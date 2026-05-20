"""
viz_utils.py

Module utilitaire pour la visualisation d’images et de résultats de classification
dans le projet.

Objectif dans le projet
-----------------------
Permettre une exploration visuelle rapide du dataset et des performances du modèle
afin de détecter :

- anomalies (images corrompues, floues, bruitées),
- différences entre classes (normal / cancer / unlabeled),
- problèmes de contraste,
- erreurs du modèle (FN / FP),
- qualité globale (courbes ROC/PR, matrice de confusion).

Fonctions disponibles
---------------------
- show_grid(paths, title, n=24, cols=6, seed=None)
    Affiche une grille d’images tirées aléatoirement.

- show_images_grid_with_proba(image_paths, probas, title="Images", ncols=4, figsize=(12, 8))
    Affiche une grille d’images avec la probabilité associée (utile pour FN/FP).

- plot_confusion(y_true, y_pred, title="Confusion Matrix", labels=("normal","cancer"))
    Affiche une matrice de confusion.

- plot_roc(y_true, y_proba, title="ROC Curve")
    Affiche une courbe ROC + AUC.

- plot_pr(y_true, y_proba, title="Precision-Recall Curve")
    Affiche une courbe Precision-Recall + AP.

- show_errors(test_df, y_true, y_pred, y_proba, title_prefix="", show_images=True, max_print=50)
    Identifie FN/FP et (optionnel) affiche une grille d’images avec proba.

Utilité concrète
----------------
- Contrôle qualité visuel du dataset (EDA).
- Vérification rapide des dossiers d’images.
- Analyse d’erreurs (FN/FP) et interprétation des sorties modèle.

Dépendances principales
-----------------------
- matplotlib : affichage
- PIL (Pillow) : ouverture des images
- numpy : calculs de grille
- scikit-learn : métriques (confusion, ROC, PR)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union, Any, Dict

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

PathLike = Union[Path, str]


def show_grid(
    paths: Sequence[PathLike],
    title: str,
    n: int = 24,
    cols: int = 6,
    seed: Optional[int] = None,
) -> None:
    """
    Affiche une grille d’images aléatoires du dataset.

    Objectif (dans le projet)
    -------------------------
    Vérification visuelle rapide :
    - qualité globale,
    - différences entre classes,
    - détection d’images bizarres / corrompues.

    Paramètres
    ----------
    paths : sequence[Path | str]
        Chemins vers les images.
    title : str
        Titre affiché au-dessus de la grille.
    n : int, default=24
        Nombre maximum d’images à afficher.
    cols : int, default=6
        Nombre de colonnes dans la grille.
    seed : int | None, default=None
        Si renseigné, rend l’échantillonnage reproductible.

    Comportement
    ------------
    - Sélection aléatoire de min(n, len(paths)) images.
    - Ignore une image si elle est illisible (ne plante pas la grille).
    - RGB et niveaux de gris gérés automatiquement.
    """
    if not paths:
        print(f"Aucune image pour {title}")
        return

    rng = random.Random(seed)
    paths_p = [Path(p) for p in paths]

    pick = rng.sample(paths_p, k=min(n, len(paths_p)))
    rows = int(np.ceil(len(pick) / cols))

    plt.figure(figsize=(cols * 2.6, rows * 2.6))

    i_plot = 1
    for p in pick:
        try:
            with Image.open(p) as im:
                plt.subplot(rows, cols, i_plot)
                plt.imshow(im, cmap="gray" if im.mode == "L" else None)
                plt.axis("off")
                plt.title(p.name[:16])
                i_plot += 1
        except Exception:
            continue

    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def plot_confusion(
    y_true,
    y_pred,
    title: str = "Confusion Matrix",
    labels: Tuple[str, str] = ("normal", "cancer"),
) -> None:
    """
    Affiche la matrice de confusion.

    Objectif (dans le projet)
    -------------------------
    Donner une vue “clinique” des erreurs :
    - FN : cancers ratés (le plus critique)
    - FP : fausses alertes (à contrôler)

    Paramètres
    ----------
    y_true : array-like
        Labels réels (0/1).
    y_pred : array-like
        Labels prédits (0/1).
    title : str
        Titre du graphique.
    labels : tuple[str, str]
        Noms d’affichage des classes (ordre = 0 puis 1).
    """
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=list(labels))
    disp.plot(values_format="d")
    plt.title(title)
    plt.grid(False)
    plt.show()


def plot_roc(y_true, y_proba, title: str = "ROC Curve") -> None:
    """
    Affiche la courbe ROC + AUC.

    Objectif (dans le projet)
    -------------------------
    Mesurer la capacité de séparation globale des scores (indépendante d’un seuil).

    Paramètres
    ----------
    y_true : array-like
        Labels réels (0/1).
    y_proba : array-like
        Probabilité P(cancer=1).
    title : str
        Titre du graphique.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_pr(y_true, y_proba, title: str = "Precision-Recall Curve") -> None:
    """
    Affiche la courbe Precision-Recall + AP.

    Objectif (dans le projet)
    -------------------------
    Suivre le compromis précision/rappel.
    En médical : on surveille surtout le recall cancer (FN critiques).

    Paramètres
    ----------
    y_true : array-like
        Labels réels (0/1).
    y_proba : array-like
        Probabilité P(cancer=1).
    title : str
        Titre du graphique.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def show_images_grid_with_proba(
    image_paths: Sequence[PathLike],
    probas: Sequence[float],
    title: str = "Images",
    ncols: int = 4,
    figsize: Tuple[int, int] = (12, 8),
) -> None:
    """
    Affiche une grille d’images avec leur probabilité associée.

    Objectif (dans le projet)
    -------------------------
    Analyse d’erreurs :
    - afficher les FN (cancers prédits “normal”)
    - afficher les FP (normaux prédits “cancer”)
    en montrant la proba P(cancer) pour comprendre la “confiance” du modèle.

    Paramètres
    ----------
    image_paths : sequence[Path | str]
        Chemins des images à afficher.
    probas : sequence[float]
        Probabilités associées (même ordre que image_paths).
    title : str
        Titre global.
    ncols : int
        Nombre de colonnes dans la grille.
    figsize : tuple[int,int]
        Taille matplotlib.
    """
    n = len(image_paths)
    if n == 0:
        print("Aucune image à afficher.")
        return

    if len(probas) != n:
        raise ValueError("image_paths et probas doivent avoir la même longueur")

    nrows = int(np.ceil(n / ncols))

    plt.figure(figsize=figsize)
    for i, (path, proba) in enumerate(zip(image_paths, probas)):
        img = Image.open(path).convert("RGB")
        plt.subplot(nrows, ncols, i + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"p={float(proba):.3f}")

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()


def show_errors(
    test_df,
    y_true,
    y_pred,
    y_proba,
    title_prefix: str = "",
    show_images: bool = True,
    max_print: int = 50,
) -> Dict[str, Any]:
    """
    Identifie et affiche les erreurs de classification (FN / FP).

    Objectif (dans le projet)
    -------------------------
    Rendre l’analyse d’erreurs concrète et exploitable :
    - FN (cancers ratés) : priorité clinique
    - FP (fausses alertes) : charge clinique / stress patient

    Ce helper :
    - calcule les index FN/FP,
    - récupère les paths correspondant dans le test_df,
    - affiche (optionnel) une grille d’images avec la proba P(cancer).

    Paramètres
    ----------
    test_df : pd.DataFrame
        Doit contenir une colonne "path" dans le même ordre que y_true/y_pred/y_proba.
    y_true : array-like
        Labels réels (0/1).
    y_pred : array-like
        Labels prédits (0/1).
    y_proba : array-like
        Probabilité P(cancer=1) (float).
    title_prefix : str
        Préfixe pour les prints et titres.
    show_images : bool, default=True
        Si True, affiche les grilles FN/FP.
    max_print : int, default=50
        Nombre max de lignes (path+proba) à afficher pour FN et FP.

    Retour
    ------
    dict
        {
          "fn_idx": np.ndarray,
          "fp_idx": np.ndarray,
          "fn_paths": list[str],
          "fp_paths": list[str],
          "fn_probas": list[float],
          "fp_probas": list[float],
        }
    """
    test_paths = test_df["path"].values

    fn_idx = np.where((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 0))[0]
    fp_idx = np.where((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 1))[0]

    fn_paths = [str(test_paths[i]) for i in fn_idx]
    fn_probas = [float(np.asarray(y_proba)[i]) for i in fn_idx]

    fp_paths = [str(test_paths[i]) for i in fp_idx]
    fp_probas = [float(np.asarray(y_proba)[i]) for i in fp_idx]

    print(f"\n[{title_prefix}] FN={len(fn_paths)} | FP={len(fp_paths)}")

    if len(fn_paths) > 0:
        print("FN paths + proba_cancer:")
        for p, pr in list(zip(fn_paths, fn_probas))[:max_print]:
            print(f" - {p} | proba_cancer={pr:.4f}")
        if show_images:
            show_images_grid_with_proba(fn_paths, fn_probas, title=f"{title_prefix} — Faux négatifs")

    if len(fp_paths) > 0:
        print("FP paths + proba_cancer:")
        for p, pr in list(zip(fp_paths, fp_probas))[:max_print]:
            print(f" - {p} | proba_cancer={pr:.4f}")
        if show_images:
            show_images_grid_with_proba(fp_paths, fp_probas, title=f"{title_prefix} — Faux positifs")

    return {
        "fn_idx": fn_idx,
        "fp_idx": fp_idx,
        "fn_paths": fn_paths,
        "fp_paths": fp_paths,
        "fn_probas": fn_probas,
        "fp_probas": fp_probas,
    }
