"""
train_utils.py

Module utilitaire pour l'entraînement, l'évaluation et le calcul des métriques
dans le projet BrainScanAI.

Objectif dans le projet
-----------------------
Ce module centralise tout le "coeur ML" du pipeline Deep Learning :

- création du modèle CNN (ResNet18 pré-entraîné ImageNet)
- gestion du transfer learning (freeze backbone / fine-tuning partiel)
- boucle d'entraînement (loss + accuracy)
- évaluation sur un DataLoader de test
- calcul des métriques adaptées au contexte médical (precision/recall/F1/AUC)
- calcul d'un coût métier pondéré (FN >> FP)

Ce fichier est conçu pour être réutilisé dans tous les notebooks :
- entraînement weak (pseudo-labels)
- entraînement strong (labels réels)
- entraînement semi-supervisé (prétrain pseudo puis fine-tuning strong)
- cross-validation (cv_utils)

Le but est de garantir un code clair, stable et reproductible.

Fonctions disponibles
---------------------
1) Modèle
- create_model(device)
    Crée un ResNet18 pré-entraîné ImageNet et remplace la tête par une sortie binaire (2 classes).

2) Transfer learning
- freeze_backbone_train_head(model)
    Gèle toutes les couches sauf la tête (fc).

- unfreeze_layer4_and_head(model)
    Dégèle uniquement layer4 + tête (fc) pour un fine-tuning léger.

3) Entraînement / évaluation
- train_model(model, loader, criterion, optimizer, device, epochs=5, tag="MODEL")
    Entraîne le modèle et retourne un DataFrame d'historique (loss + accuracy par epoch).

- evaluate_model(model, loader, device)
    Retourne y_true, y_pred, y_proba(P(cancer)).

4) Métriques médicales
- compute_metrics_df(y_true, y_pred, y_proba, model_name="model", cost_fn=10, cost_fp=1)
    Calcule accuracy, precision/recall/F1 sur la classe cancer, ROC-AUC, confusion matrix,
    et un coût métier pondéré (FN plus grave que FP).

Utilité concrète
----------------
- Comparer factuellement plusieurs approches (weak vs strong vs semi-supervised).
- Fournir des métriques adaptées à la priorité médicale : limiter les FN.
- Alimenter MLflow (metrics + params).
- Standardiser la logique de training pour éviter les différences entre notebooks.

Dépendances principales
-----------------------
- torch / torchvision : modèle ResNet18 + entraînement
- numpy / pandas : stockage des résultats
- sklearn.metrics : métriques classification (AUC, confusion, precision, recall, etc.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import models

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def create_model(device: torch.device) -> nn.Module:
    """
    Crée un modèle CNN ResNet18 pré-entraîné ImageNet, adapté à la classification binaire.

    Objectif (dans le projet)
    -------------------------
    Utiliser un modèle pré-entraîné (transfer learning) afin de profiter
    de représentations visuelles robustes (bords, textures, motifs),
    puis remplacer la dernière couche (fc) pour prédire :
    - classe 0 : normal
    - classe 1 : cancer

    Paramètres
    ----------
    device : torch.device
        CPU ou CUDA.

    Retour
    ------
    torch.nn.Module
        ResNet18 pré-entraîné avec tête modifiée.
    """
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Remplacement de la couche fully connected finale pour 2 classes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)

    return model.to(device)


def freeze_backbone_train_head(model: nn.Module) -> None:
    """
    Gèle toutes les couches du réseau sauf la tête (fc).

    Objectif (dans le projet)
    -------------------------
    Entraîner uniquement la couche finale (fc) permet :
    - un entraînement plus rapide
    - moins de surapprentissage (dataset small)
    - une adaptation légère aux données médicales

    Principe
    --------
    - requires_grad=False pour toutes les couches
    - requires_grad=True uniquement pour model.fc
    """
    for p in model.parameters():
        p.requires_grad = False

    for p in model.fc.parameters():
        p.requires_grad = True


def unfreeze_layer4_and_head(model: nn.Module) -> None:
    """
    Fine-tuning léger : dégel uniquement de layer4 + fc.

    Objectif (dans le projet)
    -------------------------
    Adapter plus finement le modèle au domaine médical sans ré-entraîner tout le backbone.
    On débloque uniquement :
    - layer4 : dernière partie convolutionnelle (features haut niveau)
    - fc     : tête de classification

    Cela permet :
    - meilleure adaptation au dataset
    - coût d'entraînement raisonnable
    - risque de surapprentissage limité

    Principe
    --------
    - tout geler
    - puis dégeler layer4 et fc
    """
    for p in model.parameters():
        p.requires_grad = False

    for p in model.layer4.parameters():
        p.requires_grad = True

    for p in model.fc.parameters():
        p.requires_grad = True


def train_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 5,
    tag: str = "MODEL",
) -> pd.DataFrame:
    """
    Boucle d'entraînement simple (loss + accuracy).

    Objectif (dans le projet)
    -------------------------
    Entraîner un modèle sur un DataLoader donné (pseudo-labels ou strong labels)
    et afficher un suivi lisible.

    Le but n'est pas de faire un training ultra-optimisé,
    mais un training clair, stable et suffisant pour comparer les approches.

    Paramètres
    ----------
    model : torch.nn.Module
        Modèle à entraîner.
    loader : DataLoader
        DataLoader d'entraînement (shuffle=True recommandé).
    criterion : nn.Module
        Fonction de perte (CrossEntropyLoss dans ce projet).
    optimizer : torch.optim.Optimizer
        Optimiseur (Adam utilisé dans ce projet).
    device : torch.device
        CPU ou CUDA.
    epochs : int
        Nombre d'epochs.
    tag : str
        Préfixe affiché dans les logs console (ex : "WEAK", "STRONG", "SEMI_PRE").

    Retour
    ------
    pd.DataFrame
        Historique par epoch :
        - loss
        - accuracy
    """
    history: list[dict] = []

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())

            preds = logits.argmax(dim=1)
            correct += int((preds == yb).sum().item())
            total += int(yb.size(0))

        epoch_loss = running_loss / max(len(loader), 1)
        epoch_acc = correct / max(total, 1)

        print(f"[{tag}] Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

        history.append({
            "model": tag,
            "epoch": epoch + 1,
            "loss": epoch_loss,
            "accuracy": epoch_acc
        })

    return pd.DataFrame(history)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Évalue un modèle sur un DataLoader et retourne y_true, y_pred et y_proba.

    Objectif (dans le projet)
    -------------------------
    Obtenir les sorties nécessaires pour :
    - calculer les métriques (accuracy, recall, AUC, etc.)
    - afficher ROC / PR curves
    - analyser les erreurs (FN/FP)

    Format des sorties
    ------------------
    - y_true : labels réels (0/1)
    - y_pred : labels prédits (0/1)
    - y_proba : probabilité P(cancer=1) (float)

    Notes
    -----
    - On utilise softmax sur les logits (2 classes).
    - y_proba correspond à la colonne 1 (classe cancer).

    Paramètres
    ----------
    model : torch.nn.Module
        Modèle entraîné.
    loader : DataLoader
        DataLoader de test.
    device : torch.device
        CPU ou CUDA.

    Retour
    ------
    tuple(np.ndarray, np.ndarray, np.ndarray)
        (y_true, y_pred, y_proba)
    """
    model.eval()
    y_true, y_pred, y_proba = [], [], []

    for xb, yb in loader:
        xb = xb.to(device)

        logits = model(xb)                 # shape (B,2)
        probs = F.softmax(logits, dim=1)   # shape (B,2)
        preds = probs.argmax(dim=1)        # shape (B,)

        # On force le retour CPU numpy pour éviter tout bug GPU
        y_true.append(yb.cpu().numpy())
        y_pred.append(preds.cpu().numpy())
        y_proba.append(probs[:, 1].cpu().numpy())  # proba cancer

    return (
        np.concatenate(y_true),
        np.concatenate(y_pred),
        np.concatenate(y_proba),
    )


def compute_metrics_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "model",
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> pd.DataFrame:
    """
    Calcule les métriques principales + confusion matrix + coût métier.

    Objectif (dans le projet)
    -------------------------
    Fournir un tableau standardisé de métriques comparables entre modèles,
    avec une logique adaptée au contexte médical.

    Contexte médical
    ----------------
    - FN (cancer raté) = erreur critique
    - FP (fausse alerte) = moins grave mais coûteuse

    On modélise cela via un coût métier :
        cost = cost_fn * FN + cost_fp * FP

    Paramètres
    ----------
    y_true : np.ndarray
        Labels réels (0 normal / 1 cancer).
    y_pred : np.ndarray
        Labels prédits (0/1).
    y_proba : np.ndarray
        Probabilités P(cancer=1).
    model_name : str
        Nom du modèle affiché dans le DataFrame.
    cost_fn : float
        Poids attribué à un faux négatif.
    cost_fp : float
        Poids attribué à un faux positif.

    Retour
    ------
    pd.DataFrame
        Une ligne contenant :
        - accuracy
        - precision_cancer
        - recall_cancer
        - f1_cancer
        - roc_auc
        - tn/fp/fn/tp
        - coût métier
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Coût métier pondéré (FN beaucoup plus cher que FP)
    cost = cost_fn * fn + cost_fp * fp

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_cancer": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_cancer": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_cancer": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_fn": float(cost_fn),
        "cost_fp": float(cost_fp),
        "cost": float(cost),
    }

    return pd.DataFrame([metrics])