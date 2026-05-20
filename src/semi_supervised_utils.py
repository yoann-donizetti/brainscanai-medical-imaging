# src/semi_supervised_utils.py

# src/semi_supervised_utils.py

"""
semi_supervised_utils.py


Module utilitaire SEMI-supervisé pour BrainScanAI.


Objectif (projet)
-----------------
Ce module centralise le pipeline semi-supervisé de manière SIMPLE et reproductible,


1) run_semi_supervised
   - Exécution classique (sans cross-validation)
   - Fine-tuning sur strong_train
   - Évaluation sur strong_test

2) cv_semi_supervised
   - Exécution avec Cross-Validation sur df_strong
   - Fine-tuning et évaluation sur chaque fold


Principe clé : réutilisation du modèle WEAK
-------------------------------------------
Dans BrainScanAI, le modèle WEAK correspond à un modèle pré-entraîné sur les données
pseudo-labellisées (df_pseudo).

Le modèle WEAK est entraîné UNE SEULE FOIS, puis réutilisé comme point de départ :

- pour le fine-tuning final
- pour chaque fold de la cross-validation

Cela permet :
- d’éviter de recalculer le PRETRAIN à chaque variante / fold
- de réduire fortement le temps de calcul
- de rendre les comparaisons entre runs plus fiables

"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.datasets import ImageClassificationDataset
from src.train_utils import (
    create_model,
    unfreeze_layer4_and_head,
    train_model,
    evaluate_model,
    compute_metrics_df,
)


# ============================================================
# 1) RUN SEMI (sans CV) : FT only, depuis weak
# ============================================================
def run_semi_supervised(
    *,
    model_weak: torch.nn.Module,
    df_strong_train: pd.DataFrame,
    df_strong_test: pd.DataFrame,
    preprocess,
    device: torch.device,
    semi_params: Dict,
    batch_size: int = 32,
    num_workers: int = 0,
    criterion: nn.Module | None = None,
) -> Tuple[torch.nn.Module, pd.DataFrame, float]:
    """
    Exécute le pipeline semi-supervisé complet (sans Cross-Validation),
    en partant d'un modèle WEAK déjà pré-entraîné.

    Pipeline exécuté
    ----------------
    1) Initialisation :
       - création d'un nouveau modèle ResNet18
       - chargement des poids depuis le modèle weak (model_weak)

    2) Fine-tuning (FT) sur strong_train :
       - dégel partiel du modèle (layer4 + head)
       - entraînement sur les labels réels (strong)

    3) Évaluation sur strong_test :
       - calcul des prédictions
       - calcul des métriques métier (recall cancer, précision, F1, ROC-AUC, coût...)
    Retour
    ------
    model_final : torch.nn.Module
        Modèle final après fine-tuning.

    df_metrics : pd.DataFrame
        DataFrame contenant 1 ligne avec toutes les métriques finales.

    run_time_sec : float
        Temps total d'exécution du fine-tuning + évaluation.
    """
    required = ["name", "lr_ft", "epochs_ft", "wd_ft"]
    missing = [k for k in required if k not in semi_params]
    if missing:
        raise ValueError(f"semi_params missing keys: {missing}")

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    pin_memory = (device.type == "cuda")

    # loaders strong
    strong_train_ds = ImageClassificationDataset(df_strong_train, transform=preprocess, label_col="label")
    strong_test_ds  = ImageClassificationDataset(df_strong_test,  transform=preprocess, label_col="label")

    strong_train_loader = DataLoader(
        strong_train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    strong_test_loader = DataLoader(
        strong_test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    # --- copie des poids weak -> nouveau modèle ---
    # snapshot CPU-safe pour éviter des surprises device
    base_state = {k: v.detach().cpu().clone() for k, v in model_weak.state_dict().items()}

    model = create_model(device)
    model.load_state_dict(base_state, strict=True)
    model.to(device)

    t0 = time.time()

    # FT only
    unfreeze_layer4_and_head(model)

    opt_ft = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=float(semi_params["lr_ft"]),
        weight_decay=float(semi_params["wd_ft"]),
    )

    _ = train_model(
        model=model,
        loader=strong_train_loader,
        criterion=criterion,
        optimizer=opt_ft,
        device=device,
        epochs=int(semi_params["epochs_ft"]),
        tag=f"{semi_params['name']}_FT",
    )

    # EVAL
    y_true, y_pred, y_proba = evaluate_model(model, strong_test_loader, device)
    df_metrics = compute_metrics_df(y_true, y_pred, y_proba, model_name=semi_params["name"])

    run_time = time.time() - t0
    return model, df_metrics, float(run_time)


# ============================================================
# 2) CV SEMI : FT only par fold, depuis weak
# ============================================================
def cv_semi_supervised(
    *,
    model_weak: torch.nn.Module,
    df_strong: pd.DataFrame,
    preprocess,
    device: torch.device,
    semi_params: Dict,
    n_splits: int = 5,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    criterion: nn.Module | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lance une Cross-Validation (CV) du pipeline semi-supervisé,
    en partant à chaque fold d’un modèle WEAK identique.

    ------------
    La CV est réalisée uniquement sur df_strong car ce dataset contient les vrais labels.
    On cherche à mesurer la capacité du modèle à généraliser sur des données fiables.

    Fonctionnement
    --------------
    1) Split stratifié de df_strong en K folds
       (même proportion cancer/normal dans chaque fold)

    2) Pour chaque fold :
       - création d'un nouveau modèle ResNet18
       - chargement des poids weak (copie via state_dict)
       - fine-tuning sur strong_train_fold
       - évaluation sur strong_test_fold
       - stockage des métriques + temps d'exécution

    Retour
    ------
    df_folds : pd.DataFrame
        DataFrame contenant une ligne par fold avec :
        accuracy, precision, recall, f1, auc, tn/fp/fn/tp, cost, run_time_sec...

    df_summary : pd.DataFrame
        Tableau de synthèse avec moyenne et écart-type des métriques principales.
    """
   # ----------------------------
    # Checks
    # ----------------------------
    required = ["name", "lr_ft", "epochs_ft", "wd_ft"]
    missing = [k for k in required if k not in semi_params]
    if missing:
        raise ValueError(f"semi_params missing keys: {missing}")

    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    pin_memory = (device.type == "cuda")

    # Snapshot CPU-safe des poids weak
    base_state = {k: v.detach().cpu().clone() for k, v in model_weak.state_dict().items()}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = df_strong["label"].values

    fold_results = []

    # ----------------------------
    # CV loop
    # ----------------------------
    for fold, (train_idx, test_idx) in enumerate(skf.split(df_strong, y), start=1):
        print(f"\n======================\n Fold {fold}/{n_splits}\n======================")

        df_train = df_strong.iloc[train_idx].reset_index(drop=True)
        df_test  = df_strong.iloc[test_idx].reset_index(drop=True)

        train_ds = ImageClassificationDataset(df_train, transform=preprocess, label_col="label")
        test_ds  = ImageClassificationDataset(df_test,  transform=preprocess, label_col="label")

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        # Modèle fold = modèle neuf + poids weak
        model = create_model(device)
        model.load_state_dict(base_state, strict=True)
        model = model.to(device)

        t0 = time.time()

        # FT only
        unfreeze_layer4_and_head(model)

        opt_ft = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=float(semi_params["lr_ft"]),
            weight_decay=float(semi_params["wd_ft"]),
        )

        _ = train_model(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=opt_ft,
            device=device,
            epochs=int(semi_params["epochs_ft"]),
            tag=f"{semi_params['name']}_FT_FOLD{fold}",
        )

        # Eval fold
        y_true, y_pred, y_proba = evaluate_model(model, test_loader, device)

        df_metrics = compute_metrics_df(
            y_true, y_pred, y_proba,
            model_name=f"{semi_params['name']}_fold{fold}",
        )

        run_time = time.time() - t0
        df_metrics["fold"] = fold
        df_metrics["run_time_sec"] = float(run_time)

        fold_results.append(df_metrics)

    df_folds = pd.concat(fold_results, ignore_index=True)

    # ----------------------------
    # Résumé CV : mean + std (1 ligne)
    # ----------------------------
    cols_metrics = [
        "accuracy", "precision_cancer", "recall_cancer", "f1_cancer", "roc_auc",
        "tn", "fp", "fn", "tp",
        "cost", "run_time_sec"
    ]

    df_mean = df_folds[cols_metrics].mean(numeric_only=True)
    df_std  = df_folds[cols_metrics].std(numeric_only=True)

    summary_dict = {
    "run_name": f"{semi_params['name']}_CV",
    "n_splits": n_splits
    }

    for col in cols_metrics:
        summary_dict[f"{col}_mean"] = float(df_mean[col])
        summary_dict[f"{col}_std"]  = float(df_std[col])

    df_summary = pd.DataFrame([summary_dict])

    return df_folds, df_summary