"""
mlflow_utils.py

Helpers MLflow pour le projet BrainScanAI.

Objectif dans le projet
-----------------------
Centraliser les interactions MLflow pour :
- logger des runs d'entraînement (params + métriques),
- configurer un tracking local SQLite,
- charger un modèle depuis la MLflow Registry ou un run (runs:/).

Fonctions disponibles
---------------------
- setup_mlflow_sqlite(project_root, db_name="mlflow.db")
    Configure MLflow pour utiliser une base SQLite locale.



- load_model_from_mlflow(device, model_name, stage=None, version=None, run_id=None, artifact_path="model")
    Charge un modèle (PyTorch) depuis :
    1) la Registry (stage ou version)
    2) ou un run (runs:/run_id/artifact_path)

"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple

import mlflow
import torch


# ============================================================
# SETUP TRACKING (SQLite local)
# ============================================================
def setup_mlflow_sqlite(project_root: Path, db_name: str = "mlflow.db") -> str:
    """
    Configure MLflow pour un tracking local via SQLite.

    Objectif (dans le projet)
    -------------------------
    - Permettre un tracking offline/simple sur Windows,
      sans serveur externe.
    - Centraliser la base `mlflow.db` dans le dossier projet.

    Paramètres
    ----------
    project_root : Path
        Racine du projet (ex: Path.cwd().parent).
    db_name : str, default="mlflow.db"
        Nom du fichier SQLite.

    Retour
    ------
    str
        Chemin (string) vers le fichier SQLite.
    """
    mlflow_db = (project_root / db_name).as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    return mlflow_db


# ============================================================
# LOG RUN (métriques + params)
# ============================================================
def mlflow_log_run(
    run_name: str,
    method: str,
    start_from: str,
    train_data: str,
    metrics_df,
    config: dict,
    extra_params: dict | None = None,
    run_time_sec: float | None = None,
) -> None:
    """
    Log minimaliste d'un run (métriques + params).

    Objectif (dans le projet)
    -------------------------
    - Garder un historique clair des expériences (baseline, semi, etc.)
    - Logger seulement l’essentiel (params + métriques) pour rester simple.

    Important
    ---------
    - Ne log PAS le modèle ni d’artefacts (choix projet, volontaire).

    Paramètres
    ----------
    run_name : str
        Nom du run dans MLflow.
    method : str
        Méthode (ex: "supervised", "semi_supervised", "weak_supervised_on_pseudo", ...).
    start_from : str
        Indique d’où part l’entraînement (ex: "none", "pretrained_imagenet", etc.).
    train_data : str
        Description des données utilisées (ex: "strong_only", "pseudo_only", "pseudo_then_strong").
    metrics_df : pd.DataFrame
        DataFrame (1 ligne) contenant les métriques à logger.
        La colonne "model" est ignorée.
    config : dict
        Dictionnaire de config globale (batch_size, img_size, seed, lr...).
    extra_params : dict | None
        Params additionnels à logger (epochs, notes, etc.).
    run_time_sec : float | None
        Temps d’exécution du run (si dispo).
    """
    with mlflow.start_run(run_name=run_name):
        params = {
            "method": method,
            "start_from": start_from,
            "train_data": train_data,
            "batch_size": config.get("batch_size", None),
            "img_size": config.get("img_size", None),
            "num_workers": config.get("num_workers", None),
            "seed": config.get("seed", None),
            "lr_head": config.get("lr_head", None),
            "lr_ft": config.get("lr_ft", None),
        }
        if extra_params:
            params.update(extra_params)

        mlflow.log_params(params)

        row = metrics_df.iloc[0]
        for k, v in row.items():
            if k != "model":
                mlflow.log_metric(k, float(v))

        if run_time_sec is not None:
            mlflow.log_metric("run_time_sec", float(run_time_sec))





# ============================================================
# LOAD MODEL (Registry ou run)
# ============================================================
def load_model_from_mlflow(
    device: torch.device,
    model_name: str,
    stage: str | None = None,
    version: int | None = None,
    run_id: str | None = None,
    artifact_path: str = "model",
) -> Tuple[torch.nn.Module, str]:
    """
    Charge un modèle PyTorch depuis MLflow (Registry ou run).

    Priorité
    --------
    1) Registry: models:/<name>/<stage> (si stage fourni)
    2) Registry: models:/<name>/<version> (si version fourni)
    3) Run:      runs:/<run_id>/<artifact_path> (si run_id fourni)

    Paramètres
    ----------
    device : torch.device
        "cpu" ou "cuda".
    model_name : str
        Nom du modèle en registry.
    stage : str | None
        Stage MLflow (ex: "Production", "Staging").
    version : int | None
        Version du modèle (ex: 1, 2, ...).
    run_id : str | None
        ID MLflow run (si tu charges depuis un run).
    artifact_path : str
        Chemin d’artefact dans le run (par défaut "model").

    Retour
    ------
    (model, uri) : (torch.nn.Module, str)
        Le modèle prêt à l’inférence + l’URI MLflow utilisé.
    """
    if stage is not None:
        uri = f"models:/{model_name}/{stage}"
    elif version is not None:
        uri = f"models:/{model_name}/{version}"
    elif run_id is not None:
        uri = f"runs:/{run_id}/{artifact_path}"
    else:
        raise ValueError("Donne soit stage, soit version, soit run_id.")

    print("Loading model from:", uri)

    model = mlflow.pytorch.load_model(uri)
    model = model.to(device)
    model.eval()

    return model, uri
