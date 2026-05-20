"""
gradcam_utils.py

Module utilitaire pour calculer et visualiser des Grad-CAM dans BrainScanAI.

Objectif dans le projet
-----------------------
Ce module permet de produire des visualisations Grad-CAM afin de vérifier
que le modèle CNN se concentre sur des zones médicalement pertinentes.

Il est utilisé pour :
- générer des cartes Grad-CAM sur le jeu de test strong (~30 images)
- afficher "image réelle" vs "Grad-CAM" (overlay)
- faciliter l'analyse qualitative : FN / FP / TP / TN

"""


from __future__ import annotations


from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ============================================================
# Constantes ImageNet
# ============================================================

# Moyenne et écart-type ImageNet utilisés lors du preprocessing.
# Permet de reconstruire une image "visible" pour l'affichage.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ============================================================
# Helpers: denormalize ImageNet (tensor CHW -> numpy HWC)
# ============================================================

def denorm_imagenet(x_chw: np.ndarray) -> np.ndarray:
    """
    Applique l'inverse de Normalize(ImageNet) afin de reconstruire une image
    affichable.

    Paramètres
    ----------
    x_chw : np.ndarray
        Image au format CHW (C,H,W) normalisée par mean/std ImageNet.

    Retour
    ------
    np.ndarray
        Image au format HWC (H,W,C) dans [0..1].
    """
    x = x_chw.transpose(1, 2, 0)  # CHW -> HWC
    x = (x * IMAGENET_STD) + IMAGENET_MEAN
    x = np.clip(x, 0.0, 1.0)
    return x


def overlay_cam(
    image_hwc_01: np.ndarray,
    cam_hw_01: np.ndarray,
    alpha: float = 0.45,
    cmap: str | None = None,
    thr: float | None = 0.8,
    renorm: bool = True
) -> np.ndarray:
    """
    Construit une image overlay : image originale + heatmap Grad-CAM colorée.

    Objectif dans le projet
    -----------------------
    Permet de visualiser où le modèle "regarde" lorsqu'il prédit cancer/normal.

    Paramètres
    ----------
    image_hwc_01 : np.ndarray
        Image originale au format HWC dans [0..1].
    cam_hw_01 : np.ndarray
        Heatmap Grad-CAM au format HW dans [0..1].
    alpha : float
        Intensité de superposition (0=aucune heatmap, 1=heatmap pure).
    cmap : str | None
        Colormap matplotlib.
        Si None => utilise "inferno" par défaut (choix cohérent médicalement).
    thr : float | None
        Seuil sur la heatmap.
        Exemple thr=0.8 => on affiche uniquement les activations fortes.
        Si None => pas de filtrage.
    renorm : bool
        Si True, après seuillage on renormalise pour que le max repasse à 1.

    Retour
    ------
    np.ndarray
        Overlay au format HWC dans [0..1].
    """
    if cmap is None:
        cmap = "inferno"

    cam = np.clip(cam_hw_01, 0.0, 1.0)

    # Optionnel : seuillage pour afficher uniquement les zones très activées
    if thr is not None:
        cam = np.where(cam >= float(thr), cam, 0.0)

        # Renormalisation après suppression des zones faibles
        if renorm and cam.max() > 0:
            cam = cam / cam.max()

    cm = plt.get_cmap(cmap)
    heat = cm(cam)[..., :3].astype(np.float32)

    out = (1 - alpha) * image_hwc_01 + alpha * heat
    return np.clip(out, 0.0, 1.0)


# ============================================================
# Grad-CAM engine
# ============================================================

class GradCAMResNet:
    """
    Moteur Grad-CAM minimal pour un modèle ResNet-like.

    Principe Grad-CAM
    -----------------
    - Hook forward : récupère les activations du layer cible
    - Hook backward : récupère les gradients associés
    - Poids = moyenne des gradients (Global Average Pooling)
    - CAM = ReLU(sum(weights * activations))

    Remarque projet
    ---------------
    Sur ResNet18, on cible généralement model.layer4.
    """

    def __init__(self, model: torch.nn.Module, target_module: torch.nn.Module):
        self.model = model
        self.target_module = target_module

        self.activations = None
        self.gradients = None

        self.hook_a = target_module.register_forward_hook(self._forward_hook)
        self.hook_g = target_module.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        """Stocke les activations (feature maps) du layer cible."""
        self.activations = out

    def _backward_hook(self, module, grad_input, grad_output):
        """Stocke les gradients associés aux activations du layer cible."""
        self.gradients = grad_output[0]

    def remove(self):
        """Retire les hooks pour éviter les fuites mémoire."""
        self.hook_a.remove()
        self.hook_g.remove()

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None):
        """
        Calcule logits + Grad-CAM.

        Paramètres
        ----------
        x : torch.Tensor
            Batch images (B,C,H,W)
        class_idx : int | None
            Si None => Grad-CAM sur la classe prédite.
            Sinon => Grad-CAM sur la classe spécifiée.

        Retour
        ------
        logits : torch.Tensor
            Logits du modèle (B,2)
        cam : torch.Tensor
            Heatmap Grad-CAM normalisée (B,h,w) dans [0..1]
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)

        # Si aucune classe donnée, on explique la classe prédite
        if class_idx is None:
            cls = logits.argmax(dim=1)
        else:
            cls = torch.full((x.size(0),), int(class_idx), device=x.device, dtype=torch.long)

        scores = logits.gather(1, cls.view(-1, 1)).squeeze(1)
        scores.sum().backward()

        A = self.activations  # (B,C,h,w)
        dA = self.gradients   # (B,C,h,w)

        # poids = moyenne des gradients sur la spatial dimension
        weights = dA.mean(dim=(2, 3), keepdim=True)  # (B,C,1,1)

        # combinaison pondérée des feature maps
        cam = (weights * A).sum(dim=1)  # (B,h,w)
        cam = F.relu(cam)

        # normalisation par image
        cam_min = cam.flatten(1).min(dim=1)[0].view(-1, 1, 1)
        cam_max = cam.flatten(1).max(dim=1)[0].view(-1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return logits, cam


# ============================================================
# Data structure
# ============================================================

@dataclass
class GradCAMItem:
    """
    Structure représentant un exemple Grad-CAM calculé.

    Permet de stocker :
    - chemin fichier
    - vérité terrain
    - prédiction
    - proba cancer
    - image originale (dénormalisée)
    - heatmap Grad-CAM (upscale)
    """
    path: str
    y_true: int
    y_pred: int
    proba_cancer: float
    image_hwc_01: np.ndarray
    cam_hw_01: np.ndarray


def _softmax_proba_cancer(logits: torch.Tensor) -> torch.Tensor:
    """
    Convertit logits -> probabilité cancer (classe 1).
    """
    probs = F.softmax(logits, dim=1)
    return probs[:, 1]


# ============================================================
# Compute Grad-CAM sur loader
# ============================================================

def compute_gradcam_on_loader(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    df_paths: Sequence[str],
    y_true: Sequence[int],
    target_module: torch.nn.Module,
    max_items: Optional[int] = None,
    imagenet_denorm: bool = True,
) -> List[GradCAMItem]:
    """
    Calcule Grad-CAM sur un DataLoader.

    Hypothèse projet
    ---------------
    - Le DataLoader doit être en shuffle=False afin de garantir que l'ordre
      correspond à df_paths et y_true.

    Paramètres
    ----------
    model : torch.nn.Module
        Modèle entraîné.
    loader : DataLoader
        Loader du dataset (test strong généralement).
    device : torch.device
        CPU ou CUDA.
    df_paths : Sequence[str]
        Liste des chemins images (même ordre que loader).
    y_true : Sequence[int]
        Labels réels (0 normal / 1 cancer).
    target_module : torch.nn.Module
        Layer cible (ex: model.layer4).
    max_items : int | None
        Limite du nombre d'items calculés.
    imagenet_denorm : bool
        Si True, applique denorm ImageNet pour affichage.

    Retour
    ------
    List[GradCAMItem]
        Liste d'items contenant image + heatmap + prédictions.
    """
    model.eval()
    cam_engine = GradCAMResNet(model, target_module=target_module)

    items: List[GradCAMItem] = []
    idx_global = 0

    for batch in loader:
        xb, yb = batch
        xb = xb.to(device)

        logits, cam = cam_engine(xb)  # cam: (B,h,w)

        proba = _softmax_proba_cancer(logits).detach().cpu().numpy()
        y_pred = logits.argmax(dim=1).detach().cpu().numpy()

        # upscale CAM à taille image
        cam_up = F.interpolate(
            cam.unsqueeze(1),
            size=(xb.shape[-2], xb.shape[-1]),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        cam_up = cam_up.detach().cpu().numpy()
        xb_cpu = xb.detach().cpu().numpy()  # (B,C,H,W)

        for i in range(xb_cpu.shape[0]):
            if max_items is not None and len(items) >= max_items:
                break

            p = df_paths[idx_global]
            yt = int(y_true[idx_global])

            img_chw = xb_cpu[i].astype(np.float32)

            # reconstruction image affichable
            if imagenet_denorm:
                img_hwc = denorm_imagenet(img_chw)
            else:
                img_hwc = np.clip(img_chw.transpose(1, 2, 0), 0.0, 1.0)

            item = GradCAMItem(
                path=p,
                y_true=yt,
                y_pred=int(y_pred[i]),
                proba_cancer=float(proba[i]),
                image_hwc_01=img_hwc,
                cam_hw_01=cam_up[i].astype(np.float32),
            )

            items.append(item)
            idx_global += 1

        if max_items is not None and len(items) >= max_items:
            break

    cam_engine.remove()
    return items


# ============================================================
# Filtrage erreurs / correct
# ============================================================

def filter_items(items: Sequence[GradCAMItem], kind: str) -> List[GradCAMItem]:
    """
    Filtre les items Grad-CAM selon le type de cas.

    kind :
    - "fn" : vrai=1, pred=0
    - "fp" : vrai=0, pred=1
    - "tp" : vrai=1, pred=1
    - "tn" : vrai=0, pred=0
    - "errors" : fn + fp

    Retour
    ------
    List[GradCAMItem]
        Sous-liste filtrée.
    """
    kind = kind.lower()
    out = []

    for it in items:
        if kind == "fn" and it.y_true == 1 and it.y_pred == 0:
            out.append(it)
        elif kind == "fp" and it.y_true == 0 and it.y_pred == 1:
            out.append(it)
        elif kind == "tp" and it.y_true == 1 and it.y_pred == 1:
            out.append(it)
        elif kind == "tn" and it.y_true == 0 and it.y_pred == 0:
            out.append(it)
        elif kind == "errors" and (it.y_true != it.y_pred):
            out.append(it)

    return out


# ============================================================
# Plot grille
# ============================================================

def plot_gradcam_grid(
    items: Sequence[GradCAMItem],
    n: int = 12,
    cols: int = 3,
    alpha: float = 0.45,
    cmap: str | None = None,
    thr: float = 0.0,
    title: str = "",
):
    """
    Affiche une grille d'exemples Grad-CAM.

    Chaque item est affiché en 2 colonnes :
    - gauche  : image originale
    - droite  : overlay Grad-CAM

    Paramètres
    ----------
    items : list[GradCAMItem]
        Liste d'exemples.
    n : int
        Nombre d'exemples affichés.
    cols : int
        Nombre d'items par ligne.
    alpha : float
        Intensité heatmap.
    cmap : str | None
        Colormap utilisée.
        Si None => "inferno" par défaut.
    thr : float
        Seuil heatmap (ex: thr=0.8 => zones fortes uniquement).
    title : str
        Titre global du plot.
    """
    if cmap is None:
        cmap = "inferno"

    n = min(n, len(items))
    if n <= 0:
        print("Aucun item à afficher.")
        return

    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 6, rows * 3.5))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for k in range(rows * cols):
        r = k // cols
        c = k % cols

        ax_img = axes[r, c * 2]
        ax_cam = axes[r, c * 2 + 1]

        if k < n:
            it = items[k]
            ov = overlay_cam(it.image_hwc_01, it.cam_hw_01, alpha=alpha, cmap=cmap, thr=thr)

            ax_img.imshow(it.image_hwc_01)
            ax_img.axis("off")
            ax_img.set_title("Image")

            ax_cam.imshow(ov)
            ax_cam.axis("off")
            ax_cam.set_title("Grad-CAM")

            header = f"y={it.y_true} pred={it.y_pred} p(cancer)={it.proba_cancer:.3f}"
            ax_img.text(0.0, -0.12, header, transform=ax_img.transAxes, fontsize=9)
        else:
            ax_img.axis("off")
            ax_cam.axis("off")

    if title:
        fig.suptitle(title, fontsize=14)

    plt.tight_layout()
    plt.show()