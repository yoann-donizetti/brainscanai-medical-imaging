# BrainScanAI — Apprentissage semi-supervisé en imagerie médicale

Projet de **Computer Vision appliqué à l’imagerie médicale** visant à comparer différentes stratégies d’apprentissage lorsque le nombre d’images annotées est limité.

Le jeu de données est composé de :
- un **petit ensemble fortement labellisé** (*cancer / normal*),
- un **grand ensemble non annoté**.

L’objectif principal est d’évaluer dans quelle mesure les approches **semi-supervisées** et de **self-training** permettent d’améliorer la détection du cancer par rapport à un apprentissage supervisé classique.


## Table des matières

- [Objectifs du projet](#objectifs-du-projet)
- [Stratégies d’entraînement](#stratégies-dentraînement)
- [Métriques d’évaluation](#métriques-dévaluation)
- [Structure du projet](#structure-du-projet)
- [Description des notebooks](#description-des-notebooks)
- [Approches expérimentées](#approches-expérimentées)
- [Suivi expérimental avec MLflow](#suivi-expérimental-avec-mlflow)
- [Prérequis](#prérequis)
- [Création de l’environnement virtuel](#création-de-lenvironnement-virtuel)
- [Installation des dépendances](#installation-des-dépendances)
- [Utilisation avec Jupyter Notebook](#utilisation-avec-jupyter-notebook)
- [Accélération GPU (optionnelle – NVIDIA CUDA)](#accélération-gpu-optionnelle--nvidia-cuda)
- [Conclusion](#conclusion)
---

## Objectifs du projet

- Extraire des **représentations visuelles (embeddings)** à partir d’un CNN pré-entraîné.
- Analyser la structure des données via des méthodes **non supervisées**.
- Mettre en œuvre et comparer :
  - apprentissage **supervisé**,
  - apprentissage **semi-supervisé**,
  - **pseudo-labeling itératif (self-training)**.
- Évaluer les performances dans un **contexte médical** où la réduction des faux négatifs est critique.

---

### Stratégies d’entraînement

#### Backbone gelé — entraînement de la tête uniquement
- **Utilisé pour** :  
  `model_weak`, `model_strong` (supervisé), **pré-entraînement** du `model_semi` sur pseudo-labels.
- **Justification** :  
  Avec peu de labels fiables, geler le backbone limite l’overfitting et permet un entraînement rapide et stable


#### Fine-tuning léger — déblocage de `layer4` + `fc`
- **Utilisé pour** :  
  apprentissage **semi-supervisé (phase B)**, **self-training**, **weighted loss**, **consistency regularization**, **FixMatch**, **Mean Teacher**.
- **Justification** :  
  dégel partiel des couches haut niveau afin d’adapter le modèle au domaine médical, avec un learning rate plus faible (≈ 1e-4).

  Ce choix offre un bon **compromis performance / stabilité / coût de calcul**, adapté à un dataset fortement annoté très réduit.



- **Backbone gelé** : utilisé lorsque les données labellisées sont **peu nombreuses ou bruitées** (pseudo-labels).  
  Cette stratégie limite l’**overfitting** et permet d’obtenir une **baseline stable** à faible coût de calcul.

- **Fine-tuning léger (`layer4` + tête)** : utilisé lorsque des **labels fiables** sont disponibles.  
  Il permet d’**adapter le modèle au domaine médical** et d’améliorer le **recall** et le **F1-score** sur la classe *cancer*.

Ce choix permet un **bon compromis entre performance, stabilité et coût de calcul**, adapté à un faible volume de données annotées.

---

##  Métriques d’évaluation

- Accuracy  
- Precision (classe *cancer*)  
- Recall (classe *cancer*)  
- F1-Score  
- ROC-AUC  
- Matrice de confusion  

Le **recall** sur la **classe cancer** constitue la métrique prioritaire afin de limiter les faux négatifs, enjeu central en imagerie médicale.
**Le F1-score** est également s*uivi avec attention*, car il permet de garantir un é**quilibre entre rappel et précision**, et d’éviter qu’une amélioration du recall ne se fasse au prix d’un nombre excessif de faux positifs.
---

##  Structure du projet
project/
│
├── data/
│   ├── avec_labels/
│   │   ├── cancer/
│   │   └── normal/
│   └── sans_labels/
│
├── notebook/
│   ├── 01_preparation_features.ipynb
│   ├── 02_analyse_non_supervisee.ipynb
│   └── 03_apprentissage_semi_supervise.ipynb
│
├── outputs/
│
├── src/
│   ├── datasets.py
│   ├── cv_utils.py
│   ├── embeddings.py
│   ├── image_utils.py
│   ├── io_utils.py
│   ├── label_utils.py
│   ├── mlflow_utils.py
│   ├── train_utils.py
│   └── semi_supervised_utils.py
    └── gradcam_utils.py
    └── viz_utils.py
│
├── requirements.txt
└── README.md

---
##  Description des notebooks

Le projet est structuré autour de **trois notebooks principaux**, chacun correspondant à une étape clé du pipeline.

### 01_préparation et extraction de features.ipynb
Ce notebook constitue la **phase de préparation des données**.

Il comprend :
- une exploration visuelle du jeu de données (format, canaux, résolution) ;
- le préprocessing des images (redimensionnement, normalisation ImageNet) ;
- l’extraction d’**embeddings visuels** à l’aide d’un CNN pré-entraîné (ResNet18) ;
- la sauvegarde des représentations vectorielles pour les étapes suivantes.

L’objectif est de transformer les images brutes en **features exploitables** pour l’analyse non supervisée.

---

### 02_Analyse non supervisée.ipynb
Ce notebook est dédié à l’**exploration non supervisée** des embeddings.

Il contient :
- la réduction de dimension (PCA, t-SNE) pour visualisation ;
- l’application de méthodes de clustering (ex. K-Means, GMM) ;
- l’analyse qualitative et quantitative des regroupements obtenus ;
- l’évaluation des clusters sur les données fortement labellisées via des métriques adaptées (ARI).

Les clusters obtenus sont utilisés pour produire une **labellisation faible (pseudo-labels)**, conservée séparément du jeu fortement labellisé.

---

### 03_approche_semi_supervisée_V2.ipynb
Ce notebook constitue le **cœur du projet**.

Il met en œuvre et compare :
- un apprentissage **supervisé classique** (labels réels uniquement) ;
- un apprentissage **semi-supervisé** (pseudo-labels + labels réels) ;
- Variantes **de tuning du semi-supervisé** (ajustement du learning rate, nombre d’epochs, régularisation);

Toutes les méthodes sont évaluées sur le **même jeu de test fortement labellisé**, avec un focus particulier sur :
- le recall cancer (priorité métier : minimiser les faux négatifs),
- le coût métier (FN pondéré ×10 vs FP ×1),
- ainsi que les métriques globales (F1, ROC-AUC).


Le notebook intègre également un **suivi expérimental complet via MLflow**, incluant : les métriques, hyperparamètres, temps d’exécution et artefacts d’analyse d’erreurs (FN/FP).

---

##  Approches expérimentées

###  Apprentissage supervisé
Entraînement uniquement sur les labels réels disponibles(GMM).

###  Apprentissage semi-supervisé
- Pré-entrainement sur pseudo-labels
- Fine-tuning sur les labels réels.


---
## Suivi expérimental avec MLflow

Un suivi expérimental est mis en place à l’aide de **MLflow**, dans une optique de traçabilité et de comparaison des approches testées.

### Choix techniques
- Backend de suivi : **SQLite** (`mlflow.db`)
- Tracking local (pas de serveur distant)
- Pas de registry de modèles
- Pas de sauvegarde d’artefacts lourds

Ce choix est volontaire et cohérent avec le **périmètre exploratoire** du projet.

### Ce qui est enregistré
Pour chaque expérience :
- le nom du run et la méthode utilisée ;
- le point de départ du modèle (supervisé, semi-supervisé, aucun) ;
- les paramètres clés (learning rate, epochs, seuils, pondérations) ;
- les métriques finales :
  - accuracy,
  - precision cancer,
  - recall cancer,
  - F1-score,
  - ROC-AUC,
  - matrice de confusion (via métriques agrégées).

Le logging est centralisé dans le module `src/mlflow_utils.py` afin de garantir une **interface homogène** pour toutes les expériences.

### Lancement de l’interface MLflow
Depuis la racine du projet :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
--- 

##  Prérequis

- **Python 3.10** (recommandé)
- **pip**
- Systèmes compatibles : Windows / Linux / macOS

---

##  Création de l’environnement virtuel

À la racine du projet :

```bash
python -m venv .venv
```
**Activation de l’environnement :**

*Windows (PowerShell)*

```bash
.\.venv\Scripts\Activate.ps1
```

*Linux / macOS*

```bash
source .venv/bin/activate
```

## Installation des dépendances

L’installation est réalisée en deux étapes afin de garantir une version stable de PyTorch en CPU-only.

### Installation des bibliothèques scientifiques et utilitaires

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Le fichier **requirements.txt** contient :
- NumPy
- pandas
- matplotlib
- scikit-learn
- Pillow
- OpenCV
- tqdm

### PyTorch et torchvision (CPU-only)
PyTorch est installé séparément depuis l’index officiel afin d’éviter les problèmes de dépendances CUDA sous Windows

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Vérification de l’installation

python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"

**Résultat attendu** :
- aucune erreur
- CUDA available: False (installation CPU-only)




### Utilisation avec Jupyter Notebook
Si nécessaire, installer le kernel Jupyter :

```bash
python -m pip install ipykernel
python -m ipykernel install --user --name braincv --display-name "Python (braincv)"


```

### Remarques techniques

- Les expériences ont été réalisées sur CPU.
- Cette configuration est suffisante pour l’extraction d’embeddings compte tenu de la taille du jeu de données.
- Le pipeline est compatible GPU si une version CUDA de PyTorch est installée ultérieurement.
- L’environnement virtuel garantit la reproductibilité des résultats.


---

### Accélération GPU (optionnelle – NVIDIA CUDA)

Le pipeline est compatible avec l’exécution sur GPU via CUDA lorsque la machine dispose d’une carte graphique **NVIDIA** et des pilotes appropriés.

#### Prérequis GPU

- Carte graphique **NVIDIA**
- Pilotes NVIDIA récents
- CUDA pris en charge par PyTorch

##### Installation de PyTorch avec CUDA (optionnel)



```bash
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

#### Vérification CUDA

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

Le code sélectionne automatiquement le dispositif de calcul :


```bash
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

### Résumé rapide (CPU par défaut)

```bash
python -m venv .venv
source .venv/bin/activate   # ou Activate.ps1 sous Windows
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

```
## Conclusion

Ce projet a permis de mettre en œuvre un **pipeline complet de classification d’images médicales** dans un contexte réaliste où le nombre d’images annotées est fortement limité.

À partir d’un jeu de données majoritairement non labellisé, plusieurs stratégies ont été explorées :
- apprentissage supervisé classique,
- apprentissage semi-supervisé basé sur des pseudo-labels,
- méthodes avancées de self-training et de régularisation par cohérence.

Les résultats montrent clairement que :
- l’apprentissage supervisé seul est **limité par la taille réduite du jeu labellisé** ;
- l’introduction de données faiblement labellisées permet un **gain net et stable des performances**, en particulier sur le *recall de la classe cancer* ;
- les méthodes plus avancées (self-training, FixMatch, Mean Teacher, MixUp/CutMix) conduisent à des **performances très proches**, avec des écarts portant souvent sur une seule image du jeu de test.

Dans ce contexte, les performances semblent **plafonner**, non pas à cause des méthodes utilisées, mais en raison du **faible volume de données fortement labellisées**.  
Les différences observées doivent donc être interprétées avec prudence, le jeu de test étant lui-même de petite taille.

D’un point de vue métier et médical, le projet met en évidence qu’une approche semi-supervisée bien contrôlée permet :
- de **réduire significativement les faux négatifs** par rapport à un modèle supervisé seul ;
- d’exploiter efficacement des données non annotées à moindre coût ;
- de poser une base crédible pour un **passage à l’échelle**, sous réserve d’un contrôle qualité et d’un enrichissement progressif des labels.

Enfin, le suivi expérimental via MLflow et la structuration modulaire du code offrent une base saine pour des évolutions futures, telles que :
- l’augmentation du volume de données annotées,
- l’intégration d’une validation croisée plus robuste,
- ou la mise en place d’un pipeline MLOps complet en environnement de production.