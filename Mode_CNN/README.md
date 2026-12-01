# 🌿 AgriVision — Détection Précoce & Quantification de Sévérité des Maladies des Plantes

Projet de **Master 2 Intelligence Artificielle** combinant **Deep Learning (MobileNet Transfer Learning)** et **Vision par Ordinateur (OpenCV)** pour l'identification de maladies foliaires, la mesure exacte de la surface infectée et l'aide à la décision agronomique via une application web **Streamlit**.

---

## 🎯 Fonctionnalités Principales

- **Classification Multi-Classes (38 classes / 14 espèces végétales)** : Identification de l'espèce, de la pathologie (ou statut sain) et affichage du Top-3 des prédictions avec score de confiance.
- **Quantification de la Sévérité Foliaire (Vision par Ordinateur)** : Isolation automatique de la silhouette de la feuille (**Excess Green `ExG`** + **CIE-Lab** + **HSV**) et segmentation des lésions (nécroses, pourritures, chloroses) par filtrage morphologique pour calculer le pourcentage exact de surface atteinte.
- **Diagnostic Clinique de Précocité** : Classification en 3 stades configurables (**Stade 1 Précoce** `< 5%`, **Stade 2 Modéré** `5%–20%`, **Stade 3 Critique** `> 20%`) avec plan d'intervention phytosanitaire adapté.
- **Simulateur de Risque Agro-Climatique** : Évaluation du risque de germination des spores fongiques selon la température (°C) et l'humidité relative (%).

---

## 📂 Structure du Projet

```text
Mode_CNN/
├── app.py                              # Application Web Streamlit AgriVision (Inférence + CV OpenCV)
├── train_model.py                      # Pipeline d'entraînement (MobileNet Phase 1 + Fine-Tuning)
├── split_dataset.py                    # Partitionnement du dataset en Train (70%), Valid (15%), Test (15%)
├── test_image.py                       # Script CLI de test unitaire d'inférence sur une image
├── check_images.py                     # Audit et visualisation de la distribution brute des classes
├── check_images_train.py               # Audit et visualisation de la distribution du dossier Train
├── Data_Exploration_and_Cleaning.ipynb # Notebook d'EDA, audit qualité et Data Augmentation
├── plant_disease_model_optimized.h5    # Modèle final entraîné (3 773 158 paramètres)
├── model_epoch_01.h5 ... 20.h5         # Checkpoints sauvegardés par époque
├── training_curves.png                 # Courbes de précision et de perte (Train / Validation)
├── confusion_matrix.png                # Matrice de confusion sur le jeu de Test (8 162 images)
├── image_test.JPG                      # Image d'exemple pour tester l'application
├── Train/                              # 37 997 images (69,97 %) — 38 classes
├── Valid/                              #  8 146 images (15,00 %) — 38 classes
└── Test/                               #  8 162 images (15,03 %) — 38 classes
```

---

## 📊 Jeu de Données (PlantVillage)

- **Volume total** : `54 305` images RGB standardisées au format `256 × 256` pixels.
- **Couverture** : `38` classes réparties sur `14` espèces végétales (`12` classes saines / `15 084` images ; `26` classes malades / `39 221` images).
- **Gestion du déséquilibre** : Compensation par calcul automatique des poids de classes (`class_weights`) et Data Augmentation dynamique (`rotation_range=30`, `width/height_shift=0.3`, `zoom_range=0.2`, `horizontal_flip=True`, `brightness_range=[0.8, 1.2]`).

---

## 🧠 Architecture du Modèle & Entraînement

- **Backbone** : `MobileNet` pré-entraîné sur `ImageNet` (`include_top=False`, entrée `224 × 224 × 3`).
- **Tête de classification** :
  - `GlobalAveragePooling2D`
  - `Dense(512, activation='relu')`
  - `Dropout(0.3)`
  - `Dense(38, activation='softmax')`
- **Paramètres totaux** : `3 773 158` paramètres.
- **Protocole d'entraînement (`train_model.py`)** :
  1. **Phase 1 (20 époques)** : Backbone gelé, optimiseur `Adam(lr=0.001)`, perte `categorical_crossentropy`.
  2. **Phase 2 — Fine-Tuning (10 époques)** : Dégel des 20 dernières couches de `MobileNet`, optimiseur `Adam(lr=0.0001)`.
  3. **Callbacks** : `EarlyStopping`, `ReduceLROnPlateau` et `ModelCheckpoint`.

---

## 🚀 Installation & Utilisation

### 1. Prérequis et dépendances

```bash
pip install tensorflow tf_keras streamlit opencv-python pillow numpy matplotlib seaborn scikit-learn
```

### 2. Lancer l'application Web AgriVision

Depuis le dossier `Mode_CNN/` :

```bash
streamlit run app.py
```

### 3. Tester une image en ligne de commande

```bash
python test_image.py
# Ou avec une image spécifique :
python test_image.py chemin/vers/image.jpg
```

### 4. Ré-entraîner le modèle (optionnel)

1. Adapter la variable `DATA_DIR` dans `train_model.py` (et dans `split_dataset.py` si vous repartez du dataset brut).
2. Exécuter :

```bash
python split_dataset.py
python train_model.py
```

---

## 📄 Documentation Complète

Le rapport technique et académique complet du projet est disponible dans :
`../Rapport_Technique_AgriVision_Master2_IA.docx`
