# Projet Deep Learning : Système de Comptage d'Entrées et Sorties de Personnes

## 📋 Table des Matières
1. [Compréhension du Problème](#compréhension-du-problème)
2. [Collecte et Exploration des Données](#collecte-et-exploration-des-données)
3. [Prétraitement et Nettoyage](#prétraitement-et-nettoyage)
4. [Sélection et Construction du Modèle](#sélection-et-construction-du-modèle)
5. [Optimisation et Réglage des Hyperparamètres](#optimisation-et-réglage-des-hyperparamètres)
6. [Évaluation du Modèle](#évaluation-du-modèle)
7. [Interprétation et Analyse](#interprétation-et-analyse)
8. [Déploiement](#déploiement)
9. [Résultats](#résultats)
10. [Installation et Utilisation](#installation-et-utilisation)

---

## 🎯 Compréhension du Problème

### Contexte
Dans de nombreux environnements (centres commerciaux, bureaux, transports publics), il est essentiel de surveiller et compter le nombre de personnes entrant et sortant d'un espace donné.

### Objectifs
- **Détecter** automatiquement les personnes dans une vidéo
- **Suivre** leurs déplacements en temps réel
- **Compter** le nombre d'entrées et de sorties
- **Afficher** les statistiques en temps réel

### Applications Pratiques
- Gestion de la capacité des espaces publics
- Analyse du flux de clientèle
- Sécurité et surveillance
- Optimisation des ressources

---

## 📊 Collecte et Exploration des Données

### Source des Données
- **Type** : Vidéo surveillance
- **Format** : MP4
- **Contenu** : Personnes en mouvement dans un espace défini
- **Résolution** : Redimensionnée à 1020x600 pixels pour l'analyse

### Caractéristiques des Données
- Vidéo avec différentes conditions d'éclairage
- Plusieurs personnes simultanément
- Mouvement bidirectionnel (entrées/sorties)
- Angles de caméra fixes

---

## 🧹 Prétraitement et Nettoyage

### Techniques Appliquées

1. **Redimensionnement**
   ```python
   frame = cv2.resize(frame, (1020, 600))
   ```
   - Standardisation de la taille des frames
   - Optimisation de la performance

2. **Échantillonnage de Frames**
   ```python
   if count % 2 != 0:
       continue
   ```
   - Traitement d'une frame sur deux
   - Réduction de la charge computationnelle
   - Maintien de la fluidité

3. **Définition des Zones de Détection**
   - **Zone 1 (area1)** : Zone intérieure (sortie)
   - **Zone 2 (area2)** : Zone extérieure (entrée)
   - Polygones définis par coordonnées précises

---

## 🤖 Sélection et Construction du Modèle

### Choix du Modèle : YOLO11

#### Pourquoi YOLO11 ?

1. **Performance en Temps Réel**
   - Détection ultra-rapide
   - Idéal pour le traitement vidéo en direct

2. **Précision Élevée**
   - État de l'art en détection d'objets
   - Excellente performance sur la classe "person"

3. **Tracking Intégré**
   - Suivi automatique des objets entre frames
   - Attribution d'IDs uniques aux personnes

4. **Facilité d'Utilisation**
   - API simple avec Ultralytics
   - Modèle pré-entraîné disponible

### Architecture du Modèle
```python
model = YOLO("yolo11n.pt")
```
- **yolo11n** : Version nano (légère et rapide)
- Pré-entraîné sur COCO dataset
- 80 classes d'objets dont "person"

---

## ⚙️ Optimisation et Réglage des Hyperparamètres

### Paramètres du Modèle

1. **Tracking**
   ```python
   results = model.track(frame, persist=True)
   ```
   - `persist=True` : Maintien des IDs entre frames

2. **Zones de Détection**
   - Polygones optimisés pour la géométrie de la scène
   - Positionnement stratégique pour éviter les faux positifs

3. **Seuils de Détection**
   - Utilisation des scores de confiance intégrés
   - Filtrage par classe (uniquement "person")

### Optimisations Implémentées

- **Échantillonnage de frames** : Traitement 1/2 frames
- **Redimensionnement adaptatif** : 1020x600px
- **Tracking persistant** : Réduction des calculs de détection

---

## 📈 Évaluation du Modèle

### Métriques de Performance

1. **Détection**
   - Taux de détection des personnes
   - Précision des bounding boxes
   - Scores de confiance

2. **Tracking**
   - Stabilité des IDs
   - Précision du suivi entre frames
   - Gestion des occlusions

3. **Comptage**
   - Précision du comptage entrées/sorties
   - Détection des faux positifs
   - Gestion des cas limites

### Résultats Attendus
- ✅ Détection fiable des personnes
- ✅ Suivi stable des trajectoires
- ✅ Comptage précis des franchissements de zones

---

## 🔍 Interprétation et Analyse

### Logique de Comptage

#### Détection d'Entrée
```python
1. Personne détectée dans area2 (zone extérieure)
2. ID enregistré dans dictionnaire 'enter'
3. Personne franchit vers area1 (zone intérieure)
4. Compteur d'entrées incrémenté
```

#### Détection de Sortie
```python
1. Personne détectée dans area1 (zone intérieure)
2. ID enregistré dans dictionnaire 'exit'
3. Personne franchit vers area2 (zone extérieure)
4. Compteur de sorties incrémenté
```

### Algorithme de Franchissement
- **Test Point-Polygone** : `cv2.pointPolygonTest()`
- Vérification du passage entre les deux zones
- Évite le double comptage avec listes de tracking

### Visualisation
- Rectangle rouge autour des personnes détectées
- Affichage de l'ID de tracking
- Point bleu au niveau des pieds (position de référence)
- Compteurs en temps réel en haut à gauche

---

## 🚀 Déploiement

### Architecture du Système

```
┌─────────────────┐
│   Vidéo Input   │
│  (Caméra/File)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   YOLO11 Model  │
│   Detection &   │
│     Tracking    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Zone Analysis  │
│  Entry/Exit     │
│    Detection    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Visualization  │
│  & Statistics   │
└─────────────────┘
```

### Technologies Utilisées

- **Python 3.13**
- **OpenCV** : Traitement vidéo et affichage
- **Ultralytics YOLO11** : Détection et tracking
- **NumPy** : Calculs matriciels
- **cvzone** : Utilitaires d'affichage

### Interface Utilisateur
- Fenêtre OpenCV en temps réel
- Affichage des compteurs d'entrées/sorties
- Visualisation des zones de détection
- Touche 'q' pour quitter

---

## 📊 Résultats

### Capacités du Système

✅ **Détection en temps réel** : Traitement fluide de la vidéo
✅ **Tracking multi-personnes** : Suivi simultané de plusieurs individus
✅ **Comptage bidirectionnel** : Entrées et sorties séparées
✅ **Visualisation claire** : Interface intuitive
✅ **Robustesse** : Gestion des occlusions et croisements

### Points Forts

1. **Précision** : YOLO11 offre une détection fiable
2. **Performance** : Traitement en temps réel
3. **Simplicité** : Code modulaire et maintenable
4. **Flexibilité** : Zones ajustables selon la scène

### Limites et Améliorations Possibles

- **Occlusions prolongées** : Peut perdre le tracking
- **Conditions d'éclairage** : Performance variable
- **Angle de caméra** : Optimisé pour vue en plongée

**Améliorations futures** :
- Sauvegarde des statistiques dans une base de données
- Export des données vers CSV/Excel
- Interface graphique avancée
- Support multi-caméras
- Alertes en temps réel (capacité maximale)

---

## 💻 Installation et Utilisation

### Prérequis
```bash
Python 3.8+
CUDA (optionnel, pour GPU)
```

### Installation des Dépendances
```bash
pip install opencv-python
pip install ultralytics
pip install cvzone
pip install numpy
```

### Configuration
1. Placer le modèle `yolo11n.pt` dans le dossier du projet
2. Ajuster le chemin de la vidéo dans `main.py`
3. Modifier les coordonnées des zones si nécessaire

### Exécution
```bash
python main.py
```

### Utilisation
- Le système démarre automatiquement
- Les compteurs s'affichent en temps réel
- Appuyer sur 'q' pour quitter

---

## 📝 Conclusion

Ce projet démontre l'application pratique du Deep Learning pour résoudre un problème réel de surveillance et de comptage. En utilisant YOLO11, nous avons créé un système robuste, performant et facilement déployable qui suit toutes les étapes du pipeline Machine Learning.

### Compétences Démontrées

✅ Compréhension des problématiques de Computer Vision
✅ Maîtrise des modèles de détection d'objets
✅ Implémentation d'algorithmes de tracking
✅ Optimisation pour le temps réel
✅ Développement d'une solution complète et fonctionnelle

---

## 👨‍💻 Auteur

**Emna Mansouri**
Projet Deep Learning - 2025

---

## 📚 Références

- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [YOLO: You Only Look Once](https://arxiv.org/abs/1506.02640)
