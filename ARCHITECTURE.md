# 🚦 TrafficVision — Architecture & Documentation

## Vue d'ensemble du système

```
┌─────────────────────────────────────────────────────────────┐
│                     PIPELINE PRINCIPAL                      │
│                                                             │
│  Vidéo/Webcam → Détection → Tracking → Comptage → Logs     │
│                   (YOLO)   (ByteTrack)  (Lignes)  (JSON/CSV)│
└─────────────────────────────────────────────────────────────┘
         │                                        │
         ▼                                        ▼
   Frames annotées                        API FastAPI
   (bbox, ID, classe)                   (WebSocket)
         │                                        │
         └────────────────┬───────────────────────┘
                          ▼
                   Dashboard Web
              (Compteurs, Graphiques, Heatmap)
```

---

## 1. Choix du modèle — Justification

### YOLOv11 (Ultralytics)
| Critère         | YOLOv11n | YOLOv11s | YOLOv11m |
|----------------|----------|----------|----------|
| Params         | 2.6M     | 9.4M     | 20.1M    |
| mAP (COCO)     | 39.5     | 47.0     | 51.5     |
| Vitesse (GPU)  | ~200fps  | ~130fps  | ~90fps   |
| Vitesse (CPU)  | ~30fps   | ~15fps   | ~8fps    |

**Recommandation :** `yolo11m.pt` pour l'équilibre précision/vitesse.
- Sur GPU faible → `yolo11n.pt`
- Pour la meilleure précision → `yolo11l.pt`

### Pourquoi YOLO plutôt que Faster-RCNN ou DETR ?
- **Vitesse** : YOLO traite en 1 seul passage réseau (one-stage)
- **Temps réel** : capable de dépasser 30 FPS facilement
- **Écosystème** : Ultralytics fournit fine-tuning, export ONNX, intégration ByteTrack

### Pourquoi ByteTrack ?
- **Robuste aux occlusions** : garde les objets même cachés temporairement
- **Sans détecteur spécifique** : fonctionne avec n'importe quel détecteur
- **Faible latence** : algorithme Kalman Filter + Hungarian matching
- **Intégré dans Ultralytics** : `model.track(source, tracker="bytetrack.yaml")`

---

## 2. Architecture des dossiers

```
traffic_vision/
│
├── ARCHITECTURE.md          ← Ce fichier
├── requirements.txt         ← Dépendances Python
│
├── core/
│   ├── detector.py          ← Classe de détection YOLO
│   ├── tracker.py           ← Wrapper ByteTrack + IDs uniques
│   ├── counter.py           ← Ligne/zone de comptage
│   └── logger.py            ← Export JSON + CSV
│
├── pipeline.py              ← Script principal (orchestrateur)
├── api.py                   ← Backend FastAPI + WebSocket
│
├── dashboard/
│   └── index.html           ← Interface web complète
│
├── configs/
│   ├── bytetrack.yaml       ← Config ByteTrack
│   └── classes.yaml         ← Classes cibles
│
├── outputs/
│   ├── logs/                ← Fichiers JSON et CSV
│   ├── videos/              ← Vidéos annotées
│   └── stats/               ← Statistiques agrégées
│
└── data/
    └── videos/              ← Vidéos sources
```

---

## 3. Classes détectées

| Classe COCO ID | Nom          | Catégorie     |
|---------------|--------------|---------------|
| 0             | person       | Piéton        |
| 1             | bicycle      | Vélo          |
| 2             | car          | Voiture       |
| 3             | motorcycle   | Moto          |
| 5             | bus          | Bus           |
| 7             | truck        | Camion        |

---

## 4. Pipeline détaillé

### Étape 1 — Lecture vidéo
```
OpenCV lit frame par frame à la fréquence native
→ Redimensionnement si nécessaire (640x640 optimal YOLO)
```

### Étape 2 — Détection YOLO
```
Frame → Réseau YOLO → [bbox, confidence, class_id]
Filtre : conf > 0.4, classes cibles uniquement
```

### Étape 3 — Tracking ByteTrack
```
Détections → ByteTrack → [bbox, track_id, class_id]
Chaque objet reçoit un track_id stable entre frames
```

### Étape 4 — Comptage
```
Ligne virtuelle définie (ex: y = hauteur/2)
Objet compte si :  centroid franchit la ligne
                   AND track_id pas encore compté
→ Compteur unique par classe
```

### Étape 5 — Logging
```
Chaque frame → JSON en mémoire
Toutes les N secondes → flush vers fichier
En fin de session → export CSV agrégé
```

### Étape 6 — Diffusion WebSocket
```
Frame annotée → JPEG encodé → Base64 → WebSocket
Statistiques → JSON → WebSocket (canal séparé)
Dashboard reçoit → affiche en temps réel
```

---

## 5. Format des logs

### JSON (détail frame par frame)
```json
{
  "session_id": "scene_001_20240115_143022",
  "frame": 450,
  "timestamp": "2024-01-15T14:31:30.123Z",
  "elapsed_seconds": 15.0,
  "detections": [
    {
      "track_id": 7,
      "class_id": 2,
      "class_name": "car",
      "confidence": 0.91,
      "bbox": {"x1": 120, "y1": 80, "x2": 280, "y2": 190},
      "centroid": {"x": 200, "y": 135},
      "crossed_line": true,
      "direction": "south",
      "speed_kmh": 42.5
    }
  ],
  "counts": {
    "car": 12, "bus": 2, "truck": 1,
    "motorcycle": 3, "bicycle": 0, "person": 5
  }
}
```

### CSV (statistiques par intervalle)
```
timestamp,interval_start,car,bus,truck,motorcycle,bicycle,person,total
2024-01-15T14:31:00,0,8,1,0,2,0,3,14
2024-01-15T14:31:30,30,4,1,1,1,0,2,9
```

---

## 6. Optimisations recommandées

### Performance temps réel
- `half=True` → FP16 sur GPU (2x plus rapide)
- `imgsz=640` → taille optimale YOLO
- Skip frames : traiter 1 frame sur 2 pour les vidéos > 60fps
- `vid_stride=2` → natif dans Ultralytics

### Précision du modèle
- Fine-tuning sur dataset trafic local (Roboflow universe)
- Augmentation : `fliplr, mosaic, brightness`
- Seuil de confiance adaptatif selon la scène

### Robustesse du tracking
- `track_thresh: 0.5` (ByteTrack) → seuil d'association
- `track_buffer: 30` → frames conservées si objet caché
- Calibration caméra pour l'estimation de vitesse

---

## 7. Estimation de vitesse (bonus)

```
vitesse (km/h) = (distance_pixels / fps) × pixels_to_meters × 3.6
```
- `pixels_to_meters` : calibré avec une référence connue (ex: largeur voie = 3.5m)
- Calculé sur 10 frames consécutives pour lisser

## 8. Heatmap de densité (bonus)

Accumulation des centroids sur toutes les frames :
```python
heatmap = np.zeros((height, width), dtype=np.float32)
heatmap[cy, cx] += 1  # pour chaque détection
# Appliquer Gaussian blur pour lisser
heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)
# Normaliser et coloriser
colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
```
