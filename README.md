# 🚦 TrafficVision

> Détection, Tracking et Comptage d'objets de trafic routier en temps réel
> Basé sur **YOLOv11** + **ByteTrack** + **FastAPI** + Dashboard Web

---

## ⚡ Démarrage en 3 commandes

```bash
# 1. Installer les dépendances
python setup.py install

# 2a. Lancer le pipeline (vidéo locale)
python pipeline.py --video data/videos/sample.mp4

# 2b. OU lancer le Dashboard Web
python run_dashboard.py
#     → Ouvrir http://localhost:8000
```

---

## 🗂️ Structure du projet

```
traffic_vision/
│
├── README.md               ← Ce fichier
├── setup.py                ← Installation automatique
├── run_dashboard.py        ← Lance API + ouvre le navigateur
│
├── pipeline.py             ← Script principal (mode terminal)
├── api.py                  ← Backend FastAPI + WebSocket
├── finetune.py             ← Fine-tuning du modèle YOLO
├── stats.py                ← Génération de graphiques post-session
│
├── core/
│   ├── detector.py         ← Détection YOLO
│   ├── tracker.py          ← Tracking ByteTrack
│   ├── counter.py          ← Comptage par ligne/zone + heatmap
│   └── logger.py           ← Export JSON + CSV
│
├── dashboard/
│   └── index.html          ← Interface web complète
│
├── configs/
│   └── bytetrack.yaml      ← Configuration ByteTrack
│
├── data/
│   └── videos/             ← Mettre vos vidéos ici (.mp4)
│
├── outputs/                ← Résultats (créé automatiquement)
│   ├── logs/               ← Fichiers JSON et CSV
│   ├── videos/             ← Vidéos annotées
│   ├── screenshots/        ← Captures
│   └── stats/              ← Graphiques
│
├── ARCHITECTURE.md         ← Documentation technique complète
└── requirements.txt        ← Dépendances Python
```

---

## 📋 Prérequis

| Logiciel | Version minimum | Vérification |
|----------|----------------|--------------|
| Python   | 3.9+           | `python --version` |
| pip      | 23+            | `pip --version` |
| GPU CUDA | optionnel      | `nvidia-smi` |

---

## 🎮 Utilisation détaillée

### Mode Terminal (pipeline.py)

```bash
# Vidéo locale
python pipeline.py --video data/videos/intersection.mp4

# Webcam (index 0)
python pipeline.py --video 0

# Options complètes
python pipeline.py \
  --video  data/videos/intersection.mp4 \
  --model  yolo11m.pt \          # yolo11n/s/m/l/x
  --conf   0.45 \                # Seuil de confiance
  --line   0.5 \                 # Position ligne de comptage (0.0-1.0)
  --scene  intersection_nord \   # Nom pour les logs
  --save                         # Sauvegarder la vidéo annotée
```

**Touches clavier pendant l'exécution :**
| Touche | Action |
|--------|--------|
| `q` | Quitter |
| `p` | Pause / Reprendre |
| `h` | Afficher/Cacher la heatmap |
| `s` | Screenshot |
| `r` | Réinitialiser les compteurs |

---

### Mode Dashboard Web (run_dashboard.py)

```bash
python run_dashboard.py
```

Puis dans le navigateur sur `http://localhost:8000` :
1. Renseigner le chemin de la vidéo
2. Choisir le modèle YOLO
3. Cliquer **▶ START**

---

### Fine-tuning (optionnel)

```bash
# 1. Télécharger un dataset sur https://universe.roboflow.com
#    Format : YOLOv8, placer dans data/dataset/

# 2. Lancer l'entraînement
python finetune.py \
  --data    configs/traffic_dataset.yaml \
  --model   yolo11m.pt \
  --epochs  30

# 3. Utiliser le modèle fine-tuné
python pipeline.py --model runs/finetune/traffic_yolo11m/weights/best.pt
```

---

### Statistiques post-session

```bash
# Générer les graphiques d'une session
python stats.py --session outputs/logs/NOM_DE_SESSION

# Comparer toutes les sessions
python stats.py --all
```

---

## 🏷️ Classes détectées

| Classe | Couleur | ID COCO |
|--------|---------|---------|
| 🚗 Voiture | Cyan | 2 |
| 🚌 Bus | Orange | 5 |
| 🚚 Camion | Rouge | 7 |
| 🏍️ Moto | Violet | 3 |
| 🚲 Vélo | Vert | 1 |
| 🚶 Piéton | Jaune | 0 |

---

## 📁 Format des sorties

### JSON (détail frame par frame)
```json
{
  "session_id": "intersection_20240115_143022",
  "frames": [
    {
      "frame": 450,
      "elapsed_seconds": 15.0,
      "detections": [
        {
          "track_id": 7, "class_name": "car",
          "confidence": 0.91,
          "bbox": {"x1":120,"y1":80,"x2":280,"y2":190},
          "direction": "south", "speed_kmh": 42.5
        }
      ],
      "cumulative_counts": {"car":12, "bus":2, "truck":1}
    }
  ]
}
```

### CSV (agrégé par intervalle)
```
timestamp,elapsed_s,car,bus,truck,motorcycle,bicycle,person,total
2024-01-15T14:31:00,30,8,1,0,2,0,3,14
2024-01-15T14:31:30,60,4,1,1,1,0,2,9
```

---

## 🐛 Résolution de problèmes

**`ModuleNotFoundError: ultralytics`**
```bash
pip install ultralytics
```

**Fenêtre vidéo ne s'ouvre pas (serveur sans écran)**
```bash
python pipeline.py --video video.mp4 --no-display --save
```

**Lenteur sur CPU**
```bash
python pipeline.py --video video.mp4 --model yolo11n.pt --skip 2
# yolo11n = plus rapide, --skip 2 = traiter 1 frame sur 2
```

**Port 8000 déjà utilisé**
```bash
python run_dashboard.py --port 8080
```

---

## 📚 Ressources

- [Ultralytics YOLOv11](https://docs.ultralytics.com)
- [ByteTrack Paper](https://arxiv.org/abs/2110.06864)
- [Roboflow Universe](https://universe.roboflow.com) (datasets)
- [ARCHITECTURE.md](ARCHITECTURE.md) — Documentation technique complète
