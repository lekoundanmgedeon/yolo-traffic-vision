"""
finetune.py
===========
Script de fine-tuning de YOLOv11 sur un dataset de trafic personnalisé.

Pédagogie :
  Le fine-tuning consiste à partir d'un modèle pré-entraîné (COCO)
  et à l'entraîner quelques epochs supplémentaires sur NOS données.
  → Le modèle "apprend" les spécificités visuelles de notre contexte.

Sources de datasets recommandées :
  1. Roboflow Universe : https://universe.roboflow.com
     - Chercher "traffic detection" ou "vehicle detection"
     - Télécharger au format YOLOv8 (compatible YOLOv11)
  2. UA-DETRAC : http://detrac-db.rit.albany.edu/
  3. CityPersons / BDD100K : https://bdd-data.berkeley.edu/

Usage :
  python finetune.py --data configs/traffic_dataset.yaml --epochs 30
  python finetune.py --data configs/traffic_dataset.yaml --resume runs/detect/train/weights/last.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tuning YOLOv11 pour le trafic")
    parser.add_argument("--data",    type=str, default="configs/traffic_dataset.yaml",
                        help="Fichier YAML du dataset")
    parser.add_argument("--model",   type=str, default="yolo11m.pt",
                        help="Modèle de base (pré-entraîné)")
    parser.add_argument("--epochs",  type=int, default=30,
                        help="Nombre d'époques d'entraînement")
    parser.add_argument("--imgsz",   type=int, default=640,
                        help="Taille des images d'entrée")
    parser.add_argument("--batch",   type=int, default=16,
                        help="Taille du batch (-1 = auto)")
    parser.add_argument("--device",  type=str, default="0",
                        help="Device (0 = GPU 0, cpu = CPU)")
    parser.add_argument("--resume",  type=str, default=None,
                        help="Reprendre l'entraînement depuis un checkpoint")
    parser.add_argument("--project", type=str, default="runs/finetune",
                        help="Dossier de sauvegarde")
    parser.add_argument("--name",    type=str, default="traffic_yolo11m",
                        help="Nom de l'expérience")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def create_dataset_yaml(output_path: str = "configs/traffic_dataset.yaml"):
    """
    Crée un fichier YAML de configuration du dataset.

    Structure attendue du dossier dataset/ :
      dataset/
        images/
          train/  ← images d'entraînement (.jpg)
          val/    ← images de validation (.jpg)
        labels/
          train/  ← annotations YOLO (.txt)
          val/    ← annotations YOLO (.txt)

    Format annotation YOLO (.txt, une ligne par objet) :
      class_id  cx  cy  w  h   ← valeurs normalisées 0-1
      2  0.512  0.437  0.123  0.089   ← exemple : voiture

    Classes dans notre dataset (IDs 0 à 5) :
      0 : person
      1 : bicycle
      2 : car
      3 : motorcycle
      4 : bus
      5 : truck
    """
    yaml_content = """# Dataset de trafic routier pour TrafficVision
# Compatible avec YOLOv8/v11 (format Ultralytics)

path: ./dataset         # Dossier racine du dataset
train: images/train     # Sous-dossier images d'entraînement
val: images/val         # Sous-dossier images de validation

# Nombre de classes
nc: 6

# Noms des classes (ordre important !)
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
  4: bus
  5: truck

# Augmentations recommandées (configurées dans l'entraînement)
# - Mosaic : combine 4 images → apprend mieux les petits objets
# - Flip horizontal : voitures vues dans les 2 sens
# - Brightness/contrast : robustesse aux conditions lumineuses
"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(yaml_content)
    print(f"[Dataset] Fichier YAML créé : {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Créer le YAML dataset si nécessaire
    if not Path(args.data).exists():
        print(f"[Fine-tuning] Fichier dataset non trouvé : {args.data}")
        print("[Fine-tuning] Création d'un template YAML...")
        create_dataset_yaml(args.data)
        print("\n⚠️  Remplir le fichier YAML avec votre dataset avant de continuer.")
        print("   Télécharger un dataset sur : https://universe.roboflow.com")
        return

    # ── Chargement du modèle ──────────────────────────────────────────────────
    if args.resume:
        print(f"[Fine-tuning] Reprise depuis : {args.resume}")
        model = YOLO(args.resume)
    else:
        print(f"[Fine-tuning] Chargement du modèle de base : {args.model}")
        model = YOLO(args.model)

    # ── Lancement de l'entraînement ───────────────────────────────────────────
    print(f"""
╔══════════════════════════════════════╗
║   FINE-TUNING YOLOv11 — TRAFIC     ║
╠══════════════════════════════════════╣
║  Dataset   : {args.data:<24}║
║  Modèle    : {args.model:<24}║
║  Époques   : {args.epochs:<24}║
║  Batch     : {args.batch:<24}║
║  ImgSz     : {args.imgsz:<24}║
║  Device    : {args.device:<24}║
╚══════════════════════════════════════╝
    """)

    results = model.train(
        data    = args.data,
        epochs  = args.epochs,
        imgsz   = args.imgsz,
        batch   = args.batch,
        device  = args.device,
        project = args.project,
        name    = args.name,

        # ── Hyperparamètres d'optimisation ────────────────────────────────────
        optimizer = "AdamW",        # Meilleur que SGD pour la convergence rapide
        lr0       = 0.001,          # Learning rate initial
        lrf       = 0.01,           # Learning rate final (lr0 × lrf)
        warmup_epochs = 3,          # Montée progressive du LR (stabilité)
        weight_decay  = 0.0005,

        # ── Augmentations de données ──────────────────────────────────────────
        # (toutes entre 0 et 1 = probabilité ou amplitude)
        mosaic    = 1.0,            # Mosaïque 4 images (très efficace !)
        flipud    = 0.0,            # Flip vertical (non pertinent pour trafic)
        fliplr    = 0.5,            # Flip horizontal (voiture dans les 2 sens)
        degrees   = 5.0,            # Rotation légère (éviter trop pour trafic)
        translate = 0.1,            # Translation
        scale     = 0.5,            # Zoom
        hsv_h     = 0.015,          # Variation de teinte (robustesse météo)
        hsv_s     = 0.7,            # Variation de saturation
        hsv_v     = 0.4,            # Variation de luminosité

        # ── Divers ────────────────────────────────────────────────────────────
        save         = True,        # Sauvegarder les checkpoints
        save_period  = 5,           # Sauvegarder toutes les N epochs
        val          = True,        # Valider pendant l'entraînement
        plots        = True,        # Générer les graphiques (loss, métriques)
        verbose      = True,
    )

    # ── Résultats ─────────────────────────────────────────────────────────────
    print("\n✅ Fine-tuning terminé !")
    print(f"   Meilleur modèle : {args.project}/{args.name}/weights/best.pt")
    print(f"   Résultats       : {args.project}/{args.name}/")

    # Évaluation sur le set de validation
    print("\n[Fine-tuning] Évaluation finale...")
    metrics = model.val(data=args.data, imgsz=args.imgsz)

    print(f"\n📊 Métriques de validation :")
    print(f"   mAP50    : {metrics.box.map50:.3f}")
    print(f"   mAP50-95 : {metrics.box.map:.3f}")
    print(f"   Précision: {metrics.box.mp:.3f}")
    print(f"   Rappel   : {metrics.box.mr:.3f}")


# ── Conseils pour le fine-tuning ──────────────────────────────────────────────
TIPS = """
╔═══════════════════════════════════════════════════════╗
║         CONSEILS POUR UN BON FINE-TUNING              ║
╠═══════════════════════════════════════════════════════╣
║                                                       ║
║  DATASET                                              ║
║  • Minimum 500 images par classe                      ║
║  • Équilibrer les classes (éviter le déséquilibre)    ║
║  • Annoter des exemples difficiles (nuit, pluie)      ║
║                                                       ║
║  RESSOURCES GRATUITES                                 ║
║  • Roboflow : universe.roboflow.com (ex: COCO Traffic)║
║  • CARLA Simulator : données synthétiques             ║
║  • OpenDataCam : caméra + annotations automatiques    ║
║                                                       ║
║  ENTRAÎNEMENT                                         ║
║  • Commencer avec yolo11m.pt (bon équilibre)          ║
║  • 20-50 epochs suffisent en général                  ║
║  • Monitorer le mAP50 (doit monter puis se stabiliser)║
║  • Arrêter si val_loss remonte (surapprentissage)     ║
║                                                       ║
║  EXPORT (optionnel)                                   ║
║  • ONNX pour CPU rapide :                             ║
║    model.export(format="onnx")                        ║
║  • TensorRT pour GPU ultra rapide :                   ║
║    model.export(format="engine")                      ║
╚═══════════════════════════════════════════════════════╝
"""

if __name__ == "__main__":
    print(TIPS)
    main()
