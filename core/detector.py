"""
core/detector.py
================
Module de détection d'objets de trafic avec YOLOv11 (Ultralytics).

Rôle : Prendre une frame vidéo, appliquer YOLO, retourner les détections filtrées.

Pédagogie :
  - On crée une classe `TrafficDetector` qui encapsule tout
  - La méthode `detect()` renvoie une liste de dicts (une par objet détecté)
  - On filtre par confiance et par classes cibles
"""

from ultralytics import YOLO
import numpy as np
import torch
import cv2
from pathlib import Path


# ── Classes COCO que l'on veut détecter ──────────────────────────────────────
# Ces IDs correspondent aux classes dans le modèle COCO standard.
TARGET_CLASSES = {
    0: "person",       # Piéton
    1: "bicycle",      # Vélo
    2: "car",          # Voiture
    3: "motorcycle",   # Moto
    5: "bus",          # Bus
    7: "truck",        # Camion
}

# ── Couleurs d'affichage par classe (BGR pour OpenCV) ────────────────────────
CLASS_COLORS = {
    "person":     (255, 165,   0),   # Orange
    "bicycle":    ( 50, 205,  50),   # Vert lime
    "car":        (  0, 255, 255),   # Cyan
    "motorcycle": (255,   0, 255),   # Magenta
    "bus":        (  0, 165, 255),   # Orange foncé
    "truck":      (  0,   0, 255),   # Rouge
}


class TrafficDetector:
    """
    Détecteur d'objets de trafic basé sur YOLOv11.

    Usage :
        detector = TrafficDetector(model_path="yolo11m.pt")
        results = detector.detect(frame)
        annotated = detector.draw(frame, results)
    """

    def __init__(
        self,
        model_path: str = "yolo11m.pt",   # Modèle pré-entraîné ou fine-tuné
        confidence: float = 0.40,          # Seuil de confiance minimum
        iou_threshold: float = 0.45,       # Seuil NMS (suppression doublons)
        device: str = "auto",              # "cpu", "cuda", "mps" ou "auto"
        imgsz: int = 640,                  # Taille d'entrée (640 recommandé)
        use_half: bool = False,            # FP16 (GPU uniquement, + rapide)
    ):
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz

        # ── Sélection automatique du device ──────────────────────────────────
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"   # Apple Silicon
            else:
                self.device = "cpu"
        else:
            self.device = device

        # FP16 seulement sur CUDA
        self.use_half = use_half and self.device == "cuda"

        print(f"[Detector] Chargement modèle : {model_path}")
        print(f"[Detector] Device : {self.device} | FP16 : {self.use_half}")

        # ── Chargement du modèle YOLO ─────────────────────────────────────────
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # Classes à détecter (IDs uniquement)
        self.target_ids = list(TARGET_CLASSES.keys())

        print(f"[Detector] Classes surveillées : {list(TARGET_CLASSES.values())}")
        print("[Detector] Prêt ✓")

    # ─────────────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Applique YOLO sur une frame et retourne les détections filtrées.

        Paramètre :
            frame : image BGR (tableau NumPy HxWx3)

        Retourne :
            Liste de dicts, un par objet détecté :
            {
                "class_id"  : int,    # ID de classe COCO
                "class_name": str,    # Nom lisible
                "confidence": float,  # Score de confiance (0-1)
                "bbox"      : [x1, y1, x2, y2],  # Coordonnées pixels
                "centroid"  : (cx, cy)            # Centre de la bbox
            }
        """
        # ── Inférence YOLO ────────────────────────────────────────────────────
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.target_ids,   # Filtre directement dans YOLO
            imgsz=self.imgsz,
            half=self.use_half,
            verbose=False,             # Pas de logs internes YOLO
        )

        detections = []

        # ── Extraction des résultats ──────────────────────────────────────────
        # results[0] car on traite 1 frame à la fois
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = TARGET_CLASSES.get(class_id, "unknown")
            confidence = float(box.conf[0])

            # Coordonnées entières de la bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Centroïde = centre de la bounding box
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detections.append({
                "class_id"  : class_id,
                "class_name": class_name,
                "confidence": round(confidence, 3),
                "bbox"      : [x1, y1, x2, y2],
                "centroid"  : (cx, cy),
            })

        return detections

    # ─────────────────────────────────────────────────────────────────────────
    def draw(
        self,
        frame: np.ndarray,
        detections: list[dict],
        track_ids: dict = None,      # {index_détection: track_id} (optionnel)
        line_y: int = None,          # Position de la ligne de comptage
    ) -> np.ndarray:
        """
        Dessine les bboxes, labels et la ligne de comptage sur la frame.

        Paramètres :
            frame      : image originale
            detections : sorties de detect()
            track_ids  : mapping index→track_id pour afficher l'ID
            line_y     : ordonnée Y de la ligne de comptage
        """
        vis = frame.copy()

        # ── Ligne de comptage (si définie) ───────────────────────────────────
        if line_y is not None:
            cv2.line(
                vis,
                (0, line_y), (vis.shape[1], line_y),
                (0, 255, 0), 2
            )
            cv2.putText(
                vis, "LIGNE DE COMPTAGE",
                (10, line_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )

        # ── Annotations par objet ─────────────────────────────────────────────
        for i, det in enumerate(detections):
            color = CLASS_COLORS.get(det["class_name"], (200, 200, 200))
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = det["centroid"]
            tid = track_ids.get(i, "?") if track_ids else "?"

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Centroïde
            cv2.circle(vis, (cx, cy), 4, color, -1)

            # Label : "car #7 | 0.91"
            label = f"{det['class_name']} #{tid} | {det['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # Fond coloré pour le texte (lisibilité)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                vis, label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )

        return vis

    # ─────────────────────────────────────────────────────────────────────────
    def warmup(self):
        """
        Exécute une inférence factice pour charger le modèle en mémoire GPU.
        À appeler une fois avant la boucle principale pour éviter le lag initial.
        """
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.detect(dummy)
        print("[Detector] Warmup GPU effectué ✓")


# ── Test rapide du module (exécuter directement) ──────────────────────────────
if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "yolo11m.pt"
    video_path = sys.argv[2] if len(sys.argv) > 2 else "data/videos/test.mp4"

    detector = TrafficDetector(model_path=model_path)
    detector.warmup()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[Erreur] Impossible d'ouvrir : {video_path}")
        sys.exit(1)

    print("[Test] Appuyer sur 'q' pour quitter.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        dets = detector.detect(frame)
        vis  = detector.draw(frame, dets)

        cv2.imshow("TrafficDetector — Test", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
