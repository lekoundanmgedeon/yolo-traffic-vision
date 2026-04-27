"""
core/tracker.py
===============
Module de tracking d'objets avec ByteTrack via Ultralytics.

Rôle : Associer un ID stable à chaque objet entre les frames.
       ByteTrack garde les objets même lors d'occlusions courtes.

Pédagogie :
  - On utilise `model.track()` d'Ultralytics (ByteTrack intégré)
  - Chaque track_id est unique pour toute la session vidéo
  - On expose les informations de direction et vitesse estimée

Architecture ByteTrack (simplifié) :
  Frame t  → Détections  → ┐
                            ├→ Association Hungarian → Tracks mis à jour
  Frame t-1 → Prédictions ─┘   (Kalman Filter prédit la position)
"""

from ultralytics import YOLO
import numpy as np
import cv2
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


# ── Classes cibles (mêmes IDs COCO que detector.py) ──────────────────────────
TARGET_CLASSES = {0: "person", 1: "bicycle", 2: "car",
                  3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class TrackedObject:
    """
    Représente un objet suivi entre plusieurs frames.
    Conserve l'historique des positions pour calculer vitesse et direction.
    """
    track_id   : int
    class_id   : int
    class_name : str
    bbox       : list          # [x1, y1, x2, y2] frame actuelle
    centroid   : tuple         # (cx, cy) frame actuelle
    confidence : float
    # Historique des positions (max 30 frames)
    history    : list = field(default_factory=list)
    # Infos calculées
    direction  : str = "unknown"       # "north", "south", "east", "west"
    speed_kmh  : float = 0.0
    crossed_line: bool = False         # A-t-il franchi la ligne de comptage ?
    frame_first_seen : int = 0
    frame_last_seen  : int = 0


class TrafficTracker:
    """
    Tracker d'objets de trafic utilisant ByteTrack (via Ultralytics).

    Usage :
        tracker = TrafficTracker(model_path="yolo11m.pt")
        tracked = tracker.track(frame, frame_number)
        # tracked = liste de TrackedObject
    """

    def __init__(
        self,
        model_path   : str = "yolo11m.pt",
        confidence   : float = 0.40,
        iou_threshold: float = 0.45,
        device       : str = "auto",
        imgsz        : int = 640,
        use_half     : bool = False,
        # Paramètres ByteTrack
        track_buffer : int = 30,       # Frames à garder un objet "perdu"
        # Estimation de vitesse
        fps          : float = 30.0,   # FPS de la vidéo source
        meters_per_pixel: float = 0.05 # Calibration : 1 pixel = ? mètres
    ):
        self.confidence    = confidence
        self.iou_threshold = iou_threshold
        self.imgsz         = imgsz
        self.fps           = fps
        self.meters_per_pixel = meters_per_pixel

        # Sélection du device
        import torch
        if device == "auto":
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available()
                           else "cpu")
        else:
            self.device = device

        self.use_half = use_half and self.device == "cuda"

        print(f"[Tracker] Chargement : {model_path} sur {self.device}")

        # ── Chargement du modèle ──────────────────────────────────────────────
        self.model = YOLO(model_path)
        self.model.to(self.device)

        # ── Stockage des tracks actifs ────────────────────────────────────────
        # clé = track_id, valeur = TrackedObject
        self.active_tracks: dict[int, TrackedObject] = {}

        # Ensemble de TOUS les track_ids vus (pour comptage unique)
        self.all_seen_ids: set[int] = set()

        # Historique des positions par track_id (pour calculs)
        self.position_history: dict[int, list] = defaultdict(list)

        print("[Tracker] Prêt ✓")

    # ─────────────────────────────────────────────────────────────────────────
    def track(self, frame: np.ndarray, frame_number: int = 0) -> list[TrackedObject]:
        """
        Effectue la détection + tracking sur une frame.

        Retourne une liste de TrackedObject avec ID, bbox, direction, vitesse.
        """
        # ── Inférence avec tracking ByteTrack ────────────────────────────────
        results = self.model.track(
            source     = frame,
            conf       = self.confidence,
            iou        = self.iou_threshold,
            classes    = list(TARGET_CLASSES.keys()),
            imgsz      = self.imgsz,
            half       = self.use_half,
            tracker    = "bytetrack.yaml",   # Algorithme ByteTrack
            persist    = True,                # Garder l'état entre frames
            verbose    = False,
        )

        tracked_objects = []

        if results[0].boxes is None or results[0].boxes.id is None:
            # Aucune détection cette frame
            return tracked_objects

        boxes = results[0].boxes

        # ── Parcours de chaque objet tracké ──────────────────────────────────
        for i in range(len(boxes)):
            class_id  = int(boxes.cls[i])
            track_id  = int(boxes.id[i])
            conf      = float(boxes.conf[i])
            x1, y1, x2, y2 = map(int, boxes.xyxy[i])

            class_name = TARGET_CLASSES.get(class_id, "unknown")
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # ── Mise à jour de l'historique de positions ──────────────────────
            self.position_history[track_id].append((cx, cy, frame_number))
            # Garder max 30 positions (1 seconde à 30fps)
            if len(self.position_history[track_id]) > 30:
                self.position_history[track_id].pop(0)

            # ── Calcul de la direction ────────────────────────────────────────
            direction = self._compute_direction(track_id)

            # ── Estimation de vitesse ─────────────────────────────────────────
            speed = self._estimate_speed(track_id)

            # ── Création/mise à jour du TrackedObject ─────────────────────────
            if track_id not in self.active_tracks:
                obj = TrackedObject(
                    track_id        = track_id,
                    class_id        = class_id,
                    class_name      = class_name,
                    bbox            = [x1, y1, x2, y2],
                    centroid        = (cx, cy),
                    confidence      = round(conf, 3),
                    direction       = direction,
                    speed_kmh       = speed,
                    frame_first_seen= frame_number,
                    frame_last_seen = frame_number,
                )
                self.active_tracks[track_id] = obj
            else:
                obj = self.active_tracks[track_id]
                obj.bbox           = [x1, y1, x2, y2]
                obj.centroid       = (cx, cy)
                obj.confidence     = round(conf, 3)
                obj.direction      = direction
                obj.speed_kmh      = speed
                obj.frame_last_seen= frame_number

            # Enregistrement global (pour comptage unique)
            self.all_seen_ids.add(track_id)

            tracked_objects.append(obj)

        # Nettoyer les tracks perdus depuis > 60 frames
        self._cleanup_lost_tracks(frame_number, max_gap=60)

        return tracked_objects

    # ─────────────────────────────────────────────────────────────────────────
    def _compute_direction(self, track_id: int) -> str:
        """
        Calcule la direction de déplacement basée sur l'historique.

        Stratégie : comparer la position actuelle à la position 10 frames avant.
        → Si déplacement Y dominant : "north" ou "south"
        → Si déplacement X dominant : "east" ou "west"
        """
        history = self.position_history[track_id]
        if len(history) < 5:
            return "unknown"

        # Comparer position actuelle vs position 10 frames avant (ou début)
        recent = history[-1]
        old    = history[max(0, len(history) - 10)]

        dx = recent[0] - old[0]   # Déplacement horizontal
        dy = recent[1] - old[1]   # Déplacement vertical (y augmente vers le bas)

        # Seuil minimum de mouvement pour éviter le bruit
        if abs(dx) < 3 and abs(dy) < 3:
            return "stationary"

        if abs(dy) > abs(dx):
            return "south" if dy > 0 else "north"
        else:
            return "east" if dx > 0 else "west"

    # ─────────────────────────────────────────────────────────────────────────
    def _estimate_speed(self, track_id: int) -> float:
        """
        Estime la vitesse en km/h basée sur le déplacement pixel.

        Formule :
            distance_pixels = sqrt(dx² + dy²) sur N frames
            vitesse_m_s = (distance_pixels × meters_per_pixel) / (N / fps)
            vitesse_km_h = vitesse_m_s × 3.6
        """
        history = self.position_history[track_id]
        if len(history) < 10:
            return 0.0

        n_frames = min(10, len(history))
        p1 = history[-n_frames]    # Position il y a N frames
        p2 = history[-1]           # Position actuelle

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist_pixels = np.sqrt(dx**2 + dy**2)

        dist_meters = dist_pixels * self.meters_per_pixel
        time_seconds = n_frames / self.fps

        if time_seconds == 0:
            return 0.0

        speed_ms  = dist_meters / time_seconds
        speed_kmh = speed_ms * 3.6

        return round(min(speed_kmh, 200.0), 1)  # Plafonner à 200 km/h

    # ─────────────────────────────────────────────────────────────────────────
    def _cleanup_lost_tracks(self, current_frame: int, max_gap: int = 60):
        """
        Supprime les tracks qui n'ont pas été vus depuis max_gap frames.
        Libère la mémoire.
        """
        ids_to_remove = [
            tid for tid, obj in self.active_tracks.items()
            if current_frame - obj.frame_last_seen > max_gap
        ]
        for tid in ids_to_remove:
            del self.active_tracks[tid]

    # ─────────────────────────────────────────────────────────────────────────
    def get_stats(self) -> dict:
        """
        Retourne les statistiques globales de la session de tracking.
        """
        counts_by_class = defaultdict(set)

        for tid, obj in self.active_tracks.items():
            counts_by_class[obj.class_name].add(tid)

        # Compter tous les IDs vus, pas juste les actifs
        all_counts = defaultdict(int)
        # On recalcule depuis les tracks connus
        known_classes = {}
        for tid, obj in self.active_tracks.items():
            known_classes[tid] = obj.class_name

        return {
            "total_unique_objects": len(self.all_seen_ids),
            "active_tracks"       : len(self.active_tracks),
        }

    # ─────────────────────────────────────────────────────────────────────────
    def draw_tracks(
        self,
        frame          : np.ndarray,
        tracked_objects: list[TrackedObject],
        show_trail     : bool = True,
        line_y         : Optional[int] = None,
    ) -> np.ndarray:
        """
        Dessine les objets trackés avec trajectoires, IDs et vitesses.
        """
        from core.detector import CLASS_COLORS  # Importer les couleurs partagées
        vis = frame.copy()

        # ── Ligne de comptage ─────────────────────────────────────────────────
        if line_y is not None:
            cv2.line(vis, (0, line_y), (vis.shape[1], line_y), (0, 255, 0), 2)
            cv2.putText(vis, "COMPTAGE", (10, line_y - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # ── Objets trackés ────────────────────────────────────────────────────
        for obj in tracked_objects:
            color = CLASS_COLORS.get(obj.class_name, (200, 200, 200))
            x1, y1, x2, y2 = obj.bbox
            cx, cy = obj.centroid

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            # Trajectoire (trail) — historique des positions
            if show_trail:
                history = self.position_history.get(obj.track_id, [])
                for j in range(1, len(history)):
                    alpha = j / len(history)
                    trail_color = tuple(int(c * alpha) for c in color)
                    cv2.circle(vis, (history[j][0], history[j][1]), 2, trail_color, -1)

            # Centroïde
            cv2.circle(vis, (cx, cy), 5, color, -1)

            # ── Label complet ─────────────────────────────────────────────────
            # Ligne 1 : classe + ID
            label1 = f"{obj.class_name} #{obj.track_id}"
            # Ligne 2 : vitesse + direction
            label2 = f"{obj.speed_kmh:.0f}km/h {obj.direction[:1].upper()}"

            # Fond du label
            (w1, h1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(vis, (x1, y1 - h1 * 2 - 10), (x1 + max(w1, 80) + 4, y1), color, -1)

            cv2.putText(vis, label1, (x1 + 2, y1 - h1 - 6),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            cv2.putText(vis, label2, (x1 + 2, y1 - 3),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1)

        return vis


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    model = sys.argv[1] if len(sys.argv) > 1 else "yolo11m.pt"
    video = sys.argv[2] if len(sys.argv) > 2 else "data/videos/test.mp4"

    tracker = TrafficTracker(model_path=model, fps=30.0)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker.fps = fps

    frame_num = 0
    print("[Test] Appuyer sur 'q' pour quitter.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        tracked = tracker.track(frame, frame_num)
        vis     = tracker.draw_tracks(frame, tracked, show_trail=True)

        # HUD : comptage en temps réel
        cv2.putText(vis, f"Tracks actifs : {len(tracked)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("TrafficTracker — Test", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_num += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nStats : {tracker.get_stats()}")
