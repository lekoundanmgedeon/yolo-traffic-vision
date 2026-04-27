"""
core/counter.py
===============
Module de comptage d'objets uniques dans une vidéo de trafic.

Stratégie de comptage :
  - LIGNE : un objet est compté quand son centroïde franchit une ligne virtuelle
  - ZONE  : un objet est compté quand il entre dans une zone rectangulaire

Principe "unique" :
  - On maintient un ensemble des track_ids déjà comptés
  - Même si l'objet repasse par la ligne → pas recompté

Pédagogie :
  - La classe LineCounter gère une seule ligne
  - La classe ZoneCounter gère une zone rectangulaire
  - Les deux héritent de BaseCounter pour partager la logique de comptage unique
"""

import numpy as np
import cv2
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional
from core.tracker import TrackedObject


@dataclass
class CountEvent:
    """
    Événement de franchissement : enregistré quand un objet est compté.
    """
    track_id   : int
    class_name : str
    frame      : int
    timestamp  : float      # Secondes depuis le début
    direction  : str        # Direction au moment du franchissement
    speed_kmh  : float      # Vitesse estimée
    position   : tuple      # (cx, cy) au moment du comptage


class BaseCounter:
    """Classe de base avec la logique de comptage unique."""

    def __init__(self):
        # track_ids déjà comptés (ne seront plus comptés même s'ils repassent)
        self.counted_ids: set[int] = set()

        # Compteurs par classe
        self.counts: dict[str, int] = defaultdict(int)

        # Historique des événements
        self.events: list[CountEvent] = []

    def _register_count(self, obj: TrackedObject, frame: int, ts: float) -> bool:
        """
        Enregistre le comptage d'un objet s'il n'a pas encore été compté.
        Retourne True si l'objet vient d'être compté.
        """
        if obj.track_id in self.counted_ids:
            return False

        # Nouveau comptage
        self.counted_ids.add(obj.track_id)
        self.counts[obj.class_name] += 1

        event = CountEvent(
            track_id   = obj.track_id,
            class_name = obj.class_name,
            frame      = frame,
            timestamp  = ts,
            direction  = obj.direction,
            speed_kmh  = obj.speed_kmh,
            position   = obj.centroid,
        )
        self.events.append(event)

        return True

    def get_total(self) -> int:
        return sum(self.counts.values())

    def get_summary(self) -> dict:
        return dict(self.counts)


# ═════════════════════════════════════════════════════════════════════════════
class LineCounter(BaseCounter):
    """
    Comptage par franchissement d'une ligne horizontale ou verticale.

    La ligne est définie par :
      - orientation : "horizontal" (une valeur Y) ou "vertical" (une valeur X)
      - position    : valeur Y (horizontal) ou X (vertical) en pixels

    Algorithme de franchissement :
      On regarde le signe de (position_objet - position_ligne).
      Si le signe change entre deux frames → l'objet a franchi la ligne.
    """

    def __init__(
        self,
        orientation : str = "horizontal",   # "horizontal" ou "vertical"
        position    : int = 0,              # Position en pixels
        direction_filter: Optional[str] = None,  # Compter seulement une direction
    ):
        super().__init__()

        assert orientation in ("horizontal", "vertical"), \
            "orientation doit être 'horizontal' ou 'vertical'"

        self.orientation      = orientation
        self.position         = position
        self.direction_filter = direction_filter

        # Mémorise le côté précédent de chaque track_id par rapport à la ligne
        # +1 = au-dessus/gauche, -1 = en-dessous/droite
        self._prev_side: dict[int, int] = {}

        print(f"[LineCounter] Ligne {orientation} à {position}px")
        if direction_filter:
            print(f"[LineCounter] Filtre direction : {direction_filter} uniquement")

    # ─────────────────────────────────────────────────────────────────────────
    def update(
        self,
        tracked_objects: list[TrackedObject],
        frame_number   : int = 0,
        timestamp      : float = 0.0,
    ) -> list[CountEvent]:
        """
        Mise à jour du compteur pour la frame actuelle.

        Retourne la liste des NOUVEAUX événements de comptage cette frame.
        """
        new_events = []

        for obj in tracked_objects:
            cx, cy = obj.centroid

            # Calculer le côté actuel par rapport à la ligne
            if self.orientation == "horizontal":
                current_pos  = cy
                current_side = 1 if cy < self.position else -1
            else:  # vertical
                current_pos  = cx
                current_side = 1 if cx < self.position else -1

            prev_side = self._prev_side.get(obj.track_id)

            # ── Détection de franchissement ───────────────────────────────────
            if prev_side is not None and prev_side != current_side:
                # L'objet vient de changer de côté → il a franchi la ligne

                # Vérification du filtre de direction
                if self.direction_filter and obj.direction != self.direction_filter:
                    pass  # Ne pas compter cette direction
                else:
                    if self._register_count(obj, frame_number, timestamp):
                        new_events.append(self.events[-1])
                        print(
                            f"[COMPTAGE] #{obj.track_id} {obj.class_name} | "
                            f"dir={obj.direction} | v={obj.speed_kmh}km/h | "
                            f"t={timestamp:.1f}s"
                        )

            # Mémoriser le côté pour la prochaine frame
            self._prev_side[obj.track_id] = current_side

        return new_events

    # ─────────────────────────────────────────────────────────────────────────
    def draw(self, frame: np.ndarray, show_counts: bool = True) -> np.ndarray:
        """Dessine la ligne et les compteurs sur la frame."""
        vis = frame.copy()
        h, w = vis.shape[:2]

        # ── Ligne de comptage ─────────────────────────────────────────────────
        color_line = (0, 255, 100)
        if self.orientation == "horizontal":
            cv2.line(vis, (0, self.position), (w, self.position), color_line, 2)
            label_pos = (10, self.position - 10)
        else:
            cv2.line(vis, (self.position, 0), (self.position, h), color_line, 2)
            label_pos = (self.position + 5, 30)

        cv2.putText(vis, f"LIGNE | Total: {self.get_total()}",
                   label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_line, 2)

        # ── Panneau de comptage (coin haut gauche) ────────────────────────────
        if show_counts:
            vis = self._draw_counts_panel(vis)

        return vis

    def _draw_counts_panel(self, frame: np.ndarray) -> np.ndarray:
        """Dessine un panneau HUD avec les comptages par classe."""
        from core.detector import CLASS_COLORS

        # Classes à afficher (même si count = 0)
        all_classes = ["car", "bus", "truck", "motorcycle", "bicycle", "person"]

        x, y = 10, 10
        padding = 8
        line_h  = 28
        panel_w = 200
        panel_h = padding + len(all_classes) * line_h + padding + 30

        # Fond semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h),
                     (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Titre
        cv2.putText(frame, "COMPTAGE TRAFIC",
                   (x + padding, y + padding + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Ligne de séparation
        cv2.line(frame, (x + padding, y + 30), (x + panel_w - padding, y + 30),
                (150, 150, 150), 1)

        # Compteurs par classe
        for i, cls_name in enumerate(all_classes):
            count  = self.counts.get(cls_name, 0)
            color  = CLASS_COLORS.get(cls_name, (200, 200, 200))
            text_y = y + 38 + i * line_h

            # Point coloré
            cv2.circle(frame, (x + padding + 5, text_y - 4), 6, color, -1)

            # Texte
            cv2.putText(frame, f"{cls_name:<12} {count:>3}",
                       (x + padding + 18, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)

        # Total
        total_y = y + panel_h - 10
        cv2.line(frame, (x + padding, total_y - 18),
                (x + panel_w - padding, total_y - 18), (150, 150, 150), 1)
        cv2.putText(frame, f"TOTAL : {self.get_total():>4}",
                   (x + padding, total_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)

        return frame


# ═════════════════════════════════════════════════════════════════════════════
class ZoneCounter(BaseCounter):
    """
    Comptage par zone rectangulaire.
    Un objet est compté lorsque son centroïde entre dans la zone définie.

    Usage :
        counter = ZoneCounter(x1=100, y1=200, x2=500, y2=400)
    """

    def __init__(self, x1: int, y1: int, x2: int, y2: int):
        super().__init__()
        self.x1, self.y1 = x1, y1
        self.x2, self.y2 = x2, y2
        # Mémorise si l'objet était dans la zone la frame précédente
        self._was_inside: dict[int, bool] = {}
        print(f"[ZoneCounter] Zone définie : ({x1},{y1}) → ({x2},{y2})")

    def _is_inside(self, cx: int, cy: int) -> bool:
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2

    def update(
        self,
        tracked_objects: list[TrackedObject],
        frame_number   : int = 0,
        timestamp      : float = 0.0,
    ) -> list[CountEvent]:
        """Compte les objets entrant dans la zone (transition extérieur → intérieur)."""
        new_events = []

        for obj in tracked_objects:
            cx, cy = obj.centroid
            inside_now = self._is_inside(cx, cy)
            was_inside = self._was_inside.get(obj.track_id, False)

            # Entrée dans la zone (transition False → True)
            if inside_now and not was_inside:
                if self._register_count(obj, frame_number, timestamp):
                    new_events.append(self.events[-1])

            self._was_inside[obj.track_id] = inside_now

        return new_events

    def draw(self, frame: np.ndarray, show_counts: bool = True) -> np.ndarray:
        vis = frame.copy()
        cv2.rectangle(vis, (self.x1, self.y1), (self.x2, self.y2),
                     (0, 200, 255), 2)
        cv2.putText(vis, f"ZONE | {self.get_total()} objets",
                   (self.x1 + 5, self.y1 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        return vis


# ═════════════════════════════════════════════════════════════════════════════
class HeatmapAccumulator:
    """
    Accumule les positions des centroïdes pour créer une heatmap de densité.

    Usage :
        heatmap = HeatmapAccumulator(width=1280, height=720)
        heatmap.update(tracked_objects)
        colored = heatmap.render(alpha=0.5)  # superposé sur une frame
    """

    def __init__(self, width: int, height: int, blur_kernel: int = 51):
        self.width  = width
        self.height = height
        self.blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
        # Tableau d'accumulation (float pour pas saturer)
        self._accumulator = np.zeros((height, width), dtype=np.float32)

    def update(self, tracked_objects: list[TrackedObject], weight: float = 1.0):
        """Ajoute les positions actuelles à l'accumulateur."""
        for obj in tracked_objects:
            cx, cy = obj.centroid
            if 0 <= cx < self.width and 0 <= cy < self.height:
                self._accumulator[cy, cx] += weight

    def render(self, background: Optional[np.ndarray] = None, alpha: float = 0.5) -> np.ndarray:
        """
        Génère la heatmap colorée.
        Si background fourni, la superpose dessus.
        """
        # Copie pour ne pas modifier l'original
        acc = self._accumulator.copy()

        # Flou gaussien pour lisser
        acc = cv2.GaussianBlur(acc, (self.blur_kernel, self.blur_kernel), 0)

        # Normalisation 0-255
        if acc.max() > 0:
            acc = (acc / acc.max() * 255).astype(np.uint8)
        else:
            acc = acc.astype(np.uint8)

        # Colorisation (COLORMAP_JET : bleu→vert→rouge selon densité)
        colored = cv2.applyColorMap(acc, cv2.COLORMAP_JET)

        if background is not None:
            # Superposition semi-transparente sur le fond
            result = cv2.addWeighted(background, 1 - alpha, colored, alpha, 0)
            return result

        return colored

    def reset(self):
        """Remet l'accumulateur à zéro."""
        self._accumulator = np.zeros((self.height, self.width), dtype=np.float32)


# ── Test rapide ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    """
    Test manuel : simule des objets franchissant une ligne.
    """
    from dataclasses import dataclass

    counter = LineCounter(orientation="horizontal", position=360)

    # Simuler des objets
    class FakeObj:
        def __init__(self, tid, name, cx, cy):
            self.track_id = tid; self.class_name = name
            self.centroid = (cx, cy); self.direction = "south"
            self.speed_kmh = 40.0

    # Objet approchant la ligne (cy va de 200 à 400)
    obj = FakeObj(1, "car", 100, 200)
    for cy in range(200, 420, 20):
        obj.centroid = (100, cy)
        events = counter.update([obj], frame_number=cy//20, timestamp=cy/100)
        if events:
            print(f"  → Événement : {events[0]}")

    print(f"\nRésultat : {counter.get_summary()}")
    print(f"Total    : {counter.get_total()}")
