"""
core/logger.py
==============
Module de journalisation structurée pour TrafficVision.

Deux formats de sortie :
  - JSON : détail frame par frame (pour analyse fine)
  - CSV  : statistiques agrégées par intervalle (pour graphiques/dashboard)

Pédagogie :
  - JSONLogger : buffer en mémoire, flush périodique sur disque
  - CSVLogger  : une ligne toutes les N secondes
  - SessionLogger : combine les deux + statistiques de session

Format JSON (une entrée par frame) :
  { session_id, frame, timestamp, elapsed_seconds, detections[], counts{} }

Format CSV (une ligne par intervalle) :
  timestamp, elapsed_s, car, bus, truck, motorcycle, bicycle, person, total
"""

import json
import csv
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from typing import Optional

from loguru import logger   # pip install loguru (meilleur que logging standard)


class JSONLogger:
    """
    Enregistre les détections frame par frame en format JSON.

    Stratégie d'écriture :
      - On accumule en mémoire (liste)
      - Toutes les `flush_every` frames → on écrit sur disque
      - À la fin → flush final
    """

    def __init__(
        self,
        output_path : str,
        session_id  : str,
        flush_every : int = 100,   # Écrire toutes les N frames
    ):
        self.output_path = Path(output_path)
        self.session_id  = session_id
        self.flush_every = flush_every
        self._buffer: list[dict] = []
        self._frame_count = 0

        # Créer le dossier si nécessaire
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialiser le fichier avec la structure de base
        self._init_file()

        logger.info(f"[JSONLogger] Fichier : {self.output_path}")

    def _init_file(self):
        """Crée le fichier JSON avec les métadonnées de session."""
        initial_data = {
            "session_id"   : self.session_id,
            "created_at"   : datetime.now(timezone.utc).isoformat(),
            "version"      : "1.0",
            "frames"       : []
        }
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(initial_data, f, indent=2)

    def log_frame(
        self,
        frame_number    : int,
        tracked_objects : list,        # liste de TrackedObject
        counts          : dict,        # compteurs actuels {classe: count}
        elapsed_seconds : float = 0.0,
        extra           : dict = None, # données supplémentaires optionnelles
    ):
        """
        Enregistre les données d'une frame dans le buffer.

        Paramètres :
            frame_number    : numéro de la frame (0-indexé)
            tracked_objects : objets trackés (depuis TrafficTracker)
            counts          : compteurs de la session (depuis LineCounter)
            elapsed_seconds : temps écoulé depuis le début
            extra           : dict avec données bonus (heatmap_peak, etc.)
        """
        ts = datetime.now(timezone.utc).isoformat()

        # ── Sérialisation des objets trackés ──────────────────────────────────
        detections_data = []
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj.bbox
            cx, cy = obj.centroid

            det = {
                "track_id"   : obj.track_id,
                "class_id"   : obj.class_id,
                "class_name" : obj.class_name,
                "confidence" : obj.confidence,
                "bbox"       : {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "centroid"   : {"x": cx, "y": cy},
                "direction"  : obj.direction,
                "speed_kmh"  : obj.speed_kmh,
                "crossed_line": obj.crossed_line,
            }
            detections_data.append(det)

        # ── Entrée de frame ───────────────────────────────────────────────────
        frame_entry = {
            "frame"          : frame_number,
            "timestamp"      : ts,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "object_count"   : len(tracked_objects),
            "detections"     : detections_data,
            "cumulative_counts": dict(counts),
        }

        if extra:
            frame_entry["extra"] = extra

        self._buffer.append(frame_entry)
        self._frame_count += 1

        # ── Flush périodique ──────────────────────────────────────────────────
        if self._frame_count % self.flush_every == 0:
            self.flush()

    def flush(self):
        """Écrit le buffer sur disque. Recharge le fichier existant."""
        if not self._buffer:
            return

        try:
            # Lire le fichier existant
            with open(self.output_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Ajouter les nouvelles frames
            data["frames"].extend(self._buffer)
            data["last_updated"] = datetime.now(timezone.utc).isoformat()
            data["total_frames"] = len(data["frames"])

            # Réécrire
            with open(self.output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logger.debug(f"[JSONLogger] Flush : +{len(self._buffer)} frames")
            self._buffer.clear()

        except Exception as e:
            logger.error(f"[JSONLogger] Erreur flush : {e}")

    def close(self):
        """Flush final + fermeture."""
        self.flush()
        logger.info(f"[JSONLogger] Fermé → {self.output_path}")


# ═════════════════════════════════════════════════════════════════════════════
class CSVLogger:
    """
    Enregistre des statistiques agrégées par intervalle de temps.
    Idéal pour les graphiques de flux temporel.

    Format CSV :
      timestamp, session_id, elapsed_s, interval_s,
      car, bus, truck, motorcycle, bicycle, person, total
    """

    FIELDNAMES = [
        "timestamp", "session_id", "elapsed_s", "interval_s",
        "car", "bus", "truck", "motorcycle", "bicycle", "person", "total"
    ]

    def __init__(
        self,
        output_path : str,
        session_id  : str,
        interval_s  : int = 30,   # Écrire une ligne toutes les N secondes
    ):
        self.output_path = Path(output_path)
        self.session_id  = session_id
        self.interval_s  = interval_s
        self._last_write_s = -interval_s  # Force première écriture dès le début
        self._prev_counts: dict[str, int] = defaultdict(int)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Créer/initialiser le fichier CSV avec les en-têtes
        with open(self.output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()

        logger.info(f"[CSVLogger] Fichier : {self.output_path} (interval={interval_s}s)")

    def update(self, elapsed_s: float, cumulative_counts: dict) -> bool:
        """
        Vérifie si un intervalle est écoulé. Si oui, écrit une ligne CSV.

        Retourne True si une ligne a été écrite.
        """
        if elapsed_s - self._last_write_s < self.interval_s:
            return False

        # Compter les NOUVEAUX objets depuis le dernier intervalle
        interval_counts = {}
        for cls in ["car", "bus", "truck", "motorcycle", "bicycle", "person"]:
            current = cumulative_counts.get(cls, 0)
            previous = self._prev_counts.get(cls, 0)
            interval_counts[cls] = max(0, current - previous)
            self._prev_counts[cls] = current

        total = sum(interval_counts.values())

        row = {
            "timestamp"  : datetime.now(timezone.utc).isoformat(),
            "session_id" : self.session_id,
            "elapsed_s"  : round(elapsed_s, 1),
            "interval_s" : self.interval_s,
            **interval_counts,
            "total"      : total,
        }

        with open(self.output_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(row)

        self._last_write_s = elapsed_s
        logger.info(f"[CSVLogger] Intervalle {elapsed_s:.0f}s → {total} nouveaux objets")

        return True


# ═════════════════════════════════════════════════════════════════════════════
class SessionLogger:
    """
    Orchestrateur de logging : combine JSON + CSV + stats de session.

    Usage :
        logger = SessionLogger(
            scene_name="intersection_nord",
            output_dir="outputs/logs"
        )
        logger.log_frame(frame_num, tracked, counts, elapsed)
        ...
        summary = logger.close()
    """

    def __init__(
        self,
        scene_name : str = "scene",
        output_dir : str = "outputs/logs",
        interval_s : int = 30,
    ):
        # ── Génération d'un ID de session unique ──────────────────────────────
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{scene_name}_{timestamp_str}"

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        json_path = output_path / f"{self.session_id}.json"
        csv_path  = output_path / f"{self.session_id}.csv"

        self.json_logger = JSONLogger(str(json_path), self.session_id)
        self.csv_logger  = CSVLogger(str(csv_path),  self.session_id, interval_s)

        # Stats globales de session
        self._start_time = time.time()
        self._total_frames = 0
        self._final_counts: dict = {}

        logger.success(f"[Session] Démarrée : {self.session_id}")

    def log_frame(
        self,
        frame_number    : int,
        tracked_objects : list,
        counts          : dict,
        elapsed_seconds : Optional[float] = None,
    ):
        """Point d'entrée unique pour logger une frame."""
        if elapsed_seconds is None:
            elapsed_seconds = time.time() - self._start_time

        self.json_logger.log_frame(frame_number, tracked_objects, counts, elapsed_seconds)
        self.csv_logger.update(elapsed_seconds, counts)

        self._total_frames = frame_number
        self._final_counts = counts

    def close(self) -> dict:
        """
        Ferme tous les loggers et retourne le résumé de session.
        Écrit aussi un fichier JSON de résumé.
        """
        self.json_logger.close()

        duration = time.time() - self._start_time

        summary = {
            "session_id"   : self.session_id,
            "duration_s"   : round(duration, 1),
            "total_frames" : self._total_frames,
            "avg_fps"      : round(self._total_frames / max(duration, 1), 1),
            "final_counts" : self._final_counts,
            "total_objects": sum(self._final_counts.values()),
            "ended_at"     : datetime.now(timezone.utc).isoformat(),
        }

        # Sauvegarder le résumé
        summary_path = Path(self.json_logger.output_path).parent / f"{self.session_id}_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.success(
            f"[Session] Terminée | {self._total_frames} frames | "
            f"{summary['total_objects']} objets | {duration:.1f}s"
        )
        logger.info(f"[Session] Résumé → {summary_path}")

        return summary


# ── Utilisation simple ────────────────────────────────────────────────────────
def create_session_id(scene_name: str) -> str:
    """Génère un ID de session lisible + unique."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:6]
    return f"{scene_name}_{ts}_{uid}"


# ── Test du module ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    """Test des loggers avec des données simulées."""

    class FakeObj:
        def __init__(self, tid):
            self.track_id = tid; self.class_id = 2
            self.class_name = "car"; self.confidence = 0.85
            self.bbox = [100, 100, 250, 200]; self.centroid = (175, 150)
            self.direction = "south"; self.speed_kmh = 45.0
            self.crossed_line = True

    session = SessionLogger(
        scene_name = "test_intersection",
        output_dir = "outputs/logs",
        interval_s = 5,
    )

    # Simuler 150 frames (~5 secondes à 30fps)
    for i in range(150):
        objs   = [FakeObj(j) for j in range(1, 4)]
        counts = {"car": i // 30, "bus": i // 60, "truck": 0,
                  "motorcycle": 0, "bicycle": 0, "person": i // 90}

        session.log_frame(
            frame_number    = i,
            tracked_objects = objs,
            counts          = counts,
            elapsed_seconds = i / 30.0
        )

    summary = session.close()
    print(f"\n=== Résumé ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
