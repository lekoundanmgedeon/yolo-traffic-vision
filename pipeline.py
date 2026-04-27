"""
pipeline.py
===========
Script principal de TrafficVision.

Orchestre la chaîne complète :
  Vidéo → Tracker → Compteur → Logger → Affichage

Usage :
  python pipeline.py --video data/videos/intersection.mp4 --model yolo11m.pt
  python pipeline.py --video 0  # Webcam
  python pipeline.py --help

Touches interactives pendant l'exécution :
  q : quitter
  p : pause/reprise
  h : afficher/cacher la heatmap
  s : screenshot
  r : réinitialiser les compteurs
"""

import argparse
import time
import sys
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# Ajouter le dossier racine au path Python
sys.path.insert(0, str(Path(__file__).parent))

from core.tracker  import TrafficTracker
from core.counter  import LineCounter, ZoneCounter, HeatmapAccumulator
from core.logger   import SessionLogger
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="TrafficVision — Détection, Tracking et Comptage de trafic",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python pipeline.py --video data/videos/intersection.mp4
  python pipeline.py --video 0 --model yolo11n.pt --conf 0.5
  python pipeline.py --video video.mp4 --line 0.5 --save
        """
    )

    parser.add_argument("--video",   type=str, default="0",
                        help="Chemin vidéo ou index webcam (défaut: 0)")
    parser.add_argument("--model",   type=str, default="yolo11m.pt",
                        help="Modèle YOLO (défaut: yolo11m.pt)")
    parser.add_argument("--conf",    type=float, default=0.40,
                        help="Seuil de confiance (défaut: 0.40)")
    parser.add_argument("--iou",     type=float, default=0.45,
                        help="Seuil IoU NMS (défaut: 0.45)")
    parser.add_argument("--imgsz",   type=int, default=640,
                        help="Taille image YOLO (défaut: 640)")
    parser.add_argument("--device",  type=str, default="auto",
                        choices=["auto", "cpu", "cuda", "mps"],
                        help="Device d'inférence (défaut: auto)")
    parser.add_argument("--line",    type=float, default=0.5,
                        help="Position ligne comptage (0.0-1.0, défaut: 0.5)")
    parser.add_argument("--save",    action="store_true",
                        help="Sauvegarder la vidéo annotée")
    parser.add_argument("--no-display", action="store_true",
                        help="Ne pas afficher la fenêtre (mode headless)")
    parser.add_argument("--scene",   type=str, default="scene",
                        help="Nom de la scène pour les logs")
    parser.add_argument("--skip",    type=int, default=1,
                        help="Traiter 1 frame sur N (optimisation)")
    parser.add_argument("--output-dir", type=str, default="outputs",
                        help="Dossier de sortie")

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
def setup_video_writer(cap, output_path: str) -> cv2.VideoWriter:
    """Configure l'enregistreur vidéo avec les mêmes paramètres que la source."""
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    logger.info(f"[VideoWriter] {w}x{h} @ {fps:.1f}fps → {output_path}")
    return writer


# ─────────────────────────────────────────────────────────────────────────────
def draw_hud(frame: np.ndarray, info: dict) -> np.ndarray:
    """
    Dessine un HUD (Head-Up Display) en bas de la frame avec les infos de session.

    Infos affichées : FPS, frame, temps écoulé, mode
    """
    h, w = frame.shape[:2]

    # Bande noire en bas (hauteur 35px)
    cv2.rectangle(frame, (0, h - 35), (w, h), (10, 10, 10), -1)

    text = (
        f"Scene: {info.get('scene', '?')}  |  "
        f"Frame: {info.get('frame', 0):06d}  |  "
        f"Temps: {info.get('elapsed', 0):.1f}s  |  "
        f"FPS: {info.get('fps', 0):.1f}  |  "
        f"Tracks actifs: {info.get('active_tracks', 0)}"
    )

    cv2.putText(frame, text, (10, h - 12),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return frame


# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Préparation des dossiers de sortie ────────────────────────────────────
    output_dir = Path(args.output_dir)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    (output_dir / "videos").mkdir(parents=True, exist_ok=True)
    (output_dir / "screenshots").mkdir(parents=True, exist_ok=True)

    logger.info(f"{'='*60}")
    logger.info(f"  TrafficVision — Démarrage")
    logger.info(f"  Vidéo   : {args.video}")
    logger.info(f"  Modèle  : {args.model}")
    logger.info(f"  Scène   : {args.scene}")
    logger.info(f"{'='*60}")

    # ── Ouverture de la source vidéo ──────────────────────────────────────────
    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error(f"Impossible d'ouvrir la source vidéo : {args.video}")
        sys.exit(1)

    # Informations vidéo
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    video_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(f"[Vidéo] {video_width}x{video_height} @ {video_fps:.1f}fps | "
                f"{total_frames} frames total")

    # ── Initialisation des composants ─────────────────────────────────────────

    # 1. Tracker (YOLO + ByteTrack)
    tracker = TrafficTracker(
        model_path    = args.model,
        confidence    = args.conf,
        iou_threshold = args.iou,
        device        = args.device,
        imgsz         = args.imgsz,
        fps           = video_fps,
        meters_per_pixel = 0.05,    # Calibrer selon la caméra
    )

    # 2. Compteur par ligne horizontale
    line_y = int(video_height * args.line)   # Ex: 0.5 → milieu de l'image
    counter = LineCounter(
        orientation = "horizontal",
        position    = line_y,
    )

    # 3. Accumulateur heatmap
    heatmap_acc = HeatmapAccumulator(
        width  = video_width,
        height = video_height,
        blur_kernel = 51,
    )

    # 4. Logger de session
    session_logger = SessionLogger(
        scene_name = args.scene,
        output_dir = str(output_dir / "logs"),
        interval_s = 30,
    )

    # ── Configuration de la sauvegarde vidéo ──────────────────────────────────
    writer = None
    if args.save:
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = str(output_dir / "videos" / f"{args.scene}_{ts_str}.mp4")
        writer = setup_video_writer(cap, out_path)

    # ── Variables de contrôle ─────────────────────────────────────────────────
    frame_number   = 0
    paused         = False
    show_heatmap   = False
    start_time     = time.time()
    fps_counter    = 0
    fps_display    = 0.0
    fps_timer      = time.time()

    logger.success("Démarrage de la boucle principale. Appuyer sur 'q' pour quitter.")
    logger.info("Touches : [q] quitter | [p] pause | [h] heatmap | [s] screenshot | [r] reset")

    # ═════════════════════════════════════════════════════════════════════════
    #  BOUCLE PRINCIPALE
    # ═════════════════════════════════════════════════════════════════════════
    while cap.isOpened():

        # ── Gestion de la pause ───────────────────────────────────────────────
        if paused:
            key = cv2.waitKey(100) & 0xFF
            if key == ord("p"):
                paused = False
            elif key == ord("q"):
                break
            continue

        # ── Lecture de la frame ───────────────────────────────────────────────
        ret, frame = cap.read()
        if not ret:
            logger.info("[Pipeline] Fin de la vidéo.")
            break

        frame_number += 1

        # ── Skip de frames (optimisation temps réel) ──────────────────────────
        # On traite 1 frame sur `args.skip`
        if frame_number % args.skip != 0:
            continue

        elapsed = time.time() - start_time

        # ── TRACKING BYTETRACK ────────────────────────────────────────────────
        tracked_objects = tracker.track(frame, frame_number)

        # ── COMPTAGE PAR LIGNE ────────────────────────────────────────────────
        new_events = counter.update(tracked_objects, frame_number, elapsed)

        # Marquer les objets qui viennent de franchir la ligne
        counted_ids = counter.counted_ids
        for obj in tracked_objects:
            obj.crossed_line = obj.track_id in counted_ids

        # ── HEATMAP (accumulation continue) ───────────────────────────────────
        heatmap_acc.update(tracked_objects)

        # ── LOGGING ───────────────────────────────────────────────────────────
        session_logger.log_frame(
            frame_number    = frame_number,
            tracked_objects = tracked_objects,
            counts          = counter.get_summary(),
            elapsed_seconds = elapsed,
        )

        # ── CALCUL FPS RÉEL ───────────────────────────────────────────────────
        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_timer   = time.time()

        # ── RENDU VISUEL ──────────────────────────────────────────────────────
        if not args.no_display or writer:

            # Dessin des tracks (bbox, label, trajectoire)
            vis = tracker.draw_tracks(frame, tracked_objects,
                                      show_trail=True, line_y=line_y)

            # Panneau de comptage
            vis = counter.draw(vis, show_counts=True)

            # Superposition heatmap si activée
            if show_heatmap:
                hmap = heatmap_acc.render(alpha=0.45)
                vis  = cv2.addWeighted(vis, 0.65, hmap, 0.35, 0)
                cv2.putText(vis, "MODE HEATMAP", (video_width - 200, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # HUD bas de frame
            vis = draw_hud(vis, {
                "scene"        : args.scene,
                "frame"        : frame_number,
                "elapsed"      : elapsed,
                "fps"          : fps_display,
                "active_tracks": len(tracked_objects),
            })

            # Indicateur de nouveaux comptages
            if new_events:
                for i, evt in enumerate(new_events[-3:]):  # Afficher les 3 derniers
                    msg = f"+1 {evt.class_name} #{evt.track_id} ({evt.direction})"
                    cv2.putText(vis, msg,
                               (video_width - 280, 60 + i * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2)

            # ── Affichage ─────────────────────────────────────────────────────
            if not args.no_display:
                cv2.imshow(f"TrafficVision — {args.scene}", vis)

            # ── Enregistrement ────────────────────────────────────────────────
            if writer:
                writer.write(vis)

        # ── Gestion des touches ───────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):           # Quitter
            break
        elif key == ord("p"):         # Pause
            paused = True
            logger.info("[Pipeline] Pause. Appuyer 'p' pour reprendre.")
        elif key == ord("h"):         # Toggle heatmap
            show_heatmap = not show_heatmap
            logger.info(f"[Pipeline] Heatmap : {'ON' if show_heatmap else 'OFF'}")
        elif key == ord("r"):         # Reset compteurs
            counter = LineCounter(orientation="horizontal", position=line_y)
            heatmap_acc.reset()
            logger.info("[Pipeline] Compteurs réinitialisés.")
        elif key == ord("s"):         # Screenshot
            ts_str = datetime.now().strftime("%H%M%S")
            shot_path = str(output_dir / "screenshots" / f"shot_{ts_str}.jpg")
            cv2.imwrite(shot_path, vis)
            logger.info(f"[Pipeline] Screenshot → {shot_path}")

        # ── Log de progression toutes les 100 frames ──────────────────────────
        if frame_number % 100 == 0:
            logger.info(
                f"[Pipeline] Frame {frame_number} | {elapsed:.1f}s | "
                f"FPS: {fps_display} | Tracks: {len(tracked_objects)} | "
                f"Total compté: {counter.get_total()}"
            )

    # ═════════════════════════════════════════════════════════════════════════
    #  CLÔTURE
    # ═════════════════════════════════════════════════════════════════════════
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Finalisation des logs
    summary = session_logger.close()

    # Afficher le résumé final
    print("\n" + "="*60)
    print("  RÉSUMÉ DE SESSION")
    print("="*60)
    print(f"  Scène        : {args.scene}")
    print(f"  Durée        : {summary['duration_s']:.1f}s")
    print(f"  Frames       : {summary['total_frames']}")
    print(f"  FPS moyen    : {summary['avg_fps']:.1f}")
    print(f"  COMPTAGES :")
    for cls, cnt in summary.get("final_counts", {}).items():
        bar = "█" * cnt + "░" * max(0, 20 - cnt)
        print(f"    {cls:<12} {cnt:>4}  {bar}")
    print(f"  TOTAL        : {summary['total_objects']}")
    print("="*60)

    # Sauvegarder la heatmap finale
    heatmap_final = heatmap_acc.render()
    hmap_path = output_dir / "videos" / f"{args.scene}_heatmap.jpg"
    cv2.imwrite(str(hmap_path), heatmap_final)
    logger.info(f"[Pipeline] Heatmap finale → {hmap_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
