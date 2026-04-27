"""
api.py
======
Backend FastAPI pour TrafficVision.

Fournit :
  - REST API : statut, stats, logs, liste des sessions
  - WebSocket : diffusion temps réel des frames annotées + statistiques
  - Interface web : sert le dashboard HTML

Architecture :
  Client Web ←── WebSocket ──→ API FastAPI ←── Thread ──→ Pipeline YOLO

Démarrage :
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints REST :
  GET  /              → Dashboard HTML
  GET  /api/status    → Statut du pipeline
  GET  /api/stats     → Statistiques en cours
  GET  /api/sessions  → Liste des sessions enregistrées
  POST /api/start     → Démarrer l'analyse d'une vidéo
  POST /api/stop      → Arrêter l'analyse
  GET  /api/logs/{session_id} → Récupérer les logs JSON

WebSocket :
  WS /ws/video  → Frames annotées en Base64 + stats JSON
"""

import asyncio
import base64
import json
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from core.tracker import TrafficTracker
from core.counter import LineCounter, HeatmapAccumulator
from core.logger  import SessionLogger
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="TrafficVision API",
    description="API temps réel pour la détection et le comptage de trafic",
    version="1.0.0",
)

# CORS : autoriser le dashboard à accéder à l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# État global du pipeline (partagé entre les threads)
# ─────────────────────────────────────────────────────────────────────────────
pipeline_state = {
    "running"        : False,
    "paused"         : False,
    "source"         : None,
    "scene"          : "scene",
    "model"          : "yolo11m.pt",
    "frame_number"   : 0,
    "elapsed_s"      : 0.0,
    "fps"            : 0.0,
    "active_tracks"  : 0,
    "counts"         : defaultdict(int),
    "total_objects"  : 0,
    "recent_events"  : deque(maxlen=20),   # 20 derniers événements de comptage
    "error"          : None,
    "session_id"     : None,
}

# Buffer de la dernière frame annotée (encodée en JPEG)
last_frame_jpeg: Optional[bytes] = None
last_frame_lock = threading.Lock()

# Connexions WebSocket actives
ws_connections: list[WebSocket] = []


# ─────────────────────────────────────────────────────────────────────────────
# THREAD PIPELINE (tourne en arrière-plan)
# ─────────────────────────────────────────────────────────────────────────────
def pipeline_thread(
    source    : str,
    model     : str,
    scene     : str,
    conf      : float = 0.40,
    line_pos  : float = 0.5,
):
    """
    Boucle principale du pipeline (exécutée dans un thread séparé).
    Met à jour `pipeline_state` et `last_frame_jpeg` en continu.
    """
    global last_frame_jpeg, pipeline_state

    logger.info(f"[Thread] Démarrage pipeline : {source}")

    try:
        # ── Ouverture vidéo ───────────────────────────────────────────────────
        src = int(source) if str(source).isdigit() else source
        cap = cv2.VideoCapture(src)

        if not cap.isOpened():
            pipeline_state["error"] = f"Impossible d'ouvrir : {source}"
            pipeline_state["running"] = False
            return

        video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
        video_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # ── Initialisation des composants ─────────────────────────────────────
        tracker = TrafficTracker(
            model_path = model,
            confidence = conf,
            fps        = video_fps,
        )

        line_y = int(video_height * line_pos)
        counter = LineCounter(orientation="horizontal", position=line_y)

        heatmap_acc = HeatmapAccumulator(video_width, video_height)

        session_logger = SessionLogger(
            scene_name = scene,
            output_dir = "outputs/logs",
        )
        pipeline_state["session_id"] = session_logger.session_id

        start_time  = time.time()
        frame_num   = 0
        fps_frames  = 0
        fps_timer   = time.time()

        logger.success("[Thread] Pipeline démarré ✓")

        # ── Boucle principale ─────────────────────────────────────────────────
        while pipeline_state["running"] and cap.isOpened():

            # Pause
            if pipeline_state["paused"]:
                time.sleep(0.1)
                continue

            ret, frame = cap.read()
            if not ret:
                logger.info("[Thread] Fin de la vidéo.")
                # Pour une webcam, on continue ; pour une vidéo, on boucle
                if str(source).isdigit():
                    continue
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Rebobiner
                    continue

            frame_num += 1
            elapsed = time.time() - start_time

            # ── Tracking ──────────────────────────────────────────────────────
            tracked = tracker.track(frame, frame_num)

            # ── Comptage ──────────────────────────────────────────────────────
            new_events = counter.update(tracked, frame_num, elapsed)
            for evt in new_events:
                pipeline_state["recent_events"].appendleft({
                    "time"      : round(elapsed, 1),
                    "class"     : evt.class_name,
                    "track_id"  : evt.track_id,
                    "direction" : evt.direction,
                    "speed_kmh" : evt.speed_kmh,
                })

            # ── Heatmap ───────────────────────────────────────────────────────
            heatmap_acc.update(tracked, weight=0.5)

            # ── Logging ───────────────────────────────────────────────────────
            counts = counter.get_summary()
            session_logger.log_frame(frame_num, tracked, counts, elapsed)

            # ── Mise à jour état global ───────────────────────────────────────
            fps_frames += 1
            if time.time() - fps_timer >= 1.0:
                pipeline_state["fps"] = fps_frames
                fps_frames = 0
                fps_timer  = time.time()

            pipeline_state.update({
                "frame_number"  : frame_num,
                "elapsed_s"     : round(elapsed, 1),
                "active_tracks" : len(tracked),
                "counts"        : dict(counts),
                "total_objects" : counter.get_total(),
            })

            # ── Rendu et encodage JPEG ────────────────────────────────────────
            vis = tracker.draw_tracks(frame, tracked, show_trail=True, line_y=line_y)
            vis = counter.draw(vis, show_counts=True)

            # Encodage JPEG efficace (qualité 75 = bon équilibre taille/qualité)
            _, jpeg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])

            with last_frame_lock:
                last_frame_jpeg = jpeg.tobytes()

        # ── Fin de session ────────────────────────────────────────────────────
        cap.release()
        summary = session_logger.close()
        logger.info(f"[Thread] Session terminée : {summary}")

    except Exception as e:
        logger.exception(f"[Thread] Erreur pipeline : {e}")
        pipeline_state["error"] = str(e)
    finally:
        pipeline_state["running"] = False
        logger.info("[Thread] Pipeline arrêté.")


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINTS REST
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Sert le dashboard HTML."""
    dashboard_path = Path("dashboard/index.html")
    if dashboard_path.exists():
        return HTMLResponse(content=dashboard_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Dashboard non trouvé. Placer index.html dans dashboard/</h1>")


@app.get("/api/status")
async def get_status():
    """Retourne le statut actuel du pipeline."""
    return JSONResponse({
        "running"     : pipeline_state["running"],
        "paused"      : pipeline_state["paused"],
        "source"      : pipeline_state["source"],
        "scene"       : pipeline_state["scene"],
        "model"       : pipeline_state["model"],
        "session_id"  : pipeline_state["session_id"],
        "error"       : pipeline_state["error"],
        "frame"       : pipeline_state["frame_number"],
        "elapsed_s"   : pipeline_state["elapsed_s"],
        "fps"         : pipeline_state["fps"],
    })


@app.get("/api/stats")
async def get_stats():
    """Retourne les statistiques en cours (comptages, vitesses, etc.)."""
    return JSONResponse({
        "counts"        : pipeline_state["counts"],
        "total_objects" : pipeline_state["total_objects"],
        "active_tracks" : pipeline_state["active_tracks"],
        "recent_events" : list(pipeline_state["recent_events"])[:10],
        "elapsed_s"     : pipeline_state["elapsed_s"],
        "fps"           : pipeline_state["fps"],
        "frame"         : pipeline_state["frame_number"],
    })


@app.post("/api/start")
async def start_pipeline(body: dict):
    """
    Démarre l'analyse d'une vidéo.

    Body JSON :
    {
        "source"  : "data/videos/video.mp4",  // ou "0" pour webcam
        "model"   : "yolo11m.pt",
        "scene"   : "intersection_nord",
        "conf"    : 0.40,
        "line_pos": 0.5
    }
    """
    if pipeline_state["running"]:
        raise HTTPException(status_code=400, detail="Pipeline déjà en cours.")

    source   = body.get("source", "0")
    model    = body.get("model",  "yolo11m.pt")
    scene    = body.get("scene",  "scene")
    conf     = float(body.get("conf", 0.40))
    line_pos = float(body.get("line_pos", 0.5))

    # Réinitialiser l'état
    pipeline_state.update({
        "running"       : True,
        "paused"        : False,
        "source"        : source,
        "scene"         : scene,
        "model"         : model,
        "error"         : None,
        "frame_number"  : 0,
        "elapsed_s"     : 0.0,
        "fps"           : 0.0,
        "active_tracks" : 0,
        "counts"        : defaultdict(int),
        "total_objects" : 0,
        "recent_events" : deque(maxlen=20),
    })

    # Démarrer le thread pipeline
    t = threading.Thread(
        target = pipeline_thread,
        kwargs = dict(source=source, model=model, scene=scene, conf=conf, line_pos=line_pos),
        daemon = True,
    )
    t.start()

    logger.info(f"[API] Pipeline démarré : {source}")
    return {"status": "started", "scene": scene, "source": source}


@app.post("/api/stop")
async def stop_pipeline():
    """Arrête le pipeline en cours."""
    pipeline_state["running"] = False
    return {"status": "stopped"}


@app.post("/api/pause")
async def pause_pipeline():
    """Bascule la pause du pipeline."""
    pipeline_state["paused"] = not pipeline_state["paused"]
    state = "paused" if pipeline_state["paused"] else "resumed"
    return {"status": state}


@app.get("/api/sessions")
async def list_sessions():
    """Liste les sessions de logs disponibles."""
    logs_dir = Path("outputs/logs")
    if not logs_dir.exists():
        return []

    sessions = []
    for f in sorted(logs_dir.glob("*_summary.json"), reverse=True):
        try:
            data = json.loads(f.read_text())
            sessions.append(data)
        except Exception:
            pass

    return sessions[:20]   # 20 sessions les plus récentes


@app.get("/api/logs/{session_id}")
async def get_session_logs(session_id: str):
    """Récupère les logs JSON d'une session."""
    log_path = Path(f"outputs/logs/{session_id}.json")
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Session introuvable.")
    return FileResponse(str(log_path), media_type="application/json")


# ─────────────────────────────────────────────────────────────────────────────
# WEBSOCKET — Diffusion temps réel
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    """
    WebSocket : envoie la frame annotée + statistiques au client.

    Format message envoyé :
    {
        "type"   : "frame",
        "image"  : "<base64 JPEG>",
        "stats"  : { counts, fps, elapsed, active_tracks, ... },
        "events" : [{ class, track_id, time, direction }, ...]
    }
    """
    await websocket.accept()
    ws_connections.append(websocket)
    logger.info(f"[WS] Client connecté. Total : {len(ws_connections)}")

    try:
        while True:
            # Attendre 33ms (≈ 30fps WebSocket)
            await asyncio.sleep(0.033)

            # Récupérer la dernière frame
            with last_frame_lock:
                frame_data = last_frame_jpeg

            if frame_data is None:
                # Pas encore de frame → envoyer juste les stats
                payload = {
                    "type"  : "stats_only",
                    "stats" : {
                        "running"       : pipeline_state["running"],
                        "counts"        : pipeline_state["counts"],
                        "total_objects" : pipeline_state["total_objects"],
                        "active_tracks" : pipeline_state["active_tracks"],
                        "fps"           : pipeline_state["fps"],
                        "elapsed_s"     : pipeline_state["elapsed_s"],
                        "frame"         : pipeline_state["frame_number"],
                    }
                }
            else:
                # Encoder en Base64 pour transport JSON
                b64_image = base64.b64encode(frame_data).decode("utf-8")

                payload = {
                    "type"  : "frame",
                    "image" : b64_image,
                    "stats" : {
                        "running"       : pipeline_state["running"],
                        "counts"        : pipeline_state["counts"],
                        "total_objects" : pipeline_state["total_objects"],
                        "active_tracks" : pipeline_state["active_tracks"],
                        "fps"           : pipeline_state["fps"],
                        "elapsed_s"     : pipeline_state["elapsed_s"],
                        "frame"         : pipeline_state["frame_number"],
                    },
                    "events": list(pipeline_state["recent_events"])[:5],
                }

            await websocket.send_json(payload)

    except WebSocketDisconnect:
        ws_connections.remove(websocket)
        logger.info(f"[WS] Client déconnecté. Restants : {len(ws_connections)}")
    except Exception as e:
        logger.error(f"[WS] Erreur : {e}")
        if websocket in ws_connections:
            ws_connections.remove(websocket)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("  TrafficVision API")
    print("  Dashboard : http://localhost:8000")
    print("  API Docs  : http://localhost:8000/docs")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
