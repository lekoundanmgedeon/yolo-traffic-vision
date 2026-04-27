"""
setup.py
========
Script d'installation automatique de TrafficVision.

Usage :
    python setup.py install         ← Installation complète
    python setup.py install --gpu   ← Avec support CUDA
    python setup.py check           ← Vérifier l'installation
    python setup.py download-sample ← Télécharger une vidéo de test
"""

import subprocess
import sys
import os
import platform
import argparse
from pathlib import Path


# ── Couleurs terminal ──────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):    print(f"  {GREEN}✓{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}⚠{RESET}  {msg}")
def err(msg):   print(f"  {RED}✗{RESET} {msg}")
def info(msg):  print(f"  {BLUE}→{RESET} {msg}")
def title(msg): print(f"\n{BOLD}{msg}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
def check_python():
    """Vérifie la version Python."""
    title("1. Vérification de Python")
    version = sys.version_info
    if version >= (3, 9):
        ok(f"Python {version.major}.{version.minor}.{version.micro} ✓")
        return True
    else:
        err(f"Python {version.major}.{version.minor} détecté — Python 3.9+ requis")
        return False


def check_gpu():
    """Détecte la présence d'un GPU CUDA ou Apple Silicon."""
    title("2. Détection GPU")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024**3)
            ok(f"GPU CUDA détecté : {gpu_name} ({vram} GB VRAM)")
            return "cuda"
        elif torch.backends.mps.is_available():
            ok("Apple Silicon (MPS) détecté")
            return "mps"
        else:
            warn("Aucun GPU détecté — mode CPU (plus lent)")
            return "cpu"
    except ImportError:
        warn("PyTorch pas encore installé — sera détecté après installation")
        return "unknown"


def install_dependencies(with_gpu: bool = False):
    """Installe les dépendances Python."""
    title("3. Installation des dépendances")

    pip = [sys.executable, "-m", "pip", "install", "--upgrade"]

    # PyTorch selon le device
    if with_gpu:
        info("Installation de PyTorch avec CUDA 11.8...")
        subprocess.run(
            pip + ["torch", "torchvision",
                   "--index-url", "https://download.pytorch.org/whl/cu118"],
            check=True
        )
        ok("PyTorch CUDA installé")
    else:
        info("Installation de PyTorch CPU...")
        subprocess.run(pip + ["torch", "torchvision"], check=True)
        ok("PyTorch CPU installé")

    # Dépendances principales
    info("Installation des dépendances TrafficVision...")
    requirements = Path(__file__).parent / "requirements.txt"

    # Filtrer les lignes de commentaires GPU
    deps = []
    with open(requirements) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("torch"):
                deps.append(line.split("#")[0].strip())

    deps = [d for d in deps if d]
    subprocess.run(pip + deps, check=True)
    ok("Toutes les dépendances installées")


def create_directories():
    """Crée la structure de dossiers nécessaire."""
    title("4. Création de la structure de dossiers")

    dirs = [
        "data/videos",
        "outputs/logs",
        "outputs/videos",
        "outputs/screenshots",
        "outputs/stats",
        "runs/finetune",
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        ok(f"Dossier créé : {d}/")


def download_yolo_model(model: str = "yolo11m.pt"):
    """Pré-télécharge le modèle YOLO."""
    title(f"5. Téléchargement du modèle {model}")
    if Path(model).exists():
        ok(f"Modèle déjà présent : {model}")
        return

    try:
        info(f"Téléchargement de {model} depuis Ultralytics...")
        from ultralytics import YOLO
        YOLO(model)  # Télécharge automatiquement dans ~/.ultralytics
        ok(f"Modèle téléchargé : {model}")
    except Exception as e:
        warn(f"Téléchargement échoué : {e}")
        warn(f"Il sera téléchargé automatiquement au premier lancement.")


def download_sample_video():
    """Télécharge une vidéo de test de trafic."""
    title("Téléchargement d'une vidéo de test")
    sample_path = Path("data/videos/sample_traffic.mp4")

    if sample_path.exists():
        ok(f"Vidéo de test déjà présente : {sample_path}")
        return

    # URL d'une vidéo libre de droits (NASA/Pexels/etc.)
    sample_url = "https://www.pexels.com/download/video/traffic-city-street-cars-855792/"
    info("Note : téléchargez manuellement une vidéo de trafic :")
    info("  → https://www.pexels.com/search/videos/traffic/")
    info(f"  → Placer dans : {sample_path}")

    # Créer une vidéo de test synthétique si OpenCV est disponible
    try:
        import cv2
        import numpy as np

        info("Génération d'une vidéo de test synthétique (30s)...")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w, h, fps = 1280, 720, 30
        out = cv2.VideoWriter(str(sample_path), fourcc, fps, (w, h))

        for frame_i in range(fps * 10):  # 10 secondes
            frame = np.ones((h, w, 3), dtype=np.uint8) * 50  # Fond gris foncé

            # Route simulée
            cv2.rectangle(frame, (0, h//3), (w, 2*h//3), (80, 80, 80), -1)
            cv2.line(frame, (0, h//2), (w, h//2), (200, 200, 0), 3)

            # Quelques rectangles simulant des voitures
            for i in range(3):
                x = (frame_i * (4 + i) + i * 300) % w
                y = h//3 + 30 + i * 60
                cv2.rectangle(frame, (x, y), (x+80, y+40), (0, 200, 255), -1)

            out.write(frame)

        out.release()
        ok(f"Vidéo de test créée : {sample_path} (10s synthétique)")

    except ImportError:
        warn("OpenCV non disponible pour la vidéo de test — installez d'abord les dépendances.")


def check_installation():
    """Vérifie que tout est bien installé."""
    title("Vérification de l'installation")

    all_ok = True
    modules = {
        "ultralytics"  : "YOLOv11",
        "cv2"          : "OpenCV",
        "torch"        : "PyTorch",
        "fastapi"      : "FastAPI",
        "uvicorn"      : "Uvicorn",
        "numpy"        : "NumPy",
        "pandas"       : "Pandas",
        "matplotlib"   : "Matplotlib",
        "loguru"       : "Loguru",
    }

    for module, name in modules.items():
        try:
            m = __import__(module)
            version = getattr(m, "__version__", "?")
            ok(f"{name:<15} {version}")
        except ImportError:
            err(f"{name:<15} NON INSTALLÉ")
            all_ok = False

    # Vérifier PyTorch + GPU
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"CUDA disponible : {torch.cuda.get_device_name(0)}")
        elif torch.backends.mps.is_available():
            ok("Apple Silicon MPS disponible")
        else:
            warn("Mode CPU uniquement")
    except:
        pass

    if all_ok:
        print(f"\n{GREEN}{BOLD}✅ Installation complète ! Tout est prêt.{RESET}")
        print_usage()
    else:
        print(f"\n{RED}❌ Certains modules sont manquants. Relancez : python setup.py install{RESET}")


def print_usage():
    """Affiche les commandes de démarrage."""
    print(f"""
{BOLD}{'='*55}
  COMMANDES DE DÉMARRAGE
{'='*55}{RESET}

{BOLD}Mode Terminal :{RESET}
  python pipeline.py --video data/videos/sample_traffic.mp4

{BOLD}Mode Dashboard Web :{RESET}
  python run_dashboard.py
  → Ouvrir {BLUE}http://localhost:8000{RESET}

{BOLD}Fine-tuning (optionnel) :{RESET}
  python finetune.py --data configs/traffic_dataset.yaml

{BOLD}Statistiques :{RESET}
  python stats.py --all
{'='*55}
""")


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Setup TrafficVision")
    parser.add_argument("action", nargs="?", default="install",
                        choices=["install", "check", "download-sample"],
                        help="Action à effectuer")
    parser.add_argument("--gpu", action="store_true",
                        help="Installer avec support GPU CUDA")
    parser.add_argument("--model", type=str, default="yolo11m.pt",
                        help="Modèle YOLO à télécharger")
    args = parser.parse_args()

    print(f"""
{BOLD}{'='*55}
   🚦 TrafficVision — Setup
   Détection & Comptage de Trafic en Temps Réel
{'='*55}{RESET}
""")

    if args.action == "check":
        check_installation()

    elif args.action == "download-sample":
        download_sample_video()

    elif args.action == "install":
        ok_python = check_python()
        if not ok_python:
            sys.exit(1)

        device = check_gpu()

        use_gpu = args.gpu or (device == "cuda")
        if use_gpu and device != "cuda":
            warn("--gpu spécifié mais pas de GPU CUDA détecté. Installation CPU.")
            use_gpu = False

        try:
            install_dependencies(with_gpu=use_gpu)
            create_directories()
            download_yolo_model(args.model)
            download_sample_video()
            check_installation()
        except subprocess.CalledProcessError as e:
            err(f"Erreur lors de l'installation : {e}")
            sys.exit(1)
        except KeyboardInterrupt:
            warn("Installation interrompue.")
            sys.exit(1)


if __name__ == "__main__":
    main()
