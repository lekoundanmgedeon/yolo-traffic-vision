"""
run_dashboard.py
================
Lance le serveur FastAPI et ouvre automatiquement le navigateur.

Usage :
    python run_dashboard.py
    python run_dashboard.py --port 8080
    python run_dashboard.py --no-browser   ← Ne pas ouvrir le navigateur
"""

import argparse
import os
import sys
import time
import threading
import webbrowser
import subprocess
from pathlib import Path


def open_browser(url: str, delay: float = 2.0):
    """Ouvre le navigateur après un court délai (pour laisser le serveur démarrer)."""
    time.sleep(delay)
    print(f"\n  🌐 Ouverture du navigateur → {url}")
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description="Lance le dashboard TrafficVision")
    parser.add_argument("--host",       type=str, default="0.0.0.0",
                        help="Adresse d'écoute (défaut: 0.0.0.0)")
    parser.add_argument("--port",       type=int, default=8000,
                        help="Port (défaut: 8000)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Ne pas ouvrir le navigateur automatiquement")
    parser.add_argument("--reload",     action="store_true",
                        help="Mode développement avec rechargement auto")
    args = parser.parse_args()

    url = f"http://localhost:{args.port}"

    print("""
╔══════════════════════════════════════════════════════╗
║         🚦 TrafficVision — Dashboard Web             ║
╠══════════════════════════════════════════════════════╣
║                                                      ║
║  Démarrage du serveur FastAPI...                     ║
║                                                      ║
║  Le dashboard s'ouvrira automatiquement dans         ║
║  votre navigateur dans quelques secondes.            ║
║                                                      ║
║  Pour arrêter : Ctrl+C                               ║
╚══════════════════════════════════════════════════════╝
""")

    # Ouvrir le navigateur en arrière-plan
    if not args.no_browser:
        t = threading.Thread(target=open_browser, args=(url,), daemon=True)
        t.start()

    print(f"  → Dashboard : {url}")
    print(f"  → API Docs  : {url}/docs")
    print(f"  → Logs      : outputs/logs/\n")

    # Lancer uvicorn
    cmd = [
        sys.executable, "-m", "uvicorn",
        "api:app",
        "--host", args.host,
        "--port", str(args.port),
        "--log-level", "warning",   # Réduire le bruit des logs
    ]
    if args.reload:
        cmd.append("--reload")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n  👋 Serveur arrêté. À bientôt !\n")
    except FileNotFoundError:
        print("\n  ❌ uvicorn non trouvé. Lancez d'abord : python setup.py install")
        sys.exit(1)


if __name__ == "__main__":
    main()
