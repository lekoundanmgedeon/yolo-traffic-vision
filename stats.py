"""
stats.py
========
Génère des graphiques et statistiques agrégées à partir des logs CSV/JSON.

Usage :
  python stats.py --session outputs/logs/scene_001_20240115_143022
  python stats.py --all  # Analyser toutes les sessions

Graphiques générés :
  1. Flux temporel par classe (ligne)
  2. Répartition totale (camembert/barres)
  3. Heatmap de l'activité horaire
  4. Comparaison multi-scènes
  5. Distribution des vitesses
"""

import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from pathlib import Path
from datetime import datetime


# ── Style global Matplotlib ───────────────────────────────────────────────────
plt.style.use('dark_background')
COLORS = {
    'car'       : '#00d4ff',
    'bus'       : '#ff7849',
    'truck'     : '#ef4444',
    'motorcycle': '#a855f7',
    'bicycle'   : '#22c55e',
    'person'    : '#fbbf24',
}
CLASSES = list(COLORS.keys())


# ─────────────────────────────────────────────────────────────────────────────
def load_csv(csv_path: str) -> pd.DataFrame:
    """Charge et nettoie un fichier CSV de logs."""
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def load_json_summary(json_path: str) -> dict:
    """Charge le fichier JSON résumé d'une session."""
    with open(json_path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
def plot_flux_temporel(df: pd.DataFrame, title: str = "Flux Temporel") -> plt.Figure:
    """
    Graphique 1 : Flux de véhicules par intervalle de temps.
    Montre comment le trafic évolue au cours du temps.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111827')

    x = df['elapsed_s']

    for cls in CLASSES:
        if cls in df.columns:
            ax.fill_between(x, df[cls], alpha=0.15, color=COLORS[cls])
            ax.plot(x, df[cls], label=cls.capitalize(), color=COLORS[cls],
                   linewidth=2, marker='o', markersize=4)

    ax.set_xlabel('Temps écoulé (secondes)', color='#94a3b8', fontsize=11)
    ax.set_ylabel('Objets comptés (par intervalle)', color='#94a3b8', fontsize=11)
    ax.set_title(f'📈 {title}', color='white', fontsize=14, fontweight='bold', pad=15)

    ax.tick_params(colors='#64748b')
    ax.spines['bottom'].set_color('#1e2d4a')
    ax.spines['left'].set_color('#1e2d4a')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(color='#1e2d4a', linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', framealpha=0.3, facecolor='#1a2235')

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_repartition(summary: dict, title: str = "Répartition") -> plt.Figure:
    """
    Graphique 2 : Répartition des objets par classe (barres horizontales).
    """
    counts = summary.get('final_counts', {})
    classes = [c for c in CLASSES if c in counts and counts[c] > 0]
    values  = [counts[c] for c in classes]
    colors  = [COLORS[c] for c in classes]

    if not classes:
        print("[Stats] Aucune donnée pour la répartition.")
        return None

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111827')

    bars = ax.barh(classes, values, color=colors, height=0.6, edgecolor='none')

    # Labels sur les barres
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val}', va='center', ha='left', color='white', fontweight='bold')

    ax.set_xlabel('Nombre d\'objets comptés', color='#94a3b8')
    ax.set_title(f'📊 {title}', color='white', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#e2e8f0')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#1e2d4a')
    ax.spines['bottom'].set_color('#1e2d4a')
    ax.grid(axis='x', color='#1e2d4a', linestyle='--', alpha=0.6)

    # Total en annotation
    total = sum(values)
    ax.text(0.98, 0.02, f'Total : {total}',
            transform=ax.transAxes, ha='right', va='bottom',
            color='#00f5a0', fontsize=14, fontweight='bold')

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_vitesses(json_path: str, title: str = "Distribution des Vitesses") -> plt.Figure:
    """
    Graphique 3 : Distribution des vitesses par classe.
    Extrait les données de vitesse depuis le fichier JSON détaillé.
    """
    with open(json_path) as f:
        data = json.load(f)

    speeds_by_class = {cls: [] for cls in CLASSES}

    for frame in data.get('frames', []):
        for det in frame.get('detections', []):
            cls   = det.get('class_name')
            speed = det.get('speed_kmh', 0)
            if cls in speeds_by_class and speed > 0:
                speeds_by_class[cls].append(speed)

    # Filtrer les classes avec données
    classes_with_data = {c: v for c, v in speeds_by_class.items() if len(v) >= 5}

    if not classes_with_data:
        print("[Stats] Pas de données de vitesse disponibles.")
        return None

    fig, axes = plt.subplots(1, len(classes_with_data), figsize=(14, 5))
    fig.patch.set_facecolor('#0a0e1a')
    if len(classes_with_data) == 1:
        axes = [axes]

    for ax, (cls, speeds) in zip(axes, classes_with_data.items()):
        ax.set_facecolor('#111827')
        ax.hist(speeds, bins=20, color=COLORS[cls], alpha=0.8, edgecolor='none')
        ax.axvline(np.mean(speeds), color='white', linestyle='--', linewidth=1.5,
                  label=f'Moy: {np.mean(speeds):.0f} km/h')
        ax.set_title(cls.capitalize(), color='white', fontweight='bold')
        ax.set_xlabel('Vitesse (km/h)', color='#94a3b8', fontsize=9)
        ax.tick_params(colors='#64748b', labelsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#1e2d4a')
        ax.spines['bottom'].set_color('#1e2d4a')
        ax.legend(fontsize=8, framealpha=0.3)

    fig.suptitle(f'🚀 {title}', color='white', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def plot_multi_scenes(summaries: list[dict]) -> plt.Figure:
    """
    Graphique 4 : Comparaison de plusieurs scènes.
    """
    if len(summaries) < 2:
        print("[Stats] Au moins 2 sessions nécessaires pour la comparaison.")
        return None

    scenes  = [s['session_id'].split('_')[0] for s in summaries]
    x       = np.arange(len(scenes))
    width   = 0.12
    n_cls   = len(CLASSES)

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#0a0e1a')
    ax.set_facecolor('#111827')

    for i, cls in enumerate(CLASSES):
        values = [s.get('final_counts', {}).get(cls, 0) for s in summaries]
        offset = (i - n_cls / 2) * width
        ax.bar(x + offset, values, width, label=cls.capitalize(),
               color=COLORS[cls], alpha=0.85, edgecolor='none')

    ax.set_xticks(x)
    ax.set_xticklabels(scenes, color='#e2e8f0', fontsize=10)
    ax.set_ylabel('Objets comptés', color='#94a3b8')
    ax.set_title('🗺️ Comparaison Multi-Scènes', color='white', fontsize=14,
                fontweight='bold', pad=15)
    ax.tick_params(colors='#64748b')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color='#1e2d4a', linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', framealpha=0.3, facecolor='#1a2235')

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
def generate_report(session_path: str, output_dir: str = "outputs/stats"):
    """
    Génère un rapport complet (tous les graphiques) pour une session.
    """
    base_path = Path(session_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Chercher les fichiers de logs
    csv_files  = list(base_path.parent.glob("*.csv")) if base_path.is_dir() else [base_path.with_suffix('.csv')]
    json_files = list(base_path.parent.glob("*_summary.json")) if base_path.is_dir() else [base_path.with_suffix('_summary.json')]

    session_name = base_path.stem

    print(f"\n📊 Génération du rapport : {session_name}")
    print(f"{'─'*50}")

    saved = []

    # 1. Flux temporel
    csv_path = base_path.parent / f"{session_name}.csv"
    if csv_path.exists():
        df = load_csv(str(csv_path))
        fig = plot_flux_temporel(df, f"Flux Temporel — {session_name}")
        path = output_path / f"{session_name}_flux.png"
        fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0e1a')
        plt.close(fig)
        saved.append(str(path))
        print(f"  ✓ Flux temporel → {path.name}")

    # 2. Répartition
    summary_path = base_path.parent / f"{session_name}_summary.json"
    if summary_path.exists():
        summary = load_json_summary(str(summary_path))
        fig = plot_repartition(summary, f"Répartition — {session_name}")
        if fig:
            path = output_path / f"{session_name}_repartition.png"
            fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0e1a')
            plt.close(fig)
            saved.append(str(path))
            print(f"  ✓ Répartition → {path.name}")

    # 3. Vitesses
    json_path = base_path.parent / f"{session_name}.json"
    if json_path.exists():
        fig = plot_vitesses(str(json_path), f"Vitesses — {session_name}")
        if fig:
            path = output_path / f"{session_name}_vitesses.png"
            fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0e1a')
            plt.close(fig)
            saved.append(str(path))
            print(f"  ✓ Vitesses → {path.name}")

    print(f"\n✅ Rapport généré : {len(saved)} graphiques")
    print(f"   Dossier : {output_path}")
    return saved


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Génération de statistiques TrafficVision")
    parser.add_argument("--session", type=str, help="Chemin vers la session (sans extension)")
    parser.add_argument("--all",     action="store_true", help="Analyser toutes les sessions")
    parser.add_argument("--output",  type=str, default="outputs/stats")
    args = parser.parse_args()

    if args.all:
        logs_dir = Path("outputs/logs")
        summaries = []
        for f in sorted(logs_dir.glob("*_summary.json"))[-5:]:
            summaries.append(load_json_summary(str(f)))

        if len(summaries) >= 2:
            fig = plot_multi_scenes(summaries)
            if fig:
                path = Path(args.output) / "multi_scenes_comparison.png"
                Path(args.output).mkdir(parents=True, exist_ok=True)
                fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='#0a0e1a')
                print(f"✓ Comparaison multi-scènes → {path}")
        else:
            print("⚠️  Pas assez de sessions pour la comparaison (minimum 2).")

    elif args.session:
        generate_report(args.session, args.output)
    else:
        print("Usage : python stats.py --session outputs/logs/ma_session")
        print("        python stats.py --all")
