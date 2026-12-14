"""
Step 8: Visualization
------------------------
Plots the overall emotional arc with turning points marked, the
multi-emotion breakdown, per-character arcs, and the best archetype match.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_overall_arc(curve, smoothed, peaks, valleys, title="Emotional Arc", save_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(curve))
    ax.plot(x, curve, color="lightgray", linewidth=1, label="Raw valence")
    ax.plot(x, smoothed, color="#4CC9F0", linewidth=2.5, label="Smoothed arc")
    ax.scatter(peaks, smoothed[peaks], color="#FFD166", s=70, zorder=5, label="Peak (high point)")
    ax.scatter(valleys, smoothed[valleys], color="#EF476F", s=70, zorder=5, label="Valley (low point)")
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Narrative time (chunk index)")
    ax.set_ylabel("Emotional valence")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_emotion_breakdown(emotion_matrix, emotions, title="Multi-Emotion Breakdown", save_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(emotion_matrix))
    for i, emo in enumerate(emotions):
        if emo == "neutral":
            continue
        ax.plot(x, emotion_matrix[:, i], label=emo, linewidth=1.8)
    ax.set_xlabel("Narrative time (chunk index)")
    ax.set_ylabel("Emotion score")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_character_arcs(arcs: dict, title="Character Emotional Arcs", save_path=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, arc in arcs.items():
        ax.plot(np.arange(len(arc)), arc, linewidth=2, label=name)
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Narrative time (chunk index)")
    ax.set_ylabel("Emotional valence")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_archetype_match(curve, best_name, archetype_curve, title=None, save_path=None):
    x_curve = np.linspace(0, 1, len(curve))
    x_arch = np.linspace(0, 1, len(archetype_curve))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_curve, (curve - curve.mean()) / (curve.std() + 1e-9), color="#4CC9F0", linewidth=2.5, label="Story arc")
    ax.plot(x_arch, archetype_curve, color="#FFD166", linewidth=2, linestyle="--", label=f"Archetype: {best_name}")
    ax.set_xlabel("Normalized narrative position")
    ax.set_ylabel("Normalized valence")
    ax.set_title(title or f"Best Archetype Match — {best_name}")
    ax.legend(loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
