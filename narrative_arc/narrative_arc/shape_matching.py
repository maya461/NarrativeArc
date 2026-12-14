"""
Step 6 & 7: Narrative Shape Matching & Story Comparison
-----------------------------------------------------------
Implements Dynamic Time Warping (DTW) from scratch (numpy only — no
external DTW dependency) and uses it to:
  (a) match a story's valence curve against Vonnegut/Reagan-style
      reference archetype shapes, and
  (b) directly compare any two stories' curves to each other.

DTW compares two sequences that may differ in length / be stretched or
compressed in time, finding the best alignment between them — this is
what lets us compare a 40-chunk novella against a 200-chunk novel.
"""

import numpy as np


def normalize(curve: np.ndarray) -> np.ndarray:
    """Z-score normalize so curves of different scales/lengths compare fairly."""
    std = curve.std()
    if std < 1e-9:
        return curve - curve.mean()
    return (curve - curve.mean()) / std


def dtw_distance(a: np.ndarray, b: np.ndarray):
    """
    Classic DTW with Euclidean local cost, O(n*m) dynamic program.
    Returns (distance, warping_path) where warping_path is a list of
    (i, j) index pairs aligning a[i] with b[j].
    """
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(a[i - 1] - b[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    # backtrack to recover the alignment path
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            step = min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
            if step == cost[i - 1, j - 1]:
                i, j = i - 1, j - 1
            elif step == cost[i - 1, j]:
                i -= 1
            else:
                j -= 1
    path.reverse()

    return cost[n, m] / (n + m), path  # normalize by path length so long/short curves are comparable


# ---------------------------------------------------------------------
# Reference archetype shapes (Vonnegut / Reagan et al. 2016), defined as
# simple control-point curves then resampled to a fixed resolution.
# ---------------------------------------------------------------------
_ARCHETYPE_CONTROL_POINTS = {
    "Rags to Riches":        [0.0, 0.3, 0.6, 1.0],
    "Tragedy (Riches to Rags)": [1.0, 0.6, 0.3, 0.0],
    "Man in a Hole":         [0.5, -0.2, 0.2, 0.9],
    "Icarus":                [0.0, 0.8, 0.9, -0.5],
    "Cinderella":            [-0.3, 0.6, -0.4, 1.0],
    "Oedipus":               [0.4, -0.6, 0.3, -0.8],
}


def get_archetype_curves(resolution: int = 50) -> dict:
    """Resample each archetype's control points to `resolution` points via linear interpolation."""
    curves = {}
    for name, points in _ARCHETYPE_CONTROL_POINTS.items():
        x_ctrl = np.linspace(0, 1, len(points))
        x_full = np.linspace(0, 1, resolution)
        curves[name] = normalize(np.interp(x_full, x_ctrl, points))
    return curves


def match_archetype(curve: np.ndarray, resolution: int = 50):
    """
    Compare a story's (normalized) curve against every reference archetype
    via DTW. Returns the best-matching archetype name, its distance, and
    a full ranked list of (name, distance) for all archetypes.
    """
    x_full = np.linspace(0, 1, resolution)
    x_curve = np.linspace(0, 1, len(curve))
    resampled = np.interp(x_full, x_curve, curve)
    resampled = normalize(resampled)

    archetypes = get_archetype_curves(resolution)
    distances = {name: dtw_distance(resampled, ref)[0] for name, ref in archetypes.items()}
    ranked = sorted(distances.items(), key=lambda kv: kv[1])
    best_name, best_dist = ranked[0]
    return best_name, best_dist, ranked


def compare_stories(curve_a: np.ndarray, curve_b: np.ndarray, resolution: int = 50):
    """Direct DTW comparison between two arbitrary stories' curves (not against fixed archetypes)."""
    x_full = np.linspace(0, 1, resolution)
    a_r = normalize(np.interp(x_full, np.linspace(0, 1, len(curve_a)), curve_a))
    b_r = normalize(np.interp(x_full, np.linspace(0, 1, len(curve_b)), curve_b))
    distance, path = dtw_distance(a_r, b_r)
    return distance, path
