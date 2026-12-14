"""
Step 5: Turning-Point Detection
----------------------------------
Smooths the raw valence curve (Savitzky-Golay filter) then finds the
story's key emotional beats as peaks and valleys (scipy.signal.find_peaks,
using prominence so only genuinely significant shifts are flagged).
"""

import numpy as np
from scipy.signal import savgol_filter, find_peaks


def smooth_curve(curve: np.ndarray, window: int = None, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing. Window must be odd and <= len(curve)."""
    n = len(curve)
    if n < 5:
        return curve.copy()
    if window is None:
        window = max(5, (n // 10) | 1)  # ~10% of the series, forced odd
    window = min(window, n if n % 2 == 1 else n - 1)
    window = max(window, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
    if window >= n:
        window = n - 1 if (n - 1) % 2 == 1 else n - 2
    if window <= polyorder:
        return curve.copy()  # too short to smooth meaningfully
    return savgol_filter(curve, window_length=window, polyorder=polyorder)


def detect_turning_points(curve: np.ndarray, prominence: float = None):
    """
    Find peaks (local emotional highs) and valleys (local lows) in a
    smoothed curve. `prominence` controls how big a swing must be to
    count as a real turning point, filtering out small wiggles.
    Returns two arrays of chunk-indices: (peak_indices, valley_indices).
    """
    if prominence is None:
        prominence = 0.15 * (np.max(curve) - np.min(curve) + 1e-9)
    peaks, _ = find_peaks(curve, prominence=prominence)
    valleys, _ = find_peaks(-curve, prominence=prominence)
    return peaks, valleys


def describe_turning_points(curve: np.ndarray, peaks, valleys):
    """Human-readable summary of each turning point's position and strength."""
    n = len(curve)
    events = []
    for idx in peaks:
        events.append({"type": "peak", "index": int(idx), "position_pct": round(100 * idx / n, 1), "value": float(curve[idx])})
    for idx in valleys:
        events.append({"type": "valley", "index": int(idx), "position_pct": round(100 * idx / n, 1), "value": float(curve[idx])})
    events.sort(key=lambda e: e["index"])
    return events
