"""Kvalitetsmetrikker: PSNR og Bjøntegaard Delta Rate (BD-Rate) / BD-PSNR."""

import math
from typing import Sequence
import numpy as np


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    mse = float(np.mean((img_a.astype(np.float64) - img_b.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 99.9
    return 10.0 * math.log10((255.0 ** 2) / mse)


def bjontegaard_delta_rate(
    r1: Sequence[float],
    p1: Sequence[float],
    r2: Sequence[float],
    p2: Sequence[float],
) -> float:
    """
    Beregner Bjøntegaard Delta Rate (BD-Rate i %) mellom referansekurve (r1, p1)
    og testkurve (r2, p2) ved lik PSNR.
    Negativ verdi = testkurven bruker MINDRE bitrate enn referansen (bedre!).
    """
    r1a = np.asarray(r1, dtype=np.float64)
    p1a = np.asarray(p1, dtype=np.float64)
    r2a = np.asarray(r2, dtype=np.float64)
    p2a = np.asarray(p2, dtype=np.float64)

    # Sorter etter stigende PSNR
    idx1 = np.argsort(p1a)
    idx2 = np.argsort(p2a)
    p1s, l1s = p1a[idx1], np.log10(np.maximum(r1a[idx1], 1e-9))
    p2s, l2s = p2a[idx2], np.log10(np.maximum(r2a[idx2], 1e-9))

    p_min = max(float(p1s[0]), float(p2s[0]))
    p_max = min(float(p1s[-1]), float(p2s[-1]))
    if p_max - p_min < 0.25:
        # Fallback: sammenlign gjennomsnittlig bitrate hvis overlapp mangler
        return (float(np.mean(r2a)) / max(float(np.mean(r1a)), 1e-9) - 1.0) * 100.0

    deg = min(3, len(p1s) - 1, len(p2s) - 1)
    c1 = np.polyfit(p1s, l1s, deg)
    c2 = np.polyfit(p2s, l2s, deg)

    i1 = np.polyint(c1)
    i2 = np.polyint(c2)
    int1 = float(np.polyval(i1, p_max) - np.polyval(i1, p_min))
    int2 = float(np.polyval(i2, p_max) - np.polyval(i2, p_min))
    avg_diff = (int2 - int1) / (p_max - p_min)
    return (10.0 ** avg_diff - 1.0) * 100.0


def bjontegaard_delta_psnr(
    r1: Sequence[float],
    p1: Sequence[float],
    r2: Sequence[float],
    p2: Sequence[float],
) -> float:
    """
    Beregner Bjøntegaard Delta PSNR (BD-PSNR i dB) ved lik bitrate.
    Positiv verdi = testkurven har HØYERE kvalitet ved samme BPP (bedre!).
    """
    r1a = np.asarray(r1, dtype=np.float64)
    p1a = np.asarray(p1, dtype=np.float64)
    r2a = np.asarray(r2, dtype=np.float64)
    p2a = np.asarray(p2, dtype=np.float64)

    l1 = np.log10(np.maximum(r1a, 1e-9))
    l2 = np.log10(np.maximum(r2a, 1e-9))
    idx1 = np.argsort(l1)
    idx2 = np.argsort(l2)
    l1s, p1s = l1[idx1], p1a[idx1]
    l2s, p2s = l2[idx2], p2a[idx2]

    l_min = max(float(l1s[0]), float(l2s[0]))
    l_max = min(float(l1s[-1]), float(l2s[-1]))
    if l_max - l_min < 1e-4:
        return float(np.mean(p2a) - np.mean(p1a))

    deg = min(3, len(l1s) - 1, len(l2s) - 1)
    c1 = np.polyfit(l1s, p1s, deg)
    c2 = np.polyfit(l2s, p2s, deg)

    i1 = np.polyint(c1)
    i2 = np.polyint(c2)
    int1 = float(np.polyval(i1, l_max) - np.polyval(i1, l_min))
    int2 = float(np.polyval(i2, l_max) - np.polyval(i2, l_min))
    return (int2 - int1) / (l_max - l_min)
