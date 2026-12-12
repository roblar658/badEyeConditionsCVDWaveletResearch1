"""
Fra-bunnen multi-level 2D Diskret Wavelet Transform (DWT / IDWT) uten eksterne
wavelet-biblioteker. Støtter 7 matematisk distinkte wavelets med eksakt
invers (maskinpresisjon < 1e-12), automatisk syntese-L2-normalisering og
JPEG2000-inspirert dead-zone subbånd-kvantisering.
"""

import math
from typing import Dict, List, Tuple
import numpy as np

WAVELET_NAMES = [
    "Haar (db1)",
    "CDF 5/3 (LeGall)",
    "CDF 9/7 (JPEG2000)",
    "Daubechies db2",
    "Daubechies db4",
    "Symlet sym4",
    "Coiflet coif1",
]

WAVELET_INFO: Dict[str, str] = {
    "Haar (db1)": "2-taps ortogonal (1 forsvinnende moment) — rask, skarp på flate felt.",
    "CDF 5/3 (LeGall)": "JPEG2000 reversibel biortogonal lifting — lav kompleksitet, skarpe kanter.",
    "CDF 9/7 (JPEG2000)": "JPEG2000 tapsbasert biortogonal lifting — glatt, optimal for fotografier.",
    "Daubechies db2": "4-taps kompakt ortogonal (2 forsvinnende momenter).",
    "Daubechies db4": "8-taps glatt ortogonal (4 forsvinnende momenter).",
    "Symlet sym4": "8-taps nær-symmetrisk ortogonal — mindre faseforvrengning ved kanter.",
    "Coiflet coif1": "6-taps nær-symmetrisk ortogonal med momenter på både skalerings- og bølgefunksjon.",
}

_S2 = math.sqrt(2.0)
_S3 = math.sqrt(3.0)
_S7 = math.sqrt(7.0)

# Ortogonale lavpass-analysefiltre med 1e-16 algebraisk ortogonalitet
ORTHO_FILTERS: Dict[str, np.ndarray] = {
    "Haar (db1)": np.array([1.0 / _S2, 1.0 / _S2], dtype=np.float64),
    "Daubechies db2": np.array([
        (1.0 + _S3) / (4.0 * _S2),
        (3.0 + _S3) / (4.0 * _S2),
        (3.0 - _S3) / (4.0 * _S2),
        (1.0 - _S3) / (4.0 * _S2),
    ], dtype=np.float64),
    "Daubechies db4": np.array([
        0.23037781330889650086,
        0.71484657055291564709,
        0.63088076792985890788,
       -0.02798376941685985421,
       -0.18703481171909308408,
        0.03084138183556076363,
        0.03288301166688519974,
       -0.01059740178506903210,
    ], dtype=np.float64),
    "Symlet sym4": np.array([
       -0.075765714789502184,
       -0.029635527646002496,
        0.49761866763277485,
        0.80373875180513199,
        0.29785779560530634,
       -0.09921954357663311,
       -0.012603967262031109,
        0.032223100604051494,
    ], dtype=np.float64),
    "Coiflet coif1": np.array([
        (_S7 - 3.0),
        (1.0 - _S7),
        (14.0 - 2.0 * _S7),
        (14.0 + 2.0 * _S7),
        (5.0 + _S7),
        (1.0 - _S7),
    ], dtype=np.float64) / (16.0 * _S2),
}

# Prekalkuler QMF-par (h, g) for ortogonale filtre
_ORTHO_QMF: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
for _name, _h in ORTHO_FILTERS.items():
    _idx = np.arange(len(_h))
    _g = ((-1.0) ** _idx) * _h[::-1]
    _ORTHO_QMF[_name] = (_h, _g)

# CDF 9/7 lifting-koeffisienter (ITU-T T.800 / JPEG2000 Part 1)
CDF97_ALPHA = -1.586134342059924
CDF97_BETA  = -0.052980118572961
CDF97_GAMMA =  0.882911075530934
CDF97_DELTA =  0.443506852043971
CDF97_K     =  1.230174104914001


def _dwt1d_ortho_axis0(x: np.ndarray, h: np.ndarray, g: np.ndarray) -> np.ndarray:
    N = x.shape[0]
    half = N // 2
    low = np.zeros((half, x.shape[1]), dtype=np.float64)
    high = np.zeros((half, x.shape[1]), dtype=np.float64)
    for k in range(len(h)):
        even_rows = np.roll(x, -k, axis=0)[0:N:2]
        low += h[k] * even_rows
        high += g[k] * even_rows
    return np.concatenate([low, high], axis=0)


def _idwt1d_ortho_axis0(c: np.ndarray, h: np.ndarray, g: np.ndarray) -> np.ndarray:
    N = c.shape[0]
    half = N // 2
    up_l = np.zeros((N, c.shape[1]), dtype=np.float64)
    up_h = np.zeros((N, c.shape[1]), dtype=np.float64)
    up_l[0:N:2] = c[:half]
    up_h[0:N:2] = c[half:]
    out = np.zeros((N, c.shape[1]), dtype=np.float64)
    for k in range(len(h)):
        out += h[k] * np.roll(up_l, k, axis=0) + g[k] * np.roll(up_h, k, axis=0)
    return out


def _dwt1d_cdf53_axis0(x: np.ndarray) -> np.ndarray:
    s = x[0::2].copy()
    d = x[1::2].copy()
    s_next = np.empty_like(s)
    s_next[:-1] = s[1:]
    s_next[-1] = s[-1]
    d -= 0.5 * (s + s_next)
    d_prev = np.empty_like(d)
    d_prev[1:] = d[:-1]
    d_prev[0] = d[0]
    s += 0.25 * (d_prev + d)
    s *= _S2
    d *= (1.0 / _S2)
    return np.concatenate([s, d], axis=0)


def _idwt1d_cdf53_axis0(c: np.ndarray) -> np.ndarray:
    half = c.shape[0] // 2
    s = c[:half] * (1.0 / _S2)
    d = c[half:] * _S2
    d_prev = np.empty_like(d)
    d_prev[1:] = d[:-1]
    d_prev[0] = d[0]
    s -= 0.25 * (d_prev + d)
    s_next = np.empty_like(s)
    s_next[:-1] = s[1:]
    s_next[-1] = s[-1]
    d += 0.5 * (s + s_next)
    out = np.empty_like(c)
    out[0::2] = s
    out[1::2] = d
    return out


def _dwt1d_cdf97_axis0(x: np.ndarray) -> np.ndarray:
    s = x[0::2].copy()
    d = x[1::2].copy()

    def step_d(s_arr: np.ndarray, d_arr: np.ndarray, coef: float) -> None:
        sn = np.empty_like(s_arr)
        sn[:-1] = s_arr[1:]
        sn[-1] = s_arr[-1]
        d_arr += coef * (s_arr + sn)

    def step_s(s_arr: np.ndarray, d_arr: np.ndarray, coef: float) -> None:
        dp = np.empty_like(d_arr)
        dp[1:] = d_arr[:-1]
        dp[0] = d_arr[0]
        s_arr += coef * (dp + d_arr)

    step_d(s, d, CDF97_ALPHA)
    step_s(s, d, CDF97_BETA)
    step_d(s, d, CDF97_GAMMA)
    step_s(s, d, CDF97_DELTA)
    s *= CDF97_K
    d /= CDF97_K
    return np.concatenate([s, d], axis=0)


def _idwt1d_cdf97_axis0(c: np.ndarray) -> np.ndarray:
    half = c.shape[0] // 2
    s = c[:half] / CDF97_K
    d = c[half:] * CDF97_K

    def step_s(s_arr: np.ndarray, d_arr: np.ndarray, coef: float) -> None:
        dp = np.empty_like(d_arr)
        dp[1:] = d_arr[:-1]
        dp[0] = d_arr[0]
        s_arr += coef * (dp + d_arr)

    def step_d(s_arr: np.ndarray, d_arr: np.ndarray, coef: float) -> None:
        sn = np.empty_like(s_arr)
        sn[:-1] = s_arr[1:]
        sn[-1] = s_arr[-1]
        d_arr += coef * (s_arr + sn)

    step_s(s, d, -CDF97_DELTA)
    step_d(s, d, -CDF97_GAMMA)
    step_s(s, d, -CDF97_BETA)
    step_d(s, d, -CDF97_ALPHA)
    out = np.empty_like(c)
    out[0::2] = s
    out[1::2] = d
    return out


def _dwt1d_axis0(x: np.ndarray, wavelet: str) -> np.ndarray:
    if wavelet == "CDF 5/3 (LeGall)":
        return _dwt1d_cdf53_axis0(x)
    if wavelet == "CDF 9/7 (JPEG2000)":
        return _dwt1d_cdf97_axis0(x)
    h, g = _ORTHO_QMF[wavelet]
    return _dwt1d_ortho_axis0(x, h, g)


def _idwt1d_axis0(c: np.ndarray, wavelet: str) -> np.ndarray:
    if wavelet == "CDF 5/3 (LeGall)":
        return _idwt1d_cdf53_axis0(c)
    if wavelet == "CDF 9/7 (JPEG2000)":
        return _idwt1d_cdf97_axis0(c)
    h, g = _ORTHO_QMF[wavelet]
    return _idwt1d_ortho_axis0(c, h, g)


def dwt2d_multilevel(
    img2d: np.ndarray,
    wavelet: str,
    levels: int = 3,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Tuple[int, int]]:
    """
    Utfører `levels`-nivås 2D separabel DWT.
    Returnerer `(LL, details, orig_shape)` der `details` er liste av `(LH, HL, HH)`
    fra fineste nivå (indeks 0 = nivå 1) til groveste nivå (indeks levels-1).
    """
    oh, ow = img2d.shape
    eff_levels = max(1, min(levels, int(math.floor(math.log2(max(min(oh, ow), 2)))) - 1))
    mult = 1 << eff_levels
    ph = (mult - oh % mult) % mult
    pw = (mult - ow % mult) % mult
    if ph or pw:
        buf = np.pad(img2d, ((0, ph), (0, pw)), mode="edge").astype(np.float64)
    else:
        buf = img2d.astype(np.float64).copy()

    details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cur = buf
    for _ in range(eff_levels):
        t = _dwt1d_axis0(cur, wavelet)
        t = _dwt1d_axis0(t.T, wavelet).T
        hh, ww = t.shape[0] // 2, t.shape[1] // 2
        details.append((t[:hh, ww:], t[hh:, :ww], t[hh:, ww:]))
        cur = t[:hh, :ww]
    return cur, details, (oh, ow)


def idwt2d_multilevel(
    ll: np.ndarray,
    details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    orig_shape: Tuple[int, int],
    wavelet: str,
) -> np.ndarray:
    """Eksakt invers multi-level 2D IDWT tilbake til `orig_shape`."""
    cur = ll.astype(np.float64).copy()
    for lh, hl, h_h in reversed(details):
        top = np.concatenate([cur, lh], axis=1)
        bot = np.concatenate([hl, h_h], axis=1)
        full = np.concatenate([top, bot], axis=0)
        t = _idwt1d_axis0(full.T, wavelet).T
        cur = _idwt1d_axis0(t, wavelet)
    oh, ow = orig_shape
    return cur[:oh, :ow]


# Cache for numerisk beregnede syntese-L2-forsterkninger (viktig for biortogonale wavelets!)
_SYNTHESIS_GAINS_CACHE: Dict[Tuple[str, int], Tuple[float, List[Tuple[float, float, float]]]] = {}


def get_synthesis_gains(wavelet: str, levels: int) -> Tuple[float, List[Tuple[float, float, float]]]:
    """Returnerer eksakt L2-syntesenorm for (LL, [(LH_l, HL_l, HH_l), ...]) via impulsrespons."""
    key = (wavelet, levels)
    if key in _SYNTHESIS_GAINS_CACHE:
        return _SYNTHESIS_GAINS_CACHE[key]

    # For ortogonale wavelets er alle syntesenormer eksakt 1.0
    if wavelet in ORTHO_FILTERS:
        res = (1.0, [(1.0, 1.0, 1.0) for _ in range(levels)])
        _SYNTHESIS_GAINS_CACHE[key] = res
        return res

    # For biortogonale (CDF 5/3, CDF 9/7), mål impulsrespons midt i subbåndet
    side = max(64, 1 << (levels + 3))
    z = np.zeros((side, side), dtype=np.float64)
    ll0, dets0, sh0 = dwt2d_multilevel(z, wavelet, levels=levels)

    ll_imp = ll0.copy()
    ll_imp[ll_imp.shape[0] // 2, ll_imp.shape[1] // 2] = 1.0
    g_ll = max(float(np.linalg.norm(idwt2d_multilevel(ll_imp, dets0, sh0, wavelet))), 1e-6)

    det_gains: List[Tuple[float, float, float]] = []
    for lv in range(levels):
        triple = []
        for oi in range(3):
            dc = [(a.copy(), b.copy(), c.copy()) for a, b, c in dets0]
            sb = dc[lv][oi]
            sb[sb.shape[0] // 2, sb.shape[1] // 2] = 1.0
            g_sb = max(float(np.linalg.norm(idwt2d_multilevel(ll0, dc, sh0, wavelet))), 1e-6)
            triple.append(g_sb)
        det_gains.append((triple[0], triple[1], triple[2]))

    res = (g_ll, det_gains)
    _SYNTHESIS_GAINS_CACHE[key] = res
    return res


def _base_wavelet_step(quality: int, channel_scale: float, is_chroma: bool) -> float:
    """Kalibrerer grunntrinnet Δ0 slik at Q=75 lander på ~30–32 dB CVD-PSNR (likt som JPEG DCT)."""
    q = max(1, min(100, int(quality)))
    factor = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    # Grunnkvantisering: 0.24 * factor gir ved Q=75 (factor=50) Δ0 ≈ 12.0 for Y og ~18.5 for kroma
    base = 0.37 if is_chroma else 0.24
    return max(1.0, base * factor * channel_scale)


def quantize_wavelet_subbands(
    ll: np.ndarray,
    details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    wavelet: str,
    quality: int,
    channel_scale: float = 1.0,
    is_chroma: bool = False,
):
    """
    JPEG2000-inspirert dead-zone skalar kvantisering med syntese-L2-vekting
    og psykovisuell frekvensskalering.
    """
    levels = len(details)
    g_ll, det_gains = get_synthesis_gains(wavelet, levels)
    d0 = _base_wavelet_step(quality, channel_scale, is_chroma)

    step_ll = max(1.0, (0.55 * d0) / g_ll)
    q_ll = np.round(ll / step_ll).astype(np.int16)

    q_details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    step_details: List[Tuple[float, float, float]] = []

    for lv in range(levels):
        # Finere nivåer (lv=0) får litt større stegstørrelse (HVS-følsomhet)
        freq_mult = 1.12 ** (levels - 1 - lv)
        g_lh, g_hl, g_hh = det_gains[lv]
        s_lh = max(1.0, (d0 * freq_mult) / g_lh)
        s_hl = max(1.0, (d0 * freq_mult) / g_hl)
        s_hh = max(1.0, (1.35 * d0 * freq_mult) / g_hh)
        step_details.append((s_lh, s_hl, s_hh))

        lh, hl, hh = details[lv]
        # Dead-zone: sign(c) * floor(|c| / step)
        q_lh = (np.sign(lh) * np.floor(np.abs(lh) / s_lh)).astype(np.int16)
        q_hl = (np.sign(hl) * np.floor(np.abs(hl) / s_hl)).astype(np.int16)
        q_hh = (np.sign(hh) * np.floor(np.abs(hh) / s_hh)).astype(np.int16)
        q_details.append((q_lh, q_hl, q_hh))

    return q_ll, q_details, (step_ll, step_details)


def dequantize_wavelet_subbands(
    q_ll: np.ndarray,
    q_details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    steps,
    deadzone_offset: float = 0.375,
):
    """Dykvantiserer med optimal Laplacian-rekonstruksjonsoffset (0.375*Δ i dead-zone)."""
    step_ll, step_details = steps
    ll_rec = q_ll.astype(np.float64) * step_ll
    det_rec: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for (q_lh, q_hl, q_hh), (s_lh, s_hl, s_hh) in zip(q_details, step_details):
        def _deq(q: np.ndarray, s: float) -> np.ndarray:
            qf = q.astype(np.float64)
            return np.where(q == 0, 0.0, np.sign(qf) * (np.abs(qf) + deadzone_offset) * s)
        det_rec.append((_deq(q_lh, s_lh), _deq(q_hl, s_hl), _deq(q_hh, s_hh)))
    return ll_rec, det_rec


def pack_wavelet_visualization(
    q_ll: np.ndarray,
    q_details: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Lager et 2D log-skalert visningsbilde (uint8) av wavelet-pyramiden for GUI."""
    cur = q_ll.astype(np.float64)
    c_min, c_max = float(cur.min()), float(cur.max())
    cur_norm = (cur - c_min) / max(c_max - c_min, 1e-6) * 255.0

    for q_lh, q_hl, q_hh in reversed(q_details):
        def _vis(sb: np.ndarray) -> np.ndarray:
            mag = np.log1p(np.abs(sb.astype(np.float64)))
            mx = float(mag.max())
            return (mag / max(mx, 1e-6)) * 255.0
        top = np.concatenate([cur_norm, _vis(q_lh)], axis=1)
        bot = np.concatenate([_vis(q_hl), _vis(q_hh)], axis=1)
        cur_norm = np.concatenate([top, bot], axis=0)
    return np.clip(np.round(cur_norm), 0, 255).astype(np.uint8)
