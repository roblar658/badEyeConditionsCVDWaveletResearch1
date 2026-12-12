"""
Hovedmotor for CVD-tilpasset Wavelet vs. DCT benchmark med vinnerkoderen CVD-MAC.
Sammenligner:
  - Standard JPEG (Normal BT.601 DCT + Huffman) [referanse]
  - CVD-DCT + CVD-MAC (forrige beste løsning)
  - 7 ulike multi-level 2D wavelets + CVD-MAC (Haar, CDF 5/3, CDF 9/7, db2, db4, sym4, coif1)
på tvers av alle 5 synsprofiler, inkludert full Rate-Distortion & BD-Rate-analyse.
"""

import csv
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.models import TransformResult, BDRateResult
from src.cvd import (
    CVD_PROFILES,
    CVD_PIPELINE_CONFIG,
    simulate_cvd,
    rgb_to_cvd_ycbcr,
    cvd_ycbcr_to_rgb,
)
from src.transforms import (
    STD_QY,
    STD_QC,
    WAVELET_NAMES,
    TRANSFORM_NAMES,
    scale_quant_table,
    downsample_channel,
    upsample_channel,
    forward_dct_quantize,
    inverse_dequantize_idct,
    dwt2d_multilevel,
    idwt2d_multilevel,
    quantize_wavelet_subbands,
    dequantize_wavelet_subbands,
    pack_wavelet_visualization,
    tokenize_dct_channel,
    tokenize_wavelet_channel,
)
from src.codecs import encode_standard_jpeg_huffman, encode_cvd_mac
from .metrics import compute_psnr, bjontegaard_delta_rate, bjontegaard_delta_psnr


def run_dct_pipeline(
    rgb_img: np.ndarray,
    profile: str,
    quality: int = 75,
    use_adaptation: bool = True,
    use_cvd_mac: bool = True,
) -> Dict:
    """Kjører 8x8 DCT-pipeline med enten Standard Huffman eller CVD-MAC."""
    t0 = time.perf_counter()
    cfg = CVD_PIPELINE_CONFIG[profile if use_adaptation else "Normal"]
    h, w, _ = rgb_img.shape
    Y, Cb, Cr = rgb_to_cvd_ycbcr(rgb_img, profile, use_adaptation=use_adaptation)

    f_cb, f_cr = cfg["subsampling"]
    s_y, s_cb, s_cr = cfg["q_scales"]

    qY = scale_quant_table(STD_QY, quality, s_y)
    qCb = scale_quant_table(STD_QC, quality, s_cb)
    qCr = scale_quant_table(STD_QC, quality, s_cr)

    Cb_ds = downsample_channel(Cb, f_cb)
    Cr_ds = downsample_channel(Cr, f_cr)

    zzY, shY = forward_dct_quantize(Y, qY)
    zzCb, shCb = (np.zeros((1, 64), dtype=np.int16), (8, 8)) if f_cb == 0 else forward_dct_quantize(Cb_ds, qCb)
    zzCr, shCr = (np.zeros((1, 64), dtype=np.int16), (8, 8)) if f_cr == 0 else forward_dct_quantize(Cr_ds, qCr)

    ch_tokens = [
        tokenize_dct_channel(zzY),
        ([], [], 0) if f_cb == 0 else tokenize_dct_channel(zzCb),
        ([], [], 0) if f_cr == 0 else tokenize_dct_channel(zzCr),
    ]

    if use_cvd_mac:
        n_bytes = encode_cvd_mac(ch_tokens, profile, use_adaptation=use_adaptation)
    else:
        n_bytes = encode_standard_jpeg_huffman(ch_tokens)
    encode_ms = (time.perf_counter() - t0) * 1000.0

    Y_rec = inverse_dequantize_idct(zzY, shY, qY)
    Cb_rec_ds = np.full((8, 8), 128.0) if f_cb == 0 else inverse_dequantize_idct(zzCb, shCb, qCb)
    Cr_rec_ds = np.full((8, 8), 128.0) if f_cr == 0 else inverse_dequantize_idct(zzCr, shCr, qCr)

    Cb_rec = upsample_channel(Cb_rec_ds, (h, w), f_cb)
    Cr_rec = upsample_channel(Cr_rec_ds, (h, w), f_cr)
    rgb_rec = cvd_ycbcr_to_rgb(Y_rec, Cb_rec, Cr_rec, profile, use_adaptation=use_adaptation)

    orig_sim = simulate_cvd(rgb_img, profile)
    rec_sim = simulate_cvd(rgb_rec, profile)

    return {
        "compressed_bytes": n_bytes,
        "encode_time_ms": encode_ms,
        "rgb_rec": rgb_rec,
        "orig_sim": orig_sim,
        "rec_sim": rec_sim,
        "rgb_psnr": compute_psnr(rgb_img, rgb_rec),
        "cvd_psnr": compute_psnr(orig_sim, rec_sim),
        "subband_vis": None,
    }


def run_wavelet_pipeline(
    rgb_img: np.ndarray,
    profile: str,
    wavelet: str,
    quality: int = 75,
    levels: int = 3,
    use_adaptation: bool = True,
) -> Dict:
    """Kjører CVD-tilpasset multi-level 2D Wavelet-pipeline med vinnerkoderen CVD-MAC."""
    t0 = time.perf_counter()
    cfg = CVD_PIPELINE_CONFIG[profile if use_adaptation else "Normal"]
    h, w, _ = rgb_img.shape
    Y, Cb, Cr = rgb_to_cvd_ycbcr(rgb_img, profile, use_adaptation=use_adaptation)

    f_cb, f_cr = cfg["subsampling"]
    s_y, s_cb, s_cr = cfg["q_scales"]

    Cb_ds = downsample_channel(Cb, f_cb)
    Cr_ds = downsample_channel(Cr, f_cr)

    # Multi-level 2D DWT + dead-zone subbånd-kvantisering per kanal (sentrert rundt 0)
    llY, detY, shY = dwt2d_multilevel(Y - 128.0, wavelet, levels=levels)
    qllY, qdetY, stY = quantize_wavelet_subbands(llY, detY, wavelet, quality, s_y, is_chroma=False)

    if f_cb == 0:
        tokCb = ([], [], 0)
    else:
        llCb, detCb, shCb = dwt2d_multilevel(Cb_ds - 128.0, wavelet, levels=max(1, levels - 1))
        qllCb, qdetCb, stCb = quantize_wavelet_subbands(llCb, detCb, wavelet, quality, s_cb, is_chroma=True)
        tokCb = tokenize_wavelet_channel(qllCb, qdetCb)

    if f_cr == 0:
        tokCr = ([], [], 0)
    else:
        llCr, detCr, shCr = dwt2d_multilevel(Cr_ds - 128.0, wavelet, levels=max(1, levels - 1))
        qllCr, qdetCr, stCr = quantize_wavelet_subbands(llCr, detCr, wavelet, quality, s_cr, is_chroma=True)
        tokCr = tokenize_wavelet_channel(qllCr, qdetCr)

    ch_tokens = [
        tokenize_wavelet_channel(qllY, qdetY),
        tokCb,
        tokCr,
    ]
    n_bytes = encode_cvd_mac(ch_tokens, profile, use_adaptation=use_adaptation)
    encode_ms = (time.perf_counter() - t0) * 1000.0

    # Rekonstruksjon (dekvantisering + eksakt invers multi-level 2D IDWT)
    rllY, rdetY = dequantize_wavelet_subbands(qllY, qdetY, stY)
    Y_rec = np.clip(idwt2d_multilevel(rllY, rdetY, shY, wavelet) + 128.0, 0.0, 255.0)

    if f_cb == 0:
        Cb_rec = np.full((h, w), 128.0, dtype=np.float64)
    else:
        rllCb, rdetCb = dequantize_wavelet_subbands(qllCb, qdetCb, stCb)
        Cb_rec_ds = np.clip(idwt2d_multilevel(rllCb, rdetCb, shCb, wavelet) + 128.0, 0.0, 255.0)
        Cb_rec = upsample_channel(Cb_rec_ds, (h, w), f_cb)

    if f_cr == 0:
        Cr_rec = np.full((h, w), 128.0, dtype=np.float64)
    else:
        rllCr, rdetCr = dequantize_wavelet_subbands(qllCr, qdetCr, stCr)
        Cr_rec_ds = np.clip(idwt2d_multilevel(rllCr, rdetCr, shCr, wavelet) + 128.0, 0.0, 255.0)
        Cr_rec = upsample_channel(Cr_rec_ds, (h, w), f_cr)

    rgb_rec = cvd_ycbcr_to_rgb(Y_rec, Cb_rec, Cr_rec, profile, use_adaptation=use_adaptation)
    orig_sim = simulate_cvd(rgb_img, profile)
    rec_sim = simulate_cvd(rgb_rec, profile)
    subband_vis = pack_wavelet_visualization(qllY, qdetY)

    return {
        "compressed_bytes": n_bytes,
        "encode_time_ms": encode_ms,
        "rgb_rec": rgb_rec,
        "orig_sim": orig_sim,
        "rec_sim": rec_sim,
        "rgb_psnr": compute_psnr(rgb_img, rgb_rec),
        "cvd_psnr": compute_psnr(orig_sim, rec_sim),
        "subband_vis": subband_vis,
    }


def evaluate_all_transforms(
    rgb_img: np.ndarray,
    profile: str,
    quality: int = 75,
    levels: int = 3,
    use_adaptation: bool = True,
    std_normal_bytes: Optional[int] = None,
) -> Tuple[Dict[str, Dict], List[TransformResult]]:
    """Evaluerer alle 9 transformer (Std JPEG, CVD-DCT + CVD-MAC, 7 Wavelets + CVD-MAC) for én profil."""
    h, w, _ = rgb_img.shape
    n_pixels = h * w
    raw_bytes = n_pixels * 3

    if std_normal_bytes is None:
        ref_norm = run_dct_pipeline(rgb_img, "Normal", quality=quality, use_adaptation=False, use_cvd_mac=False)
        std_normal_bytes = ref_norm["compressed_bytes"]

    outputs: Dict[str, Dict] = {}

    # 1. Standard JPEG (Huffman, uten CVD-tilpasning på fargerom hvis man vil ha ren JPEG — her kjøres profil med/uten CVD)
    out_std = run_dct_pipeline(rgb_img, profile, quality=quality, use_adaptation=False, use_cvd_mac=False)
    outputs[TRANSFORM_NAMES[0]] = out_std

    # 2. Forrige vinner: CVD-tilpasset 8x8 DCT + CVD-MAC
    out_dct = run_dct_pipeline(rgb_img, profile, quality=quality, use_adaptation=use_adaptation, use_cvd_mac=True)
    outputs[TRANSFORM_NAMES[1]] = out_dct
    cvd_dct_bytes = out_dct["compressed_bytes"]

    # 3..9. De 7 ulike wavelets med CVD-tilpasning + CVD-MAC
    for wname in WAVELET_NAMES:
        tname = f"Wavelet: {wname} + CVD-MAC"
        outputs[tname] = run_wavelet_pipeline(
            rgb_img, profile, wavelet=wname, quality=quality, levels=levels, use_adaptation=use_adaptation
        )

    results: List[TransformResult] = []
    for tname in TRANSFORM_NAMES:
        out = outputs[tname]
        nb = out["compressed_bytes"]
        bpp = (nb * 8.0) / n_pixels
        cr = raw_bytes / max(nb, 1)
        sav_std = (1.0 - nb / max(std_normal_bytes, 1)) * 100.0
        sav_dct = (1.0 - nb / max(cvd_dct_bytes, 1)) * 100.0
        results.append(TransformResult(
            profile=profile,
            transform=tname,
            quality=quality,
            levels=0 if "DCT" in tname else levels,
            compressed_bytes=nb,
            raw_bytes=raw_bytes,
            bpp=bpp,
            compression_ratio=cr,
            saving_vs_std_jpeg_pct=sav_std,
            saving_vs_cvd_dct_pct=sav_dct,
            rgb_psnr_db=out["rgb_psnr"],
            cvd_psnr_db=out["cvd_psnr"],
            encode_time_ms=out["encode_time_ms"],
        ))

    return outputs, results


def run_full_wavelet_benchmark(
    rgb_img: np.ndarray,
    quality: int = 75,
    levels: int = 3,
    use_adaptation: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Dict[str, Dict[str, Dict]], List[TransformResult]]:
    """Kjører komplett 5 CVD-profiler × 9 transformer benchmark ved gitt kvalitet Q."""
    ref_norm = run_dct_pipeline(rgb_img, "Normal", quality=quality, use_adaptation=False, use_cvd_mac=False)
    std_normal_bytes = ref_norm["compressed_bytes"]

    all_outputs: Dict[str, Dict[str, Dict]] = {}
    all_results: List[TransformResult] = []
    for idx, prof in enumerate(CVD_PROFILES):
        outs, res = evaluate_all_transforms(
            rgb_img,
            prof,
            quality=quality,
            levels=levels,
            use_adaptation=use_adaptation,
            std_normal_bytes=std_normal_bytes,
        )
        all_outputs[prof] = outs
        all_results.extend(res)
        if progress_cb:
            progress_cb((idx + 1) / len(CVD_PROFILES), prof)
    return all_outputs, all_results


def run_rd_and_bdrate_analysis(
    rgb_img: np.ndarray,
    qualities: Sequence[int] = (35, 55, 75, 90),
    levels: int = 3,
    use_adaptation: bool = True,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[TransformResult], List[BDRateResult]]:
    """
    Kjører full Rate-Distortion-sweep over flere kvalitetsnivåer og beregner
    eksakt Bjøntegaard Delta Rate (BD-Rate %) og BD-PSNR (dB) ved lik CVD-PSNR
    for hver transform og hver fargeblindhetstype!
    """
    rd_results: List[TransformResult] = []
    total_steps = len(qualities) * len(CVD_PROFILES)
    step = 0

    for q in qualities:
        ref_norm = run_dct_pipeline(rgb_img, "Normal", quality=q, use_adaptation=False, use_cvd_mac=False)
        std_norm_b = ref_norm["compressed_bytes"]
        for prof in CVD_PROFILES:
            _, res = evaluate_all_transforms(
                rgb_img, prof, quality=q, levels=levels,
                use_adaptation=use_adaptation, std_normal_bytes=std_norm_b,
            )
            rd_results.extend(res)
            step += 1
            if progress_cb:
                progress_cb(step / total_steps, f"Q={q} · {prof.split(' ')[0]}")

    # Beregn BD-Rate & BD-PSNR per (profil, transform)
    bd_results: List[BDRateResult] = []
    for prof in CVD_PROFILES:
        # Referanse 1: Standard JPEG (Normal DCT + Huffman)
        std_pts = [r for r in rd_results if r.profile == prof and r.transform == TRANSFORM_NAMES[0]]
        r_std = [r.bpp for r in std_pts]
        p_std = [r.cvd_psnr_db for r in std_pts]

        # Referanse 2: CVD-DCT + CVD-MAC (forrige vinner)
        dct_pts = [r for r in rd_results if r.profile == prof and r.transform == TRANSFORM_NAMES[1]]
        r_dct = [r.bpp for r in dct_pts]
        p_dct = [r.cvd_psnr_db for r in dct_pts]

        for tname in TRANSFORM_NAMES:
            pts = [r for r in rd_results if r.profile == prof and r.transform == tname]
            rt = [r.bpp for r in pts]
            pt = [r.cvd_psnr_db for r in pts]

            bd_vs_std = 0.0 if tname == TRANSFORM_NAMES[0] else bjontegaard_delta_rate(r_std, p_std, rt, pt)
            bd_vs_dct = 0.0 if tname == TRANSFORM_NAMES[1] else bjontegaard_delta_rate(r_dct, p_dct, rt, pt)
            dp_vs_dct = 0.0 if tname == TRANSFORM_NAMES[1] else bjontegaard_delta_psnr(r_dct, p_dct, rt, pt)

            q75_match = next((r for r in pts if r.quality == 75), pts[len(pts) // 2])
            bd_results.append(BDRateResult(
                profile=prof,
                transform=tname,
                bd_rate_vs_std_jpeg_pct=bd_vs_std,
                bd_rate_vs_cvd_dct_pct=bd_vs_dct,
                bd_psnr_vs_cvd_dct_db=dp_vs_dct,
                mean_bpp_q75=q75_match.bpp,
                mean_cvd_psnr_q75=q75_match.cvd_psnr_db,
            ))

    return rd_results, bd_results


def export_transform_results_csv(results: List[TransformResult], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "CVD_Profile", "Transform", "Quality", "Levels", "Compressed_Bytes",
            "Raw_Bytes", "BPP", "Compression_Ratio", "Saving_vs_Std_JPEG_Pct",
            "Saving_vs_CVD_DCT_Pct", "RGB_PSNR_dB", "CVD_PSNR_dB", "Encode_Time_ms",
        ])
        for r in results:
            w.writerow([
                r.profile, r.transform, r.quality, r.levels, r.compressed_bytes,
                r.raw_bytes, round(r.bpp, 4), round(r.compression_ratio, 3),
                round(r.saving_vs_std_jpeg_pct, 2), round(r.saving_vs_cvd_dct_pct, 2),
                round(r.rgb_psnr_db, 2), round(r.cvd_psnr_db, 2), round(r.encode_time_ms, 2),
            ])


def export_bdrate_csv(bd_results: List[BDRateResult], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "CVD_Profile", "Transform", "BD_Rate_vs_Std_JPEG_Pct",
            "BD_Rate_vs_CVD_DCT_Pct", "BD_PSNR_vs_CVD_DCT_dB",
            "BPP_Q75", "CVD_PSNR_Q75_dB",
        ])
        for b in bd_results:
            w.writerow([
                b.profile, b.transform, round(b.bd_rate_vs_std_jpeg_pct, 2),
                round(b.bd_rate_vs_cvd_dct_pct, 2), round(b.bd_psnr_vs_cvd_dct_db, 3),
                round(b.mean_bpp_q75, 4), round(b.mean_cvd_psnr_q75, 2),
            ])
