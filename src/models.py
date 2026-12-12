"""Datamodeller for transform-resultater, RD-kurver og BD-Rate."""

from dataclasses import dataclass


@dataclass
class TransformResult:
    """Resultat for én transform (Wavelet eller DCT) på én CVD-profil og kvalitet Q."""
    profile: str
    transform: str
    quality: int
    levels: int
    compressed_bytes: int
    raw_bytes: int
    bpp: float
    compression_ratio: float
    saving_vs_std_jpeg_pct: float
    saving_vs_cvd_dct_pct: float
    rgb_psnr_db: float
    cvd_psnr_db: float
    encode_time_ms: float


@dataclass
class BDRateResult:
    """Bjøntegaard Delta Rate (%) og Delta PSNR (dB) ved lik CVD-perseptuell kvalitet."""
    profile: str
    transform: str
    bd_rate_vs_std_jpeg_pct: float
    bd_rate_vs_cvd_dct_pct: float
    bd_psnr_vs_cvd_dct_db: float
    mean_bpp_q75: float
    mean_cvd_psnr_q75: float
