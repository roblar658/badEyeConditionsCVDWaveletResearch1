"""CVD-simulering i lineær sRGB og reversibel CVD-tilpasset YCbCr-transform."""

from typing import Tuple
import numpy as np

from .profiles import CVD_SIM_MATRICES, CVD_PIPELINE_CONFIG


def _srgb_to_linear(arr01: np.ndarray) -> np.ndarray:
    return np.where(arr01 <= 0.04045, arr01 / 12.92, ((arr01 + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin_c = np.clip(lin, 0.0, 1.0)
    return np.where(
        lin_c <= 0.0031308,
        12.92 * lin_c,
        1.055 * (lin_c ** (1.0 / 2.4)) - 0.055,
    )


def simulate_cvd(rgb_img: np.ndarray, profile: str) -> np.ndarray:
    """Simulerer hvordan et RGB-bilde (uint8) oppfattes under gitt CVD-profil."""
    if profile == "Normal":
        return rgb_img.copy()
    arr = rgb_img.astype(np.float64) / 255.0
    lin = _srgb_to_linear(arr)
    mat = CVD_SIM_MATRICES[profile]
    sim_lin = np.clip(lin @ mat.T, 0.0, 1.0)
    sim_srgb = _linear_to_srgb(sim_lin)
    return np.clip(np.round(sim_srgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_cvd_ycbcr(
    rgb: np.ndarray,
    profile: str,
    use_adaptation: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Konverterer RGB til CVD-tilpasset YCbCr-rom.
    For Akromatopsi (4:0:0) beregnes eksakt lineær-lys luminans tilbake i sRGB,
    slik at monokrom rekonstruksjon samsvarer 100% med fysiologisk stav/luminans-syn.
    """
    eff_prof = profile if use_adaptation else "Normal"
    cfg = CVD_PIPELINE_CONFIG[eff_prof]
    kr, kg, kb = cfg["y_weights"]

    if eff_prof == "Akromatopsi (Total)":
        lin = _srgb_to_linear(rgb.astype(np.float64) / 255.0)
        y_lin = kr * lin[:, :, 0] + kg * lin[:, :, 1] + kb * lin[:, :, 2]
        Y = _linear_to_srgb(y_lin) * 255.0
        Cb = np.full_like(Y, 128.0)
        Cr = np.full_like(Y, 128.0)
        return Y, Cb, Cr

    arr = rgb.astype(np.float64)
    R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    Y = kr * R + kg * G + kb * B
    denom_b = max(2.0 * (1.0 - kb), 1e-6)
    denom_r = max(2.0 * (1.0 - kr), 1e-6)
    Cb = (B - Y) / denom_b + 128.0
    Cr = (R - Y) / denom_r + 128.0
    return Y, Cb, Cr


def cvd_ycbcr_to_rgb(
    Y: np.ndarray,
    Cb: np.ndarray,
    Cr: np.ndarray,
    profile: str,
    use_adaptation: bool = True,
) -> np.ndarray:
    """Invers transform tilbake fra CVD-tilpasset YCbCr til RGB (uint8)."""
    eff_prof = profile if use_adaptation else "Normal"
    if eff_prof == "Akromatopsi (Total)":
        y_u8 = np.clip(np.round(Y), 0, 255).astype(np.uint8)
        return np.stack([y_u8, y_u8, y_u8], axis=-1)

    cfg = CVD_PIPELINE_CONFIG[eff_prof]
    kr, kg, kb = cfg["y_weights"]
    denom_b = max(2.0 * (1.0 - kb), 1e-6)
    denom_r = max(2.0 * (1.0 - kr), 1e-6)

    cb_s = Cb - 128.0
    cr_s = Cr - 128.0
    R = Y + denom_r * cr_s
    B = Y + denom_b * cb_s
    G = (Y - kr * R - kb * B) / max(kg, 1e-6)

    out = np.stack([R, G, B], axis=-1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
