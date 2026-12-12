"""8x8 DCT/IDCT baseline, JPEG-kvantiseringstabeller, zig-zag-skanning og subsampling."""

import math
from typing import Tuple
import numpy as np
from PIL import Image

STD_QY = np.array([
    [16, 11, 10, 16, 24,  40,  51,  61],
    [12, 12, 14, 19, 26,  58,  60,  55],
    [14, 13, 16, 24, 40,  57,  69,  56],
    [14, 17, 22, 29, 51,  87,  80,  62],
    [18, 22, 37, 56, 68, 109, 103,  77],
    [24, 35, 55, 64, 81, 104, 113,  92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103,  99],
], dtype=np.float64)

STD_QC = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float64)


def _build_dct_matrix(n: int = 8) -> np.ndarray:
    C = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            C[k, i] = alpha * math.cos((math.pi * (2 * i + 1) * k) / (2.0 * n))
    return C


DCT_M = _build_dct_matrix(8)
DCT_MT = DCT_M.T

ZIGZAG_ORDER = np.array([
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
], dtype=np.int32)

INV_ZIGZAG_ORDER = np.argsort(ZIGZAG_ORDER)


def scale_quant_table(base_q: np.ndarray, quality: int, extra_scale: float = 1.0) -> np.ndarray:
    q = max(1, min(100, int(quality)))
    factor = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    scaled = np.floor((base_q * factor + 50.0) / 100.0) * extra_scale
    return np.clip(np.round(scaled), 1, 255).astype(np.float64)


def downsample_channel(ch: np.ndarray, factor: int) -> np.ndarray:
    if factor == 0:
        return np.full((8, 8), 128.0, dtype=np.float64)
    if factor == 1:
        return ch.copy()
    h, w = ch.shape
    h2 = (h // factor) * factor
    w2 = (w // factor) * factor
    cropped = ch[:h2, :w2]
    return cropped.reshape(h2 // factor, factor, w2 // factor, factor).mean(axis=(1, 3))


def upsample_channel(ch: np.ndarray, target_shape: Tuple[int, int], factor: int) -> np.ndarray:
    h, w = target_shape
    if factor == 0:
        return np.full((h, w), 128.0, dtype=np.float64)
    if factor == 1:
        return ch[:h, :w]
    img = Image.fromarray(np.clip(ch, 0, 255).astype(np.float32), mode="F")
    res = img.resize((w, h), resample=Image.BILINEAR)
    return np.array(res, dtype=np.float64)


def pad_to_8(ch: np.ndarray) -> Tuple[np.ndarray, int, int]:
    h, w = ch.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    if ph == 0 and pw == 0:
        return ch, h, w
    return np.pad(ch, ((0, ph), (0, pw)), mode="edge"), h, w


def forward_dct_quantize(ch: np.ndarray, q_table: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    padded, oh, ow = pad_to_8(ch - 128.0)
    H, W = padded.shape
    blocks = padded.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    dct_blocks = np.einsum("ij,njk,kl->nil", DCT_M, blocks, DCT_MT)
    q_blocks = np.round(dct_blocks / q_table).astype(np.int16)
    zz = q_blocks.reshape(-1, 64)[:, ZIGZAG_ORDER]
    return zz, (oh, ow)


def inverse_dequantize_idct(zz: np.ndarray, orig_shape: Tuple[int, int], q_table: np.ndarray) -> np.ndarray:
    oh, ow = orig_shape
    H = ((oh + 7) // 8) * 8
    W = ((ow + 7) // 8) * 8
    flat = zz[:, INV_ZIGZAG_ORDER].reshape(-1, 8, 8).astype(np.float64)
    deq = flat * q_table
    rec = np.einsum("ij,njk,kl->nil", DCT_MT, deq, DCT_M)
    rec = rec.reshape(H // 8, W // 8, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)
    return np.clip(rec[:oh, :ow] + 128.0, 0.0, 255.0)
