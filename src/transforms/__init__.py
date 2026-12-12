"""Transform-modul: 8x8 DCT baseline og 7 multi-level 2D wavelets fra bunnen."""

from .dct import (
    STD_QY,
    STD_QC,
    ZIGZAG_ORDER,
    INV_ZIGZAG_ORDER,
    scale_quant_table,
    downsample_channel,
    upsample_channel,
    forward_dct_quantize,
    inverse_dequantize_idct,
)
from .wavelets import (
    WAVELET_NAMES,
    WAVELET_INFO,
    dwt2d_multilevel,
    idwt2d_multilevel,
    quantize_wavelet_subbands,
    dequantize_wavelet_subbands,
    pack_wavelet_visualization,
)
from .tokenizer import (
    amplitude_category,
    tokenize_dct_channel,
    tokenize_wavelet_channel,
)

TRANSFORM_NAMES = [
    "Standard JPEG (DCT + Huffman)",
    "CVD-DCT + CVD-MAC",
] + [f"Wavelet: {w} + CVD-MAC" for w in WAVELET_NAMES]

__all__ = [
    "STD_QY",
    "STD_QC",
    "ZIGZAG_ORDER",
    "INV_ZIGZAG_ORDER",
    "scale_quant_table",
    "downsample_channel",
    "upsample_channel",
    "forward_dct_quantize",
    "inverse_dequantize_idct",
    "WAVELET_NAMES",
    "WAVELET_INFO",
    "TRANSFORM_NAMES",
    "dwt2d_multilevel",
    "idwt2d_multilevel",
    "quantize_wavelet_subbands",
    "dequantize_wavelet_subbands",
    "pack_wavelet_visualization",
    "amplitude_category",
    "tokenize_dct_channel",
    "tokenize_wavelet_channel",
]
