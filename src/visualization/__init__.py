"""Visualiseringsmodul for Wavelets vs. DCT på tvers av CVD-typer."""

from .plots import (
    plot_image_and_wavelet,
    plot_transforms_comparison,
    plot_cvd_matrix,
    plot_rd_curves,
    save_all_benchmark_figures,
)

__all__ = [
    "plot_image_and_wavelet",
    "plot_transforms_comparison",
    "plot_cvd_matrix",
    "plot_rd_curves",
    "save_all_benchmark_figures",
]
