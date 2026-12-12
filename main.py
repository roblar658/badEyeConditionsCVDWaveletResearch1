#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CVD-Tilpasset Wavelet vs. DCT Pipeline (med vinnerkoderen CVD-MAC)

Bruk:
    python main.py                                           # Starter Tkinter GUI
    python main.py --benchmark                               # Kjører full RD + BD-Rate benchmark på standardbilde
    python main.py --benchmark --image assets/bilder/ai_01_papegoye_regnskog.jpg --levels 3 --out resultater/ai_papegoye
"""

import argparse
import os
from typing import Optional
import numpy as np
from PIL import Image


def run_cli_benchmark(image_path: Optional[str], levels: int, out_dir: str, max_side: int) -> None:
    import matplotlib
    matplotlib.use("Agg")

    from src.cvd import CVD_PROFILES
    from src.transforms import TRANSFORM_NAMES
    from src.pipeline import (
        generate_synthetic_test_image,
        run_full_wavelet_benchmark,
        run_rd_and_bdrate_analysis,
        export_transform_results_csv,
        export_bdrate_csv,
    )
    from src.visualization import save_all_benchmark_figures

    if image_path:
        im = Image.open(image_path).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        rgb = np.array(im, dtype=np.uint8)
        print(f"Leste bilde: {image_path} ({im.width}×{im.height})")
    else:
        rgb = generate_synthetic_test_image(256, 256)
        print("Bruker innebygd ColorChecker + Ishihara testbilde (256×256)")

    print(f"Kjører komplett RD-sweep (Q=35,55,75,90) + BD-Rate for 5 CVD-profiler × 9 transformer (L={levels})...")
    all_outs_q75, all_res_q75 = run_full_wavelet_benchmark(rgb, quality=75, levels=levels, use_adaptation=True)
    rd_res, bd_res = run_rd_and_bdrate_analysis(rgb, qualities=(35, 55, 75, 90), levels=levels, use_adaptation=True)

    os.makedirs(out_dir, exist_ok=True)
    csv_q75 = os.path.join(out_dir, "benchmark_wavelets_Q75.csv")
    csv_rd = os.path.join(out_dir, "benchmark_wavelets_RD.csv")
    csv_bd = os.path.join(out_dir, "benchmark_wavelets_bdrate.csv")
    export_transform_results_csv(all_res_q75, csv_q75)
    export_transform_results_csv(rd_res, csv_rd)
    export_bdrate_csv(bd_res, csv_bd)
    figs = save_all_benchmark_figures(rgb, all_outs_q75, all_res_q75, rd_res, bd_res, out_dir=out_dir)

    lbd = {(b.transform, b.profile): b for b in bd_res}
    hdr = f"{'Transform':38s} | " + " | ".join(f"{p.split()[0]:10s}" for p in CVD_PROFILES) + " | Snitt CVD"
    print("\n=== BD-Rate (%) mot Standard Normal JPEG (mer negativ = bedre!) ===")
    print(hdr)
    print("-" * len(hdr))
    for t in TRANSFORM_NAMES:
        vals = [lbd[(t, p)].bd_rate_vs_std_jpeg_pct for p in CVD_PROFILES]
        avg_cvd = sum(vals[1:]) / 4.0
        print(f"{t:38s} | " + " | ".join(f"{v:+9.1f}%" for v in vals) + f" | {avg_cvd:+8.1f}%")

    print("\n=== BD-Rate (%) mot forrige vinner (CVD-DCT + CVD-MAC) ===")
    for t in TRANSFORM_NAMES:
        vals = [lbd[(t, p)].bd_rate_vs_cvd_dct_pct for p in CVD_PROFILES]
        avg_cvd = sum(vals[1:]) / 4.0
        print(f"{t:38s} | " + " | ".join(f"{v:+9.1f}%" for v in vals) + f" | {avg_cvd:+8.1f}%")

    print(f"\nLagret CSV: {csv_q75}, {csv_rd}, {csv_bd}")
    for fp in figs:
        print(f"Lagret figur: {fp}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CVD-Tilpasset Wavelet vs. DCT Pipeline (CVD-MAC)")
    parser.add_argument("--benchmark", action="store_true", help="Kjør headless CLI-benchmark + RD/BD-Rate")
    parser.add_argument("--image", type=str, default=None, help="Sti til bilde (valgfritt i CLI-modus)")
    parser.add_argument("--levels", type=int, default=3, help="Antall wavelet-nivåer 1..4 (standard: 3)")
    parser.add_argument("--max-side", type=int, default=384, help="Maks bildeside i CLI-modus (standard: 384)")
    parser.add_argument("--out", type=str, default="resultater", help="Utmappe for CSV og PNG")
    args = parser.parse_args()

    if args.benchmark:
        run_cli_benchmark(args.image, args.levels, args.out, args.max_side)
    else:
        from src.gui import launch_gui
        launch_gui()


if __name__ == "__main__":
    main()
