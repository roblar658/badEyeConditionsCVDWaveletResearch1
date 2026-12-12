"""Ryddige, høyoppløselige Matplotlib-figurer for både Tkinter GUI og PNG-eksport."""

import os
from typing import Dict, List, Optional
import numpy as np
from matplotlib.figure import Figure

from src.models import TransformResult, BDRateResult
from src.cvd import CVD_PROFILES
from src.transforms import TRANSFORM_NAMES

SHORT_TRANSFORM_LABELS: Dict[str, str] = {
    "Standard JPEG (DCT + Huffman)": "Std. JPEG (Huff)",
    "CVD-DCT + CVD-MAC": "CVD-DCT + MAC",
    "Wavelet: Haar (db1) + CVD-MAC": "W1. Haar (db1)",
    "Wavelet: CDF 5/3 (LeGall) + CVD-MAC": "W2. CDF 5/3",
    "Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC": "W3. CDF 9/7",
    "Wavelet: Daubechies db2 + CVD-MAC": "W4. Daubechies db2",
    "Wavelet: Daubechies db4 + CVD-MAC": "W5. Daubechies db4",
    "Wavelet: Symlet sym4 + CVD-MAC": "W6. Symlet sym4",
    "Wavelet: Coiflet coif1 + CVD-MAC": "W7. Coiflet coif1",
}


def _short(name: str) -> str:
    return SHORT_TRANSFORM_LABELS.get(name, name)


def _bar_colors(names: List[str]) -> List[str]:
    cols = []
    for n in names:
        if n == TRANSFORM_NAMES[0]:
            cols.append("#64748B")  # Standard JPEG
        elif n == TRANSFORM_NAMES[1]:
            cols.append("#D97706")  # CVD-DCT + CVD-MAC (forrige vinner)
        elif "CDF 9/7" in n:
            cols.append("#059669")  # Wavelet hovedvinner
        elif "CDF 5/3" in n or "Symlet" in n:
            cols.append("#0D9488")
        else:
            cols.append("#2563EB")
    return cols


def plot_image_and_wavelet(
    fig: Figure,
    original_rgb: np.ndarray,
    out: Dict,
    profile: str,
    transform_name: str,
) -> None:
    """Tegner 4-panels visning: Original, CVD-simulert original, CVD-rekonstruksjon + Wavelet-subbånd."""
    fig.clear()
    fig.set_facecolor("#FFFFFF")
    sp = profile.split(" (")[0]
    st = _short(transform_name)
    axes = fig.subplots(2, 2)

    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title("Original (Normalt syn)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(out["orig_sim"])
    axes[0, 1].set_title(f"Simulert original ({sp})", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
    axes[0, 1].axis("off")

    axes[1, 0].imshow(out["rec_sim"])
    axes[1, 0].set_title(
        f"{st} — Simulert ({sp})\nCVD-PSNR: {out['cvd_psnr']:.2f} dB",
        fontsize=9.2,
        fontweight="bold",
        color="#065F46",
        pad=6,
    )
    axes[1, 0].axis("off")

    if out.get("subband_vis") is not None:
        axes[1, 1].imshow(out["subband_vis"], cmap="magma")
        axes[1, 1].set_title(f"Wavelet-pyramide (Y-kanal, log|coeff|)\n{st}", fontsize=9.2, fontweight="bold", color="#0F172A", pad=6)
    else:
        axes[1, 1].imshow(out["rgb_rec"])
        axes[1, 1].set_title(f"Rekonstruert RGB ({out['rgb_psnr']:.2f} dB)\n{st}", fontsize=9.2, fontweight="bold", color="#0F172A", pad=6)
    axes[1, 1].axis("off")

    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.03, hspace=0.30, wspace=0.10)


def plot_transforms_comparison(
    fig: Figure,
    results: List[TransformResult],
    profile: str,
) -> None:
    """Tegner BPP-sammenligning og CVD-PSNR vs. BPP-spredning for alle 9 transformer."""
    fig.clear()
    fig.set_facecolor("#FFFFFF")
    sp = profile.split(" (")[0]
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})

    names = [r.transform for r in results]
    short_names = [_short(n) for n in names]
    bpps = [r.bpp for r in results]
    psnrs = [r.cvd_psnr_db for r in results]
    sav_dct = [r.saving_vs_cvd_dct_pct for r in results]
    colors = _bar_colors(names)

    y_pos = np.arange(len(names))
    bars = ax1.barh(y_pos, bpps, color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.70)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.5, color="#1E293B")
    ax1.invert_yaxis()
    ax1.set_xlabel("Bits Per Pixel (BPP) — lavere er bedre", fontsize=8.5, color="#334155")
    ax1.set_title(f"Wavelets vs. DCT ({sp}, Q={results[0].quality})", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    max_b = max(bpps) if bpps else 1.0
    for bar, bpp, sd in zip(bars, bpps, sav_dct):
        ax1.text(
            bpp + max_b * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{bpp:.3f} ({sd:+.1f}% vs DCT)",
            va="center",
            fontsize=7.8,
            color="#0F172A",
            clip_on=True,
        )
    ax1.set_xlim(0, max_b * 1.62)

    # Høyre plott: BPP vs CVD-PSNR (øvre venstre hjørne er best!)
    ax2.scatter(bpps, psnrs, c=colors, s=75, edgecolors="#0F172A", linewidths=0.7, zorder=3)
    b_min, b_max = min(bpps), max(bpps)
    p_min, p_max = min(psnrs), max(psnrs)
    b_sp = max(b_max - b_min, 0.1)
    p_sp = max(p_max - p_min, 0.5)
    ax2.set_xlim(b_min - b_sp * 0.16, b_max + b_sp * 0.22)
    ax2.set_ylim(p_min - p_sp * 0.18, p_max + p_sp * 0.18)

    placed = []
    for i, (b, p, nm) in enumerate(zip(bpps, psnrs, names)):
        lbl = "Std" if i == 0 else ("DCT" if i == 1 else f"W{i - 1}")
        dx = -7 if (b - b_min) / b_sp > 0.80 else 6
        ha = "right" if dx < 0 else "left"
        dy = 4
        for pb, pp, pdy in placed:
            if abs(b - pb) / b_sp < 0.09 and abs(p - pp) / p_sp < 0.09:
                dy = -10 if pdy >= 0 else 9
                break
        placed.append((b, p, dy))
        ax2.annotate(lbl, (b, p), textcoords="offset points", xytext=(dx, dy),
                     ha=ha, va="center", fontsize=8, fontweight="bold", color="#0F172A", clip_on=True)

    ax2.set_xlabel("BPP (lavere er bedre)", fontsize=8.5, color="#334155")
    ax2.set_ylabel("CVD-Perseptuell PSNR (dB)", fontsize=8.5, color="#334155")
    ax2.set_title("Kvalitet vs. Bitrate (øvre venstre = best)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5, w_pad=2.0)


def plot_cvd_matrix(
    fig: Figure,
    all_res: List[TransformResult],
    bd_results: Optional[List[BDRateResult]] = None,
) -> None:
    """Tegner BPP-heatmap (9 transformer × 5 CVD-typer) + BD-Rate eller snitt sparing mot CVD-DCT."""
    fig.clear()
    fig.set_facecolor("#FFFFFF")
    ax1, ax2 = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.55, 1.0]})

    short_profs = [p.split(" ")[0] for p in CVD_PROFILES]
    short_tr = [_short(t) for t in TRANSFORM_NAMES]

    if bd_results:
        # Vis eksakt BD-Rate (%) mot Standard Normal JPEG i varmekartet!
        mat = np.zeros((len(TRANSFORM_NAMES), len(CVD_PROFILES)))
        lbd = {(b.transform, b.profile): b for b in bd_results}
        for i, t in enumerate(TRANSFORM_NAMES):
            for j, p in enumerate(CVD_PROFILES):
                mat[i, j] = lbd[(t, p)].bd_rate_vs_std_jpeg_pct
        im = ax1.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=-50, vmax=10)
        ax1.set_title("BD-Rate (%) mot Standard JPEG ved lik CVD-PSNR (mer negativ = bedre!)", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                col = "#FFFFFF" if v < -32 else "#0F172A"
                ax1.text(j, i, f"{v:+.1f}%", ha="center", va="center", color=col, fontsize=8, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.04)
        cbar.set_label("BD-Rate (%)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

        # Bunnplott: Snitt BD-Rate (%) mot CVD-DCT + CVD-MAC for de 7 wavelets
        w_names = TRANSFORM_NAMES[2:]
        avg_bd_dct = [
            sum(lbd[(t, p)].bd_rate_vs_cvd_dct_pct for p in CVD_PROFILES[1:]) / 4.0
            for t in w_names
        ]
        x = np.arange(len(w_names))
        cols = ["#059669" if v < 0 else "#DC2626" for v in avg_bd_dct]
        bars = ax2.bar(x, avg_bd_dct, color=cols, edgecolor="#1E293B", linewidth=0.5, width=0.58)
        ax2.axhline(0, color="#0F172A", linewidth=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels([_short(t).replace("W", "").split(". ", 1)[-1] for t in w_names], fontsize=8.5)
        ax2.set_ylabel("BD-Rate vs DCT (%)", fontsize=8.5)
        ax2.set_title("Wavelet-gevinst utover beste CVD-DCT + CVD-MAC (snitt over 4 CVD-typer)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
        mn, mx = min(min(avg_bd_dct), -5.0), max(max(avg_bd_dct), 5.0)
        sp = mx - mn
        ax2.set_ylim(mn - sp * 0.24, mx + sp * 0.24)
        for b, v in zip(bars, avg_bd_dct):
            va = "top" if v < 0 else "bottom"
            off = -sp * 0.04 if v < 0 else sp * 0.04
            ax2.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=8, fontweight="bold", color="#0F172A")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
    else:
        lookup = {(r.transform, r.profile): r for r in all_res}
        mat = np.zeros((len(TRANSFORM_NAMES), len(CVD_PROFILES)))
        for i, t in enumerate(TRANSFORM_NAMES):
            for j, p in enumerate(CVD_PROFILES):
                mat[i, j] = lookup[(t, p)].bpp
        im = ax1.imshow(mat, cmap="YlGnBu_r", aspect="auto")
        ax1.set_title("BPP-matrise: 7 Wavelets vs. DCT på tvers av alle 5 CVD-typer", fontsize=10, fontweight="bold", color="#0F172A", pad=8)
        v_mid = 0.5 * (float(mat.min()) + float(mat.max()))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax1.text(j, i, f"{v:.3f}", ha="center", va="center", color="#FFFFFF" if v < v_mid else "#0F172A", fontsize=8, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.04)
        cbar.set_label("BPP", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

        # Bunnplott: CVD-PSNR for beste wavelet (CDF 9/7) vs CVD-DCT
        dct_p = [lookup[(TRANSFORM_NAMES[1], p)].cvd_psnr_db for p in CVD_PROFILES]
        w97_name = "Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC"
        w97_p = [lookup[(w97_name, p)].cvd_psnr_db for p in CVD_PROFILES]
        x = np.arange(len(CVD_PROFILES))
        w = 0.34
        b1 = ax2.bar(x - w / 2, dct_p, width=w, label="CVD-DCT + CVD-MAC", color="#D97706", edgecolor="#78350F", linewidth=0.5)
        b2 = ax2.bar(x + w / 2, w97_p, width=w, label="CDF 9/7 Wavelet + CVD-MAC", color="#059669", edgecolor="#064E3B", linewidth=0.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_profs, fontsize=9)
        ax2.set_ylabel("CVD-PSNR (dB)", fontsize=8.5)
        ax2.set_ylim(0, max(max(dct_p), max(w97_p), 34.0) * 1.38)
        ax2.set_title("Perseptuell kvalitet ved valgt Q: CVD-DCT vs. CDF 9/7 Wavelet", fontsize=9.8, fontweight="bold", color="#0F172A", pad=8)
        ax2.legend(fontsize=8.2, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
        for b in b1:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        for b in b2:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#065F46")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    ax1.set_xticks(np.arange(len(CVD_PROFILES)))
    ax1.set_xticklabels(short_profs, fontsize=9, fontweight="bold", color="#0F172A")
    ax1.set_yticks(np.arange(len(TRANSFORM_NAMES)))
    ax1.set_yticklabels(short_tr, fontsize=8.3, color="#1E293B")
    fig.tight_layout(pad=1.5, h_pad=2.2)


def plot_rd_curves(
    fig: Figure,
    rd_results: List[TransformResult],
    profile: str,
) -> None:
    """Tegner komplette Rate-Distortion-kurver (BPP vs. CVD-PSNR over Q=35..90)."""
    fig.clear()
    fig.set_facecolor("#FFFFFF")
    ax = fig.subplots(1, 1)
    sp = profile.split(" (")[0]

    styles = {
        "Standard JPEG (DCT + Huffman)": ("#64748B", "--", "s", 1.8),
        "CVD-DCT + CVD-MAC": ("#D97706", "-", "D", 2.2),
        "Wavelet: Haar (db1) + CVD-MAC": ("#94A3B8", ":", "v", 1.4),
        "Wavelet: CDF 5/3 (LeGall) + CVD-MAC": ("#0D9488", "-", "^", 1.9),
        "Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC": ("#059669", "-", "o", 2.5),
        "Wavelet: Daubechies db2 + CVD-MAC": ("#60A5FA", "--", "p", 1.4),
        "Wavelet: Daubechies db4 + CVD-MAC": ("#2563EB", "-", "P", 1.7),
        "Wavelet: Symlet sym4 + CVD-MAC": ("#7C3AED", "-", "*", 2.0),
        "Wavelet: Coiflet coif1 + CVD-MAC": ("#EC4899", "--", "x", 1.4),
    }

    for tname in TRANSFORM_NAMES:
        pts = sorted(
            [r for r in rd_results if r.profile == profile and r.transform == tname],
            key=lambda r: r.bpp,
        )
        if not pts:
            continue
        col, ls, mk, lw = styles.get(tname, ("#2563EB", "-", "o", 1.5))
        ax.plot(
            [r.bpp for r in pts],
            [r.cvd_psnr_db for r in pts],
            label=_short(tname),
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=5.5,
        )

    ax.set_xlabel("Bits Per Pixel (BPP) — lavere er bedre", fontsize=9, color="#334155")
    ax.set_ylabel("CVD-Perseptuell PSNR (dB) — høyere er bedre", fontsize=9, color="#334155")
    ax.set_title(f"Rate–Distortion-kurver: Wavelets vs. DCT ({sp})", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, loc="lower right", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    fig.tight_layout(pad=1.5)


def save_all_benchmark_figures(
    rgb_img: np.ndarray,
    all_outputs_q75: Dict[str, Dict[str, Dict]],
    all_res_q75: List[TransformResult],
    rd_results: List[TransformResult],
    bd_results: List[BDRateResult],
    out_dir: str,
) -> List[str]:
    """Lagrer 4 høyoppløselige PNG-figurer for komplett dokumentasjon."""
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    # Figur 1: BD-Rate Matrise + Wavelet-gevinst vs CVD-DCT
    fig1 = Figure(figsize=(11.0, 8.6), dpi=200, facecolor="white")
    plot_cvd_matrix(fig1, all_res_q75, bd_results=bd_results)
    p1 = os.path.join(out_dir, "visualisering_bdrate_matrise.png")
    fig1.savefig(p1, dpi=200, bbox_inches="tight")
    saved.append(p1)

    # Figur 2: Rate-Distortion-kurver på tvers av alle 4 CVD-typer (2x2)
    fig2 = Figure(figsize=(12.4, 8.6), dpi=200, facecolor="white")
    axes = fig2.subplots(2, 2)
    styles = {
        "Standard JPEG (DCT + Huffman)": ("#64748B", "--", "s", 1.6),
        "CVD-DCT + CVD-MAC": ("#D97706", "-", "D", 2.0),
        "Wavelet: Haar (db1) + CVD-MAC": ("#94A3B8", ":", "v", 1.3),
        "Wavelet: CDF 5/3 (LeGall) + CVD-MAC": ("#0D9488", "-", "^", 1.7),
        "Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC": ("#059669", "-", "o", 2.3),
        "Wavelet: Daubechies db4 + CVD-MAC": ("#2563EB", "-", "P", 1.6),
        "Wavelet: Symlet sym4 + CVD-MAC": ("#7C3AED", "-", "*", 1.8),
    }
    for ax, prof in zip(axes.flat, CVD_PROFILES[1:]):
        for tname, (col, ls, mk, lw) in styles.items():
            pts = sorted([r for r in rd_results if r.profile == prof and r.transform == tname], key=lambda r: r.bpp)
            if pts:
                ax.plot([r.bpp for r in pts], [r.cvd_psnr_db for r in pts], label=_short(tname),
                        color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5)
        ax.set_title(prof, fontsize=10, fontweight="bold")
        ax.set_xlabel("BPP")
        ax.set_ylabel("CVD-PSNR (dB)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="white")
    fig2.suptitle("Rate–Distortion-kurver: Wavelets vs. DCT for hver fargeblindhetstype (Q = 35..90)", fontsize=11.5, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = os.path.join(out_dir, "visualisering_rd_kurver_cvd.png")
    fig2.savefig(p2, dpi=200, bbox_inches="tight")
    saved.append(p2)

    # Figur 3: Visuell sammenligning — Simulert Original vs. CDF 9/7 Wavelet + CVD-MAC (alle 5 profiler)
    fig3 = Figure(figsize=(15, 6.8), dpi=200, facecolor="white")
    axes3 = fig3.subplots(2, 5)
    w97 = "Wavelet: CDF 9/7 (JPEG2000) + CVD-MAC"
    for j, prof in enumerate(CVD_PROFILES):
        out = all_outputs_q75[prof][w97]
        sp = prof.split(" ")[0]
        axes3[0, j].imshow(out["orig_sim"])
        axes3[0, j].set_title(f"{sp}\n(Simulert original)", fontsize=9.5, fontweight="bold", pad=6)
        axes3[0, j].axis("off")
        axes3[1, j].imshow(out["rec_sim"])
        axes3[1, j].set_title(f"CDF 9/7 + CVD-MAC\nCVD-PSNR: {out['cvd_psnr']:.1f} dB", fontsize=9, pad=6)
        axes3[1, j].axis("off")
    fig3.suptitle("Visuell sammenligning: Simulert original vs. CDF 9/7 Wavelet + CVD-MAC (Q=75)", fontsize=12, fontweight="bold", y=0.98)
    fig3.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.03, hspace=0.32, wspace=0.08)
    p3 = os.path.join(out_dir, "visualisering_wavelet_bilder.png")
    fig3.savefig(p3, dpi=200, bbox_inches="tight")
    saved.append(p3)

    # Figur 4: Detaljert sammenligning for Protanopi ved Q=75
    fig4 = Figure(figsize=(12.2, 5.8), dpi=200, facecolor="white")
    sub_prot = [r for r in all_res_q75 if r.profile == CVD_PROFILES[1]]
    plot_transforms_comparison(fig4, sub_prot, CVD_PROFILES[1])
    p4 = os.path.join(out_dir, "visualisering_wavelets_vs_dct_Q75.png")
    fig4.savefig(p4, dpi=200, bbox_inches="tight")
    saved.append(p4)

    return saved
