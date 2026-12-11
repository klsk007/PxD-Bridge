"""Generate publication-grade 5-panel depth-attention attribution figure for PxD-Bridge.

Outputs:
  - fig_depth_attnres.pdf (vector, Nature double-column width 180 mm)
  - fig_depth_attnres.png (300 dpi preview)
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def load_matrix(stats_block):
    """Stack natural parity (ell=0..4) and unnatural parity (ell=1..4) into a (9, 7) matrix."""
    nat = np.asarray(stats_block["nat_mean_by_ell"], dtype=float)  # (5, 7)
    odd = np.asarray(stats_block["odd_mean_by_ell"], dtype=float)  # (4, 7)
    return np.vstack([nat, odd])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extra-pdf-dir",
        type=Path,
        default=None,
        help="Optional additional directory to export fig_depth_attnres.pdf / ed_attnres_probe.pdf",
    )
    args = parser.parse_args()

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )

    ft_data = json.loads((HERE / "attn_stats_dft1616_from_teacher.json").read_text())
    sc_data = json.loads((HERE / "attn_stats_dft1616_scratch.json").read_text())

    # All three evaluated on the exact same 24,468 real-DFT atoms (1,616 structures)
    mat_teacher = load_matrix(ft_data["before"])
    mat_ft = load_matrix(ft_data["after"])
    mat_scratch = load_matrix(sc_data["after"])

    row_labels = [
        r"$0e$",
        r"$1o$",
        r"$2e$",
        r"$3o$",
        r"$4e$",
        r"$1e$",
        r"$2o$",
        r"$3e$",
        r"$4o$",
    ]
    col_labels = [f"B{i}" for i in range(1, 8)]

    fig = plt.figure(figsize=(7.2, 5.15), constrained_layout=False)
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.32, 0.88],
        width_ratios=[1.0, 1.0, 1.0],
        left=0.075,
        right=0.915,
        top=0.92,
        bottom=0.095,
        wspace=0.14,
        hspace=0.38,
    )

    panels = [
        ("a", "Zero-DFT distillation\n(50k EdenGNN-Uni teacher)", mat_teacher),
        ("b", "Teacher $\\rightarrow$ Real DFT\n(+1,616 DFT densities)", mat_ft),
        ("c", "Direct real DFT (scratch)\n(1,616 DFT densities, no teacher)", mat_scratch),
    ]

    cmap = plt.get_cmap("YlGnBu")
    vmin, vmax = 0.0, 0.55
    im = None

    for idx, (letter, title, mat) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, pad=6, fontweight="normal")
        ax.text(
            -0.16 if idx == 0 else -0.08,
            1.11,
            letter,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="top",
            ha="left",
        )
        ax.set_xticks(range(7))
        ax.set_xticklabels(col_labels)
        ax.set_xlabel("EqV3 OMat-G block depth")
        ax.set_yticks(range(9))
        if idx == 0:
            ax.set_yticklabels(row_labels)
            ax.set_ylabel("Irrep channel ($X^+$ / $X^-$)")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        # Separator between natural parity X+ (rows 0..4) and unnatural parity X- (rows 5..8)
        ax.axhline(4.5, color="#222222", linestyle="--", linewidth=0.9)

        # Annotate exact attention weights
        for r in range(9):
            for c in range(7):
                val = mat[r, c]
                txt_color = "white" if val >= 0.30 else "#1a1a1a"
                weight = "bold" if (c == 0 or c == 6) else "normal"
                ax.text(
                    c,
                    r,
                    f"{val*100:.0f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=6.5,
                    fontweight=weight,
                )

    # Shared colorbar on the right of top row
    cax = fig.add_axes([0.93, 0.495, 0.015, 0.425])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mean attention weight (%)", fontsize=7.8)
    cbar.set_ticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    cbar.set_ticklabels(["0%", "10%", "20%", "30%", "40%", "50%"])

    # Panel d: Deep-layer receptive field share (L5-L7 combined) across ell=0..4 (X+)
    ax_d = fig.add_subplot(gs[1, :2])
    ax_d.text(
        -0.10,
        1.14,
        "d",
        transform=ax_d.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
    )
    ells = np.arange(5)
    ell_labels = [r"$\ell=0$ ($0e$)", r"$\ell=1$ ($1o$)", r"$\ell=2$ ($2e$)", r"$\ell=3$ ($3o$)", r"$\ell=4$ ($4e$)"]

    deep_teacher = mat_teacher[:5, 4:7].sum(axis=1) * 100.0
    deep_ft = mat_ft[:5, 4:7].sum(axis=1) * 100.0
    deep_scratch = mat_scratch[:5, 4:7].sum(axis=1) * 100.0

    w = 0.25
    ax_d.axhline(3.0 / 7.0 * 100.0, color="#8C969E", linestyle=":", linewidth=0.85, zorder=1, label="Uniform init (42.9%)")
    b1 = ax_d.bar(ells - w, deep_teacher, width=w, color="#9ecae1", edgecolor="#2b5c8f", linewidth=0.6, zorder=3, label="Zero-DFT teacher (50k)")
    b2 = ax_d.bar(ells, deep_ft, width=w, color="#4292c6", edgecolor="#163c63", linewidth=0.6, zorder=3, label="Teacher → Real DFT (1,616)")
    b3 = ax_d.bar(ells + w, deep_scratch, width=w, color="#084594", edgecolor="#041e42", linewidth=0.6, zorder=3, label="Direct real DFT (1,616 scratch)")

    import matplotlib.patheffects as pe
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            txt = ax_d.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.1,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.3,
                color="#1a1a1a",
                zorder=5,
            )
            txt.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])

    ax_d.set_xticks(ells)
    ax_d.set_xticklabels(ell_labels)
    ax_d.set_ylabel("Deep-block share B5–B7 (%)")
    ax_d.set_ylim(0, 69)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), handlelength=1.2, columnspacing=1.0, fontsize=6.8)
    ax_d.set_title("Real DFT shifts weight to deep blocks (B5–B7)", pad=6)

    # Panel e: Depth profile for ell=1 showing shallow shortcut vs U-shaped real DFT
    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.text(
        -0.22,
        1.14,
        "e",
        transform=ax_e.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
    )
    x = np.arange(1, 8)
    ax_e.axhline(100.0 / 7.0, color="#8C969E", linestyle=":", linewidth=0.85, zorder=1)
    ax_e.plot(x, mat_teacher[1] * 100.0, "o--", color="#6baed6", markersize=3.8, linewidth=1.3, zorder=3, label=r"Zero-DFT ($\ell=1$)")
    ax_e.plot(x, mat_ft[1] * 100.0, "s-", color="#2171b5", markersize=3.8, linewidth=1.4, zorder=4, label=r"Teacher→DFT ($\ell=1$)")
    ax_e.plot(x, mat_scratch[1] * 100.0, "D-", color="#08306b", markersize=3.8, linewidth=1.6, zorder=5, label=r"Direct DFT ($\ell=1$)")
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(col_labels)
    ax_e.set_xlabel("EqV3 OMat-G block depth")
    ax_e.set_ylabel("Weight (%)")
    ax_e.set_ylim(0, 48)
    for side in ("top", "right", "bottom", "left"):
        ax_e.spines[side].set_visible(True)
        ax_e.spines[side].set_linewidth(0.75)
        ax_e.spines[side].set_color("#1a1a1a")
    ax_e.tick_params(direction="in", top=True, right=True)
    ax_e.legend(frameon=False, loc="upper right", handlelength=1.4, fontsize=6.4)
    ax_e.set_title(r"Dipole ($\ell=1$) U-shaped profile", pad=6)

    pdf_path = HERE / "fig_depth_attnres.pdf"
    png_path = HERE / "fig_depth_attnres.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if args.extra_pdf_dir is not None:
        args.extra_pdf_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.extra_pdf_dir / "fig_depth_attnres.pdf", bbox_inches="tight")
        fig.savefig(args.extra_pdf_dir / "ed_attnres_probe.pdf", bbox_inches="tight")
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
