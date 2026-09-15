"""Draw the Qwen3-30B-A3B decoder-only architecture in the visual style of
Figure 1 of "Attention Is All You Need".

The figure borrows the paper's conventions (pastel rounded boxes, a gray
repetition container with an N-times label, and side residual arrows)
while depicting the real pre-norm Qwen3-MoE structure: RMSNorm before
each sublayer, grouped-query attention with QK-Norm + RoPE inside the
attention block, and a top-8-of-128 expert MoE feed-forward block. Model
dimensions are kept out of the figure; the README carries them in a
parameter table next to the image.

Usage:
    python scripts/draw_qwen3_a3b_architecture.py \
        --png-out assets/qwen3_a3b_architecture.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[1]

GREEN = "#cde5c4"
BLUE = "#b8d9ea"
ORANGE = "#f6c78e"
PINK = "#f3c3cd"
PURPLE = "#c9c6dd"
GRAY = "#d8d8d8"
WHITE = "#ffffff"
INK = "black"
MUTED = "#444444"

XLIM = (21.0, 84.5)
YLIM = (5.0, 136.5)
FIG_W_IN = 5.4

XC = 50.0


class Canvas:
    """Thin wrapper holding the axes plus a pt-to-data-unit factor."""

    def __init__(self):
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["DejaVu Serif"]
        y_span = YLIM[1] - YLIM[0]
        x_span = XLIM[1] - XLIM[0]
        self.fig = plt.figure(figsize=(FIG_W_IN, FIG_W_IN * y_span / x_span))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(*XLIM)
        self.ax.set_ylim(*YLIM)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.units_per_inch = y_span / (FIG_W_IN * y_span / x_span)
        self.units_per_pt = self.units_per_inch / 72.0

    def box(self, cx, cy, w, h, face, rounding=1.0, lw=1.2, ec=INK, z=3):
        self.ax.add_patch(
            FancyBboxPatch(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rounding}",
                facecolor=face,
                edgecolor=ec,
                linewidth=lw,
                zorder=z,
            )
        )

    def stack(self, cx, cy, lines, z=5):
        """Stack text lines vertically, centered on (cx, cy).

        Each entry is (text, fontsize) or (text, fontsize, color, weight).
        """
        heights = [size * 1.55 * self.units_per_pt for _, size, *_ in lines]
        top = cy + sum(heights) / 2
        for line, h in zip(lines, heights):
            text, size, *rest = line
            color = rest[0] if rest else INK
            weight = rest[1] if len(rest) > 1 else "normal"
            self.ax.text(
                cx,
                top - h / 2,
                text,
                ha="center",
                va="center",
                fontsize=size,
                color=color,
                fontweight=weight,
                zorder=z,
            )
            top -= h

    def label(self, x, y, text, size=10, color=INK, weight="normal",
              ha="center", va="center", rotation=0, z=5):
        self.ax.text(
            x, y, text, ha=ha, va=va, fontsize=size, color=color,
            fontweight=weight, rotation=rotation, zorder=z,
        )

    def arrow(self, p1, p2, ls="-", lw=1.1, color=INK, z=2):
        self.ax.add_patch(
            FancyArrowPatch(
                p1, p2,
                arrowstyle="-|>",
                mutation_scale=9,
                lw=lw,
                color=color,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=z,
            )
        )

    def polyline(self, points, ls="-", lw=1.1, color=INK, z=2):
        xs, ys = zip(*points)
        self.ax.add_line(
            Line2D(xs, ys, linestyle=ls, lw=lw, color=color,
                   solid_capstyle="round", zorder=z)
        )

    def dot(self, x, y, z=4):
        self.ax.plot(
            [x], [y], marker="o", markersize=3.0, color=INK,
            markeredgecolor=INK, zorder=z, linestyle="none",
        )

    def add_node(self, cx, cy, r=1.6):
        """Explicit residual-add node: a circled plus on the main line."""
        self.ax.add_patch(
            Circle((cx, cy), r, facecolor=WHITE, edgecolor=INK,
                   lw=1.2, zorder=3.5)
        )
        half = 0.75 * r
        self.ax.add_line(
            Line2D([cx - half, cx + half], [cy, cy], color=INK,
                   lw=1.2, zorder=4)
        )
        self.ax.add_line(
            Line2D([cx, cx], [cy - half, cy + half], color=INK,
                   lw=1.2, zorder=4)
        )

    def rope_icon(self, cx, cy, r=1.4):
        """Rotary-position icon: a sine in a circle plus a rotation arrow."""
        self.ax.add_patch(
            Circle((cx, cy), r, facecolor=WHITE, edgecolor=INK,
                   lw=1.1, zorder=3.5)
        )
        angle = np.linspace(-math.pi, math.pi, 41)
        self.ax.add_line(
            Line2D(
                cx + 0.6 * r * np.sin(angle),
                cy + 0.72 * r * angle / math.pi,
                color=INK, lw=0.9, zorder=4,
            )
        )
        start = (
            cx + 2.05 * math.cos(math.radians(-15.0)),
            cy + 2.05 * math.sin(math.radians(-15.0)),
        )
        end = (
            cx + 2.05 * math.cos(math.radians(195.0)),
            cy + 2.05 * math.sin(math.radians(195.0)),
        )
        self.ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle="-|>",
                mutation_scale=7,
                lw=0.9,
                color=MUTED,
                connectionstyle="arc3,rad=-1.15",
                shrinkA=0,
                shrinkB=0,
            ),
        )


def build_figure():
    c = Canvas()
    ax = c.ax

    # ---- bottom: inputs and embedding ------------------------------------
    c.label(XC, 8.0, "Inputs", 11)
    c.arrow((XC, 9.4), (XC, 11.5))
    c.box(XC, 14.0, 30, 5, PINK)
    c.stack(XC, 14.0, [("Embedding", 11), ("vocab 151,936", 6.5, MUTED)])
    c.arrow((XC, 16.5), (XC, 24.0))

    # ---- gray repetition container ---------------------------------------
    c.box(XC, 67.15, 48, 86.3, GRAY, rounding=2.5, lw=1.3, ec="#333333", z=1)
    c.label(77.3, 67.0, "× 48", 13)

    # residual 1 branches before the input RMSNorm
    c.dot(XC, 27.0)
    c.polyline([(XC, 24.0), (XC, 27.0)])
    c.polyline([(XC, 27.0), (28.5, 27.0), (28.5, 69.4)])
    c.arrow((28.5, 69.4), (48.4, 69.4))

    # ---- attention sublayer ----------------------------------------------
    c.arrow((XC, 27.0), (XC, 29.0))
    c.box(XC, 31.0, 22, 4, GREEN)
    c.stack(XC, 31.0, [("RMS Norm", 10)])

    c.arrow((XC, 33.0), (XC, 36.0))
    c.box(XC, 51.2, 38, 30.4, ORANGE, rounding=1.8, lw=1.2, z=2)

    # input fans into the q/k/v projections
    c.polyline([(XC, 36.0), (XC, 37.4)])
    for x1 in (38.0, 50.0, 62.0):
        c.arrow((XC, 37.4), (x1, 38.2))
    for cx, name in ((38.0, "Q proj"), (50.0, "K proj"), (62.0, "V proj")):
        c.box(cx, 40.45, 9, 4.5, WHITE)
        c.stack(cx, 40.45, [(name, 8)])

    # per-head q/k RMSNorm, then rotary embedding applied on the q/k paths
    for cx, name in ((38.0, "Q-Norm"), (50.0, "K-Norm")):
        c.arrow((cx, 42.7), (cx, 44.5))
        c.box(cx, 46.25, 9, 3.5, GREEN)
        c.stack(cx, 46.25, [(name, 7.5)])
        c.arrow((cx, 48.0), (cx, 49.0))
        c.rope_icon(cx, 50.4)
        c.arrow((cx, 51.8), (cx, 53.1))
    c.label(44.0, 50.4, "RoPE", 8)
    c.arrow((62.0, 42.7), (62.0, 53.1))

    c.box(XC, 56.35, 26, 6.5, WHITE)
    c.stack(
        XC,
        56.35,
        [
            ("Grouped-Query", 9.5),
            ("Attention", 9.5),
            ("32 Q · 4 KV · head-dim 128", 6, MUTED),
        ],
    )
    c.arrow((XC, 59.6), (XC, 61.4))
    c.box(XC, 63.4, 14, 4, WHITE)
    c.stack(XC, 63.4, [("O proj", 8.5)])

    # residual 1 adds after attention
    c.polyline([(XC, 65.4), (XC, 66.4), (XC, 67.8)])
    c.add_node(XC, 69.4)

    # ---- MoE sublayer ------------------------------------------------------
    c.arrow((XC, 71.0), (XC, 73.0))
    c.dot(XC, 72.0)
    c.polyline([(XC, 72.0), (72.0, 72.0), (72.0, 107.2)])
    c.arrow((72.0, 107.2), (51.6, 107.2))

    c.box(XC, 75.0, 22, 4, GREEN)
    c.stack(XC, 75.0, [("RMS Norm", 10)])

    c.arrow((XC, 77.0), (XC, 80.9))
    c.box(XC, 92.55, 40, 23.3, BLUE, rounding=1.8, lw=1.2, z=2)
    c.label(32.2, 103.4, "MoE Feed Forward", 8.5, ha="left", weight="bold")

    c.arrow((XC, 80.9), (XC, 82.9))
    c.box(XC, 85.15, 18, 4.5, WHITE)
    c.stack(
        XC,
        85.15,
        [("Router", 9), ("2048 → 128 · softmax top-8", 6, MUTED)],
    )

    expert_xs = (36.75, 47.25, 55.0, 62.75)
    fan_out_xs = (44.0, 48.0, 52.0, 56.0)
    for x0, x1 in zip(fan_out_xs, expert_xs):
        c.arrow((x0, 87.4), (x1, 90.9))
    c.box(36.75, 93.9, 8.5, 6, WHITE)
    c.stack(36.75, 93.9, [("Expert 0", 7.5)])
    c.box(47.25, 93.9, 8.5, 6, WHITE)
    c.stack(47.25, 93.9, [("Expert 1", 7.5)])
    c.box(55.0, 93.9, 4.0, 6, WHITE)
    c.stack(55.0, 93.9, [("…", 11)])
    c.box(62.75, 93.9, 8.5, 6, WHITE)
    c.stack(62.75, 93.9, [("Expert 127", 7.5)])

    for x0 in expert_xs:
        c.arrow((x0, 96.9), (XC, 98.1))
    c.box(XC, 100.3, 20, 4.5, WHITE)
    c.stack(
        XC,
        100.3,
        [("Weighted Combine", 8.5), ("gate weights from router", 6, MUTED)],
    )

    # router gate weights bypassing the expert row
    c.polyline(
        [(59.0, 85.15), (68.3, 85.15), (68.3, 100.3)],
        ls="--", lw=0.9, color=MUTED,
    )
    c.arrow((68.3, 100.3), (60.0, 100.3), ls="--", lw=0.9, color=MUTED)

    # residual 2 adds after the MoE block
    c.polyline([(XC, 104.2), (XC, 105.6)])
    c.add_node(XC, 107.2)

    # ---- top: final norm, LM head, softmax --------------------------------
    c.arrow((XC, 108.8), (XC, 112.3))
    c.box(XC, 114.3, 22, 4, GREEN)
    c.stack(XC, 114.3, [("RMS Norm", 10)])

    c.arrow((XC, 116.3), (XC, 118.3))
    c.box(XC, 120.8, 28, 5, PURPLE)
    c.stack(XC, 120.8, [("Linear", 11), ("LM head · tied embeddings", 6.5, MUTED)])

    c.arrow((XC, 123.3), (XC, 125.3))
    c.box(XC, 127.3, 22, 4, GREEN)
    c.stack(XC, 127.3, [("Softmax", 10)])

    c.arrow((XC, 129.3), (XC, 131.2))
    c.stack(XC, 132.6, [("Output", 11), ("Probabilities", 11)])
    return c


def main():
    parser = argparse.ArgumentParser(
        description="Draw the Qwen3-30B-A3B architecture "
        "in the style of the Transformer paper's Figure 1."
    )
    parser.add_argument(
        "--png-out",
        type=Path,
        default=REPO_ROOT / "assets" / "qwen3_a3b_architecture.png",
        help="output PNG path (default: assets/qwen3_a3b_architecture.png)",
    )
    parser.add_argument(
        "--pdf-out",
        type=Path,
        default=REPO_ROOT / "assets" / "qwen3_a3b_architecture.pdf",
        help="output PDF path; pass an empty string to skip",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    args = parser.parse_args()

    figure = build_figure()
    args.png_out.parent.mkdir(parents=True, exist_ok=True)
    figure.fig.savefig(args.png_out, dpi=args.dpi)
    print(f"wrote {args.png_out}")
    if str(args.pdf_out):
        figure.fig.savefig(args.pdf_out)
        print(f"wrote {args.pdf_out}")


if __name__ == "__main__":
    main()
