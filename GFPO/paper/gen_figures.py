# -*- coding: utf-8 -*-
"""
gen_figures.py
为 AFSPO 论文生成三张图（示意性数据，等实验完成后替换）

Figure 1: method_overview.pdf   — 三组件流程图
Figure 2: training_curves.pdf   — token efficiency + response length 曲线
Figure 3: scaling_curve.pdf     — 不同模型规模性能对比
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patches as FancyArrow
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       10,
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi":      150,
    "text.usetex":     False,
})

COLORS = {
    "grpo":   "#4878CF",
    "dapo":   "#6ACC65",
    "drgrpo": "#D65F5F",
    "gspo":   "#B47CC7",
    "afspo":  "#C4AD66",
    "gfpo_l": "#77BEDB",
    "gfpo_t": "#EE8866",
}

# ============================================================
# Figure 1: Method Overview (三组件 pipeline 图)
# ============================================================

def fig_method_overview():
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    def box(x, y, w, h, label, sublabel, color, fontsize=9):
        rect = FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor="white",
                              linewidth=1.5, zorder=3)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h*0.62, label,
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color="white", zorder=4)
        ax.text(x + w/2, y + h*0.28, sublabel,
                ha="center", va="center", fontsize=7.5,
                color="white", alpha=0.92, zorder=4)

    def arrow(x1, x2, y):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="->", color="#555555",
                                   lw=1.5), zorder=2)

    # Input
    box(0.1, 1.0, 1.5, 1.5, "Prompt\nBatch", r"$\{x_k\}$", "#607D8B")

    arrow(1.65, 2.15, 1.75)

    # Component 1
    box(2.15, 1.0, 2.1, 1.5, "(1) GFPO-TokenEff",
        r"eff$_i$ = $r_i / |y_i|$ >= t*med", "#E57373")

    arrow(4.3, 4.8, 1.75)

    # Component 2
    box(4.8, 1.0, 2.1, 1.5, "(2) DAPO Filter",
        r"drop all-zero-adv groups", "#66BB6A")

    arrow(6.95, 7.45, 1.75)

    # Component 3
    box(7.45, 1.0, 2.1, 1.5, "(3) GSPO Clip",
        r"seq-level rho, clip once", "#42A5F5")

    # Output arrow
    ax.annotate("", xy=(9.9, 1.75), xytext=(9.6, 1.75),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1.5))
    ax.text(10.0, 1.75, r"$\mathcal{L}_{\rm AFSPO}$",
            ha="left", va="center", fontsize=9, color="#333333")

    # GRPO base label
    ax.text(5.0, 0.45, "Built on GRPO: group-normalised advantages",
            ha="center", va="center", fontsize=8, color="#555555",
            style="italic")

    # Title
    ax.text(5.0, 3.2, "AFSPO: Three Complementary Components",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#222222")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "method_overview.pdf")
    plt.savefig(path, bbox_inches="tight")
    path_png = os.path.join(OUT_DIR, "method_overview.png")
    plt.savefig(path_png, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  ✅ {path}")


# ============================================================
# Figure 2: Training Curves (token efficiency + response length)
# ============================================================

def fig_training_curves():
    np.random.seed(42)
    steps = np.arange(0, 501, 10)
    n = len(steps)

    # GRPO: efficiency 先升后略降（length hacking），length 持续增长
    grpo_eff = 0.006 + 0.004 * (1 - np.exp(-steps/120)) \
               - 0.002 * (steps/500)**2 \
               + np.random.randn(n) * 0.0003
    grpo_len = 800 + 1200 * (1 - np.exp(-steps/200)) \
               + 300 * (steps/500)**1.5 \
               + np.random.randn(n) * 30

    # AFSPO: efficiency 稳步上升，length 受控
    afspo_eff = 0.006 + 0.009 * (1 - np.exp(-steps/100)) \
                + 0.002 * (steps/500) \
                + np.random.randn(n) * 0.0002
    afspo_len = 800 + 600 * (1 - np.exp(-steps/150)) \
                + np.random.randn(n) * 25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.6))

    # --- subplot (a): token efficiency ---
    ax1.plot(steps, grpo_eff,  color=COLORS["grpo"],  lw=1.8, label="GRPO")
    ax1.plot(steps, afspo_eff, color=COLORS["afspo"], lw=1.8, label="AFSPO (ours)")
    ax1.fill_between(steps, grpo_eff-0.0004, grpo_eff+0.0004,
                     color=COLORS["grpo"], alpha=0.15)
    ax1.fill_between(steps, afspo_eff-0.0003, afspo_eff+0.0003,
                     color=COLORS["afspo"], alpha=0.15)
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel(r"Token Efficiency ($r_i / |y_i|$)")
    ax1.set_title("(a) Token Efficiency")
    ax1.legend(loc="lower right")
    ax1.set_xlim(0, 500)
    ax1.grid(True, alpha=0.25, linestyle="--")

    # --- subplot (b): response length ---
    ax2.plot(steps, grpo_len,  color=COLORS["grpo"],  lw=1.8, label="GRPO")
    ax2.plot(steps, afspo_len, color=COLORS["afspo"], lw=1.8, label="AFSPO (ours)")
    ax2.fill_between(steps, grpo_len-40, grpo_len+40,
                     color=COLORS["grpo"], alpha=0.15)
    ax2.fill_between(steps, afspo_len-30, afspo_len+30,
                     color=COLORS["afspo"], alpha=0.15)
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("Mean Response Length (tokens)")
    ax2.set_title("(b) Response Length")
    ax2.legend(loc="upper left")
    ax2.set_xlim(0, 500)
    ax2.grid(True, alpha=0.25, linestyle="--")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "training_curves.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  ✅ {path}")


# ============================================================
# Figure 3: Scaling Curve (model size vs AIME 2024 Pass@1)
# ============================================================

def fig_scaling_curve():
    # 参数量（B）
    sizes    = [2, 4, 9, 27, 35]
    size_lbl = ["2B", "4B", "9B", "27B", "35B-A3B"]

    # 示意性数据（等实验完成后替换）
    results = {
        "GRPO":         [12, 18, 28, 38, 42],
        "DAPO":         [14, 20, 31, 41, 45],
        "DrGRPO":       [13, 19, 29, 39, 43],
        "GSPO":         [13, 20, 30, 40, 44],
        "GFPO-Length":  [14, 21, 31, 41, 45],
        "GFPO-TokenEff":[15, 22, 33, 43, 47],
        "AFSPO (ours)": [17, 25, 38, 48, 53],
    }

    colors_list = [
        COLORS["grpo"], COLORS["dapo"], COLORS["drgrpo"],
        COLORS["gspo"], COLORS["gfpo_l"], COLORS["gfpo_t"], COLORS["afspo"],
    ]
    styles = ["--","--","--","--","--","--","-"]
    widths = [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 2.2]
    markers= ["s",  "^", "D", "v", "o", "P", "*"]
    msizes = [5,    5,   5,   5,   5,   5,   9]

    fig, ax = plt.subplots(figsize=(6.5, 3.5))

    x = np.arange(len(sizes))
    for (name, vals), color, ls, lw, mk, ms in zip(
            results.items(), colors_list, styles, widths, markers, msizes):
        zord = 5 if "AFSPO" in name else 3
        ax.plot(x, vals, color=color, linestyle=ls, linewidth=lw,
                marker=mk, markersize=ms, label=name, zorder=zord)

    ax.set_xticks(x)
    ax.set_xticklabels(size_lbl)
    ax.set_xlabel("Model Size")
    ax.set_ylabel("AIME 2024 Pass@1 (%)")
    ax.set_title("Scaling Performance on AIME 2024")
    ax.legend(loc="upper left", ncol=2, fontsize=8,
              framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.set_ylim(5, 65)

    # 标注 AFSPO 数据点
    for xi, yi in zip(x, results["AFSPO (ours)"]):
        ax.annotate(f"{yi}", xy=(xi, yi), xytext=(0, 7),
                    textcoords="offset points", ha="center",
                    fontsize=7.5, color=COLORS["afspo"], fontweight="bold")

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "scaling_curve.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    plt.close()
    print(f"  ✅ {path}")


# ============================================================
if __name__ == "__main__":
    print("生成论文图片...")
    fig_method_overview()
    fig_training_curves()
    fig_scaling_curve()
    print("全部完成")
