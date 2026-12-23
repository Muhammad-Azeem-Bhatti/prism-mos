import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
OUT = os.path.join(EXP, "Figures")
NAVY, GREY, LINE, INK = "#1F3A5F", "#3A4756", "#9FACBA", "#101A24"
S = 8.0
COL = {
    "C1": "#7A8794",
    "C2": "#1B6FA8",
    "C3": "#2E9E8F",
    "C4": "#D9701A",
    "C4_ws_rep_strict": "#1F3A5F",
}
LAB = {"C1": "C1", "C2": "C2", "C3": "C3", "C4": "C4", "C4_ws_rep_strict": "PRISM-MOS"}
H = pd.read_csv(os.path.join(R, "nb8_convergence_history.csv"))


def frame(a):
    for s in a.spines.values():
        s.set_color(LINE)
        s.set_linewidth(0.9)


fig, axs = plt.subplots(1, 2, figsize=(5.45, 2.75))
fig.subplots_adjust(left=0.105, right=0.962, top=0.965, bottom=0.30, wspace=0.30)
for a, col, yl, let in zip(
    axs, ("best_inner_f1", "hypervolume"), ("best inner macro-F$_1$", "hypervolume"), "ab"
):
    for cfg in COL:
        s = H[H.config == cfg].groupby("gen")[col]
        mean, lo, hi = s.mean(), s.min(), s.max()
        ok = mean.notna()
        a.fill_between(mean.index[ok], lo[ok], hi[ok], color=COL[cfg], alpha=0.16, lw=0)
        a.plot(mean.index[ok], mean[ok], color=COL[cfg], lw=1.4, solid_capstyle="round")
    a.set_xlim(0, 100)
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("generation", fontsize=S, labelpad=1.5)
    a.set_ylabel(yl, fontsize=S, labelpad=1.5)
    a.tick_params(labelsize=S, length=2.5, pad=1.5)
    frame(a)
    a.grid(color="#E3E8EE", lw=0.6, zorder=0)
    a.text(
        0.04,
        0.95,
        let,
        transform=a.transAxes,
        fontsize=S,
        fontweight="bold",
        color="white",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc=NAVY, ec="none"),
        zorder=6,
    )
axs[0].set_ylim(0.70, 0.96)
axs[1].set_ylim(-0.02, 0.80)
fig.legend(
    handles=[Line2D([], [], color=COL[c], lw=1.6, label=LAB[c]) for c in COL],
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=S,
    handlelength=1.6,
    columnspacing=1.2,
    bbox_to_anchor=(0.5, 0.0),
)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"convergence_curves.{nm}"), dpi=600, facecolor="white")
print("saved")
