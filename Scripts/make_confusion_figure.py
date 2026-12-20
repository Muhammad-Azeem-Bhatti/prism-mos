import os, numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "Figures")
NAVY, INK, LINE = ("#1F3A5F", "#101A24", "#9FACBA")
d = pd.read_csv(os.path.join(EXP, "Results", "nb5_ablation_confusion_matrices.csv"))
d = d[d.config == "C4_ws_rep_strict"]
M = d[["pred_Meningioma", "pred_Glioma", "pred_Pituitary"]].to_numpy(float)
names = ["Meningioma", "Glioma", "Pituitary"]
P = M / M.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(3.7, 3.0))
fig.subplots_adjust(left=0.27, right=0.985, top=0.975, bottom=0.185)
ax.imshow(P, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(3):
    for j in range(3):
        ax.text(
            j,
            i,
            f"{P[i, j] * 100:.1f}%\n{int(M[i, j])}",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold" if i == j else "normal",
            color="white" if P[i, j] > 0.5 else INK,
            linespacing=1.1,
        )
ax.set_xticks(range(3))
ax.set_xticklabels(names, fontsize=8)
ax.set_yticks(range(3))
ax.set_yticklabels([f"{n}\n(n = {int(M[i].sum()):,})" for i, n in enumerate(names)], fontsize=8)
ax.set_xlabel("predicted class", fontsize=8, labelpad=3)
ax.set_ylabel("true class", fontsize=8, labelpad=3)
ax.tick_params(length=0, pad=2)
[(s.set_color(LINE), s.set_linewidth(0.9)) for s in ax.spines.values()]
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"heldout_confusion_matrix.{nm}"), dpi=600, facecolor="white")
fig.canvas.draw()
print(
    "smallest font",
    min(
        (
            t.get_fontsize()
            for t in fig.findobj(plt.Text)
            if t.get_visible() and t.get_text().strip()
        )
    ),
    "| size cm",
    3.7 * 2.54,
    3.0 * 2.54,
)
