import os, pickle, numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
OUT = os.path.join(EXP, "Figures")
NAVY, GREY, LINE, INK = ("#1F3A5F", "#3A4756", "#9FACBA", "#101A24")
C_MAX, C_KNEE, C_MIN = ("#2E7D32", "#1B6FA8", "#C0392B")
S = 8.0


def frame(a):
    [(s.set_color(LINE), s.set_linewidth(0.9)) for s in a.spines.values()]


def pick(F, mode):
    f1, nf = (-F[:, 0], F[:, 1])
    red = F[:, 2] if F.shape[1] > 2 else np.zeros(len(f1))
    if mode == "max":
        return int(np.lexsort((red, nf, -f1))[0])
    if mode == "min":
        return int(np.lexsort((red, -f1, nf))[0])
    rng = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    return int(np.argmin(np.sqrt((1 - rng(f1)) ** 2 + rng(nf) ** 2 + rng(red) ** 2)))


FR = {}
for c in ("C1", "C2", "C3", "C4"):
    FR[c] = pickle.load(
        open(os.path.join(R, "nb5_cache", f"outer_seed42_fold0_pop300_gen100_k3_{c}.pkl"), "rb")
    )["front_F"]
FR["PRISM-MOS"] = pickle.load(
    open(
        os.path.join(R, "nb6_cache", "outer_seed42_fold0_pop300_gen100_k3_C4_ws_rep_strict.pkl"),
        "rb",
    )
)["front_F"]
fig, axs = plt.subplots(3, 2, figsize=(5.45, 5.6))
fig.subplots_adjust(left=0.105, right=0.975, top=0.965, bottom=0.08, wspace=0.26, hspace=0.46)
cm = plt.get_cmap("Blues_r")
allred = np.concatenate([FR[c][:, 2] for c in FR if FR[c].shape[1] > 2])
vmin, vmax = (allred.min(), allred.max())
names = ["C1", "C2", "C3", "C4", "PRISM-MOS"]
sc = None
for a, nme, let in zip(axs.flat, names, "abcde"):
    F = FR[nme]
    nf, f1 = (F[:, 1], -F[:, 0])
    if F.shape[1] > 2:
        sc = a.scatter(
            nf, f1, c=F[:, 2], cmap="Blues", vmin=vmin, vmax=vmax, s=10, edgecolor="none", zorder=2
        )
    else:
        a.scatter(nf, f1, color="#B8C2CC", s=10, edgecolor="none", zorder=2)
    for mode, col, mk in (("max", C_MAX, "*"), ("knee", C_KNEE, "D")):
        i = pick(F, mode)
        a.scatter(
            nf[i],
            f1[i],
            s=46 if mk == "*" else 20,
            marker=mk,
            color=col,
            edgecolor=INK,
            linewidth=0.6,
            zorder=4,
        )
    a.set_title(f"{nme}", fontsize=8.4, fontweight="bold", color=NAVY, pad=3)
    a.set_xlim(3, 32)
    a.set_ylim(0.74, 0.965)
    a.set_yticks([0.75, 0.85, 0.95])
    a.set_yticklabels(["0.75", "0.85", "0.95"])
    a.set_xticks([5, 10, 15, 20, 25, 30])
    a.tick_params(labelsize=S, length=2.5, pad=1.5)
    frame(a)
    a.grid(color="#E3E8EE", lw=0.6, zorder=0)
    a.text(
        0.04,
        0.05,
        let,
        transform=a.transAxes,
        fontsize=S,
        fontweight="bold",
        color="white",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc=NAVY, ec="none"),
        zorder=6,
    )
    if let in "bcde" or let == "a":
        pass
for a in (axs[1, 0], axs[1, 1], axs[2, 0]):
    a.set_xlabel("selected features", fontsize=S, labelpad=1.5)
for a in axs[:, 0]:
    a.set_ylabel("inner macro-F$_1$", fontsize=S, labelpad=1.5)
ax6 = axs[2, 1]
ax6.axis("off")
ax6.legend(
    handles=[
        Line2D(
            [], [], marker="*", ls="", color=C_MAX, mec=INK, mew=0.6, ms=8, label="max-F$_1$ pick"
        ),
        Line2D(
            [], [], marker="D", ls="", color=C_KNEE, mec=INK, mew=0.6, ms=4.5, label="knee pick"
        ),
        Line2D(
            [], [], marker="o", ls="", color="#B8C2CC", ms=4, label="no redundancy\nobjective (C1)"
        ),
    ],
    loc="upper left",
    frameon=False,
    fontsize=S,
    handletextpad=0.3,
    labelspacing=0.5,
    borderaxespad=0,
    bbox_to_anchor=(0.02, 1.0),
)
cax = fig.add_axes([0.64, 0.125, 0.3, 0.018])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
cb.set_ticks([round(vmin, 2) + 0.01, round(vmax, 2) - 0.01])
cb.ax.tick_params(labelsize=S, length=2, pad=1.5)
cb.outline.set_edgecolor(LINE)
fig.text(0.79, 0.152, "M-PCC redundancy", fontsize=S, ha="center", va="bottom", color=INK)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"ablation_pareto_fronts.{nm}"), dpi=600, facecolor="white")
plt.close(fig)
D = pd.read_csv(os.path.join(R, "nb7_selection_modes_folds.csv"))
D = D[D["mode"] == "max"]
order = ["C1", "C2", "C3", "C4", "PRISM-MOS, non-strict", "PRISM-MOS"]
fig, ax = plt.subplots(figsize=(5.45, 2.8))
fig.subplots_adjust(left=0.3, right=0.985, top=0.97, bottom=0.27)
for k, c in enumerate(order):
    v = D[D.config == c].sort_values("fold").macro_f1.to_numpy()
    yy = len(order) - 1 - k
    ax.add_patch(
        plt.Rectangle(
            (v.mean() - v.std(), yy - 0.22),
            2 * v.std(),
            0.44,
            fc="#E4ECF5" if c != "PRISM-MOS" else "#F8E3D2",
            ec="none",
            zorder=1,
        )
    )
    ax.scatter(
        v,
        np.full(5, yy) + np.linspace(-0.12, 0.12, 5),
        s=14,
        color=NAVY if c != "PRISM-MOS" else "#D55E00",
        zorder=3,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.plot([v.mean()] * 2, [yy - 0.28, yy + 0.28], color=INK, lw=1.6, zorder=4)
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order[::-1], fontsize=S)
ax.get_yticklabels()[0].set_fontweight("bold")
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xlim(0.82, 0.97)
ax.set_xlabel("macro-F$_1$ on the held-out patients of each fold", fontsize=S, labelpad=2)
ax.tick_params(labelsize=S, length=2.5, pad=1.5)
frame(ax)
ax.grid(axis="x", color="#E3E8EE", lw=0.6, zorder=0)
fig.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color=NAVY, ms=4, label="one fold"),
        Line2D([], [], color=INK, lw=1.6, label="mean"),
        plt.Rectangle((0, 0), 1, 1, fc="#E4ECF5", label="mean $\\pm$ SD"),
    ],
    loc="lower center",
    frameon=False,
    fontsize=S,
    ncol=3,
    columnspacing=1.6,
    handletextpad=0.4,
    bbox_to_anchor=(0.64, 0.0),
)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"ablation_stability.{nm}"), dpi=600, facecolor="white")
plt.close(fig)
F = FR["PRISM-MOS"]
vals = np.column_stack([-F[:, 0], F[:, 1], F[:, 2]])
lo, hi = (vals.min(0), vals.max(0))
Z = (vals - lo) / (hi - lo + 1e-12)
Zp = Z.copy()
Zp[:, 1] = 1 - Z[:, 1]
Zp[:, 2] = 1 - Z[:, 2]
fig = plt.figure(figsize=(5.45, 3.55))
ax = fig.add_axes([0.07, 0.4, 0.86, 0.5])
for z in Zp:
    ax.plot(range(3), z, color="#C9D2DB", lw=0.5, alpha=0.9, zorder=1)
for mode, col, lab in (
    ("min", C_MIN, "fewest features"),
    ("knee", C_KNEE, "knee pick"),
    ("max", C_MAX, "max-F$_1$ pick"),
):
    i = pick(F, mode)
    ax.plot(
        range(3),
        Zp[i],
        color=col,
        lw=1.9,
        marker="o",
        ms=4.5,
        zorder=3,
        label=f"{lab}: {vals[i, 1]:.0f} feat., F$_1$ {vals[i, 0]:.3f}, red. {vals[i, 2]:.3f}",
    )
ax.set_xlim(-0.12, 2.12)
ax.set_ylim(-0.05, 1.05)
ax.set_xticks(range(3))
ax.set_xticklabels(
    [
        "inner macro-F$_1$\n(higher is better)",
        "selected features\n(fewer is better)",
        "M-PCC redundancy\n(lower is better)",
    ],
    fontsize=S,
)
ax.tick_params(axis="x", length=0, pad=17)
ax.set_yticks([])
[ax.axvline(x, color=LINE, lw=1.0, zorder=0) for x in range(3)]
for x, (a_, b_, fmt) in enumerate(
    [(hi[0], lo[0], "{:.2f}"), (lo[1], hi[1], "{:.0f}"), (lo[2], hi[2], "{:.2f}")]
):
    ax.text(x, 1.075, fmt.format(a_), ha="center", va="bottom", fontsize=S, color=GREY)
    ax.text(x, -0.075, fmt.format(b_), ha="center", va="top", fontsize=S, color=GREY)
for s in ax.spines.values():
    s.set_visible(False)
fig.legend(
    *ax.get_legend_handles_labels(),
    loc="lower left",
    bbox_to_anchor=(0.07, 0.0),
    frameon=False,
    fontsize=S,
    labelspacing=0.5,
    handlelength=1.6,
)
for nm in ("png", "pdf", "svg"):
    fig.savefig(
        os.path.join(OUT, f"ablation_parallel_coordinates.{nm}"), dpi=600, facecolor="white"
    )
for nme in names:
    Fq = FR[nme]
    print(
        nme,
        "front size",
        len(Fq),
        "max-pick feats",
        int(Fq[pick(Fq, "max"), 1]),
        "inner F1 %.3f" % -Fq[pick(Fq, "max"), 0],
        "| knee feats",
        int(Fq[pick(Fq, "knee"), 1]),
    )
fig.canvas.draw()
mn = min(
    (t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip())
)
print("pcp smallest font", mn)
