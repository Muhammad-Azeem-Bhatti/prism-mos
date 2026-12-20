import os, numpy as np, pandas as pd, re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "Figures")
NAVY, GREY, LINE, INK = ("#1F3A5F", "#3A4756", "#9FACBA", "#101A24")
DEEP, RAD = ("#B5588C", "#0F8B7A")
D = pd.read_csv(os.path.join(EXP, "Results", "nb7_weights_per_fold.csv"))


def label(f):
    if f.startswith("resnet_"):
        return f"ResNet-50 feature {f.split('_')[1]}"
    img, cls, nm = f.split("_", 2)
    img = "original" if img == "original" else f"LoG {re.search('sigma-(\\d)', img).group(1)} mm"
    cl = {
        "firstorder": "first-order",
        "glcm": "GLCM",
        "glrlm": "GLRLM",
        "gldm": "GLDM",
        "glszm": "GLSZM",
        "ngtdm": "NGTDM",
    }[cls]
    return f"{nm} ({cl}, {img})"


def frame(a):
    [(s.set_color(LINE), s.set_linewidth(0.9)) for s in a.spines.values()]


S = 8.0
fig = plt.figure(figsize=(5.45, 5.15))
a1 = fig.add_axes([0.095, 0.705, 0.38, 0.235])
a2 = fig.add_axes([0.615, 0.705, 0.37, 0.235])
a3 = fig.add_axes([0.505, 0.115, 0.48, 0.435])
cnt = D.groupby(["fold", "origin"]).size().unstack().fillna(0)
a1.bar(cnt.index, cnt["deep"], color=DEEP, width=0.62, label="ResNet-50 (deep)", zorder=3)
a1.bar(
    cnt.index,
    cnt["radiomic"],
    bottom=cnt["deep"],
    color=RAD,
    width=0.62,
    label="PyRadiomics",
    zorder=3,
)
for f in cnt.index:
    a1.text(
        f,
        cnt.loc[f].sum() + 0.6,
        f"{int(cnt.loc[f].sum())}",
        ha="center",
        va="bottom",
        fontsize=S,
        fontweight="bold",
        color=INK,
    )
a1.set_xlabel("outer fold", fontsize=S, labelpad=1.5)
a1.set_ylabel("selected features", fontsize=S, labelpad=1.5)
a1.set_ylim(0, 37)
a1.set_xticks(range(1, 6))
a1.set_yticks([0, 10, 20, 30])
a1.tick_params(labelsize=S, length=2.5, pad=1.5)
frame(a1)
a1.grid(axis="y", color="#E3E8EE", lw=0.6, zorder=0)
h, l = a1.get_legend_handles_labels()
fig.legend(
    h,
    l,
    loc="upper left",
    ncol=2,
    frameon=False,
    fontsize=S,
    bbox_to_anchor=(0.07, 1.0),
    handlelength=1.0,
    handletextpad=0.4,
    columnspacing=1.2,
)
nf = D.groupby("feature").fold.nunique().value_counts().reindex(range(1, 6), fill_value=0)
a2.bar(nf.index, nf.values, color=NAVY, width=0.62, zorder=3)
for k, v in nf.items():
    a2.text(
        k, v + 1.5, str(int(v)), ha="center", va="bottom", fontsize=S, fontweight="bold", color=INK
    )
a2.set_xlabel("number of folds selected", fontsize=S, labelpad=1.5)
a2.set_ylabel("distinct features", fontsize=S, labelpad=1.5)
a2.set_ylim(0, 96)
a2.set_xticks(range(1, 6))
a2.set_yticks([0, 25, 50, 75])
a2.tick_params(labelsize=S, length=2.5, pad=1.5)
frame(a2)
a2.grid(axis="y", color="#E3E8EE", lw=0.6, zorder=0)
t = D[D.fold == 1].sort_values("weight", ascending=False).head(10).iloc[::-1]
a3.barh(
    range(10),
    t.weight,
    color=[DEEP if o == "deep" else RAD for o in t.origin],
    height=0.66,
    zorder=3,
)
a3.set_yticks(range(10))
a3.set_yticklabels([label(f) for f in t.feature], fontsize=S)
for i, v in enumerate(t.weight):
    a3.text(v + 0.01, i, f"{v:.2f}", va="center", ha="left", fontsize=S, color=INK)
a3.set_xlim(0, 0.8)
a3.set_xticks([0, 0.2, 0.4, 0.6])
a3.set_xlabel("mean |weight| (standardized features)", fontsize=S, labelpad=1.5)
a3.tick_params(labelsize=S, length=2.5, pad=1.5)
frame(a3)
a3.grid(axis="x", color="#E3E8EE", lw=0.6, zorder=0)
for a, let, x, y in ((a1, "a", 0.04, 0.95), (a2, "b", 0.04, 0.95), (a3, "c", 0.025, 0.96)):
    a.text(
        x,
        y,
        let,
        transform=a.transAxes,
        fontsize=S,
        fontweight="bold",
        color="white",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc=NAVY, ec="none"),
        zorder=6,
    )
fig.text(
    0.505,
    0.557,
    "Largest weights, fold 1",
    fontsize=8.4,
    fontweight="bold",
    color=NAVY,
    ha="left",
    va="bottom",
)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"weights_stability.{nm}"), dpi=600, facecolor="white")
fig.canvas.draw()
print(
    "smallest font",
    min(
        (
            tt.get_fontsize()
            for tt in fig.findobj(plt.Text)
            if tt.get_visible() and tt.get_text().strip()
        )
    ),
    "| size cm",
    5.45 * 2.54,
    5.15 * 2.54,
)
