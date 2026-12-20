import os, json, numpy as np, pandas as pd, h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.model_selection import StratifiedGroupKFold
import config

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = config.FIGSHARE_MAT_DIR
NAVY, GREY, LINE, ORG, INK, CONT = (
    "#1F3A5F",
    "#3A4756",
    "#9FACBA",
    "#E69F00",
    "#101A24",
    "#D55E00",
)
CLS = {2: ("Glioma", "#4C78A8"), 1: ("Meningioma", "#E45756"), 3: ("Pituitary tumor", "#59A14F")}
ORDER = (2, 1, 3)
S_MIN, S_BODY = (8.0, 8.4)
st = pd.read_csv(os.path.join(EXP, "Results", "dataset_stats.csv"))
cnt = st.groupby("label").agg(slices=("file_name", "count"), patients=("patient_id", "nunique"))
match = json.load(open(os.path.join(EXP, "Results", "dataset_examples_match.json")))
ex = {2: match["1"]["file"], 1: match["2"]["file"], 3: match["3"]["file"]}


def load(fn):
    with h5py.File(os.path.join(FIG, fn), "r") as f:
        return (
            np.array(f["cjdata/image"][()], dtype=np.float32).T,
            np.array(f["cjdata/tumorMask"][()], dtype=np.uint8).T,
        )


W = 5.45
LAB_X, LAB_W = (0.04, 0.98)
IMG = 1.4
GAP = 0.06
X0 = LAB_X + LAB_W + 0.06
HEAD = 0.46
FOOT = 0.08
STATS_TITLE = 0.66
STATS_AX = 1.22
STATS_LAB = 0.4
STATS_H = STATS_TITLE + STATS_AX + STATS_LAB
GRID_H = HEAD + 3 * IMG + 2 * GAP
H = FOOT + STATS_H + 0.1 + GRID_H
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def T(x, y, s, size=S_BODY, w="normal", ha="center", va="center", c=INK, **k):
    ax.text(x, y, s, fontsize=size, fontweight=w, ha=ha, va=va, color=c, linespacing=1.12, **k)


def badge(a, s):
    a.text(
        0.05,
        0.95,
        s,
        transform=a.transAxes,
        fontsize=S_MIN,
        fontweight="bold",
        color="white",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc=NAVY, ec="none"),
        zorder=10,
    )


def frame(a):
    [(s.set_color(LINE), s.set_linewidth(0.9)) for s in a.spines.values()]


Hg0 = H - GRID_H
heads = (
    "Original MRI slice\n(T1-CE) + tumor contour",
    "Binary tumor mask\n(ground truth)",
    "Segmented radiomics\nROI (zoomed)",
)
for c, h in enumerate(heads):
    T(X0 + c * (IMG + GAP) + IMG / 2, H - HEAD / 2 - 0.02, h, S_BODY, "bold", c=NAVY)
letters = "abcdefghi"
for r, lab in enumerate(ORDER):
    name = CLS[lab][0].replace("Pituitary tumor", "Pituitary\ntumor")
    img, mask = load(ex[lab])
    ys, xs = np.nonzero(mask)
    y0m, y1m, x0m, x1m = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
    side = int(max(y1m - y0m, x1m - x0m) * 1.5 + 8)
    cy, cx = ((y0m + y1m) // 2, (x0m + x1m) // 2)
    ya, xa = (
        int(np.clip(cy - side // 2, 0, max(img.shape[0] - side, 0))),
        int(np.clip(cx - side // 2, 0, max(img.shape[1] - side, 0))),
    )
    yt = H - HEAD - r * (IMG + GAP) - IMG
    ax.add_patch(
        FancyBboxPatch(
            (LAB_X, yt),
            LAB_W,
            IMG,
            boxstyle="round,pad=0,rounding_size=0.05",
            fc="#F3F5F8",
            ec=CLS[lab][1],
            lw=1.6,
        )
    )
    two = "\n" in name
    T(LAB_X + LAB_W / 2, yt + IMG * (0.72 if two else 0.7), name, 10.2, "bold", c=NAVY)
    T(
        LAB_X + LAB_W / 2,
        yt + IMG * (0.43 if two else 0.45),
        f"{int(cnt.loc[lab, 'slices']):,} slices",
        S_BODY,
    )
    T(
        LAB_X + LAB_W / 2,
        yt + IMG * (0.28 if two else 0.3),
        f"{int(cnt.loc[lab, 'patients'])} patients",
        S_BODY,
    )
    hi = np.percentile(img, 99.7)
    sl = np.clip(img / (hi + 1e-09), 0, 1)
    rv = img[mask > 0]
    lo2, hi2 = (np.percentile(rv, 1), np.percentile(rv, 99.5))
    roi_n = np.clip((img * mask - lo2) / (hi2 - lo2 + 1e-09), 0, 1) * mask
    for c, arr in enumerate((sl, mask.astype(float), roi_n[ya : ya + side, xa : xa + side])):
        xl = X0 + c * (IMG + GAP)
        a = fig.add_axes([xl / W, yt / H, IMG / W, IMG / H])
        a.imshow(arr, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        a.set_xticks([])
        a.set_yticks([])
        frame(a)
        if c == 0:
            a.contour(mask, levels=[0.5], colors=CONT, linewidths=0.9)
        if c < 2:
            a.add_patch(
                Rectangle((xa - 0.5, ya - 0.5), side, side, fc="none", ec=ORG, lw=1.1, ls="--")
            )
        badge(a, letters[r * 3 + c])
ys0 = FOOT + STATS_LAB
HY = FOOT + STATS_LAB + STATS_AX + 0.47
T(LAB_X, HY, "Dataset statistics", 9.2, "bold", ha="left", c=NAVY)
lx = 2.15
for lab in ORDER:
    ax.add_patch(Rectangle((lx, HY - 0.05), 0.1, 0.1, fc=CLS[lab][1], ec="none"))
    T(lx + 0.15, HY, CLS[lab][0], S_BODY, ha="left")
    lx += 0.34 + 0.072 * len(CLS[lab][0])
lefts = (0.52, 2.3, 4.08)
tit = ("Slices per patient", "Tumor size", "Held-out patients per fold")
short = {2: "Gli.", 1: "Men.", 3: "Pit."}
pp = st.groupby(["label", "patient_id"]).size().reset_index(name="n")
a1 = fig.add_axes([lefts[0] / W, ys0 / H, 1.3 / W, STATS_AX / H])
rng = np.random.RandomState(0)
for i, lab in enumerate(ORDER):
    v = pp[pp.label == lab].n.to_numpy()
    a1.scatter(
        i + (rng.rand(len(v)) - 0.5) * 0.55, v, s=5, c=CLS[lab][1], alpha=0.65, lw=0, zorder=3
    )
    a1.hlines(np.median(v), i - 0.34, i + 0.34, color=INK, lw=1.3, zorder=4)
a1.set_xticks(range(3))
a1.set_xticklabels([short[l] for l in ORDER])
a1.set_ylabel("slices", fontsize=S_MIN, labelpad=1)
a2 = fig.add_axes([lefts[1] / W, ys0 / H, 1.3 / W, STATS_AX / H])
bp = a2.boxplot(
    [st[st.label == l].area_pct.to_numpy() for l in ORDER],
    positions=range(3),
    widths=0.55,
    showfliers=False,
    whis=(5, 95),
    patch_artist=True,
    medianprops=dict(color=INK, lw=1.3),
    whiskerprops=dict(color=GREY, lw=0.9),
    capprops=dict(color=GREY, lw=0.9),
    boxprops=dict(lw=0.9, ec=GREY),
)
for p_, l in zip(bp["boxes"], ORDER):
    p_.set_facecolor(CLS[l][1])
    p_.set_alpha(0.75)
a2.set_xticks(range(3))
a2.set_xticklabels([short[l] for l in ORDER])
a2.set_ylabel("tumor area (%)", fontsize=S_MIN, labelpad=1)
mp = pd.read_csv(os.path.join(EXP, "patient_id_map.csv"))
sp = list(
    StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        np.zeros(len(mp)), mp.label.to_numpy(), mp.patient_id.to_numpy()
    )
)
a3 = fig.add_axes([lefts[2] / W, ys0 / H, 1.3 / W, STATS_AX / H])
bottom = np.zeros(5)
for lab in ORDER:
    v = np.array([mp.iloc[te][mp.iloc[te].label == lab].patient_id.nunique() for _, te in sp])
    a3.bar(range(5), v, bottom=bottom, color=CLS[lab][1], width=0.68, ec="white", lw=0.6)
    for i_, (b_, h_) in enumerate(zip(bottom, v)):
        a3.text(
            i_,
            b_ + h_ / 2,
            {2: "G", 1: "M", 3: "P"}[lab],
            ha="center",
            va="center",
            fontsize=S_MIN,
            fontweight="bold",
            color="white",
        )
    bottom += v
a3.set_xticks(range(5))
a3.set_xticklabels([str(i + 1) for i in range(5)])
a3.set_xlabel("outer fold", fontsize=S_MIN, labelpad=1)
a3.set_ylabel("patients", fontsize=S_MIN, labelpad=1)
for a, s_ in zip((a1, a2, a3), "jkl"):
    a.tick_params(labelsize=S_MIN, length=2, pad=1.5)
    frame(a)
    a.grid(axis="y", alpha=0.25, lw=0.5)
    a.set_axisbelow(True)
    badge(a, s_)
    a.set_ylim(top=a.get_ylim()[1] * 1.12)
for xl, t in zip(lefts, tit):
    T(xl + 0.65, ys0 + STATS_AX + 0.15, t, S_MIN, "bold", c=GREY)
out = os.path.join(EXP, "Figures")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "dataset_examples_figure.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(out, "dataset_examples_figure.pdf"), facecolor="white")
fig.savefig(os.path.join(out, "dataset_examples_figure.svg"), facecolor="white")
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(os.path.join(out, "dataset_examples_figure_editable.svg"), facecolor="white")
fig.canvas.draw()
rend = fig.canvas.get_renderer()
items = [(t.get_text()[:28], t.get_window_extent(rend), t.get_fontsize()) for t in ax.texts]
for a_ in fig.axes[1:]:
    items += [
        (t.get_text(), t.get_window_extent(rend), t.get_fontsize())
        for t in a_.texts
        + a_.get_xticklabels()
        + a_.get_yticklabels()
        + [a_.xaxis.label, a_.yaxis.label]
        if t.get_text()
    ]
fb = fig.bbox
print(
    "smallest font:",
    min((i[2] for i in items)),
    "| size:",
    round(W * 2.54, 2),
    "x",
    round(H * 2.54, 2),
    "cm",
)
bad = [
    (i[0], j[0])
    for n, i in enumerate(items)
    for j in items[n + 1 :]
    if min(i[1].x1, j[1].x1) - max(i[1].x0, j[1].x0) > 1
    and min(i[1].y1, j[1].y1) - max(i[1].y0, j[1].y0) > 1
]
off = [
    i[0]
    for i in items
    if i[1].x0 < fb.x0 or i[1].x1 > fb.x1 or i[1].y0 < fb.y0 or (i[1].y1 > fb.y1)
]
print("overlaps:", bad or "none", "| off page:", off or "none")
