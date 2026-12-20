import os, sys, pickle, numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, Arc
from matplotlib.text import Text
from PIL import Image

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
R = os.path.join(EXP, "Results")
EXT = os.path.join(R, "external")
OUT = os.path.join(EXP, "Figures")
BR = config.EXTERNAL_ROOT
BRAW = os.path.join(BR, "brisc_raw", "brisc2025")
NAVY, GREY, LINE, INK, PALE, RED, CONT = (
    "#1F3A5F",
    "#3A4756",
    "#9FACBA",
    "#101A24",
    "#F3F5F8",
    "#C0392B",
    "#D55E00",
)
C_INT, C_BRISC, C_BRATS = ("#1F3A5F", "#D55E00", "#1B6FA8")
CLS = {"men": "#E45756", "gli": "#4C78A8", "pit": "#59A14F"}
S_MIN, S_BODY = (8.0, 8.4)
sm = (
    pd.read_csv(os.path.join(EXT, "brisc_external_scores_summary.csv"))
    .set_index("config")
    .loc["C4_ws_rep_strict"]
)
bf = pd.read_csv(os.path.join(EXT, "brats_external_scores_folds.csv"))
bf = bf[bf.config == "C4_ws_rep_strict"]
v_int, v_bri, v_sd, v_bra = (
    sm.int_macro_f1,
    sm.ext_macro_f1,
    sm.ext_macro_f1_sd,
    bf.macro_f1_2cls.mean(),
)
import leak_free_pipeline as lf
import config

X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
cols_all = list(X.columns)
rows = pickle.load(
    open(
        os.path.join(R, "nb6_cache", "outer_seed42_fold0_pop300_gen100_k3_C4_ws_rep_strict.pkl"),
        "rb",
    )
)["rows"]
sel = [r for r in rows if r["selection"] == "max"][0]["features"]
pos = np.array([cols_all.index(c) for c in sel])
NF = len(cols_all)
man = pd.read_csv(os.path.join(BR, "brisc_manifest_with_overlap_flag.csv"))
seg = man[(man.task == "segmentation") & ~man.is_mask]
use = seg[~seg.is_figshare_duplicate]
n_all, n_use = (len(seg), len(use))
n_dup = n_all - n_use
MASK = {
    r.linked_image: r.relative_path
    for r in man[man.is_mask].itertuples()
    if isinstance(r.linked_image, str)
}


def sample(label, planename):
    d = use[(use.tumor_label == label) & (use.plane_label == planename)].copy()
    ar = []
    for fn, rp in zip(d.filename, d.relative_path):
        m = np.array(Image.open(os.path.join(BRAW, MASK[rp])).convert("L")) > 127
        ar.append(m.mean())
    d["a"] = ar
    r = d.iloc[(d.a - d.a.median()).abs().argsort().iloc[0]]
    return r.relative_path


EX = [
    ("men", "Meningioma", sample("meningioma", "coronal")),
    ("gli", "Glioma", sample("glioma", "axial")),
    ("pit", "Pituitary", sample("pituitary", "sagittal")),
]
cnt = use.tumor_label.value_counts()
W, H = (5.45, 6.5)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def Y(t):
    return H - t


def T(x, t, s, size=S_MIN, w="normal", ha="left", va="center", c=INK, **k):
    ax.text(x, Y(t), s, fontsize=size, fontweight=w, ha=ha, va=va, color=c, linespacing=1.12, **k)


def box(x, t0, w, h, ec, fc=PALE, lw=1.5, r=0.05, z=1):
    ax.add_patch(
        FancyBboxPatch(
            (x, Y(t0 + h)),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=z,
        )
    )


def num(x, t, n, col):
    ax.add_patch(Circle((x, Y(t)), 0.105, fc=col, ec="none", zorder=3))
    T(x, t, str(n), S_BODY, "bold", ha="center", c="white", zorder=4)


def arrow(x0, t0, x1, t1, col=GREY, lw=1.4):
    ax.annotate(
        "",
        xy=(x1, Y(t1)),
        xytext=(x0, Y(t0)),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=9),
        zorder=5,
    )


def lock(x, t, col, s=1.0):
    ax.add_patch(
        Rectangle((x - 0.075 * s, Y(t) - 0.09 * s), 0.15 * s, 0.11 * s, fc=col, ec="none", zorder=4)
    )
    ax.add_patch(
        Arc(
            (x, Y(t) + 0.02 * s),
            0.1 * s,
            0.13 * s,
            theta1=0,
            theta2=180,
            color=col,
            lw=1.5,
            zorder=4,
        )
    )


def cross(x, t, s=0.04):
    ax.plot([x - s, x + s], [Y(t) - s, Y(t) + s], color=RED, lw=2, zorder=4)
    ax.plot([x - s, x + s], [Y(t) + s, Y(t) - s], color=RED, lw=2, zorder=4)


LX, LW = (0.05, 2.02)
box(LX, 0.05, LW, 3.27, C_INT, lw=1.8)
num(LX + 0.2, 0.27, 1, C_INT)
T(LX + 0.38, 0.27, "Frozen model per fold", S_BODY, "bold", c=NAVY)
T(LX + 0.15, 0.58, f"fold 1: {len(pos)} of {NF:,} selected", S_MIN)
sx0, sw = (LX + 0.15, LW - 0.3)
ax.add_patch(Rectangle((sx0, Y(0.9)), sw, 0.22, fc="#DCE2E9", ec=LINE, lw=0.8, zorder=2))
for p in pos:
    ax.plot([sx0 + sw * p / NF] * 2, [Y(0.9), Y(0.68)], color=C_INT, lw=1.1, zorder=3)
arrow(LX + LW / 2, 0.94, LX + LW / 2, 1.14)
box(LX + 0.15, 1.14, sw, 0.3, LINE, fc="white", lw=1.1)
T(LX + LW / 2, 1.29, "z-score (training mean, SD)", S_MIN, ha="center")
arrow(LX + LW / 2, 1.44, LX + LW / 2, 1.64)
box(LX + 0.15, 1.64, sw, 0.62, LINE, fc="white", lw=1.1)
rng = np.random.RandomState(4)
a = rng.randn(9, 2) * 0.05 + [0.0, 0.07]
b = rng.randn(9, 2) * 0.05 + [0.19, -0.07]
cx, cy = (LX + 0.15 + 0.3, Y(1.95))
ax.scatter(cx + a[:, 0], cy + a[:, 1], s=7, color=CLS["gli"], zorder=4, lw=0)
ax.scatter(cx + b[:, 0], cy + b[:, 1], s=7, color=CLS["men"], zorder=4, lw=0)
ax.plot([cx - 0.04, cx + 0.26], [cy - 0.13, cy + 0.13], color=INK, lw=1.2, zorder=4)
T(LX + 1.05, 1.95, "Linear SVM", S_MIN, "bold", ha="left")
arrow(LX + LW / 2, 2.26, LX + LW / 2, 2.44)
for k in range(5):
    x = LX + 0.15 + k * (sw - 0.27) / 4
    box(x, 2.44, 0.27, 0.34, C_INT, fc="white", lw=1.2, r=0.03, z=2)
    lock(x + 0.135, 2.61, C_INT, 0.9)
    T(x + 0.135, 2.7, "", S_MIN)
for k in range(5):
    T(
        LX + 0.15 + k * (sw - 0.27) / 4 + 0.135,
        2.89,
        f"F{k + 1}",
        S_MIN,
        "bold",
        ha="center",
        c=NAVY,
    )
T(LX + LW / 2, 3.06, "fitted on Figshare", S_MIN, ha="center", c=GREY)
T(LX + LW / 2, 3.2, "training patients only", S_MIN, ha="center", c=GREY)
RX, RW = (2.2, 3.2)
box(RX, 0.05, RW, 1.97, C_BRISC, lw=1.8)
num(RX + 0.2, 0.27, 2, C_BRISC)
T(RX + 0.38, 0.27, "BRISC: external, with tumor masks", S_BODY, "bold", c=NAVY)
TS = 0.9
for k, (key, nm, rp) in enumerate(EX):
    x = RX + 0.12 + k * (TS + 0.12)
    a_ = fig.add_axes([x / W, Y(0.4 + TS) / H, TS / W, TS / H])
    im = np.array(Image.open(os.path.join(BRAW, rp)).convert("L"))
    mk = np.array(Image.open(os.path.join(BRAW, MASK[rp])).convert("L")) > 127
    a_.imshow(im, cmap="gray", interpolation="bilinear")
    a_.contour(mk, levels=[0.5], colors=CONT, linewidths=0.9)
    a_.set_xticks([])
    a_.set_yticks([])
    [(s.set_color(CLS[key]), s.set_linewidth(1.8)) for s in a_.spines.values()]
    T(
        x + TS / 2,
        1.48,
        f"{nm[:3]}.  {int(cnt[nm.lower()]):,}",
        S_MIN,
        "bold",
        ha="center",
        va="baseline",
        c=CLS[key],
    )
bx, bw = (RX + 0.12, RW - 0.24)
fk = n_use / n_all * bw
ax.add_patch(Rectangle((bx, Y(1.8)), fk, 0.2, fc=C_BRISC, ec="none", zorder=3))
ax.add_patch(
    Rectangle((bx + fk, Y(1.8)), bw - fk, 0.2, fc="white", ec=LINE, lw=0.9, hatch="////", zorder=3)
)
T(bx + fk / 2, 1.7, f"{n_use:,} used", S_MIN, "bold", ha="center", c="white", zorder=5)
T(
    bx + fk + (bw - fk) / 2,
    1.7,
    f"{n_dup:,} removed",
    S_MIN,
    "bold",
    ha="center",
    c=GREY,
    zorder=5,
    bbox=dict(fc="white", ec="none", pad=0.6),
)
T(bx, 1.93, f"of {n_all:,} T1 images; Figshare duplicates removed", S_MIN, c=GREY)
box(RX, 2.12, RW, 1.05, C_BRATS, lw=1.8)
num(RX + 0.2, 2.34, 2, C_BRATS)
T(RX + 0.38, 2.34, "BraTS: stress test, no pituitary", S_BODY, "bold", c=NAVY)
SMP = os.path.join(R, "external", "brats_official", "samples")
TB = 0.62
for k, (key, nm, fn) in enumerate(
    [
        ("gli", "Gli.", "glioma_BraTS-GLI-02175-100_slice.npz"),
        ("men", "Men.", "meningioma_BraTS-MEN-RT-0517-1_slice.npz"),
    ]
):
    d_ = np.load(os.path.join(SMP, fn))
    im = np.rot90(d_["img"])
    mk = np.rot90(d_["mask"])
    hd = im > 0.08 * np.percentile(im, 99.5)
    ys_, xs_ = np.nonzero(hd)
    y0_, y1_, x0_, x1_ = (ys_.min(), ys_.max() + 1, xs_.min(), xs_.max() + 1)
    sd_ = max(y1_ - y0_, x1_ - x0_)
    cy_, cx_ = ((y0_ + y1_) // 2, (x0_ + x1_) // 2)
    ya_, xa_ = (max(cy_ - sd_ // 2, 0), max(cx_ - sd_ // 2, 0))
    im, mk = (im[ya_ : ya_ + sd_, xa_ : xa_ + sd_], mk[ya_ : ya_ + sd_, xa_ : xa_ + sd_])
    lo, hi = (np.percentile(im[im > 0], 1), np.percentile(im[im > 0], 99.5))
    x = RX + 0.12 + k * (TB + 0.08)
    a_ = fig.add_axes([x / W, Y(2.5 + TB) / H, TB / W, TB / H])
    a_.imshow(np.clip((im - lo) / (hi - lo + 1e-09), 0, 1), cmap="gray", interpolation="bilinear")
    a_.contour(mk, levels=[0.5], colors=CONT, linewidths=0.9)
    a_.set_xticks([])
    a_.set_yticks([])
    [(sp.set_color(CLS[key]), sp.set_linewidth(1.8)) for sp in a_.spines.values()]
    a_.text(
        0.05,
        0.04,
        nm,
        transform=a_.transAxes,
        fontsize=S_MIN,
        fontweight="bold",
        color="white",
        ha="left",
        va="bottom",
        zorder=8,
    )
bx2, bw2 = (RX + 1.62, RW - 1.62 - 0.12)
fg = 1621 / 2121 * bw2
ax.add_patch(Rectangle((bx2, Y(2.74)), fg, 0.22, fc=CLS["gli"], ec="none", zorder=3))
ax.add_patch(Rectangle((bx2 + fg, Y(2.74)), bw2 - fg, 0.22, fc=CLS["men"], ec="none", zorder=3))
T(bx2 + fg / 2, 2.63, "1,621 glioma", S_MIN, "bold", ha="center", c="white", zorder=5)
T(bx2 + fg + (bw2 - fg) / 2, 2.63, "500", S_MIN, "bold", ha="center", c="white", zorder=5)
T(bx2, 2.92, "2,121 patients", S_MIN, "bold")
T(bx2, 3.07, "one axial T1c slice each", S_MIN, c=GREY)
arrow(RX + RW / 2, 3.17, RX + RW / 2, 3.32)
box(RX, 3.32, RW, 0.6, LINE, lw=1.4)
num(RX + 0.2, 3.62, 3, GREY)
T(RX + 0.38, 3.51, "Same extraction as training", S_BODY, "bold", c=NAVY)
T(RX + 0.38, 3.76, "ResNet-50 (2,048) + PyRadiomics (372)", S_MIN)
arrow(LX + LW / 2, 3.32, LX + LW / 2, 4.05, col=C_INT)
arrow(RX + RW / 2, 3.92, RX + RW / 2, 4.05)
box(0.05, 4.05, 5.35, 0.92, GREY, lw=1.6)
num(0.25, 4.27, 4, GREY)
T(0.43, 4.27, "Apply every fold model to every external image", S_BODY, "bold", c=NAVY)
for k, s in enumerate(["Select features", "Standardise", "Predict"]):
    x = 0.17 + k * 1.0
    box(x, 4.53, 0.88, 0.32, LINE, fc="white", lw=1.1)
    T(x + 0.44, 4.69, s, S_MIN, ha="center")
    if k < 2:
        arrow(x + 0.88, 4.69, x + 1.0, 4.69, lw=1.2)
for k, s in enumerate(["refitting", "re-tuning", "threshold change"]):
    cross(3.55, 4.43 + k * 0.18)
    T(3.68, 4.43 + k * 0.18, s, S_MIN, "bold", c=RED)
T(3.0, 4.67, "No", S_MIN, "bold", ha="center", c=RED) if False else None
arrow(W / 2, 4.97, W / 2, 5.1)
box(0.05, 5.1, 5.35, 1.35, GREY, lw=1.6)
num(0.25, 5.32, 5, GREY)
T(0.43, 5.32, "Score the 5 fold models, report mean ± SD (PRISM-MOS)", S_BODY, "bold", c=NAVY)
chips = [
    ("Figshare held-out", "macro-F1", v_int, None, C_INT),
    ("BRISC external", "macro-F1", v_bri, v_sd, C_BRISC),
    ("BraTS stress test", "macro-F1, 2 classes", v_bra, bf.macro_f1_2cls.std(), C_BRATS),
]
cw, cg = (1.66, 0.095)
x = 0.15
for t1, t2, v, sd, col in chips:
    box(x, 5.55, cw, 0.8, col, fc="white", lw=1.5)
    T(x + 0.1, 5.68, t1, S_MIN, "bold", c=NAVY)
    T(x + 0.1, 5.9, f"{v:.3f}" + (f" ± {sd:.3f}" if sd else ""), 10.4, "bold", c=col)
    gx, gw = (x + 0.1, cw - 0.2)
    ax.add_patch(Rectangle((gx, Y(6.12)), gw, 0.07, fc="#DCE2E9", ec="none", zorder=3))
    ax.add_patch(Rectangle((gx, Y(6.12)), gw * v, 0.07, fc=col, ec="none", zorder=4))
    T(x + 0.1, 6.24, t2, S_MIN, c=GREY)
    x += cw + cg
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"external_validation_protocol.{nm}"), dpi=600, facecolor="white")
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(os.path.join(OUT, "external_validation_protocol_editable.svg"), facecolor="white")
fig.canvas.draw()
rd = fig.canvas.get_renderer()
items = [
    (t, t.get_window_extent(rd))
    for t in fig.findobj(Text)
    if t.get_visible() and t.get_text().strip()
]
mn = min((t.get_fontsize() for t, _ in items))
bad = []
for i in range(len(items)):
    for j in range(i + 1, len(items)):
        A, B = (items[i][1], items[j][1])
        if min(A.x1, B.x1) - max(A.x0, B.x0) > 1.5 and min(A.y1, B.y1) - max(A.y0, B.y0) > 1.5:
            bad.append((items[i][0].get_text()[:18], items[j][0].get_text()[:18]))
Wp, Hp = fig.canvas.get_width_height()
off = [
    t.get_text()[:18]
    for t, bb in items
    if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > Wp + 1 or (bb.y1 > Hp + 1)
]
print(
    f"smallest font: {mn:.1f} | size: {W * 2.54:.2f} x {H * 2.54:.2f} cm | selected {len(pos)} of {NF}"
)
print("overlaps:", bad or "none", "| off page:", off or "none")
