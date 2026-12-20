import os, sys, json, pickle, collections
import numpy as np, pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Scripts")
)
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Arc

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(EXP, "Results")
TRAIN, TRAIN_L, TEST, TEST_L = ("#0072B2", "#E8F2FA", "#C24E00", "#FCEDE3")
DEEP, RAD, SEL = ("#B5578F", "#00796B", "#E69F00")
INK, GREY, LINE = ("#101A24", "#3A4756", "#9FACBA")
S_TITLE, S_HEAD, S_BODY, S_MIN = (10.2, 9.2, 8.4, 8.0)
CFG = "C4_ws_rep_strict"
d0 = pickle.load(
    open(os.path.join(RES, "nb6_cache", f"outer_seed42_fold0_pop300_gen100_k3_{CFG}.pkl"), "rb")
)
F = d0["front_F"]
ok = (F[:, 1] >= 5) & (F[:, 1] <= 30)
pf1, pnf, pred = (-F[ok, 0], F[ok, 1], F[ok, 2])
ibest = int(np.argmax(pf1))
cm = pd.read_csv(os.path.join(RES, "nb5_ablation_confusion_matrices.csv"))
cm = cm[cm.config == CFG]
CM = cm[["pred_Meningioma", "pred_Glioma", "pred_Pituitary"]].to_numpy(float)
met = pd.read_csv(os.path.join(RES, "nb5_ablation_full_metrics.csv")).set_index("config").loc[CFG]
_nfs = []
_X, _y, _g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
_splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(_X, _y, _g))
nd = nr = 0
top = None
for _f, (_tr, _te) in enumerate(_splits):
    _row = [
        r
        for r in pickle.load(
            open(
                os.path.join(RES, "nb6_cache", f"outer_seed42_fold{_f}_pop300_gen100_k3_{CFG}.pkl"),
                "rb",
            )
        )["rows"]
        if r["selection"] == "max"
    ][0]
    _cols = _row["features"]
    _nfs.append(len(_cols))
    nd += sum((c.startswith("resnet") for c in _cols))
    nr += sum((not c.startswith("resnet") for c in _cols))
    if _f == 0:
        _m = Pipeline(
            [
                ("sc", StandardScaler()),
                (
                    "svm",
                    SVC(kernel="linear", C=_row["C"], class_weight="balanced", random_state=42),
                ),
            ]
        ).fit(_X.iloc[_tr][_cols].to_numpy(), _y[_tr])
        _w = np.abs(_m.named_steps["svm"].coef_).mean(0)
        _o = np.argsort(-_w)[:5]
        top = [(_cols[i], float(_w[i])) for i in _o]
json.dump(
    dict(config=CFG, top_features_fold1=top, deep_selected=nd, radiomic_selected=nr),
    open(os.path.join(RES, "figure_main_data_strict.json"), "w"),
    indent=1,
)


def short(c):
    if c.startswith("resnet"):
        return f"ResNet-50 #{c.split('_')[1]}"
    p = c.split("_")
    s = p[-1]
    fam = p[1] if len(p) > 2 else ""
    s = s if len(s) <= 12 else s[:11] + "…"
    return f"{s} ({fam})"


SRC = os.path.join(os.path.dirname(EXP), "MDPI Format", "Figure_4.jpeg")
Image.MAX_IMAGE_PIXELS = None
_im = Image.open(SRC).convert("RGB")
_K = _im.width / 1947.0


def crop(x0, y0, x1, y1):
    return np.asarray(_im.crop((int(x0 * _K), int(y0 * _K), int(x1 * _K), int(y1 * _K))))


W, H = (72.7, 93.0)
fig = plt.figure(figsize=(W / 10, H / 10))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def rr(x0, y0, x1, y1, fc="white", ec=LINE, lw=1.0, r=0.8, z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=z,
        )
    )


def T(x, y, s, size=S_BODY, w="normal", ha="center", va="center", c=INK, z=6, **k):
    ax.text(
        x,
        y,
        s,
        fontsize=max(size, S_MIN),
        fontweight=w,
        ha=ha,
        va=va,
        color=c,
        zorder=z,
        linespacing=1.12,
        **k,
    )


def arrow(x0, y0, x1, y1, c=INK, lw=1.4, ms=10):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=c,
            zorder=7,
            shrinkA=0,
            shrinkB=0,
            clip_on=False,
        )
    )


def badge(x, y, n, c):
    ax.add_patch(Circle((x, y), 1.2, fc=c, ec="none", zorder=7))
    T(x, y - 0.03, str(n), 9.0, "bold", c="white", z=8)


def pic(arr, x0, x1, y0, y1, z=6):
    ax.imshow(arr, extent=(x0, x1, y0, y1), aspect="auto", zorder=z)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)


def inset(x0, y0, x1, y1):
    return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], zorder=9)


def shade(c, f):
    r = np.array(to_rgb(c))
    return tuple(np.clip(r * f if f < 1 else r + (1 - r) * (f - 1), 0, 1))


def volume(x, yc, sp, dx, col, z=6):
    dy = 0.7 * dx
    y0 = yc - sp / 2
    ax.add_patch(
        Polygon(
            [(x + sp, y0), (x + sp + dx, y0 + dy), (x + sp + dx, y0 + sp + dy), (x + sp, y0 + sp)],
            fc=shade(col, 0.8),
            ec=GREY,
            lw=0.6,
            zorder=z,
        )
    )
    ax.add_patch(
        Polygon(
            [(x, y0 + sp), (x + sp, y0 + sp), (x + sp + dx, y0 + sp + dy), (x + dx, y0 + sp + dy)],
            fc=shade(col, 1.35),
            ec=GREY,
            lw=0.6,
            zorder=z,
        )
    )
    ax.add_patch(Rectangle((x, y0), sp, sp, fc=col, ec=GREY, lw=0.6, zorder=z + 0.1))
    return (x + sp + dx, y0 + sp + dy)


rr(0.5, 69.5, 71.9, 90.8, fc="#F3F5F8", ec="#6F7D8C", lw=1.3, r=1.0)
T(0.9, 92.15, "PRISM-MOS", 11.6, "bold", ha="left", c="#1F3A5F")
T(
    11.8,
    92.15,
    "Patient-wise Radiomic-deep Integrated Selection via Multi-objective Search",
    S_BODY,
    ha="left",
    c=GREY,
)
T(
    2.4,
    89.4,
    "Data preparation  —  no labels, no learning; identical for all 233 patients",
    S_TITLE,
    "bold",
    ha="left",
    c="#1E2A36",
)
for k, x in enumerate((1328, 1470, 1614)):
    pic(crop(x, 172, x + 121, 294), 2.6 + k * 7.0, 2.6 + k * 7.0 + 6.0, 77.8, 83.8)
for k, nm in enumerate(("Glioma", "Pituitary", "Meningioma")):
    T(5.6 + k * 7.0, 76.2, nm, S_MIN, "bold", va="baseline")
T(12.6, 74.4, "T1-CE MRI slice + tumor mask", S_MIN, c=GREY)
T(12.6, 72.7, "per-slice z-score", S_MIN, "bold", c=INK)
T(12.6, 71.0, "Figshare, 3,064 slices", S_MIN, c=GREY)
YR, YP, YM = (81.2, 72.4, 80.8)
ax.plot([22.8, 24.0], [YM, YM], color=INK, lw=1.2, zorder=6)
ax.plot([24.0, 24.0], [YP, YR], color=INK, lw=1.2, zorder=6)
arrow(24.0, YR, 25.8, YR, INK, 1.2, 8)
arrow(24.0, YP, 25.8, YP, INK, 1.2, 8)
rr(26.0, 76.0, 59.4, 87.6, fc="white", ec=LINE, lw=1.0, r=0.6)
T(27.2, 86.4, "ResNet-50", S_HEAD, "bold", ha="left", c=DEEP)
T(36.2, 86.4, "(whole slice, frozen ImageNet weights)", S_BODY - 0.4, ha="left", c=GREY)
YC = 81.4
layers = [
    (3.6, 0.3, "#C9D3DE", "224×224\n×3", "input"),
    (2.7, 0.55, "#EBD3E1", "112×112\n×64", "conv1"),
    (2.1, 0.8, "#E3BBD2", "56×56\n×256", "×3"),
    (1.6, 1.05, "#D79CBE", "28×28\n×512", "×4"),
    (1.3, 1.3, "#C77AA8", "14×14\n×1024", "×6"),
    (0.95, 1.6, "#9E4A7C", "7×7\n×2048", "×3"),
]
x = 27.2
prev = None
for k, (sp, dx, col, dim, tl) in enumerate(layers):
    if prev is not None:
        ax.plot([prev, x], [YC, YC], color=GREY, lw=0.8, zorder=5)
    if k == 0:
        pic(crop(1328, 172, 1449, 294), x, x + sp, YC - sp / 2, YC + sp / 2, z=6.2)
    xr, yt = volume(x, YC, sp, dx, col)
    cx = x + (sp + dx) / 2
    if k >= 2:
        ax.add_patch(
            Arc(
                (cx, yt - 0.05),
                sp + dx - 0.15,
                0.9,
                theta1=0,
                theta2=180,
                lw=0.8,
                color=INK,
                zorder=7,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (x + sp + dx - 0.1, yt + 0.28),
                (x + sp + dx - 0.04, yt + 0.18),
                arrowstyle="-|>",
                mutation_scale=4.5,
                color=INK,
                lw=0.6,
                zorder=7,
            )
        )
        T(cx, yt + 1.15, tl, S_MIN, "bold")
    else:
        T(cx, yt + 0.75, tl, S_MIN, c=GREY)
    T(cx, 77.6, dim, S_MIN, c=INK)
    prev = x + sp + dx * 0.5
    x += sp + dx + 1.25
ax.plot([prev, x - 0.1], [YC, YC], color=GREY, lw=0.8, zorder=5)
ax.add_patch(Circle((x + 1.0, YC), 1.0, fc="white", ec=INK, lw=1.0, zorder=6))
T(x + 1.0, YC + 2.2, "GAP", S_MIN, "bold")
ax.plot([x + 2.0, x + 3.0], [YC, YC], color=GREY, lw=0.8, zorder=5)
for j in range(12):
    ax.add_patch(
        Rectangle(
            (x + 3.0, YC - 2.0 + j * 0.33),
            1.0,
            0.28,
            fc=DEEP if j % 2 == 0 else "#E3BBD2",
            ec="none",
            zorder=6,
        )
    )
T(x + 3.5, 77.6, "2,048-d", S_MIN, "bold", c=DEEP)
rr(26.0, 70.4, 59.4, 74.4, fc="white", ec=LINE, lw=1.0, r=0.6)
pic(crop(355, 505, 437, 590), 26.8, 29.6, 70.9, 73.9)
T(30.6, 73.4, "PyRadiomics", S_HEAD, "bold", ha="left", c=RAD)
T(40.6, 73.4, "(slice + tumor mask)", S_BODY - 0.4, ha="left", c=GREY)
T(30.6, 71.4, "first-order + texture, original + 3 LoG: 372", S_BODY, ha="left", c=GREY)
for yy in (YR, YP):
    ax.plot([59.6, 60.6, 60.6], [yy, yy, 78.1], color=INK, lw=1.2, zorder=6)
arrow(60.6, 78.1, 61.7, 78.1, INK, 1.2, 8)
rr(61.8, 74.6, 69.4, 81.6, fc="white", ec=INK, lw=1.2, r=0.7)
T(65.6, 78.1, "2,420\nhybrid\nfeatures", S_HEAD, "bold")
arrow(5.0, 69.5, 5.0, 66.4, INK, 1.5, 11)
T(
    36.3,
    67.7,
    "233 patients · 5 outer folds · stratified, grouped by patient · each patient held out once",
    S_BODY,
    c=GREY,
)
rr(0.5, 61.6, 57.0, 66.0, fc=TRAIN, ec=TRAIN, r=0.6)
T(28.75, 63.8, "Training patients  (≈ 186 per fold)", S_HEAD + 0.6, "bold", c="white")
rr(58.6, 61.6, 71.9, 66.0, fc=TEST, ec=TEST, r=0.6)
T(65.25, 63.8, "Held-out  (≈ 47)", S_HEAD + 0.4, "bold", c="white")
arrow(28.75, 61.4, 28.75, 59.8, TRAIN, 1.8, 11)
arrow(65.25, 61.4, 65.25, 59.8, TEST, 1.8, 11)
rr(0.5, 26.2, 57.0, 59.4, fc=TRAIN_L, ec=TRAIN, lw=1.4, r=1.0)
T(
    2.4,
    57.9,
    "Feature selection and classifier training  —  training patients only",
    S_TITLE - 0.2,
    "bold",
    ha="left",
    c=TRAIN,
)


def tile(x0, y0, x1, y1, n, title):
    rr(x0, y0, x1, y1, lw=1.0, r=0.7)
    badge(x0 + 1.8, y1 - 2.0, n, TRAIN)
    T(x0 + 3.7, y1 - 2.0, title, S_HEAD, "bold", ha="left")


tile(1.5, 35.8, 23.4, 55.4, 1, "Feature reduction")
T(12.45, 51.8, "filters fitted on a separate 25%", S_MIN, c=GREY)
rows = [
    ("2,420", "hybrid pool"),
    ("≈ 2,350", "cleaning"),
    ("≈ 1,050", "filter 1: F-score"),
    ("300", "filter 2: L1-SVM"),
]
widths = [6.6 * np.sqrt(n / 2420) for n in (2420, 2350, 1050, 300)]
for i, ((a_, b_), w_) in enumerate(zip(rows, widths)):
    yc = 49.3 - i * 3.3
    cx = 6.35
    if i == 0:
        wd = w_ * 2048 / 2420
        ax.add_patch(Rectangle((cx - w_ / 2, yc - 1.2), wd, 2.4, fc=DEEP, ec="none", zorder=5))
        ax.add_patch(
            Rectangle((cx - w_ / 2 + wd, yc - 1.2), w_ - wd, 2.4, fc=RAD, ec="none", zorder=5)
        )
    else:
        ax.add_patch(Rectangle((cx - w_ / 2, yc - 1.2), w_, 2.4, fc="#5C97C8", ec="none", zorder=5))
    T(10.65, yc + 0.75, a_, S_BODY + 0.4, "bold", ha="left")
    T(
        10.65,
        yc - 0.95,
        b_,
        S_MIN,
        "bold" if i >= 2 else "normal",
        ha="left",
        c=INK if i >= 2 else GREY,
    )
T(12.45, 36.9, "bar width: sqrt scale", S_MIN, c=GREY)
tile(24.4, 35.8, 56.0, 55.4, 2, "Multi-objective search")
T(40.2, 51.7, "OHHO-NSGA-II · warm start · 3×3 inner folds", S_BODY - 0.4, c=GREY)
from matplotlib.colors import LinearSegmentedColormap
import config

CMAP = LinearSegmentedColormap.from_list("bl", plt.cm.Blues(np.linspace(0.22, 1.0, 256)))
ia = inset(30.4, 42.9, 52.0, 50.0)
_o = np.argsort(pred)
ia.scatter(
    pnf[_o],
    pf1[_o],
    s=8,
    c=pred[_o],
    cmap=CMAP,
    vmin=pred.min(),
    vmax=pred.max(),
    alpha=0.9,
    lw=0,
    zorder=3,
)
ia.scatter(pnf[ibest], pf1[ibest], s=26, c=SEL, ec=INK, lw=0.6, zorder=5)
ia.annotate(
    "selected",
    (pnf[ibest], pf1[ibest]),
    (pnf[ibest] - 1.0, pf1[ibest] - 0.13),
    fontsize=S_MIN,
    ha="center",
    color=INK,
    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7),
)
ia.set_xlabel("selected features", fontsize=S_MIN, labelpad=1)
ia.set_ylabel("inner macro-F1", fontsize=S_MIN, labelpad=1)
ia.tick_params(labelsize=S_MIN, length=1.5, pad=1)
ia.set_xlim(4, 31)
ia.set_ylim(0.7, pf1.max() + 0.02)
ia.set_yticks([0.7, 0.8, 0.9])
[sp.set_color(LINE) for sp in ia.spines.values()]
ia.grid(alpha=0.25, lw=0.4)
_cb = inset(53.2, 43.3, 54.0, 49.6)
_cb.imshow(np.linspace(1, 0, 256)[:, None], cmap=CMAP, aspect="auto")
_cb.set_xticks([])
_cb.set_yticks([])
[sp.set_color(LINE) for sp in _cb.spines.values()]
T(55.2, 46.4, "redundancy", S_MIN, c=GREY, rotation=90)
T(40.2, 39.0, "↑ macro-F1   ↓ features (5–30)   ↓ redundancy", S_BODY, "bold")
T(40.2, 37.0, "linear-SVM fitness, on the other 75% of patients", S_MIN, c=GREY)
rr(1.5, 27.2, 56.0, 35.0, lw=1.0, r=0.7)
badge(3.3, 33.2, 3, TRAIN)
T(5.2, 33.2, "Classifier", S_HEAD, "bold", ha="left")


def box(x0, x1, s, fc="white", ec=LINE, lw=1.0, w="normal"):
    rr(x0, 29.6, x1, 33.6, fc=fc, ec=ec, lw=lw, r=0.5)
    T((x0 + x1) / 2, 31.6, s, S_MIN, w)


box(13.2, 22.4, f"≈ {int(round(np.mean(_nfs)))} selected\nfeatures")
arrow(22.5, 31.6, 24.0, 31.6, INK, 1.2, 8)
box(24.1, 36.8, "Standardise\n(training statistics)")
arrow(36.9, 31.6, 38.4, 31.6, INK, 1.2, 8)
box(
    38.5, 55.2, "Linear SVM (balanced)\nC tuned on inner CV", fc=TRAIN_L, ec=TRAIN, lw=1.5, w="bold"
)
T(
    34.4,
    28.2,
    "trained on all training patients  ·  classes: glioma, meningioma, pituitary",
    S_MIN,
    c=GREY,
)
rr(58.6, 26.2, 71.9, 59.4, fc=TEST_L, ec=TEST, lw=1.4, r=1.0)
T(65.25, 57.2, "Held-out patients", S_HEAD - 0.2, "bold", c=TEST)
ax.add_patch(Arc((65.25, 52.9), 2.4, 3.2, theta1=0, theta2=180, lw=2.4, color=TEST, zorder=6))
rr(63.35, 50.4, 67.15, 53.0, fc=TEST, ec=TEST, lw=0.8, r=0.5, z=6)
ax.add_patch(Circle((65.25, 51.9), 0.4, fc="white", ec="none", zorder=7))
T(65.25, 47.6, "never used for", S_MIN, "bold", c=GREY)
for i, s_ in enumerate(("cleaning, filters", "prefilter, search", "choosing C", "SVM training")):
    yy = 44.9 - i * 2.7
    T(60.3, yy, "×", 10.5, "bold", c=TEST, ha="center")
    T(61.5, yy, s_, S_MIN, ha="left")
rr(59.8, 28.8, 70.7, 34.4, fc="white", ec=TEST, lw=1.2, r=0.6)
T(65.25, 31.6, "scored once\nper fold", S_BODY, "bold", c=TEST)
rr(0.5, 1.0, 71.9, 24.0, fc=TEST_L, ec=TEST, lw=1.4, r=1.0)
badge(2.5, 22.4, 4, TEST)
T(
    4.4,
    22.4,
    "Evaluation and explanation  —  held-out patients, 5 folds",
    S_TITLE - 0.2,
    "bold",
    ha="left",
    c=TEST,
)
arrow(44.0, 26.2, 44.0, 24.3, TRAIN, 1.8, 11)
T(45.2, 25.2, "model + features", S_MIN, "bold", ha="left", c=TRAIN)
arrow(65.25, 26.2, 65.25, 24.3, TEST, 1.8, 11)
T(64.2, 25.2, "test slices", S_MIN, "bold", ha="right", c=TEST)
T(13.0, 19.9, "Confusion matrix (pooled)", S_HEAD, "bold")
ic = inset(7.6, 5.4, 19.6, 18.0)
Rn = CM / CM.sum(1, keepdims=True)
ic.imshow(Rn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(3):
    for j in range(3):
        ic.text(
            j,
            i,
            f"{int(CM[i, j])}",
            ha="center",
            va="center",
            fontsize=S_BODY,
            color="white" if Rn[i, j] > 0.5 else INK,
            fontweight="bold" if i == j else "normal",
        )
lab = ["Men.", "Gli.", "Pit."]
ic.set_xticks(range(3))
ic.set_xticklabels(lab, fontsize=S_MIN)
ic.set_yticks(range(3))
ic.set_yticklabels(lab, fontsize=S_MIN)
ic.set_xlabel("predicted", fontsize=S_MIN, labelpad=0.5)
ic.set_ylabel("true", fontsize=S_MIN, labelpad=0.5)
ic.tick_params(length=0, pad=1.2)
[s.set_color(LINE) for s in ic.spines.values()]
T(36.0, 19.9, "Performance (5 folds)", S_HEAD, "bold")
for k, (v, n) in enumerate(
    (
        (met.macro_f1, "macro-F1"),
        (met.mcc, "MCC"),
        (met.balanced_accuracy, "balanced acc."),
        (met.macro_auc_ovr, "AUC (OvR)"),
    )
):
    x0 = 25.6 + k % 2 * 10.4
    y0 = 11.4 - k // 2 * 7.2
    rr(x0, y0, x0 + 9.8, y0 + 6.4, fc="white", ec=LINE, lw=1.0, r=0.6)
    T(x0 + 4.9, y0 + 4.0, f"{v:.3f}", 11.5, "bold", c=TEST)
    T(x0 + 4.9, y0 + 1.4, n, S_MIN, "bold", c=GREY)
T(60.2, 19.9, "Largest SVM weights (fold 1)", S_HEAD, "bold")
mx = max((v for _, v in top))
for i, (c, v) in enumerate(top):
    yy = 17.6 - i * 1.65
    ax.add_patch(
        Rectangle(
            (58.0, yy - 0.55),
            10.0 * v / mx,
            1.1,
            fc=DEEP if c.startswith("resnet") else RAD,
            ec="none",
            zorder=5,
        )
    )
    T(57.6, yy, short(c), S_MIN, ha="right")
T(62.4, 9.6, "mean |weight|, standardised", S_MIN, c=GREY)
T(60.2, 7.9, "Feature origin (5 folds)", S_BODY, "bold")
tot = nd + nr
wd = 22.0 * nd / tot
rr(48.0, 4.5, 48.0 + wd, 6.5, fc=DEEP, ec="none", r=0.3)
rr(48.0 + wd, 4.5, 70.0, 6.5, fc=RAD, ec="none", r=0.3)
T(48.0 + wd / 2, 5.5, f"{100 * nd / tot:.0f}%", S_MIN + 0.4, "bold", c="white")
T(48.0 + wd + (22.0 - wd) / 2, 5.5, f"{100 * nr / tot:.0f}%", S_MIN + 0.4, "bold", c="white")
ax.add_patch(Rectangle((49.2, 2.35), 1.2, 1.2, fc=DEEP, ec="none", zorder=6))
T(51.0, 2.95, f"ResNet-50 deep: {nd}", S_MIN, ha="left", c=INK)
ax.add_patch(Rectangle((62.0, 2.35), 1.2, 1.2, fc=RAD, ec="none", zorder=6))
T(63.8, 2.95, f"radiomic: {nr}", S_MIN, ha="left", c=INK)
fig.canvas.draw()
rend = fig.canvas.get_renderer()
items = []
for t in ax.texts:
    items.append(
        (
            t.get_text().replace("\n", " ")[:30],
            t.get_window_extent(rend),
            t.get_fontsize(),
            t.get_fontweight(),
        )
    )
for a_ in fig.axes[1:]:
    for t in (
        a_.texts + a_.get_xticklabels() + a_.get_yticklabels() + [a_.xaxis.label, a_.yaxis.label]
    ):
        if t.get_text():
            items.append(
                (
                    t.get_text().replace("\n", " ")[:30],
                    t.get_window_extent(rend),
                    t.get_fontsize(),
                    t.get_fontweight(),
                )
            )
print("smallest font:", min((i[2] for i in items)), "pt;  texts:", len(items))
for (sz, wt), n in sorted(
    collections.Counter(
        ((round(i[2], 1), "bold" if i[3] in ("bold", 700) else "regular") for i in items)
    ).items()
):
    print(f"  {sz:>4} pt {wt:<8} x{n}")
fb = fig.bbox
bad = 0
for i in range(len(items)):
    n1, b1 = (items[i][0], items[i][1])
    if b1.x0 < fb.x0 or b1.y0 < fb.y0 or b1.x1 > fb.x1 or (b1.y1 > fb.y1):
        print("OFF PAGE:", n1)
        bad += 1
    for j in range(i + 1, len(items)):
        n2, b2 = (items[j][0], items[j][1])
        ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ox > 1 and oy > 1:
            print(f"OVERLAP: '{n1}' x '{n2}'")
            bad += 1
print("layout check:", "clean" if bad == 0 else f"{bad} problem(s)")
out = os.path.join(EXP, "Figures")
fig.savefig(os.path.join(out, "main_figure_v7_A4.png"), dpi=600, facecolor="white")
fig.savefig(os.path.join(out, "main_figure_v7_A4.pdf"), facecolor="white")
fig.savefig(os.path.join(out, "main_figure_v7_A4.svg"), facecolor="white")
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(os.path.join(out, "main_figure_v7_A4_editable.svg"), facecolor="white")
print("saved", round(W / 10 * 2.54, 2), "cm x", round(H / 10 * 2.54, 2), "cm")
