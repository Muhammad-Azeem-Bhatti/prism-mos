import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from matplotlib.text import Text

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(EXP, "Figures")
NAVY, GREY, LINE, INK, PALE = ("#1F3A5F", "#3A4756", "#9FACBA", "#101A24", "#F3F5F8")
C_INIT, C_OP, C_EVAL, C_SEL = ("#2E7D32", "#1B6FA8", "#D55E00", "#1F3A5F")
S_MIN, S_BODY = (8.0, 8.4)
W, H = (5.45, 8.2)
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
Y = lambda t: H - t
shapes = []


def T(x, t, s, size=S_MIN, w="normal", c=INK, ha="center", box=None, **k):
    o = ax.text(
        x, Y(t), s, fontsize=size, fontweight=w, ha=ha, va="center", color=c, linespacing=1.12, **k
    )
    if box:
        shapes.append((o, box))
    return o


def rbox(x0, t0, w, h, ec, fc=PALE, lw=1.5, r=0.05):
    ax.add_patch(
        FancyBboxPatch(
            (x0, Y(t0 + h)),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=1,
        )
    )
    return (x0, x0 + w, t0, t0 + h)


def diamond(cx, ct, w, h, ec):
    ax.add_patch(
        Polygon(
            [(cx, Y(ct - h / 2)), (cx + w / 2, Y(ct)), (cx, Y(ct + h / 2)), (cx - w / 2, Y(ct))],
            closed=True,
            fc=PALE,
            ec=ec,
            lw=1.5,
            zorder=1,
        )
    )


def arrow(x0, t0, x1, t1, col=GREY, lw=1.3, head=True):
    ax.annotate(
        "",
        xy=(x1, Y(t1)),
        xytext=(x0, Y(t0)),
        arrowprops=dict(
            arrowstyle="-|>" if head else "-",
            color=col,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=9,
        ),
        zorder=3,
    )


def dot(x, t):
    ax.add_patch(Circle((x, Y(t)), 0.055, fc=GREY, ec="none", zorder=4))


MX = 2.15
b = rbox(MX - 2.0, 0.05, 4.0, 0.74, C_SEL, lw=1.7)
T(MX, 0.2, "INPUT: filtered feature pool (300 features)", S_BODY, "bold", NAVY, box=b)
T(
    MX,
    0.5,
    "F-score and L1-SVM filters, fitted on a separate\n25% of the training patients",
    S_MIN,
    box=b,
)
arrow(MX, 0.79, MX, 0.96)
GC = 1.3
diamond(MX, GC, 1.7, 0.68, GREY)
T(MX, GC, "Generation = 0?", S_MIN, "bold", box=(MX - 0.62, MX + 0.62, GC - 0.18, GC + 0.18))
arrow(MX + 0.85, GC, 3.45, GC)
T(3.22, GC - 0.14, "YES", S_MIN, "bold", GREY)
b = rbox(3.45, 0.87, 1.9, 0.9, C_INIT, lw=1.7)
T(4.4, 1.02, "Warm start + OBL fill", S_MIN, "bold", C_INIT, box=b)
T(
    4.4,
    1.4,
    "seeds: top-k F-score and\nL1-SVM subsets (k = 5-30),\nthen random vectors and\ntheir opposites",
    S_MIN,
    box=b,
)
arrow(MX, GC + 0.34, MX, 1.97)
T(MX + 0.3, GC + 0.52, "NO", S_MIN, "bold", GREY)
dot(MX, 2.0)
ax.plot([4.4, 4.4, MX + 0.06], [Y(1.77), Y(2.0), Y(2.0)], color=GREY, lw=1.3, zorder=3)
arrow(MX, 2.0, MX, 2.2)
PC = 2.6
diamond(MX, PC, 2.2, 0.8, GREY)
T(
    MX,
    PC,
    "Evolutionary\nprobability < 0.7?",
    S_MIN,
    "bold",
    box=(MX - 0.66, MX + 0.66, PC - 0.22, PC + 0.22),
)
arrow(MX + 1.1, PC, 3.7, PC)
T(3.47, PC - 0.14, "YES", S_MIN, "bold", GREY)
b = rbox(3.7, PC - 0.29, 1.65, 0.58, C_OP, lw=1.7)
T(4.525, PC - 0.1, "Uniform crossover", S_MIN, "bold", C_OP, box=b)
T(4.525, PC + 0.12, "(UC, 70%)", S_MIN, box=b)
arrow(MX, PC + 0.4, MX, 3.2)
T(MX + 0.3, PC + 0.46, "NO", S_MIN, "bold", GREY)
b = rbox(MX - 1.25, 3.2, 2.5, 0.56, C_OP, lw=1.7)
T(MX, 3.38, "Harris Hawks optimizer", S_MIN, "bold", C_OP, box=b)
T(MX, 3.6, "(HHO, 30%)", S_MIN, box=b)
arrow(MX, 3.76, MX, 3.94, head=False)
dot(MX, 3.97)
ax.plot([4.525, 4.525, MX + 0.06], [Y(PC + 0.29), Y(3.97), Y(3.97)], color=GREY, lw=1.3, zorder=3)
arrow(MX, 3.97, MX, 4.14)
b = rbox(MX - 1.25, 4.14, 2.5, 0.4, C_OP, lw=1.7)
T(MX, 4.34, "Bit-flip mutation", S_MIN, "bold", C_OP, box=b)
arrow(MX, 4.54, MX, 4.72)
b = rbox(MX - 1.85, 4.72, 3.7, 1.04, C_EVAL, lw=1.7)
T(MX, 4.9, "Evaluate objectives", S_MIN, "bold", C_EVAL, box=b)
T(MX, 5.08, "linear SVM, patient-grouped inner CV (3 x 3 folds)", S_MIN, box=b)
for k, s_ in enumerate(
    ["f1: maximize macro-F1", "f2: minimize feature count (5-30)", "f3: minimize M-PCC redundancy"]
):
    T(MX - 1.65, 5.27 + k * 0.16, s_, S_MIN, ha="left", box=b)
arrow(MX, 5.76, MX, 5.94)
b = rbox(MX - 1.25, 5.94, 2.5, 0.38, C_SEL, lw=1.7)
T(MX, 6.13, "Non-dominated sorting (NSGA-II)", S_MIN, "bold", NAVY, box=b)
arrow(MX, 6.32, MX, 6.5)
DC = 6.8
diamond(MX, DC, 1.7, 0.6, GREY)
T(MX, DC, "Generation = T?", S_MIN, "bold", box=(MX - 0.62, MX + 0.62, DC - 0.15, DC + 0.15))
ax.plot(
    [MX - 0.85, 0.12, 0.12, MX - 0.06], [Y(DC), Y(DC), Y(2.0), Y(2.0)], color=GREY, lw=1.3, zorder=3
)
arrow(0.2, 2.0, MX - 0.06, 2.0)
T(0.62, DC - 0.14, "NO", S_MIN, "bold", GREY)
arrow(MX + 0.85, DC, 3.45, DC)
T(3.22, DC - 0.14, "YES", S_MIN, "bold", GREY)
b = rbox(3.45, 6.38, 1.9, 0.88, C_SEL, lw=1.7)
T(4.4, 6.53, "OUTPUT", S_MIN, "bold", NAVY, box=b)
T(
    4.4,
    6.92,
    "subset with the highest\ninner macro-F1 (ties: fewer\nfeatures, then lower\nredundancy)",
    S_MIN,
    box=b,
)
LT0 = 7.46
b = rbox(0.12, LT0, 5.21, 0.64, LINE, fc="white", lw=1.0, r=0.04)
T(0.24, LT0 + 0.16, "Colour key", S_MIN, "bold", NAVY, ha="left", box=b)
items = [
    (C_SEL, "Input, selection, output", 1.05, LT0 + 0.16),
    (C_INIT, "Initialization", 3.35, LT0 + 0.16),
    (C_OP, "Variation operators", 1.05, LT0 + 0.43),
    (C_EVAL, "Objective evaluation", 3.35, LT0 + 0.43),
]
for col, lab, x0, tt in items:
    ax.add_patch(
        FancyBboxPatch(
            (x0, Y(tt) - 0.045),
            0.16,
            0.09,
            boxstyle="round,pad=0,rounding_size=0.02",
            fc="white",
            ec=col,
            lw=1.6,
            zorder=2,
        )
    )
    T(x0 + 0.24, tt, lab, S_MIN, ha="left", box=b)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"wrapper_flowchart.{nm}"), dpi=600, facecolor="white")
plt.rcParams["svg.fonttype"] = "none"
fig.savefig(os.path.join(OUT, "wrapper_flowchart_editable.svg"), facecolor="white")
fig.canvas.draw()
rd = fig.canvas.get_renderer()
inv = ax.transData.inverted()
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
outside = []
for o, (x0, x1, t0, t1) in shapes:
    bb = o.get_window_extent(rd)
    (a0, b0), (a1, b1) = (inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1)))
    if a0 < x0 + 0.02 or a1 > x1 - 0.02 or Y(t1) + 0.01 > b0 or (Y(t0) - 0.01 < b1):
        outside.append(o.get_text()[:30])
Wp, Hp = fig.canvas.get_width_height()
off = [
    t.get_text()[:18]
    for t, bb in items
    if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > Wp + 1 or (bb.y1 > Hp + 1)
]
print(f"smallest font: {mn:.1f} | size: {W * 2.54:.2f} x {H * 2.54:.2f} cm")
print(
    "overlaps:",
    bad or "none",
    "| outside its shape:",
    outside or "none",
    "| off page:",
    off or "none",
)
