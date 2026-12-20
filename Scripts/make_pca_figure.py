import os, sys, pickle, numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "path"})
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
OUT = os.path.join(EXP, "Figures")
import leak_free_pipeline as lf
import config

NAVY, GREY, LINE, INK = ("#1F3A5F", "#3A4756", "#9FACBA", "#101A24")
CLS = {2: ("Glioma", "#4C78A8"), 1: ("Meningioma", "#E45756"), 3: ("Pituitary tumor", "#59A14F")}
X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
FOLD = 0
tr, te = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))[FOLD]
d = pickle.load(
    open(
        os.path.join(
            EXP,
            "Results",
            "nb6_cache",
            f"outer_seed42_fold{FOLD}_pop300_gen100_k3_C4_ws_rep_strict.pkl",
        ),
        "rb",
    )
)
sel = [r for r in d["rows"] if r["selection"] == "max"][0]["features"]
filt = d["kept_cols"]
clean = lf.fit_cleaning(X.iloc[tr])
sets = [
    ("A", f"Cleaned pool ({len(clean):,})", clean),
    ("B", f"Filtered ({len(filt)})", filt),
    ("C", f"Selected ({len(sel)})", sel),
]
fig, axes = plt.subplots(1, 3, figsize=(5.45, 2.2))
fig.subplots_adjust(left=0.085, right=0.995, top=0.855, bottom=0.315, wspace=0.34)
stats = []
for ax, (let, title, cols) in zip(axes, sets):
    sc = StandardScaler().fit(X.iloc[tr][cols])
    p = PCA(2, random_state=0).fit(sc.transform(X.iloc[tr][cols]))
    Z = p.transform(sc.transform(X.iloc[te][cols]))
    yt = y[te]
    for lab, (nm, col) in CLS.items():
        m = yt == lab
        ax.scatter(Z[m, 0], Z[m, 1], s=4, color=col, alpha=0.75, lw=0, rasterized=True)
    ev = p.explained_variance_ratio_
    sil = silhouette_score(Z, yt)
    stats.append((let, len(cols), ev.sum(), sil))
    ax.set_title(title, fontsize=8.4, fontweight="bold", color=NAVY, pad=4)
    ax.set_xlabel(f"PC1 ({ev[0] * 100:.0f}%)", fontsize=8, labelpad=1.5)
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.0f}%)", fontsize=8, labelpad=1.5)
    ax.tick_params(labelsize=8, length=2.5, pad=1.5)
    [(s.set_color(LINE), s.set_linewidth(0.9)) for s in ax.spines.values()]
    ax.text(
        0.04,
        0.96,
        let,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        color="white",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc=NAVY, ec="none"),
    )
hs = [plt.Line2D([], [], marker="o", ls="", color=c, ms=4.5, label=n) for n, c in CLS.values()]
fig.legend(
    handles=hs,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=8,
    handletextpad=0.2,
    columnspacing=1.6,
    bbox_to_anchor=(0.5, 0.0),
)
for nm in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"pca_feature_space.{nm}"), dpi=600, facecolor="white")
for s in stats:
    print(
        "panel %s: %d features | PC1+PC2 variance %.1f%% | silhouette (2-D, held-out) %.3f"
        % (s[0], s[1], s[2] * 100, s[3])
    )
print("held-out patients/slices:", len(set(g[te])), len(te), "| train patients:", len(set(g[tr])))
fig.canvas.draw()
mn = min(
    (t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_visible() and t.get_text().strip())
)
print("smallest font", mn, "| size cm", 5.45 * 2.54, 2.35 * 2.54)
