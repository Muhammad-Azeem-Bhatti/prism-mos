import os, sys, pickle, warnings

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import leak_free_pipeline as lf
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    recall_score,
)
import config

R = os.path.join(EXP, "Results")
EXT = os.path.join(R, "external")
rad = pd.read_csv(os.path.join(EXT, "brisc_radiomic_features.csv"))
deep = pd.read_csv(os.path.join(EXT, "brisc_deep_features.csv"))
B = rad.merge(deep, on="filename")
yb = B["target"].to_numpy(int)
print("BRISC:", B.shape, np.bincount(yb)[1:])
man = pd.read_csv(config.BRISC_MANIFEST)
man = man[(man.task == "segmentation") & ~man.is_mask].set_index("filename")
assert man.index.is_unique
plane = man.loc[B.filename, "plane_code"].to_numpy()
X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))


def feats(cfg, fold):
    if cfg.startswith("baseline_"):
        r = [
            r
            for r in pickle.load(
                open(os.path.join(R, "nb5_cache", f"baselines_seed42_fold{fold}_n10000.pkl"), "rb")
            )
            if r["config"] == cfg
        ][0]
        return (r["features"], 1.0)
    cache = "nb5_cache" if cfg in ("C1", "C2", "C3", "C4") else "nb6_cache"
    r = [
        r
        for r in pickle.load(
            open(
                os.path.join(R, cache, f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"), "rb"
            )
        )["rows"]
        if r["selection"] == "max"
    ][0]
    return (r["features"], r.get("C", 1.0))


def metrics(yt, yp, dec, classes):
    return dict(
        accuracy=accuracy_score(yt, yp),
        balanced_acc=balanced_accuracy_score(yt, yp),
        macro_f1=f1_score(yt, yp, average="macro"),
        mcc=matthews_corrcoef(yt, yp),
        auc=np.mean([roc_auc_score(yt == c, dec[:, i]) for i, c in enumerate(classes)]),
        **{
            f"recall_{n}": r
            for n, r in zip(("men", "gli", "pit"), recall_score(yt, yp, average=None))
        },
    )


CFGS = [
    "C4_ws_rep_strict",
    "C4_ws_rep",
    "C4",
    "C1",
    "baseline_l1_svm",
    "baseline_topk_F",
    "baseline_rfe",
]
rows = []
cms = {}
plane_rows = []
for cfg in CFGS:
    for fold, (tr, te) in enumerate(splits):
        cols, C = feats(cfg, fold)
        missing = [c for c in cols if c not in B.columns]
        assert not missing, missing[:3]
        m = Pipeline(
            [
                ("sc", StandardScaler()),
                ("svm", SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)),
            ]
        ).fit(X.iloc[tr][cols].to_numpy(), y[tr])
        yi = m.predict(X.iloc[te][cols].to_numpy())
        mi = metrics(y[te], yi, m.decision_function(X.iloc[te][cols].to_numpy()), m.classes_)
        dec = m.decision_function(B[cols].to_numpy())
        ye = m.classes_[dec.argmax(1)] if False else m.predict(B[cols].to_numpy())
        me = metrics(yb, ye, dec, m.classes_)
        rows.append(
            dict(
                config=cfg,
                fold=fold,
                n_features=len(cols),
                **{f"int_{k}": v for k, v in mi.items()},
                **{f"ext_{k}": v for k, v in me.items()},
            )
        )
        if cfg == "C4_ws_rep_strict":
            cms[fold] = confusion_matrix(yb, ye, labels=[1, 2, 3])
            for pl in ("ax", "co", "sa"):
                s = plane == pl
                plane_rows.append(
                    dict(
                        fold=fold,
                        plane=pl,
                        n=int(s.sum()),
                        macro_f1=f1_score(yb[s], ye[s], average="macro"),
                        accuracy=accuracy_score(yb[s], ye[s]),
                    )
                )
df = pd.DataFrame(rows)
df.to_csv(os.path.join(EXT, "brisc_external_scores_folds.csv"), index=False)
st = [
    pickle.load(
        open(
            os.path.join(
                R, "nb6_cache", f"outer_seed42_fold{f}_pop300_gen100_k3_C4_ws_rep_strict.pkl"
            ),
            "rb",
        )
    )["rows"]
    for f in range(5)
]
stored = [[r for r in rr if r["selection"] == "max"][0]["macro_f1"] for rr in st]
mine = df[df.config == "C4_ws_rep_strict"].sort_values("fold").int_macro_f1.to_numpy()
print(
    "sanity (strict) refit vs stored internal macro-F1, max abs diff:",
    float(np.abs(np.array(stored) - mine).max()),
)
agg = (
    df.groupby("config").agg(
        **{
            f"{k}_{s}": (f"{p}_{k}", fn)
            for k in ("macro_f1", "mcc", "balanced_acc", "auc", "accuracy")
            for p in ("int", "ext")
            for s, fn in (("mean", "mean"),)
        }
    )
    if False
    else None
)
out = []
for cfg in CFGS:
    d = df[df.config == cfg].sort_values("fold")
    r = dict(config=cfg, n_features=d.n_features.mean())
    for k in ("macro_f1", "mcc", "balanced_acc", "auc", "accuracy"):
        r[f"int_{k}"] = d[f"int_{k}"].mean()
        r[f"ext_{k}"] = d[f"ext_{k}"].mean()
        r[f"ext_{k}_sd"] = d[f"ext_{k}"].std(ddof=1)
    r["drop_macro_f1"] = (d.int_macro_f1 - d.ext_macro_f1).mean()
    out.append(r)
S = pd.DataFrame(out)
S.to_csv(os.path.join(EXT, "brisc_external_scores_summary.csv"), index=False)
pd.set_option("display.width", 220, "display.max_columns", 30)
print(
    S[
        [
            "config",
            "n_features",
            "int_macro_f1",
            "ext_macro_f1",
            "ext_macro_f1_sd",
            "drop_macro_f1",
            "ext_mcc",
            "ext_balanced_acc",
            "ext_auc",
            "ext_accuracy",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
d = df[df.config == "C4_ws_rep_strict"].sort_values("fold")
print(
    "\nSTRICT per fold  internal -> external macro-F1:",
    [f"{a:.3f}->{b:.3f}" for a, b in zip(d.int_macro_f1, d.ext_macro_f1)],
)
dd = d.int_macro_f1.values - d.ext_macro_f1.values
print(
    f"paired drop mean {dd.mean():.4f} sd {dd.std(ddof=1):.4f} | t-test p = {stats.ttest_1samp(dd, 0).pvalue:.3f} | wilcoxon p = {stats.wilcoxon(dd).pvalue:.3f}"
)
print(
    "strict external per-class recall (mean over folds): men %.3f gli %.3f pit %.3f"
    % tuple((d[f"ext_recall_{n}"].mean() for n in ("men", "gli", "pit")))
)
cm = sum(cms.values()) / 5
pd.DataFrame(
    cm.round(1),
    index=["true_men", "true_gli", "true_pit"],
    columns=["pred_men", "pred_gli", "pred_pit"],
).to_csv(os.path.join(EXT, "brisc_external_confusion_strict_avg.csv"))
print("avg confusion (rows true men/gli/pit; cols pred):\n", cm.round(0).astype(int))
pd.DataFrame(plane_rows).to_csv(os.path.join(EXT, "brisc_external_by_plane_folds.csv"), index=False)
P = (
    pd.DataFrame(plane_rows)
    .groupby("plane")
    .agg(n=("n", "first"), macro_f1=("macro_f1", "mean"), accuracy=("accuracy", "mean"))
    .round(3)
)
print("strict external by plane:\n", P.to_string())
