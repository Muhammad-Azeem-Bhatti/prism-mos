import os, sys, pickle, collections, numpy as np, pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import config

X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))
rows = []
for fold, (tr, te) in enumerate(splits):
    r = [
        x
        for x in pickle.load(
            open(
                os.path.join(
                    R, "nb6_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_C4_ws_rep_strict.pkl"
                ),
                "rb",
            )
        )["rows"]
        if x["selection"] == "max"
    ][0]
    cols = r["features"]
    m = Pipeline(
        [
            ("sc", StandardScaler()),
            ("svm", SVC(kernel="linear", C=r["C"], class_weight="balanced", random_state=42)),
        ]
    ).fit(X.iloc[tr][cols].to_numpy(), y[tr])
    w = np.abs(m.named_steps["svm"].coef_).mean(0)
    for c, v in zip(cols, w):
        rows.append(
            dict(
                fold=fold + 1,
                feature=c,
                weight=float(v),
                origin="deep" if c.startswith("resnet") else "radiomic",
                C=r["C"],
            )
        )
D = pd.DataFrame(rows)
D.to_csv(os.path.join(R, "nb7_weights_per_fold.csv"), index=False)
print("per-fold origin counts:\n", D.groupby(["fold", "origin"]).size().unstack().to_string())
cnt = (
    D.groupby("feature")
    .agg(folds=("fold", "nunique"), mean_w=("weight", "mean"), origin=("origin", "first"))
    .sort_values(["folds", "mean_w"], ascending=False)
)
print(
    "distinct", len(cnt), "| by number of folds:", cnt.folds.value_counts().sort_index().to_dict()
)
print(cnt[cnt.folds >= 2].round(3).to_string())
print("fold 1 top 10:")
print(
    D[D.fold == 1]
    .sort_values("weight", ascending=False)
    .head(10)
    .round(3)[["feature", "weight", "origin"]]
    .to_string(index=False)
)
print("C per fold", D.groupby("fold").C.first().to_dict())
