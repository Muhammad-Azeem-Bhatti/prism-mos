import os, sys, io, pickle

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import numpy as np, pandas as pd
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
from pymoo.indicators.hv import HV
import config

R = os.path.join(EXP, "Results")
CSV = os.path.join(R, "nb5_ablation_overall_metrics.csv")
NAME = "C4_ws_rep_strict"


def hv(F):
    k = F[:, 1]
    ok = (k >= 5) & (k <= 30)
    return (
        float(HV(ref_point=np.array([1.0, 1.0]))(np.column_stack([1 + F[ok, 0], k[ok] / 30.0])))
        if ok.any()
        else 0.0
    )


X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
rec = dict(n=[], acc=[], f1=[], mcc=[], red=[], hv=[], inner=[], rt=[])
for f, (tr, te) in enumerate(splits):
    d = pickle.load(
        open(
            os.path.join(R, "nb6_cache", f"outer_seed42_fold{f}_pop300_gen100_k3_{NAME}.pkl"), "rb"
        )
    )
    r = [x for x in d["rows"] if x["selection"] == "max"][0]
    cols = r["features"]
    c = np.abs(np.corrcoef(X.iloc[tr][cols].to_numpy(), rowvar=False))
    red = float(c[np.triu_indices(len(cols), 1)].mean())
    for k, v in zip(
        ("n", "acc", "f1", "mcc", "red", "hv", "inner", "rt"),
        (
            r["n_features"],
            r["accuracy"],
            r["macro_f1"],
            r["mcc"],
            red,
            hv(d["front_F"]),
            r["inner_f1"],
            r["runtime_sec"],
        ),
    ):
        rec[k].append(v)
rec = {k: np.array(v) for k, v in rec.items()}
pm = lambda v, dgt=4: f"{v.mean():.{dgt}f} ± {v.std(ddof=1):.{dgt}f}"
full = pd.read_csv(os.path.join(R, "nb5_ablation_full_metrics.csv")).set_index("config").loc[NAME]
txt = open(CSV, encoding="utf-8-sig").read().replace("\r\n", "\n").strip()
b1, b2 = txt.split("\n\n")
d1 = pd.read_csv(io.StringIO(b1))
d2 = pd.read_csv(io.StringIO(b2), dtype=str)
assert NAME not in set(d1.Config), "row already present"
desc = "3 objectives; HHO crossover; filter 1 (F-score) + filter 2 (L1-SVM, top 300) and warm-start seeds fitted on a separate 25% of the training patients; 3x3 repeated inner folds on the other 75%; SVM C tuned on inner folds"
new1 = {
    "Config": NAME,
    "Description": desc,
    "Features": round(float(full.n_features), 1),
    "Accuracy": full.accuracy,
    "Balanced accuracy": full.balanced_accuracy,
    "Macro precision": full.macro_precision,
    "Macro recall (sensitivity)": full.macro_recall,
    "Macro specificity": full.macro_specificity,
    "Macro-F1": full.macro_f1,
    "Weighted F1": full.weighted_f1,
    "MCC": full.mcc,
    "Cohen kappa": full.kappa,
    "AUC (OvR)": full.macro_auc_ovr,
    "Fold macro-F1 mean": full.fold_f1_mean,
    "Fold macro-F1 sd": full.fold_f1_sd,
}
d1 = pd.concat(
    [d1, pd.DataFrame([{k: round(v, 4) if isinstance(v, float) else v for k, v in new1.items()}])],
    ignore_index=True,
)
cols2 = list(d2.columns)
new2 = [
    NAME,
    f"{rec['n'].mean():.1f}",
    pm(rec["acc"]),
    pm(rec["f1"]),
    pm(rec["mcc"]),
    f"{rec['red'].mean():.4f}",
    pm(rec["hv"]),
    pm(rec["inner"]),
    f"{(rec['inner'] - rec['f1']).mean():+.4f}",
    pm(rec["rt"] / 100, 2),
    f"{rec['rt'].mean() / 60:.1f}",
]
assert len(new2) == len(cols2), (len(new2), cols2)
d2 = pd.concat([d2, pd.DataFrame([new2], columns=cols2)], ignore_index=True)
out = d1.to_csv(index=False).rstrip("\n") + "\n\n" + d2.to_csv(index=False).rstrip("\n") + "\n"
open(CSV, "w", encoding="utf-8-sig", newline="").write(out)
print(d2.iloc[-1].to_dict())
