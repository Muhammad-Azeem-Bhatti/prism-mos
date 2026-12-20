import os, sys, pickle, warnings

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    f1_score,
)
import config

R = os.path.join(EXP, "Results")
NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}


def load_sets(fold):
    out = {}
    for cfg in ["C1", "C2", "C3", "C4", "C4_as_run"]:
        d = pickle.load(
            open(
                os.path.join(R, "nb5_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"),
                "rb",
            )
        )
        r = [x for x in d["rows"] if x["selection"] == "max"][0]
        out[cfg] = (r["features"], 1.0)
    for cfg in ["C4_ws", "C4_ws_rep", "C4_ws_rep_strict"]:
        d = pickle.load(
            open(
                os.path.join(R, "nb6_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"),
                "rb",
            )
        )
        r = [x for x in d["rows"] if x["selection"] == "max"][0]
        out[cfg] = (r["features"], r.get("C", 1.0))
    for r in pickle.load(
        open(os.path.join(R, "nb5_cache", f"baselines_seed42_fold{fold}_n10000.pkl"), "rb")
    ):
        out[r["config"].replace("baseline_", "")] = (r["features"], 1.0)
    return out


if __name__ == "__main__":
    X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
    classes = np.unique(y)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    store = {}
    for fold, (tr, te) in enumerate(splits):
        for cfg, (cols, C) in load_sets(fold).items():
            m = Pipeline(
                [
                    ("sc", StandardScaler()),
                    ("svm", SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)),
                ]
            )
            m.fit(X.iloc[tr][cols].to_numpy(), y[tr])
            Xt = X.iloc[te][cols].to_numpy()
            s = store.setdefault(cfg, dict(y=[], p=[], d=[], f1=[], nf=[], auc=[]))
            p = m.predict(Xt)
            s["y"].append(y[te])
            s["p"].append(p)
            s["d"].append(m.decision_function(Xt))
            s["f1"].append(f1_score(y[te], p, average="macro"))
            s["nf"].append(len(cols))
            dfn = m.decision_function(Xt)
            s["auc"].append(
                np.mean([roc_auc_score(y[te] == c, dfn[:, i]) for i, c in enumerate(classes)])
            )
    rows, cms = ([], [])
    order = [
        "C1",
        "C2",
        "C3",
        "C4",
        "C4_as_run",
        "C4_ws",
        "C4_ws_rep",
        "C4_ws_rep_strict",
        "topk_F",
        "l1_svm",
        "rfe",
        "random",
    ]
    for cfg in order:
        s = store[cfg]
        yt, yp, dd = map(np.concatenate, (s["y"], s["p"], s["d"]))
        cm = confusion_matrix(yt, yp, labels=classes)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        tn = cm.sum() - tp - fp - fn
        prec, rec, spec = (tp / (tp + fp), tp / (tp + fn), tn / (tn + fp))
        f1 = 2 * prec * rec / (prec + rec)
        r = dict(
            config=cfg,
            n_features=np.mean(s["nf"]),
            accuracy=tp.sum() / cm.sum(),
            balanced_accuracy=balanced_accuracy_score(yt, yp),
            macro_precision=prec.mean(),
            macro_recall=rec.mean(),
            macro_specificity=spec.mean(),
            macro_f1=f1.mean(),
            weighted_f1=f1_score(yt, yp, average="weighted"),
            mcc=matthews_corrcoef(yt, yp),
            kappa=cohen_kappa_score(yt, yp),
            macro_auc_ovr=np.mean(s["auc"]),
            fold_f1_mean=np.mean(s["f1"]),
            fold_f1_sd=np.std(s["f1"], ddof=1),
        )
        for i, c in enumerate(classes):
            r.update(
                {
                    f"{NAMES[c]}_precision": prec[i],
                    f"{NAMES[c]}_recall": rec[i],
                    f"{NAMES[c]}_specificity": spec[i],
                    f"{NAMES[c]}_f1": f1[i],
                    f"{NAMES[c]}_TP": tp[i],
                    f"{NAMES[c]}_FP": fp[i],
                    f"{NAMES[c]}_FN": fn[i],
                    f"{NAMES[c]}_TN": tn[i],
                }
            )
        rows.append(r)
        for i, c in enumerate(classes):
            cms.append(
                dict(
                    config=cfg,
                    true=NAMES[c],
                    **{f"pred_{NAMES[k]}": int(cm[i, j]) for j, k in enumerate(classes)},
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "nb5_ablation_full_metrics.csv"), index=False)
    pd.DataFrame(cms).to_csv(os.path.join(R, "nb5_ablation_confusion_matrices.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(
        df[
            [
                "config",
                "n_features",
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_specificity",
                "macro_f1",
                "weighted_f1",
                "mcc",
                "kappa",
                "macro_auc_ovr",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(pd.DataFrame(cms).to_string(index=False))
