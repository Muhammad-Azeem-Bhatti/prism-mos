import os, sys, pickle, numpy as np, pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
import config

X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))


def red(cols, tr):
    C = np.abs(np.corrcoef(X.iloc[tr][cols].to_numpy(), rowvar=False))
    k = len(cols)
    return float(C[np.triu_indices(k, 1)].mean()) if k > 1 else 0.0


rows = []
nb5 = pd.read_csv(os.path.join(R, "nb5_ablation_folds.csv"))
sf = pd.read_csv(os.path.join(R, "nb5_ablation_selected_features.csv"))
for cfg in ("C1", "C2", "C3", "C4"):
    for mode in ("max", "knee"):
        for fold, (tr, te) in enumerate(splits):
            r = nb5[(nb5.config == cfg) & (nb5.selection == mode) & (nb5.fold == fold)].iloc[0]
            cols = (
                sf[(sf.config == cfg) & (sf.selection == mode) & (sf.fold == fold)]
                .features.iloc[0]
                .split("|")
            )
            rows.append(
                dict(
                    config=cfg,
                    mode=mode,
                    fold=fold,
                    n_features=len(cols),
                    accuracy=r.accuracy,
                    macro_f1=r.macro_f1,
                    mcc=r.mcc,
                    redundancy=red(cols, tr),
                )
            )
for cfg, lab in (("C4_ws_rep", "PRISM-MOS, non-strict"), ("C4_ws_rep_strict", "PRISM-MOS")):
    for fold, (tr, te) in enumerate(splits):
        d = pickle.load(
            open(
                os.path.join(R, "nb6_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"),
                "rb",
            )
        )
        for r in d["rows"]:
            rows.append(
                dict(
                    config=lab,
                    mode=r["selection"],
                    fold=fold,
                    n_features=r["n_features"],
                    accuracy=r["accuracy"],
                    macro_f1=r["macro_f1"],
                    mcc=r["mcc"],
                    redundancy=red(r["features"], tr),
                )
            )
D = pd.DataFrame(rows)
D.to_csv(os.path.join(R, "nb7_selection_modes_folds.csv"), index=False)
S = (
    D.groupby(["mode", "config"])
    .agg(
        n_features=("n_features", "mean"),
        accuracy=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        mcc=("mcc", "mean"),
        mcc_sd=("mcc", "std"),
        redundancy=("redundancy", "mean"),
    )
    .round(4)
)
S.to_csv(os.path.join(R, "nb7_selection_modes_summary.csv"))
order = ["C1", "C2", "C3", "C4", "PRISM-MOS, non-strict", "PRISM-MOS"]
for mode in ("max", "knee"):
    print("== mode", mode)
    for c in order:
        s = S.loc[mode, c]
        print(
            f"{c:24s} {s.n_features:5.1f} | acc {s.accuracy:.3f}+-{s.accuracy_sd:.3f} | F1 {s.macro_f1:.3f}+-{s.macro_f1_sd:.3f} | MCC {s.mcc:.3f}+-{s.mcc_sd:.3f} | red {s.redundancy:.3f}"
        )
