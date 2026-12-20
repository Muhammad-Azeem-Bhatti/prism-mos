import os, sys, pickle

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import numpy as np, pandas as pd
import leak_free_pipeline as lf, grouped_nsga as gn
from sklearn.model_selection import StratifiedGroupKFold
import config

if __name__ == "__main__":
    X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    R = os.path.join(EXP, "Results")
    rows = []
    for fold, (tr, te) in enumerate(splits):
        base = pickle.load(
            open(os.path.join(R, "nb5_cache", f"baselines_seed42_fold{fold}_n10000.pkl"), "rb")
        )
        c_nsga = pickle.load(
            open(
                os.path.join(
                    R, "nb6_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_C4_ws_rep.pkl"
                ),
                "rb",
            )
        )["rows"][0]["C"]
        for b in base:
            cols = b["features"]
            Xtr, Xte = (X.iloc[tr][cols], X.iloc[te][cols])
            Ztr, Zte, Ytr, Yte = gn.build_inner_repeated(
                Xtr.to_numpy(), y[tr], groups[tr], 3, 3, 42
            )
            corr = np.abs(np.corrcoef(Xtr.to_numpy(), rowvar=False))
            m = np.ones((1, len(cols)), dtype=bool)
            inner = {
                C: gn._eval_batch(m, Ztr, Zte, Ytr, Yte, corr, 1, 99, C)[0, 3] for C in gn.C_GRID
            }
            c_own = max(inner, key=inner.get)
            for tag, C in (("C1", 1.0), ("own", c_own), ("same", c_nsga)):
                r = gn.outer_score(Xtr, y[tr], Xte, y[te], cols, C=C)
                r.update(config=b["config"], tag=tag, C=C, fold=fold, n_features=len(cols))
                rows.append(r)
        print("fold", fold, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(R, "nb6_baselines_matched_C_folds.csv"), index=False)
    s = (
        df.groupby(["config", "tag"])
        .agg(macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"), mcc=("mcc", "mean"))
        .round(4)
    )
    print(s.to_string())
    s.to_csv(os.path.join(R, "nb6_baselines_matched_C_summary.csv"))
    print(df[df.tag == "own"].pivot(index="fold", columns="config", values="C"))
