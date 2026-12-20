import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import config

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(HERE)
DEFAULT_CODE_DIR = config.DATA_ROOT


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--code-dir", default=DEFAULT_CODE_DIR, help="Folder holding the experiment CSVs."
    )
    p.add_argument(
        "--features",
        default=os.path.join("Ablation CSV Results", "selected_features_C4_max.csv"),
        help="CSV (relative to --code-dir) with selected features + label as last column.",
    )
    p.add_argument(
        "--cleaned",
        default="figshare_cleaned_hybrid_features.csv",
        help="Cleaned CSV (relative to --code-dir), used only to check row alignment.",
    )
    p.add_argument("--id-map", default=os.path.join(EXP_DIR, "patient_id_map.csv"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 7, 13])
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--out-dir", default=os.path.join(EXP_DIR, "Results"))
    return p.parse_args()


def load_data(args):
    feat_path = os.path.join(args.code_dir, args.features)
    df = pd.read_csv(feat_path)
    y = df.iloc[:, -1].to_numpy()
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    m = pd.read_csv(args.id_map).sort_values("row_index")
    if len(m) != len(df):
        sys.exit(f"Row mismatch: feature CSV has {len(df)} rows, id map has {len(m)}.")
    pairs = pd.DataFrame({"map": m["label"].to_numpy(), "csv": y}).drop_duplicates()
    if pairs["map"].nunique() != len(pairs) or pairs["csv"].nunique() != len(pairs):
        sys.exit(
            "Label mismatch between feature CSV and patient_id_map.csv - rows are not aligned."
        )
    cleaned_path = os.path.join(args.code_dir, args.cleaned)
    cols = list(df.columns[:-1])
    cl = pd.read_csv(cleaned_path, usecols=cols + [])
    if not np.allclose(cl[cols].to_numpy(), X, atol=1e-09):
        sys.exit("Feature CSV rows do not match the cleaned CSV row order.")
    groups = m["patient_id"].astype(str).to_numpy()
    print(f"Features: {feat_path}")
    print(
        f"Samples {X.shape[0]} | features {X.shape[1]} | patients {len(set(groups))} | classes {np.unique(y).tolist()}"
    )
    return (X, y, groups, cols)


def fit_eval(X, y, tr, te):
    sc = StandardScaler().fit(X[tr])
    clf = SVC(kernel="linear", C=1.0, class_weight="balanced", random_state=42)
    clf.fit(sc.transform(X[tr]), y[tr])
    pred = clf.predict(sc.transform(X[te]))
    return dict(
        accuracy=accuracy_score(y[te], pred),
        precision=precision_score(y[te], pred, average="macro", zero_division=0),
        recall=recall_score(y[te], pred, average="macro", zero_division=0),
        macro_f1=f1_score(y[te], pred, average="macro", zero_division=0),
        mcc=matthews_corrcoef(y[te], pred),
    )


def shared_patient_fraction(groups, tr, te):
    return float(np.isin(groups[te], np.unique(groups[tr])).mean())


def splitters(scheme, n_splits, seed):
    if scheme == "slice":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def run(X, y, groups, folds, seeds):
    rows = []
    for protocol, n_splits, take_first in (("cv", folds, False), ("holdout80_20", 5, True)):
        for scheme in ("slice", "patient"):
            for seed in seeds:
                spl = splitters(scheme, n_splits, seed)
                for k, (tr, te) in enumerate(
                    spl.split(X, y, groups if scheme == "patient" else None)
                ):
                    r = fit_eval(X, y, tr, te)
                    r.update(
                        protocol=protocol,
                        scheme=scheme,
                        seed=seed,
                        fold=k,
                        n_test=len(te),
                        shared_patient_frac=shared_patient_fraction(groups, tr, te),
                    )
                    rows.append(r)
                    if take_first:
                        break
    return pd.DataFrame(rows)


def summarise(res):
    metrics = ["accuracy", "macro_f1", "mcc", "shared_patient_frac"]
    per_seed = res.groupby(["protocol", "scheme", "seed"])[metrics].mean().reset_index()
    out = per_seed.groupby(["protocol", "scheme"])[metrics].agg(["mean", "std"])
    return out


def main():
    args = parse_args()
    X, y, groups, cols = load_data(args)
    res = run(X, y, groups, args.folds, args.seeds)
    os.makedirs(args.out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.features))[0]
    res.to_csv(os.path.join(args.out_dir, f"svm_slice_vs_patient_folds_{tag}.csv"), index=False)
    summ = summarise(res)
    summ.to_csv(os.path.join(args.out_dir, f"svm_slice_vs_patient_summary_{tag}.csv"))
    pd.set_option("display.width", 200)
    print("\nMean (std) across seeds; folds averaged within seed\n")
    print(summ.round(4).to_string())
    for protocol in ("cv", "holdout80_20"):
        s = (
            res[res.protocol == protocol]
            .groupby(["scheme", "seed"])[["accuracy", "macro_f1", "mcc"]]
            .mean()
            .groupby("scheme")
            .mean()
        )
        d = s.loc["slice"] - s.loc["patient"]
        print(
            f"\n[{protocol}] leakage gap (slice - patient): accuracy {d.accuracy:+.4f} | macro-F1 {d.macro_f1:+.4f} | MCC {d.mcc:+.4f}"
        )
    print(f"\nSaved to: {args.out_dir}")


if __name__ == "__main__":
    main()
