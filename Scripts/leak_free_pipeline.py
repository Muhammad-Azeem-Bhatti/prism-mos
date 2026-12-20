import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

F_THRESHOLD = 50.0


def load_raw(code_dir, id_map_path, raw_name="figshare_brain_tumor_hybrid_features.csv"):
    raw = pd.read_csv(os.path.join(code_dir, raw_name))
    m = pd.read_csv(id_map_path).sort_values("row_index").reset_index(drop=True)
    if len(raw) != len(m) or not (raw["file_name"].to_numpy() == m["file_name"].to_numpy()).all():
        raise ValueError(
            "Raw CSV rows are not aligned with patient_id_map.csv (file_name mismatch)."
        )
    if not (raw["target_label"].to_numpy() == m["label"].to_numpy()).all():
        raise ValueError("Label mismatch between raw CSV and patient_id_map.csv.")
    X = raw.drop(columns=["target_label", "file_name"])
    return (X, raw["target_label"].to_numpy(), m["patient_id"].astype(str).to_numpy())


def fit_cleaning(X_train):
    keep = X_train.columns[X_train.nunique() > 1]
    Xk = X_train[keep]
    corr = Xk.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = [c for c in upper.columns if (upper[c] >= 1.0).any()]
    return [c for c in keep if c not in set(drop)]


def fit_filter(X_train, y_train, threshold=F_THRESHOLD):
    F, _ = f_classif(X_train, y_train)
    return list(X_train.columns[np.nan_to_num(F) > threshold])


def make_model():
    return Pipeline(
        [("scaler", StandardScaler()), ("svm", SVC(kernel="linear", C=1.0, random_state=42))]
    )


def score(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    p = model.predict(Xte)
    return dict(
        accuracy=accuracy_score(yte, p),
        macro_f1=f1_score(yte, p, average="macro"),
        weighted_f1=f1_score(yte, p, average="weighted"),
        mcc=matthews_corrcoef(yte, p),
    )


def one_task(X, y, groups, protocol, seed, fold, tr, te, global_cols):
    if protocol == "C":
        clean_cols = fit_cleaning(X.iloc[tr])
        filt_cols = fit_filter(X.iloc[tr][clean_cols], y[tr])
    else:
        clean_cols, filt_cols = global_cols
    out = []
    for stage, cols in (("cleaned", clean_cols), ("cleaned+F>50", filt_cols)):
        r = score(
            make_model(), X.iloc[tr][cols].to_numpy(), y[tr], X.iloc[te][cols].to_numpy(), y[te]
        )
        r.update(
            protocol=protocol,
            stage=stage,
            seed=seed,
            fold=fold,
            n_features=len(cols),
            shared_patient_frac=float(np.isin(groups[te], np.unique(groups[tr])).mean()),
        )
        out.append(r)
    return out


def run(X, y, groups, seeds=(42, 0, 1), n_splits=5, n_jobs=-1):
    g_clean = fit_cleaning(X)
    g_filt = fit_filter(X[g_clean], y)
    print(
        f"Global preprocessing: {X.shape[1]} -> {len(g_clean)} (cleaning) -> {len(g_filt)} (F>{F_THRESHOLD:g})"
    )
    tasks = []
    for protocol in ("A", "B", "C"):
        for seed in seeds:
            if protocol == "A":
                spl = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(
                    X, y
                )
            else:
                spl = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=seed
                ).split(X, y, groups)
            for fold, (tr, te) in enumerate(spl):
                tasks.append((protocol, seed, fold, tr, te))
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        (
            delayed(one_task)(X, y, groups, p, s, f, tr, te, (g_clean, g_filt))
            for p, s, f, tr, te in tasks
        )
    )
    return (pd.DataFrame([r for rs in results for r in rs]), (len(g_clean), len(g_filt)))


def summarise(res):
    metrics = ["accuracy", "macro_f1", "weighted_f1", "mcc", "n_features", "shared_patient_frac"]
    per_seed = res.groupby(["stage", "protocol", "seed"])[metrics].mean().reset_index()
    return per_seed.groupby(["stage", "protocol"])[metrics].agg(["mean", "std"])
