import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import RFE, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
import grouped_nsga as gn
import leak_free_pipeline as lf


def topk_F(Xtr, ytr, k):
    F, _ = f_classif(Xtr, ytr)
    return list(Xtr.columns[np.argsort(-np.nan_to_num(F))[:k]])


def l1_svm(Xtr, ytr, k):
    Z = StandardScaler().fit_transform(Xtr.to_numpy())
    coef = None
    for C in (0.002, 0.004, 0.008, 0.016, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0):
        m = LinearSVC(penalty="l1", dual=False, C=C, max_iter=5000).fit(Z, ytr)
        coef = np.abs(m.coef_).mean(axis=0)
        if (coef > 1e-08).sum() >= k:
            break
    return list(Xtr.columns[np.argsort(-coef)[:k]])


def rfe(Xtr, ytr, k):
    Z = StandardScaler().fit_transform(Xtr.to_numpy())
    sel = RFE(SVC(kernel="linear", C=1.0), n_features_to_select=k, step=0.1).fit(Z, ytr)
    return list(Xtr.columns[sel.support_])


def random_search(Xtr, ytr, gtr, n_evals, inner_k, seed, n_jobs=-1, min_f=5, max_f=30):
    Ztr, Zte, Ytr, Yte = gn.build_inner(Xtr.to_numpy(), ytr, gtr, inner_k, seed)
    corr = np.abs(np.corrcoef(Xtr.to_numpy(), rowvar=False))
    rng = np.random.RandomState(seed)
    n = Xtr.shape[1]
    masks = np.zeros((n_evals, n), dtype=bool)
    for i in range(n_evals):
        masks[i, rng.choice(n, rng.randint(min_f, max_f + 1), replace=False)] = True
    chunks = np.array_split(np.arange(n_evals), 48)
    res = Parallel(n_jobs=n_jobs)(
        (delayed(gn._eval_batch)(masks[c], Ztr, Zte, Ytr, Yte, corr, min_f, max_f) for c in chunks)
    )
    R = np.vstack(res)
    order = np.lexsort((R[:, 2], R[:, 1], R[:, 0]))
    best = order[0]
    return (list(Xtr.columns[masks[best]]), float(R[best, 3]))


def run_baselines(X, y, groups, tr, te, seed, fold, k=25, n_evals=5000, inner_k=5):
    Xtr_all = X.iloc[tr]
    clean = lf.fit_cleaning(Xtr_all)
    filt = lf.fit_filter(Xtr_all[clean], y[tr])
    Xtr, Xte = (Xtr_all[filt], X.iloc[te][filt])
    out = []
    inner_f1 = {"random": np.nan}
    methods = {
        "topk_F": lambda: topk_F(Xtr, y[tr], k),
        "l1_svm": lambda: l1_svm(Xtr, y[tr], k),
        "rfe": lambda: rfe(Xtr, y[tr], k),
    }
    for name, fn in methods.items():
        cols = fn()
        r = gn.outer_score(Xtr, y[tr], Xte, y[te], cols)
        r.update(
            config=f"baseline_{name}",
            selection="fixed_k",
            seed=seed,
            fold=fold,
            n_features=len(cols),
            inner_f1=np.nan,
            features=cols,
        )
        out.append(r)
    cols, f1 = random_search(Xtr, y[tr], groups[tr], n_evals, inner_k, seed)
    r = gn.outer_score(Xtr, y[tr], Xte, y[te], cols)
    r.update(
        config="baseline_random",
        selection="best_inner",
        seed=seed,
        fold=fold,
        n_features=len(cols),
        inner_f1=f1,
        features=cols,
    )
    out.append(r)
    return out
