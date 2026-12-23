import os
import pickle
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ["PYTHONPATH"] = _HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.crossover import Crossover
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import leak_free_pipeline as lf


class HybridHHOCrossover(Crossover):

    def __init__(self, hho_prob=0.3, **kwargs):
        super().__init__(2, 2, **kwargs)
        self.hho_prob = hho_prob

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.full((2, n_matings, n_var), False)
        algorithm = kwargs.get("algorithm")
        t = algorithm.n_gen
        T = algorithm.termination.n_max_gen if hasattr(algorithm.termination, "n_max_gen") else 100
        for i in range(n_matings):
            p1, p2 = (X[0, i], X[1, i])
            if np.random.random() < self.hho_prob:
                E = 2 * (2 * np.random.random() - 1) * (1 - t / T)
                if abs(E) >= 1:
                    mask = np.random.random(n_var) > 0.5
                    Y[0, i] = np.where(mask, p1, np.random.random(n_var) > 0.5)
                    Y[1, i] = np.where(~mask, p2, np.random.random(n_var) > 0.5)
                elif abs(E) >= 0.5:
                    Y[0, i] = np.logical_and(p1, p2)
                    Y[1, i] = np.logical_or(p1, p2)
                else:
                    Y[0, i] = p1 if np.random.random() > 0.5 else p2
                    Y[1, i] = np.logical_and(p1, p2)
            else:
                mask = np.random.random(n_var) > 0.5
                Y[0, i] = np.where(mask, p1, p2)
                Y[1, i] = np.where(mask, p2, p1)
        return Y.astype(float)


class SafeBitflip(BitflipMutation):

    def _do(self, problem, X, **kwargs):
        return super()._do(problem, X.astype(bool), **kwargs)


class OBLSampling(Sampling):

    def _do(self, problem, n_samples, **kwargs):
        X_rand = np.random.random((n_samples // 2, problem.n_var)) > 0.5
        return np.vstack([X_rand, ~X_rand]).astype(float)


class WarmSampling(Sampling):

    def __init__(self, seeds):
        super().__init__()
        self.seeds = seeds

    def _do(self, problem, n_samples, **kwargs):
        n_fill = max(n_samples - len(self.seeds), 0)
        half = np.random.random(((n_fill + 1) // 2, problem.n_var)) > 0.5
        fill = np.vstack([half, ~half])[:n_fill]
        return np.vstack([self.seeds.astype(float), fill.astype(float)])[:n_samples]


def l1_rank(Xtr, ytr, k):
    from sklearn.svm import LinearSVC

    Z = StandardScaler().fit_transform(Xtr)
    for C in (0.002, 0.004, 0.008, 0.016, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0):
        coef = np.abs(
            LinearSVC(penalty="l1", dual=False, C=C, max_iter=5000).fit(Z, ytr).coef_
        ).mean(axis=0)
        if (coef > 1e-08).sum() >= k:
            break
    return np.argsort(-coef)


def warm_seeds(Xtr, ytr, k_lo=5, k_hi=30):
    from sklearn.feature_selection import f_classif

    F, _ = f_classif(Xtr, ytr)
    f_order = np.argsort(-np.nan_to_num(F))
    l_order = l1_rank(Xtr, ytr, k_hi)
    seeds = []
    for order in (f_order, l_order):
        for k in range(k_lo, k_hi + 1):
            m = np.zeros(Xtr.shape[1], dtype=bool)
            m[order[:k]] = True
            seeds.append(m)
    return np.unique(np.array(seeds), axis=0)


CONFIGS = {
    "C1": dict(n_obj=2, sampling="random", crossover="uniform"),
    "C2": dict(n_obj=3, sampling="random", crossover="uniform"),
    "C3": dict(n_obj=3, sampling="obl", crossover="uniform"),
    "C4": dict(n_obj=3, sampling="obl", crossover="hho"),
    "C4_as_run": dict(n_obj=3, sampling="random", crossover="hho"),
    "C4_nf": dict(n_obj=3, sampling="obl", crossover="hho", no_filter=True),
    "C1_nf": dict(n_obj=2, sampling="random", crossover="uniform", no_filter=True),
    "C2_nf": dict(n_obj=3, sampling="random", crossover="uniform", no_filter=True),
    "C3_nf": dict(n_obj=3, sampling="obl", crossover="uniform", no_filter=True),
    "C4_ws_rep_strict": dict(
        n_obj=3,
        sampling="warm",
        crossover="hho",
        prefilter=300,
        inner_reps=3,
        tune_C=True,
        strict=True,
    ),
    "C4_ws": dict(n_obj=3, sampling="warm", crossover="hho", prefilter=300),
    "C4_ws_rep": dict(
        n_obj=3, sampling="warm", crossover="hho", prefilter=300, inner_reps=3, tune_C=True
    ),
}


def _eval_batch(masks, Ztr, Zte, ytr, yte, corr, min_f, max_f, C=1.0):
    rows = []
    for m in masks:
        k = int(m.sum())
        if k == 0 or k > max_f:
            rows.append((0.0, float(k), 1.0, 0.0, 0.0, 1.0))
            continue
        idx = np.flatnonzero(m)
        f1s, accs, mccs = ([], [], [])
        for a, b, ya, yb in zip(Ztr, Zte, ytr, yte):
            clf = SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)
            clf.fit(a[:, idx], ya)
            p = clf.predict(b[:, idx])
            f1s.append(f1_score(yb, p, average="macro"))
            accs.append(accuracy_score(yb, p))
            mccs.append(matthews_corrcoef(yb, p))
        red = float(corr[np.ix_(idx, idx)][np.triu_indices(k, 1)].mean()) if k > 1 else 0.0
        f1 = float(np.mean(f1s))
        rows.append((-f1, float(k), red, f1, float(np.mean(accs)), float(np.mean(mccs))))
    return np.array(rows)


class GroupedFeatureSelection(Problem):

    def __init__(
        self, Ztr, Zte, ytr, yte, corr, n_jobs=-1, min_features=5, max_features=30, n_obj=3, C=1.0
    ):
        super().__init__(n_var=corr.shape[0], n_obj=n_obj, n_constr=2, xl=0, xu=1)
        self.n_obj_used = n_obj
        self.Ztr, self.Zte, self.ytr, self.yte, self.corr = (Ztr, Zte, ytr, yte, corr)
        self.n_jobs, self.min_f, self.max_f, self.C = (n_jobs, min_features, max_features, C)

    def _evaluate(self, X, out, *args, **kwargs):
        masks = X > 0.5
        n_chunks = min(len(masks), 48)
        chunks = np.array_split(np.arange(len(masks)), n_chunks)
        res = Parallel(n_jobs=self.n_jobs)(
            (
                delayed(_eval_batch)(
                    masks[c],
                    self.Ztr,
                    self.Zte,
                    self.ytr,
                    self.yte,
                    self.corr,
                    self.min_f,
                    self.max_f,
                    self.C,
                )
                for c in chunks
            )
        )
        R = np.vstack(res)
        k = masks.sum(axis=1)
        out["F"] = R[:, : self.n_obj_used]
        out["G"] = np.column_stack([self.min_f - k, k - self.max_f])
        out["f1"], out["acc"], out["mcc"] = (R[:, 3], R[:, 4], R[:, 5])


def build_inner(Xtr_std_cols, ytr, gtr, k, seed):
    Ztr, Zte, Ytr, Yte = ([], [], [], [])
    for a, b in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(
        Xtr_std_cols, ytr, gtr
    ):
        sc = StandardScaler().fit(Xtr_std_cols[a])
        Ztr.append(np.ascontiguousarray(sc.transform(Xtr_std_cols[a])))
        Zte.append(np.ascontiguousarray(sc.transform(Xtr_std_cols[b])))
        Ytr.append(ytr[a])
        Yte.append(ytr[b])
    return (Ztr, Zte, Ytr, Yte)


def build_inner_repeated(X, y, g, k, reps, seed):
    out = ([], [], [], [])
    for r in range(reps):
        for lst, part in zip(out, build_inner(X, y, g, k, seed + 1000 * r)):
            lst.extend(part)
    return out


C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def tune_C(seed_masks, Ztr, Zte, Ytr, Yte, corr, n_jobs=-1):
    best, best_f1 = (1.0, -1)
    chunks = np.array_split(np.arange(len(seed_masks)), min(len(seed_masks), 24))
    for C in C_GRID:
        res = Parallel(n_jobs=n_jobs)(
            (
                delayed(_eval_batch)(seed_masks[c], Ztr, Zte, Ytr, Yte, corr, 5, 30, C)
                for c in chunks
            )
        )
        f1 = float(np.vstack(res)[:, 3].mean())
        if f1 > best_f1:
            best, best_f1 = (C, f1)
    return best


def pick(front_X, front_F, mode):
    f1, nf = (-front_F[:, 0], front_F[:, 1])
    red = front_F[:, 2] if front_F.shape[1] > 2 else np.zeros(len(f1))
    if mode == "max":
        order = np.lexsort((red, nf, -f1))
        return int(order[0])
    rng = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-12)
    d = np.sqrt((1 - rng(f1)) ** 2 + rng(nf) ** 2 + rng(red) ** 2)
    return int(np.argmin(d))


def outer_score(Xtr, ytr, Xte, yte, cols, C=1.0):
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)),
        ]
    )
    return lf.score(model, Xtr[cols].to_numpy(), ytr, Xte[cols].to_numpy(), yte)


def run_outer_fold(
    X,
    y,
    groups,
    tr,
    te,
    seed,
    fold,
    pop_size,
    n_gen,
    inner_k,
    cache_dir,
    n_jobs=-1,
    verbose=False,
    config=None,
    callback=None,
    cache_suffix="",
):
    cfg = CONFIGS[config] if config else CONFIGS["C4_as_run"]
    tag = f"_{config}" if config else ""
    path = os.path.join(
        cache_dir,
        f"outer_seed{seed}_fold{fold}_pop{pop_size}_gen{n_gen}_k{inner_k}{tag}{cache_suffix}.pkl",
    )
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    np.random.seed(seed)
    Xtr_all, Xte_all = (X.iloc[tr], X.iloc[te])
    clean = lf.fit_cleaning(Xtr_all)
    sp = fit_ix = np.arange(len(tr))
    if cfg.get("strict"):
        sp, fit_ix = next(
            iter(
                StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed).split(
                    np.zeros(len(tr)), y[tr], groups[tr]
                )
            )
        )
    if cfg.get("no_filter"):
        filt = list(clean)
    elif cfg.get("strict"):
        from sklearn.feature_selection import f_classif

        Fs, _ = f_classif(Xtr_all[clean].iloc[fit_ix], y[tr][fit_ix])
        filt = [clean[i] for i in np.sort(np.argsort(-np.nan_to_num(Fs))[:1050])]
    else:
        filt = lf.fit_filter(Xtr_all[clean], y[tr])
    Xtr, Xte = (Xtr_all[filt], Xte_all[filt])
    seeds = None
    if cfg.get("prefilter"):
        top = np.sort(
            l1_rank(Xtr.to_numpy()[fit_ix], y[tr][fit_ix], cfg["prefilter"])[: cfg["prefilter"]]
        )
        filt = [filt[i] for i in top]
        Xtr, Xte = (Xtr_all[filt], Xte_all[filt])
    if cfg["sampling"] == "warm":
        seeds = warm_seeds(Xtr.to_numpy()[fit_ix], y[tr][fit_ix])
    Ztr, Zte, Ytr, Yte = build_inner_repeated(
        Xtr.to_numpy()[sp], y[tr][sp], groups[tr][sp], inner_k, cfg.get("inner_reps", 1), seed
    )
    corr = np.abs(np.corrcoef(Xtr.to_numpy()[sp], rowvar=False))
    C_svm = tune_C(seeds, Ztr, Zte, Ytr, Yte, corr, n_jobs) if cfg.get("tune_C") else 1.0
    problem = GroupedFeatureSelection(
        Ztr, Zte, Ytr, Yte, corr, n_jobs=n_jobs, n_obj=cfg["n_obj"], C=C_svm
    )
    sampling = (
        WarmSampling(seeds)
        if cfg["sampling"] == "warm"
        else OBLSampling() if cfg["sampling"] == "obl" else BinaryRandomSampling()
    )
    crossover = HybridHHOCrossover() if cfg["crossover"] == "hho" else UniformCrossover(prob=0.9)
    algo = NSGA2(
        pop_size=pop_size,
        sampling=sampling,
        crossover=crossover,
        mutation=SafeBitflip(prob=1.0 / len(filt)),
        eliminate_duplicates=True,
    )
    res = minimize(
        problem,
        algo,
        get_termination("n_gen", n_gen),
        seed=seed,
        verbose=verbose,
        callback=callback,
    )
    if res.X is None:
        pop = res.algorithm.pop
        cv = pop.get("CV").ravel()
        keep = cv <= cv.min()
        front_X, front_F = (pop.get("X")[keep] > 0.5, pop.get("F")[keep])
    else:
        front_X, front_F = (res.X > 0.5, res.F)
    if front_X.ndim == 1:
        front_X, front_F = (front_X[None, :], front_F[None, :])
    rows = []
    for mode in ("max", "knee"):
        i = pick(front_X, front_F, mode)
        cols = list(Xtr.columns[front_X[i]])
        r = outer_score(Xtr, y[tr], Xte, y[te], cols, C=C_svm)
        r.update(
            selection=mode,
            C=C_svm,
            seed=seed,
            fold=fold,
            config=config or "C4_as_run",
            n_features=len(cols),
            inner_f1=float(-front_F[i, 0]),
            inner_redundancy=float(front_F[i, 2]) if front_F.shape[1] > 2 else np.nan,
            n_filtered=len(filt),
            n_pareto=len(front_F),
            runtime_sec=time.time() - t0,
            features=cols,
        )
        rows.append(r)
    out = dict(
        rows=rows,
        front_F=front_F,
        front_X=front_X,
        kept_cols=list(Xtr.columns),
        n_gen=n_gen,
        pop_size=pop_size,
    )
    if callback is not None and hasattr(callback, "history"):
        out["history"] = callback.history
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out
