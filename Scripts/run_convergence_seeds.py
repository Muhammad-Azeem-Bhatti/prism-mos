import os
import sys
import time
import pickle

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))

import numpy as np
from pymoo.core.callback import Callback
from pymoo.indicators.hv import HV
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

import config
import grouped_nsga as gn
import leak_free_pipeline as lf

HV_REF = HV(ref_point=np.array([1.0, 1.0]))


class GenerationHistory(Callback):
    def __init__(self, cfg="", seed=0, fold=0, n_gen=100):
        super().__init__()
        self.history = []
        self.meta = dict(cfg=cfg, seed=seed, fold=fold, n_gen=n_gen)
        self.t0 = time.time()
        self.bar = tqdm(
            total=n_gen,
            desc=f"{cfg} seed {seed} fold {fold}",
            ncols=100,
            mininterval=30,
            file=sys.stdout,
        )

    def notify(self, algorithm):
        self.bar.update(1)
        if algorithm.n_gen >= self.meta["n_gen"]:
            self.bar.close()
        F = algorithm.opt.get("F")
        k = F[:, 1]
        ok = (k >= 5) & (k <= 30)
        hv = float(HV_REF(np.column_stack([1 + F[ok, 0], k[ok] / 30.0]))) if ok.any() else 0.0
        pop_F = algorithm.pop.get("F")
        feasible = algorithm.pop.get("G").max(axis=1) <= 0
        best_f1 = float(-pop_F[feasible, 0].min()) if feasible.any() else float("nan")
        self.history.append(
            dict(
                gen=int(algorithm.n_gen),
                best_inner_f1=best_f1,
                hypervolume=hv,
                n_front=int(ok.sum()),
                min_features=float(k[ok].min()) if ok.any() else float("nan"),
                mean_features=float(k[ok].mean()) if ok.any() else float("nan"),
                mean_redundancy=(
                    float(F[ok, 2].mean()) if ok.any() and F.shape[1] > 2 else float("nan")
                ),
            )
        )


def main():
    mode = sys.argv[1]
    toy = "--toy" in sys.argv
    budget = (20, 3, 3) if toy else (300, 100, 3)
    cache = os.path.join(EXP, "Results", "nb8_toy" if toy else "nb8_cache")
    X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    if mode == "convergence":
        folds = [int(a) for a in sys.argv[2].split(",")]
        jobs = [(cfg, 42, f) for f in folds for cfg in ("C4_ws_rep_strict", "C1", "C2", "C3", "C4")]
        suffix = "_hist"
    else:
        seeds = [int(a) for a in sys.argv[2].split(",")]
        jobs = [("C4_ws_rep_strict", s, f) for s in seeds for f in range(5)]
        suffix = "_hist" if False else ""
    if toy:
        jobs = jobs[:2]
    for cfg, seed, fold in jobs:
        tr, te = splits[fold]
        t0 = time.time()
        cb = GenerationHistory(cfg, seed, fold, budget[1])
        out = gn.run_outer_fold(
            X,
            y,
            groups,
            tr,
            te,
            seed,
            fold,
            *budget,
            cache,
            config=cfg,
            callback=cb,
            cache_suffix=suffix,
        )
        r = [r for r in out["rows"] if r["selection"] == "max"][0]
        print(
            f"{cfg} seed {seed} fold {fold}: {r['n_features']} feats | inner {r['inner_f1']:.4f} -> outer {r['macro_f1']:.4f}"
            f" | {(time.time() - t0) / 60:.1f} min",
            flush=True,
        )


if __name__ == "__main__":
    main()
