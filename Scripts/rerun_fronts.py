import os, sys, time

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import pickle, numpy as np
import leak_free_pipeline as lf, grouped_nsga as gn
from sklearn.model_selection import StratifiedGroupKFold
import config

if __name__ == "__main__":
    X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    cache = os.path.join(EXP, "Results", "nb6_cache")
    for cfg in ["C4", "C1"]:
        for fold, (tr, te) in enumerate(splits):
            t0 = time.time()
            out = gn.run_outer_fold(X, y, groups, tr, te, 42, fold, 300, 100, 3, cache, config=cfg)
            old = pickle.load(
                open(
                    os.path.join(
                        EXP,
                        "Results",
                        "nb5_cache",
                        f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl",
                    ),
                    "rb",
                )
            )
            same = out["front_F"].shape == old["front_F"].shape and np.allclose(
                np.sort(out["front_F"], 0), np.sort(old["front_F"], 0)
            )
            print(
                f"{cfg} fold {fold}: {(time.time() - t0) / 60:.1f} min | reproduces nb5 front: {same}",
                flush=True,
            )
