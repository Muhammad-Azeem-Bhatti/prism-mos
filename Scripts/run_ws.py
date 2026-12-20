import os, sys, time

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
import leak_free_pipeline as lf, grouped_nsga as gn
from sklearn.model_selection import StratifiedGroupKFold
import config

if __name__ == "__main__":
    cfgs = sys.argv[1:] or ["C4_ws"]
    budget = (300, 100, 3) if "--toy" not in sys.argv else (20, 3, 3)
    cfgs = [c for c in cfgs if not c.startswith("--")]
    X, y, groups = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    cache = os.path.join(EXP, "Results", "nb6_cache" if budget[0] == 300 else "nb6_toy")
    for cfg in cfgs:
        for fold, (tr, te) in enumerate(splits[: 5 if budget[0] == 300 else 1]):
            t0 = time.time()
            out = gn.run_outer_fold(X, y, groups, tr, te, 42, fold, *budget, cache, config=cfg)
            r = [r for r in out["rows"] if r["selection"] == "max"][0]
            print(
                f"{cfg} fold {fold}: {r['n_features']} feats | inner {r['inner_f1']:.4f} -> outer {r['macro_f1']:.4f} | {(time.time() - t0) / 60:.1f} min",
                flush=True,
            )
