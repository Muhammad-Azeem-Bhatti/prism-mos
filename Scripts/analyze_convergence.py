import os
import pickle

import numpy as np
import pandas as pd

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
CFGS = ["C1", "C2", "C3", "C4", "C4_ws_rep_strict"]
OLD = {
    "C1": "nb5_cache",
    "C2": "nb5_cache",
    "C3": "nb5_cache",
    "C4": "nb5_cache",
    "C4_ws_rep_strict": "nb6_cache",
}


def load(cfg, fold):
    return pickle.load(
        open(
            os.path.join(
                R, "nb8_cache", f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}_hist.pkl"
            ),
            "rb",
        )
    )


def main():
    rows, repro = [], []
    for cfg in CFGS:
        for fold in range(5):
            d = load(cfg, fold)
            old = pickle.load(
                open(
                    os.path.join(
                        R, OLD[cfg], f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"
                    ),
                    "rb",
                )
            )
            same = d["front_F"].shape == old["front_F"].shape and np.allclose(
                np.sort(d["front_F"], 0), np.sort(old["front_F"], 0)
            )
            repro.append(dict(config=cfg, fold=fold + 1, reproduces_old_front=bool(same)))
            for h in d["history"]:
                rows.append(dict(config=cfg, fold=fold + 1, **h))
    pd.DataFrame(repro).to_csv(os.path.join(R, "nb8_reproduction_check.csv"), index=False)
    H = pd.DataFrame(rows)
    H.to_csv(os.path.join(R, "nb8_convergence_history.csv"), index=False)
    print(
        "reproduces old final front:",
        pd.DataFrame(repro)
        .groupby("config")
        .reproduces_old_front.agg(["sum", "count"])
        .to_string(),
    )
    g = H.groupby(["config", "gen"]).mean(numeric_only=True).reset_index()
    marks = [1, 5, 10, 20, 30, 50, 75, 100]
    for col in ("best_inner_f1", "hypervolume"):
        print(f"\nmean over 5 folds: {col}")
        print(
            g[g.gen.isin(marks)]
            .pivot(index="config", columns="gen", values=col)
            .loc[CFGS]
            .round(4)
            .to_string()
        )
    print(
        "\ngenerations to reach 99% and 100% of the final hypervolume gain (first gen >= final - 0.01*(final-gen1)); mean over folds"
    )
    out = []
    for cfg in CFGS:
        a, b, c = [], [], []
        for fold in range(1, 6):
            s = H[(H.config == cfg) & (H.fold == fold)].sort_values("gen")
            hv, f1 = s.hypervolume.to_numpy(), s.best_inner_f1.to_numpy()
            for arr, tgt in ((hv, a), (f1, b)):
                fin, ini = arr[-1], arr[0]
                tgt.append(int(s.gen.to_numpy()[np.argmax(arr >= ini + 0.95 * (fin - ini))]))
            c.append(int(s.gen.to_numpy()[np.argmax(hv >= hv[-1] - 1e-9)]))
        out.append(
            dict(
                config=cfg,
                gen_to_95pct_hv_gain=np.mean(a),
                gen_to_95pct_f1_gain=np.mean(b),
                gen_final_hv_reached=np.mean(c),
            )
        )
    print(pd.DataFrame(out).round(1).to_string(index=False))
    fin = (
        H[H.gen == 100]
        .groupby("config")[["best_inner_f1", "hypervolume"]]
        .agg(["mean", "std"])
        .loc[CFGS]
    )
    print("\nfinal (gen 100) mean, sd over folds\n", fin.round(4).to_string())


if __name__ == "__main__":
    main()
