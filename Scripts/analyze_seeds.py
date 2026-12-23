import itertools
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(EXP, "Results")
CFG = "C4_ws_rep_strict"
SEEDS = (42, 43, 44, 45)


def load(seed, fold):
    d = "nb6_cache" if seed == 42 else "nb8_cache"
    path = os.path.join(R, d, f"outer_seed{seed}_fold{fold}_pop300_gen100_k3_{CFG}.pkl")
    out = pickle.load(open(path, "rb"))
    return [r for r in out["rows"] if r["selection"] == "max"][0]


def main():
    rows = []
    for s in SEEDS:
        for f in range(5):
            r = load(s, f)
            rows.append(
                dict(
                    seed=s,
                    fold=f + 1,
                    macro_f1=r["macro_f1"],
                    mcc=r["mcc"],
                    accuracy=r["accuracy"],
                    n_features=r["n_features"],
                    inner_f1=r["inner_f1"],
                    C=r["C"],
                    features=r["features"],
                )
            )
    D = pd.DataFrame(rows)
    D.drop(columns="features").to_csv(os.path.join(R, "nb8_seed_robustness_folds.csv"), index=False)
    lines = []
    P = lambda *a: lines.append(" ".join(str(x) for x in a))
    P("Per seed (mean +- SD over the 5 outer folds)")
    g = D.groupby("seed")
    for s, d in g:
        P(
            f"  seed {s}: macro-F1 {d.macro_f1.mean():.4f} +- {d.macro_f1.std(ddof=1):.4f} | MCC {d.mcc.mean():.4f} +- {d.mcc.std(ddof=1):.4f} | "
            f"acc {d.accuracy.mean():.4f} | features {d.n_features.mean():.1f} | inner {d.inner_f1.mean():.4f}"
        )
    piv = D.pivot(index="fold", columns="seed", values="macro_f1")
    P("\nMacro-F1 per fold and seed")
    P(piv.round(4).to_string())
    sm = piv.mean(axis=0)
    P(f"\nMean over folds per seed: {', '.join(f'{s}: {v:.4f}' for s, v in sm.items())}")
    P(f"Spread of the seed means: range {sm.max() - sm.min():.4f}, SD {sm.std(ddof=1):.4f}")
    P(f"Mean over all 4 seeds: {sm.mean():.4f}")
    fold_sd_within_seed = piv.std(axis=0, ddof=1).mean()
    seed_sd_within_fold = piv.std(axis=1, ddof=1).mean()
    P(
        f"Mean fold-to-fold SD within a seed: {fold_sd_within_seed:.4f}; mean seed-to-seed SD within a fold: {seed_sd_within_fold:.4f}"
    )
    P("\nPaired comparison with seed 42 (over the 5 folds)")
    for s in SEEDS[1:]:
        dlt = piv[s] - piv[42]
        t = stats.ttest_rel(piv[s], piv[42])
        try:
            w = stats.wilcoxon(piv[s], piv[42]).pvalue
        except ValueError:
            w = float("nan")
        P(
            f"  seed {s} vs 42: diff {dlt.mean():+.4f} (range {dlt.min():+.4f} to {dlt.max():+.4f}), paired t p={t.pvalue:.3f}, Wilcoxon p={w:.3f}"
        )
    P("\nSeed 42 against the mean of seeds 43-45 per fold")
    other = piv[[43, 44, 45]].mean(axis=1)
    dlt = piv[42] - other
    P(f"  mean diff {dlt.mean():+.4f}, paired t p={stats.ttest_rel(piv[42], other).pvalue:.3f}")
    P(
        "\nFeature stability across seeds (same outer fold): mean Jaccard overlap of the selected subsets, and features chosen in all 4 seeds"
    )
    jac, allfour = [], []
    for f in range(1, 6):
        sets = [set(D[(D.seed == s) & (D.fold == f)].features.iloc[0]) for s in SEEDS]
        jac += [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        allfour.append(len(set.intersection(*sets)))
    P(
        f"  mean pairwise Jaccard {np.mean(jac):.3f} (min {min(jac):.3f}, max {max(jac):.3f}); features in all 4 seeds per fold: {allfour}"
    )
    allsel = pd.Series([ft for fs in D.features for ft in fs]).value_counts()
    P(
        f"  distinct features over all 20 runs: {len(allsel)}; selected in >=10 of 20 runs: {int((allsel >= 10).sum())}; top: {list(allsel.head(5).index)} {list(allsel.head(5).values)}"
    )
    txt = "\n".join(lines)
    open(os.path.join(R, "nb8_seed_robustness.txt"), "w", encoding="utf8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
