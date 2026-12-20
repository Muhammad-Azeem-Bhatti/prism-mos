import os

import numpy as np
import pandas as pd
from scipy import stats

import config

RESULTS = os.path.join(config.PROJECT_ROOT, "Results")
EXTERNAL = os.path.join(RESULTS, "external")
STRICT = "C4_ws_rep_strict"
LINES = []


def emit(text=""):
    LINES.append(text)
    print(text)


def mean_sd(values, digits=3):
    return f"{np.mean(values):.{digits}f} +- {np.std(values, ddof=1):.{digits}f}"


def stage_table():
    folds = pd.read_csv(os.path.join(RESULTS, "nb2_leak_free_stages_folds.csv"))
    folds = folds[folds.seed == 42]
    emit("Stage comparison (seed 42, five folds)")
    for (protocol, stage), group in folds.groupby(["protocol", "stage"]):
        emit(
            f"  protocol {protocol} | {stage:13s} | features {group.n_features.mean():7.1f} | "
            f"macro-F1 {mean_sd(group.macro_f1)} | MCC {mean_sd(group.mcc)} | "
            f"shared-patient fraction {group.shared_patient_frac.mean():.4f}"
        )


def paired_comparison(frame, left, right, bootstrap_draws=20000):
    delta = frame[left] - frame[right]
    test = stats.ttest_rel(frame[left], frame[right])
    generator = np.random.RandomState(0)
    draws = [generator.choice(delta.values, len(delta)).mean() for _ in range(bootstrap_draws)]
    low, high = np.percentile(draws, [2.5, 97.5])
    emit(
        f"  {left:18s} - {right:16s} mean {delta.mean():+.4f} sd {delta.std():.4f} "
        f"wins {(delta > 0).sum()}/{len(delta)} boot95 [{low:+.4f},{high:+.4f}] p {test.pvalue:.2f}"
    )


def ablation_comparisons():
    selection = pd.read_csv(os.path.join(RESULTS, "nb7_selection_modes_folds.csv"))
    selection = selection[selection["mode"] == "max"]
    wide = selection.pivot(index="fold", columns="config", values="macro_f1")
    emit("Paired differences in held-out macro-F1, C1 to C4")
    for left, right in [("C2", "C1"), ("C3", "C2"), ("C4", "C3"), ("C4", "C1")]:
        paired_comparison(wide, left, right)
    wide["PRISM-MOS, non-strict"] = wide["PRISM-MOS, non-strict"]
    emit("Paired differences involving PRISM-MOS and reference selectors")
    scores = pd.read_csv(os.path.join(EXTERNAL, "brisc_external_scores_folds.csv"))
    internal = scores.pivot(index="fold", columns="config", values="int_macro_f1")
    pairs = [
        ("C4_ws_rep", "C4"),
        (STRICT, "C4"),
        (STRICT, "C4_ws_rep"),
        (STRICT, "baseline_l1_svm"),
        (STRICT, "baseline_topk_F"),
        (STRICT, "baseline_rfe"),
    ]
    for left, right in pairs:
        paired_comparison(internal, left, right)


def reference_selectors():
    folds = pd.read_csv(os.path.join(RESULTS, "nb6_baselines_matched_C_folds.csv"))
    folds = folds[folds.tag == "C1"]
    emit("Reference selectors (25 features, C = 1.0)")
    for name, group in folds.groupby("config"):
        emit(
            f"  {name:16s} accuracy {mean_sd(group.accuracy)} | macro-F1 {mean_sd(group.macro_f1)} "
            f"| MCC {mean_sd(group.mcc)}"
        )


def held_out_performance():
    scores = pd.read_csv(os.path.join(EXTERNAL, "brisc_external_scores_folds.csv"))
    strict = scores[scores.config == STRICT]
    emit("PRISM-MOS held-out (internal) metrics, mean +- SD over folds")
    for column in [
        "accuracy",
        "balanced_acc",
        "macro_f1",
        "mcc",
        "auc",
        "recall_men",
        "recall_gli",
        "recall_pit",
    ]:
        emit(f"  {column:13s} {mean_sd(strict['int_' + column])}")
    matrix = pd.read_csv(os.path.join(RESULTS, "nb5_ablation_confusion_matrices.csv"))
    matrix = matrix[matrix.config == STRICT].set_index("true")
    counts = matrix[["pred_Meningioma", "pred_Glioma", "pred_Pituitary"]].to_numpy(float)
    recall = np.diag(counts) / counts.sum(axis=1)
    precision = np.diag(counts) / counts.sum(axis=0)
    f1 = 2 * precision * recall / (precision + recall)
    emit("Pooled confusion matrix (rows: meningioma, glioma, pituitary)")
    for row in counts.astype(int):
        emit(f"  {row.tolist()}")
    for name, r, p, f in zip(["meningioma", "glioma", "pituitary"], recall, precision, f1):
        emit(f"  {name:11s} pooled recall {r:.3f} precision {p:.3f} F1 {f:.3f}")


def external_performance():
    scores = pd.read_csv(os.path.join(EXTERNAL, "brisc_external_scores_folds.csv"))
    strict = scores[scores.config == STRICT]
    emit("BRISC external, PRISM-MOS")
    for column in [
        "accuracy",
        "balanced_acc",
        "macro_f1",
        "mcc",
        "auc",
        "recall_men",
        "recall_gli",
        "recall_pit",
    ]:
        emit(f"  {column:13s} {mean_sd(strict['ext_' + column])}")
    emit(
        f"  internal-to-external drop in macro-F1 {np.mean(strict.int_macro_f1 - strict.ext_macro_f1):.3f}"
    )
    test = stats.ttest_rel(strict.int_macro_f1, strict.ext_macro_f1)
    rank = stats.wilcoxon(strict.int_macro_f1, strict.ext_macro_f1)
    emit(f"  paired t-test p {test.pvalue:.3f} | Wilcoxon p {rank.pvalue:.3f}")
    planes = pd.read_csv(os.path.join(EXTERNAL, "brisc_external_by_plane_folds.csv"))
    emit(
        "  macro-F1 by plane: "
        + "; ".join(
            f"{p} {mean_sd(g.macro_f1)} (n={int(g.n.iloc[0])})" for p, g in planes.groupby("plane")
        )
    )
    brats = pd.read_csv(os.path.join(EXTERNAL, "brats_external_scores_folds.csv"))
    brats = brats[brats.config == STRICT]
    emit("BraTS stress test, PRISM-MOS")
    for column in ["recall_gli", "recall_men", "bal_acc_2cls", "macro_f1_2cls"]:
        emit(f"  {column:13s} {mean_sd(brats[column])}")


def weight_stability():
    weights = pd.read_csv(os.path.join(RESULTS, "nb7_weights_per_fold.csv"))
    emit("Selected features per fold and origin")
    emit(weights.groupby(["fold", "origin"]).size().unstack().to_string())
    per_feature = weights.groupby("feature").agg(
        folds=("fold", "nunique"), mean_weight=("weight", "mean"), origin=("origin", "first")
    )
    emit(
        f"Distinct features {len(per_feature)}; by number of folds: {per_feature.folds.value_counts().sort_index().to_dict()}"
    )
    emit(
        per_feature[per_feature.folds >= 3]
        .sort_values(["folds", "mean_weight"], ascending=False)
        .round(3)
        .to_string()
    )


def main():
    for step in (
        stage_table,
        ablation_comparisons,
        reference_selectors,
        held_out_performance,
        external_performance,
        weight_stability,
    ):
        step()
        emit()
    with open(os.path.join(RESULTS, "reproduced_statistics.txt"), "w", encoding="utf8") as handle:
        handle.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
