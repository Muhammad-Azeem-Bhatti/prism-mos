import os, sys, pickle, warnings

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EXP, "Scripts"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import leak_free_pipeline as lf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score, confusion_matrix
import config

R = os.path.join(EXP, "Results")
EXT = os.path.join(R, "external")
Bd = pd.read_csv(config.BRATS_FEATURES_CSV)
yb = Bd["target_label"].map({0: 2, 1: 1}).to_numpy(int)
pid = Bd["patient_id"].to_numpy()
print(
    "BraTS:",
    Bd.shape,
    "glioma",
    int((yb == 2).sum()),
    "meningioma",
    int((yb == 1).sum()),
    "| unique patients",
    len(set(pid)),
)
X, y, g = lf.load_raw(config.DATA_ROOT, os.path.join(EXP, "patient_id_map.csv"))
splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g))


def feats(cfg, fold):
    if cfg.startswith("baseline_"):
        r = [
            r
            for r in pickle.load(
                open(os.path.join(R, "nb5_cache", f"baselines_seed42_fold{fold}_n10000.pkl"), "rb")
            )
            if r["config"] == cfg
        ][0]
        return (r["features"], 1.0)
    cache = "nb5_cache" if cfg in ("C1", "C2", "C3", "C4") else "nb6_cache"
    r = [
        r
        for r in pickle.load(
            open(
                os.path.join(R, cache, f"outer_seed42_fold{fold}_pop300_gen100_k3_{cfg}.pkl"), "rb"
            )
        )["rows"]
        if r["selection"] == "max"
    ][0]
    return (r["features"], r.get("C", 1.0))


CFGS = [
    "C4_ws_rep_strict",
    "C4_ws_rep",
    "C4",
    "C1",
    "baseline_l1_svm",
    "baseline_topk_F",
    "baseline_rfe",
]
rows = []
cms = {}
preds = {}
for cfg in CFGS:
    for fold, (tr, te) in enumerate(splits):
        cols, C = feats(cfg, fold)
        miss = [c for c in cols if c not in Bd.columns]
        assert not miss, miss[:3]
        nan_rows = Bd[cols].isna().any(axis=1).to_numpy()
        ok = ~nan_rows
        m = Pipeline(
            [
                ("sc", StandardScaler()),
                ("svm", SVC(kernel="linear", C=C, class_weight="balanced", random_state=42)),
            ]
        ).fit(X.iloc[tr][cols].to_numpy(), y[tr])
        yp = np.full(len(Bd), -1)
        yp[ok] = m.predict(Bd.loc[ok, cols].to_numpy())
        preds[cfg, fold] = yp
        rg, rm = ((yp[(yb == 2) & ok] == 2).mean(), (yp[(yb == 1) & ok] == 1).mean())
        rows.append(
            dict(
                config=cfg,
                fold=fold,
                n_nan_rows=int(nan_rows.sum()),
                recall_gli=rg,
                recall_men=rm,
                bal_acc_2cls=(rg + rm) / 2,
                macro_f1_2cls=f1_score(yb[ok], yp[ok], labels=[1, 2], average="macro"),
                pred_pit_share_gli=(yp[(yb == 2) & ok] == 3).mean(),
                pred_pit_share_men=(yp[(yb == 1) & ok] == 3).mean(),
            )
        )
        if cfg == "C4_ws_rep_strict":
            cms[fold] = (
                confusion_matrix(yb[ok], yp[ok], labels=[2, 1], normalize=None)[:, :0]
                if False
                else pd.crosstab(
                    pd.Series(yb[ok]).map({1: "men", 2: "gli"}),
                    pd.Series(yp[ok]).map({1: "men", 2: "gli", 3: "pit"}),
                )
                .reindex(index=["gli", "men"], columns=["men", "gli", "pit"], fill_value=0)
                .to_numpy()
            )
df = pd.DataFrame(rows)
df.to_csv(os.path.join(EXT, "brats_external_scores_folds.csv"), index=False)
S = (
    df.groupby("config")
    .agg(
        recall_gli=("recall_gli", "mean"),
        recall_gli_sd=("recall_gli", "std"),
        recall_men=("recall_men", "mean"),
        recall_men_sd=("recall_men", "std"),
        bal_acc_2cls=("bal_acc_2cls", "mean"),
        macro_f1_2cls=("macro_f1_2cls", "mean"),
        men_to_pit=("pred_pit_share_men", "mean"),
        gli_to_pit=("pred_pit_share_gli", "mean"),
        nan_rows=("n_nan_rows", "max"),
    )
    .reindex(CFGS)
)
S.to_csv(os.path.join(EXT, "brats_external_scores_summary.csv"))
pd.set_option("display.width", 220, "display.max_columns", 30)
print(S.round(3).to_string())
rng = np.random.RandomState(0)
P = np.stack([preds["C4_ws_rep_strict", f] for f in range(5)])
idx_g, idx_m = (np.where(yb == 2)[0], np.where(yb == 1)[0])
bs = []
for _ in range(2000):
    ig, im_ = (rng.choice(idx_g, len(idx_g)), rng.choice(idx_m, len(idx_m)))
    bs.append(((P[:, ig] == 2).mean(), (P[:, im_] == 1).mean()))
bs = np.array(bs)
print(
    "strict, patient-bootstrap 95%% CI  glioma recall [%.3f, %.3f]  meningioma recall [%.3f, %.3f]"
    % (*np.percentile(bs[:, 0], [2.5, 97.5]), *np.percentile(bs[:, 1], [2.5, 97.5]))
)
cm = sum(cms.values()) / 5
pd.DataFrame(
    cm, index=["true_gli", "true_men"], columns=["pred_men", "pred_gli", "pred_pit"]
).to_csv(os.path.join(EXT, "brats_external_confusion_strict_avg.csv"))
print(
    "strict avg confusion (rows true gli/men; cols predicted men/gli/pit):\n",
    cm.round(0).astype(int),
)
b = pd.read_csv(os.path.join(EXT, "brisc_external_scores_folds.csv"))
b = b[b.config == "C4_ws_rep_strict"]
print(
    "context (strict, mean over folds):  Figshare held-out recall gli %.3f / men %.3f | BRISC external gli %.3f / men %.3f | BraTS external gli %.3f / men %.3f"
    % (
        b.int_recall_gli.mean(),
        b.int_recall_men.mean(),
        b.ext_recall_gli.mean(),
        b.ext_recall_men.mean(),
        df[df.config == "C4_ws_rep_strict"].recall_gli.mean(),
        df[df.config == "C4_ws_rep_strict"].recall_men.mean(),
    )
)
