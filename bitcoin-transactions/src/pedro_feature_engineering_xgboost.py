# %% Feature engineering + XGBoost  (author: Pedro Palacios)
# Run from the project root:  python src/pedro_feature_engineering_xgboost.py
#
# We tested every engineered feature idea from the team on the strict 93-feature data. Three groups were not harmful,
# so this script adds only those 14 features and compares against other models
#   - within-step percentile ranks of the three input/output ratios          (Pedro, from Medha's ratio idea)
#   - transaction vs neighbour comparisons, as rank differences              (Fischer)
#   - transaction volume vs the step average and vs rolling earlier windows  (Medha)
# Everything is computed from FEATURES only (no labels), within or before each time step, so it can
# be computed for validation and test rows too.
#
# Three models are compared: a random forest, XGBoost, and XGBoost with the 14 added features.
# EVAL_TEST = False keeps the test set untouched. Set True ONCE for the final report numbers.
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_fscore_support, average_precision_score,
                             accuracy_score, precision_score, recall_score, f1_score)
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:                    # pip install xgboost (on macOS also: brew install libomp)
    HAS_XGB = False
    print("xgboost not installed - skipping it (pip install xgboost)")

EVAL_TEST = True
SEEDS = [1234]                        # the project seed, matching the other notebooks.
                                      # How to add more (e.g. [1234, 1, 2, 3, 4]) 

# way to handle class imbalance in XGBoost (the forests use class_weight instead).
MODELS = {
    "Random Forest": lambda seed, spw: RandomForestClassifier(
        criterion="entropy", n_estimators=200, max_depth=None, max_features="sqrt",
        random_state=seed, n_jobs=-1),
}
if HAS_XGB:
    # Tuned settings from the Ananya's XGBoost notebook (boosted_decision_tree.ipynb, Step 5),
    # so these numbers line up with the XGBoost row in the report.
    MODELS["XGBoost"] = lambda seed, spw: XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.3, objective="binary:logistic",
        scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist", random_state=seed, n_jobs=-1)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

# %% 1. Load the strict labeled data and the feature dictionary
keep = json.loads((PROC / "meta.json").read_text())["keep"]
data = pd.read_csv(PROC / "labeled_clean.csv")
assert [c for c in data.columns if c not in ["txId", "time_step", "label", "y", "split"]] == keep
# Readable names for the columns used below, from Safar et al. (2026)
col = {
    "pred_fee_mean": "agg_16",
    "pred_n_outputs_mean": "agg_34",
    "succ_n_outputs_mean": "agg_70",
    "tx_fee": "local_2",
    "tx_n_inputs": "local_4",
    "tx_n_outputs": "local_5",
    "tx_n_unique_in_addrs": "local_6",
    "tx_n_unique_out_addrs": "local_14",
    "tx_volume": "local_1",
}
print("labeled rows:", len(data), "| base features:", len(keep))

# %% 2. Recover the real input/output counts (z-scored whole numbers lie on an evenly spaced grid)
def to_counts(z):
    z = z.to_numpy(dtype="float64")
    u = np.unique(np.round(z, 6))
    gap = (u[-1] - u[0]) / np.round((u[-1] - u[0]) / np.diff(u).min())   # refined spacing
    k = (z - u[0]) / gap
    assert np.abs(k - np.round(k)).max() < 0.05, "values are not on an evenly spaced grid"
    return np.round(k).astype(int) + 1                                   # lowest value is a count of 1

n_in = to_counts(data[col["tx_n_inputs"]]); n_out = to_counts(data[col["tx_n_outputs"]])
n_ui = to_counts(data[col["tx_n_unique_in_addrs"]]); n_uo = to_counts(data[col["tx_n_unique_out_addrs"]])
assert (n_ui <= n_in).all() and (n_uo <= n_out).all()                    # sanity check

# %% 3. Build the 14 recommended features
extra = {}

# 3a. ratios, then their percentile rank among transactions of the SAME time step (Pedros)
ratios = pd.DataFrame({"input_output_ratio": n_in / n_out,
                       "unique_input_ratio": n_ui / n_in,
                       "unique_output_ratio": n_uo / n_out})
for c, v in ratios.groupby(data["time_step"]).rank(pct=True).items():
    extra[c + "_ts_rank"] = v.to_numpy()

# 3b. transaction vs its neighbours, as the difference of within-step percentile ranks (Fischer)
pairs = [("tx_n_outputs", "succ_n_outputs_mean"), ("tx_n_outputs", "pred_n_outputs_mean"),
         ("tx_fee", "pred_fee_mean")]
rk = data.groupby("time_step")[sorted({col[n] for p in pairs for n in p})].rank(pct=True)
for a, b in pairs:
    extra[f"{a}_{b}"] = (rk[col[a]] - rk[col[b]]).to_numpy()

# 3c. transaction volume vs the step average and vs the average of the 3 / 5 / 7 EARLIER steps (Medha)
vol = data[col["tx_volume"]].to_numpy()
by_step = data.groupby("time_step")[col["tx_volume"]].mean()
extra["avg_volume"] = data["time_step"].map(by_step).to_numpy()
extra["volume_diff_avg"] = vol - extra["avg_volume"]
for w, nm in ((3, "short"), (5, "medium"), (7, "long")):
    r = data["time_step"].map(by_step.shift(1).rolling(w, min_periods=1).mean().fillna(by_step)).to_numpy()
    extra[f"rolling_volume_{nm}"] = r
    extra[f"volume_diff_rolling_{nm}"] = vol - r

data = pd.concat([data, pd.DataFrame(extra, index=data.index)], axis=1)
new_cols = list(extra)
assert data[new_cols].notna().all().all()

FEATURE_GROUPS = [
    ("Pedro: reworked Medha's input/output ratios: computed from the recovered counts and"
     "\n    turned into a percentile rank within each time step", new_cols[0:3]),
    ("Fischer's neighbour comparisons: the transaction against its predecessors and successors,"
     "\n    as a difference of within-step percentile ranks", new_cols[3:6]),
    ("Medha's volume-over-time features: volume against the time-step average and against the"
     "\n    rolling average of the previous 3, 5 and 7 steps", new_cols[6:]),
]
print(f"\nRows: {len(data)} | base features: {len(keep)} | engineered features: {len(new_cols)}")
print(f"\nEngineered features ({len(new_cols)})")
n = 0
for title, names in FEATURE_GROUPS:
    print(f"  {title}")
    for name in names:
        n += 1
        print(f"    {n:2d}. {name}")

# %% 4. Evaluate (thresholds are always chosen on VALIDATION, then applied unchanged to test)
tr, va, te = (data[data["split"] == s] for s in ("train", "val", "test"))
GRID = np.arange(0.05, 0.96, 0.05)
def prf(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    return p, r, f
def best_thr(y, p):
    return float(GRID[int(np.argmax([prf(y, p >= t)[2] for t in GRID]))])

def both_classes(y, proba, thr):
    """Metrics for BOTH classes (licit = 0, illicit = 1), plus overall accuracy.
    Accuracy is one number for the whole split - there is no per-class accuracy; the
    per-class equivalent is recall. licit_pr_auc flips the positive class to licit, which
    is near 1.0 simply because licit is the majority, so it says little about model quality."""
    pred = (proba >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    return dict(accuracy=accuracy_score(y, pred),
                licit_pr_auc=average_precision_score(1 - np.asarray(y), 1 - proba),
                licit_precision=p[0], licit_recall=r[0], licit_f1=f[0],
                precision=p[1], recall=r[1], f1=f[1])

feature_sets = {"base 93": keep, "base + recommended": keep + new_cols}
spw = float((tr["y"] == 0).sum() / (tr["y"] == 1).sum())        # negatives per positive, for XGBoost

# The three configurations reported: the random forest baseline, XGBoost, and XGBoost with the
# engineered features added.
RUNS = [("Random Forest", "base 93"), ("XGBoost", "base 93"), ("XGBoost", "base + recommended")]
RUNS = [r for r in RUNS if r[0] in MODELS]

rows, saved = [], {}
for fname, sname in RUNS:
    make, cols = MODELS[fname], feature_sets[sname]
    for seed in SEEDS:
        rf = make(seed, spw).fit(tr[cols], tr["y"])
        pv = rf.predict_proba(va[cols])[:, 1]
        thr = best_thr(va["y"], pv)                      # chosen on validation only
        if seed == SEEDS[0]:
            saved[(fname, sname)] = (pv, rf.predict_proba(te[cols])[:, 1] if EVAL_TEST else None, thr)
        rows.append(dict(model=fname, features=sname, seed=seed, window="val 30-34", threshold=round(thr, 2),
                         pr_auc=average_precision_score(va["y"], pv), **both_classes(va["y"], pv, thr)))
        if EVAL_TEST:
            pt = saved[(fname, sname)][1] if seed == SEEDS[0] else rf.predict_proba(te[cols])[:, 1]
            for wname, m in (("test 35-49", np.ones(len(te), bool)),
                             ("test 35-42", (te["time_step"] <= 42).values),
                             ("test 43-49", (te["time_step"] >= 43).values)):
                rows.append(dict(model=fname, features=sname, seed=seed, window=wname, threshold=round(thr, 2),
                                 pr_auc=average_precision_score(te["y"][m], pt[m]),
                                 **both_classes(te["y"][m], pt[m], thr)))
    print("done:", fname, "|", sname, flush=True)

per_seed = pd.DataFrame(rows)
per_seed.round(4).to_csv(RES / "pedro_feature_engineering_xgboost.csv", index=False)
METRICS = ["pr_auc", "accuracy", "precision", "recall", "f1",
           "licit_pr_auc", "licit_precision", "licit_recall", "licit_f1"]
summary = (per_seed.groupby(["window", "model", "features"], sort=False)[METRICS]
           .agg(["mean", "std"]).round(3))
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary = summary.reset_index()
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

# ---- compact results table ----
show = summary.copy()
short = {"base 93": f"{len(keep)} feats", "base + recommended": f"{len(keep) + len(new_cols)} feats"}
show["model"] = show["model"] + ", " + show["features"].map(short)
cols = {"window": "split", "model": "model", "accuracy_mean": "accuracy", "precision_mean": "illicit_P",
        "recall_mean": "illicit_R", "f1_mean": "illicit_F1", "pr_auc_mean": "illicit_PR_AUC"}
print(f"\n=== Results, illicit class (seed {SEEDS[0] if len(SEEDS) == 1 else SEEDS}) ===")
print(show[list(cols)].rename(columns=cols).to_string(index=False))

# final model
def report(where, y, p, thr):
    pred = (p >= thr).astype(int)
    pr, rc, f1 = (f(y, pred, average=None, zero_division=0) for f in (precision_score, recall_score, f1_score))
    print(f"\nAccuracy in {where}: {accuracy_score(y, pred):.4f}")
    print(f"Class-wise precision in {where}: class 0 (licit) = {pr[0]:.4f}, class 1 (illicit) = {pr[1]:.4f}")
    print(f"Class-wise recall in {where}: class 0 (licit) = {rc[0]:.4f}, class 1 (illicit) = {rc[1]:.4f}")
    print(f"Class-wise F1 score in {where}: class 0 (licit) = {f1[0]:.4f}, class 1 (illicit) = {f1[1]:.4f}")
    print(f"Average precision in {where} (illicit): {average_precision_score(y, p):.4f}")

FINAL = ("XGBoost", "base + recommended")
if FINAL in saved:
    pv_, pt_, thr_ = saved[FINAL]
    print(f"\n=== FINAL MODEL: {FINAL[0]} + {len(new_cols)} engineered features "
          f"(threshold {thr_:.2f}, chosen on validation) ===")
    report("validation data", va["y"], pv_, thr_)
    if EVAL_TEST and pt_ is not None:
        report("test data", te["y"], pt_, thr_)
