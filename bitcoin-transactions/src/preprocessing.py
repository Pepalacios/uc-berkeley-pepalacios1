# %% 0. Imports and settings
import json
from pathlib import Path
import numpy as np
import pandas as pd

# Project root, so paths work no matter where the notebook is running from
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running as a notebook cell
    ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent

RAW = ROOT / "data" / "raw" / "elliptic_bitcoin_dataset"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# Temporal split (no training on the future)
TRAIN_END = 29   # time steps 1-29   -> train
VAL_END = 34     # time steps 30-34  -> validation

# %% 1. Load and merge
feats = pd.read_csv(RAW / "elliptic_txs_features.csv", header=None)
feats.columns = (["txId", "time_step"]
                 + [f"local_{i}" for i in range(1, 94)]
                 + [f"agg_{i}" for i in range(1, 73)])
classes = pd.read_csv(RAW / "elliptic_txs_classes.csv")
classes["class"] = classes["class"].astype(str)

df = feats.merge(classes, on="txId", how="left")
df["label"] = df["class"].map({"1": "illicit", "2": "licit", "unknown": "unknown"})
feature_cols = [c for c in df.columns if c.startswith(("local_", "agg_"))]

raw_label_counts = df["label"].value_counts().to_dict()
print("RAW rows:", len(df), "| features:", len(feature_cols))
print(raw_label_counts)

# %% 2. checking for the mean and std to check for standardization
print("Missing values in features:", df[feature_cols].isna().sum().sum())
print("Duplicate txIds:", df["txId"].duplicated().sum())
desc = df[feature_cols].describe().T
print("Feature means range:", desc["mean"].min(), "to", desc["mean"].max())
print("Feature std range:", desc["std"].min(), "to", desc["std"].max())

# %% 3. Getting rid of any unknown, and keeping only binary 1 = illicit and 0 = licit
n_features_raw = len(feature_cols)
data= df[df["label"] != "unknown"].copy() # keeping only illicit and licit
data["y"] = (data["label"] == "illicit").astype(int)
print("data after dropping unknown labels:", data.shape)
print("labeled rows:", len(data), " | illicit share:", data["y"].mean())

cols = ["time_step"] + feature_cols
# removing duplicate data 28 rows
data_before_cleaning = len(data)
data = data.drop_duplicates(subset = cols + ["y"], keep= "first")
print("Duplicate rows removed:", data_before_cleaning - len(data))
zero_cols = [c for c in feature_cols if (data[c] == 0).all()]      # every value is 0
const_cols = [c for c in feature_cols if data[c].nunique() <= 1]   # only one distinct value
# checking to see if any of the 165 feature columns are the same and getting rid of any duplicates
seen, dup_cols = {}, []
for c in feature_cols:
    b = data[c].values.tobytes()
    if b in seen:
        dup_cols.append(c)
    else:
        seen[b] = c
# combining  zero_cols, const_cols and duplicate_cols
dropped_cols = sorted(set(zero_cols + const_cols + dup_cols))
print("zero feature columns:", len(zero_cols), "| constant columns:", len(const_cols), "| duplicate columns:", len(dup_cols))
# this tells us there was no features dropped 
feature_cols = [ c for c in feature_cols if c not in dropped_cols]
print(" the remaining feature columns:", len(feature_cols))

# %% 4. splitting into train / val / and test split
data["split"] = np.select(
    [data["time_step"] <= TRAIN_END, data["time_step"] <= VAL_END], ["train", "val"], default= "test")
#56.6% of data
train = data[data["split"] == "train"]
#7.5% of data
val = data[data["split"] == "val"]
# 35.8% of data
test = data[data["split"] == "test"]
for name, d in [("train", train), ("val", val), ("test", test)]:
    print(f"{name}: {len(d)} rows, illicit = {d['y'].sum()} ({d['y'].mean():.2%})")

# %% 4b. Drop the 72 address-level features (computed at a block after the test period -> look-ahead leakage)
# Which columns are address-level comes from Safar et al. (2026)
address_cols = [f"local_{i}" for i in range(22, 94)]
assert len(address_cols) == 72
n_features_all = len(feature_cols)                      # 165, before the drop
feature_cols = [c for c in feature_cols if c not in address_cols]
print(f"Features: {n_features_all} -> {len(feature_cols)} after dropping address-level")   # 165 -> 93

# %% 5. Check skewness, then transform (all statistics from the TRAIN set only)
from scipy.stats import skew
from sklearn.preprocessing import PowerTransformer

skew_before = train[feature_cols].apply(skew)             # one skewness value per feature
skewed = skew_before[skew_before.abs() > 1].index.tolist()  # rule of thumb: |skew| > 1
print(f"Features with |skew| > 1: {len(skewed)} of {len(feature_cols)}")
print(skew_before.abs().sort_values(ascending=False).head(10))

# Yeo-Johnson = log-like power transform that also works for negative values
# (our features are already z-scored, so about half the values are negative)
pt = PowerTransformer(method="yeo-johnson", standardize=False).fit(train[skewed])

data_t = data.copy()                                       # transformed copy (used for the neural net)
data_t[skewed] = pt.transform(data[skewed])
assert np.isfinite(data_t[feature_cols].to_numpy()).all(), "transform produced inf/NaN"
train_t = data_t[data_t["split"] == "train"]
val_t = data_t[data_t["split"] == "val"]
test_t = data_t[data_t["split"] == "test"]

skew_after = train_t[skewed].apply(skew)
print("Median |skew| of those features: before",
      skew_before[skewed].abs().median().round(2), "-> after",
      skew_after.abs().median().round(2))
print("Still |skew| > 1 after transform:", (skew_after.abs() > 1).sum())
# No clipping: trees only use the ordering of values, so clipping would not help them,
# and extreme values may be the fraud signal.

# %% 5b. Look at the distributions before and after (check before trusting the numbers)
import matplotlib.pyplot as plt
top = skew_before.abs().sort_values(ascending=False).head(4).index
fig, axes = plt.subplots(2, 4, figsize=(14, 5))
for j, f in enumerate(top):
    axes[0, j].hist(train[f], bins=50);   axes[0, j].set_title(f"{f} (before)")
    axes[1, j].hist(train_t[f], bins=50); axes[1, j].set_title(f"{f} (after)")
fig.supxlabel("Feature value"); fig.supylabel("Count")
plt.tight_layout()
FIG_DIR = OUT.parent.parent / "figures"      # the figures folder at the repo root
FIG_DIR.mkdir(exist_ok=True)
plt.savefig(FIG_DIR / "skew_before_after.png", dpi=200)
plt.close()

# %% 6. Feature selection
# (correlation filter still commented out until the group decides)
# corr = train[feature_cols].corr().abs()
# upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
# drop_corr = [c for c in upper.columns if (upper[c] > 0.95).any()]
# Correlation cutoff   Dropped   Kept
# 0.99   35   130
# 0.95   61   104
# 0.90   74   91

# Only drop features that are truly constant in the training set
stds = train[feature_cols].std()
constant_cols = [c for c in feature_cols if stds[c] <= 1e-6]
print("Constant in train:", constant_cols)
feature_keep = [c for c in feature_cols if stds[c] > 1e-6]
print("Features kept:", len(feature_keep))

# For information only: features where one value makes up >= 98% of the training rows
top_share = train[feature_keep].apply(lambda s: s.value_counts(normalize=True).iloc[0])
print("Near-constant (>= 98% one value), not dropped:", top_share[top_share >= 0.98].round(4).to_dict())

# %% 7. Build the model arrays (from the transformed copy)
X_train = train_t[feature_keep].to_numpy()
X_val = val_t[feature_keep].to_numpy()
X_test = test_t[feature_keep].to_numpy()

y_train = train["y"].values
y_val = val["y"].values
y_test = test["y"].values

print("Final shapes:", X_train.shape, X_val.shape, X_test.shape)
print("Train mean range:", X_train.mean(axis=0).min().round(4), "to", X_train.mean(axis=0).max().round(4))
print("Train std range:", X_train.std(axis=0).min().round(4), "to", X_train.std(axis=0).max().round(4))

# %% 8. Save outputs for EDA and modeling
# Untransformed, unclipped table (for tree models and EDA)
data[["txId", "time_step", "label", "y", "split"] + feature_keep].to_csv(
    OUT / "labeled_clean.csv", index=False)

# Arrays for the TensorFlow model (Yeo-Johnson transformed; add a Normalization layer in the model)
np.savez(OUT / "scaled_arrays.npz",
         X_train=X_train, y_train=y_train,
         X_val=X_val, y_val=y_val,
         X_test=X_test, y_test=y_test)

# preprocessing metadata
meta = {
    "raw_rows": int(len(df)),
    "raw_label_counts": {k: int(v) for k, v in df["label"].value_counts().items()},
    "n_features_raw": n_features_raw,                 # 165 (defined in cell 3)
    "n_features_kept": len(feature_keep),             # 93
    "dropped_address_leakage": address_cols,          # the 72 columns removed
    "keep": feature_keep,
    "dropped_constant": constant_cols,
    "yeo_johnson_features": skewed,
    "yeo_johnson_lambdas": [float(x) for x in pt.lambdas_],
    "TRAIN_END": TRAIN_END,
    "VAL_END": VAL_END,
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print("Saved to", OUT)
