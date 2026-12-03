"""Describe how the attack file's NON-attack rows differ from the normal training data.
Descriptive only: nothing here changes the model, threshold or features."""
import os
import numpy as np
import pandas as pd

D = os.environ.get("SWAT_DIR", r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015\Physical")
OUT = os.environ.get("OUT_DIR", r"D:\Research\Self-Healing FL\results")
TRIM_ROWS = 21600
DROP = ["P202", "P401", "P404", "P502", "P601", "P603"]

n = pd.read_csv(os.path.join(D, "SWaT_Dataset_Normal_v1_clean.csv"), parse_dates=["Timestamp"])
a = pd.read_csv(os.path.join(D, "SWaT_Dataset_Attack_v0_clean.csv"), parse_dates=["Timestamp"])
feats = [c for c in n.columns if c not in DROP + ["Timestamp", "label"]]
n = n.iloc[TRIM_ROWS:].reset_index(drop=True)
train = n.iloc[: int(len(n) * 0.8)]
a0 = a[a.label == 0]                       # attack-file rows that are NOT attacks

mu, sd = train[feats].mean(), train[feats].std().replace(0, np.nan)
rows = []
for c in feats:
    lo, hi = train[c].min(), train[c].max()
    outside = ((a0[c] < lo) | (a0[c] > hi)).mean()
    rows.append({"feature": c,
                 "train_mean": mu[c], "train_std": sd[c],
                 "attackfile_mean": a0[c].mean(),
                 "shift_in_train_std": (a0[c].mean() - mu[c]) / sd[c] if sd[c] == sd[c] else np.nan,
                 "share_outside_train_range": outside})
t = pd.DataFrame(rows).sort_values("shift_in_train_std", key=lambda s: -s.abs())
pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
print("Features ranked by how far the attack file's NON-attack rows sit from normal training data")
print("(shift in units of training std; share_outside_train_range = fraction of rows outside the training min/max)\n")
print(t.head(15).to_string(index=False))
print("\nFeatures with more than 50% of rows outside the training range:",
      t[t.share_outside_train_range > 0.5].feature.tolist())

print("\n--- step or gradual? mean per 12 h block of the 4 most shifted features ---")
top = t.feature.head(4).tolist()
for c in top:
    blocks = a0.set_index("Timestamp")[c].resample("12h").mean().dropna()
    print(f"\n{c}  (training mean {mu[c]:.2f}, training std {sd[c]:.2f})")
    print("  attack file, non-attack rows:", [round(float(v), 2) for v in blocks.values])
    days = train.set_index("Timestamp")[c].resample("1D").mean().dropna()
    print("  training days            :", [round(float(v), 2) for v in days.values])

os.makedirs(OUT, exist_ok=True)
t.to_csv(os.path.join(OUT, "feature_shift_report.csv"), index=False)
print("\nsaved feature_shift_report.csv")
