import pandas as pd
D = r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015\Physical"
n = pd.read_csv(f"{D}\\SWaT_Dataset_Normal_v1_clean.csv", parse_dates=["Timestamp"])
a = pd.read_csv(f"{D}\\SWaT_Dataset_Attack_v0_clean.csv", parse_dates=["Timestamp"])
drop = ["P202", "P401", "P404", "P502", "P601", "P603"]

cols = ["LIT101", "LIT301", "LIT401", "FIT101"]
x = n.set_index("Timestamp")[cols]
print("Hourly means, first 12 hours of normal:")
print(x.iloc[:12 * 3600].resample("1h").mean().round(1))
print("Typical values, last day of normal:", x.iloc[-86400:].mean().round(1).to_dict())

print("Attack segments:", int((a.label.diff().fillna(a.label) == 1).sum()))
print("Normal gaps >1s:", int((n.Timestamp.diff().dt.total_seconds() > 1).sum()))
g = a.Timestamp.diff().dt.total_seconds()
print("Attack gaps >1s:", int((g > 1).sum()), "largest:", g.max())
print("Columns kept:", len([c for c in n.columns if c not in drop + ["Timestamp", "label"]]))