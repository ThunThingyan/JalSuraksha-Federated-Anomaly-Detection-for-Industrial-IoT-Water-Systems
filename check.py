import pandas as pd

D = r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015\Physical"

def load(name):
    print(f"Reading {name} (takes a few minutes)...")
    df = pd.read_excel(f"{D}\\{name}.xlsx", header=1)
    df.columns = [str(c).strip() for c in df.columns]
    ts = df["Timestamp"]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        ts = pd.to_datetime(ts.astype(str).str.strip(), dayfirst=True)
    df["Timestamp"] = ts
    lab = df.pop("Normal/Attack").astype(str).str.strip().str.lower()
    df["label"] = (lab != "normal").astype(int)
    return df

for n in ["SWaT_Dataset_Normal_v1", "SWaT_Dataset_Attack_v0"]:
    df = load(n)
    print(n, df.shape, df.Timestamp.min(), df.Timestamp.max())
    print("labels:", df.label.value_counts().to_dict())
    print("constant columns:", [c for c in df.columns if df[c].nunique() <= 1])
    df.to_csv(f"{D}\\{n}_clean.csv", index=False)
    print("saved", n + "_clean.csv")