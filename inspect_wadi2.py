"""WADI step 2: reads the attack list and the real column layout. Changes nothing.
Run:  python inspect_wadi2.py "D:\\Research\\Self-Healing FL\\WaDi.A1_9 Oct 2017\\WADI.A1_9 Oct 2017"
(use the folder that directly contains WADI_14days.csv). Paste the whole output back to Claude."""
import os, re, sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "."
def header_line(p):
    with open(p, "r", errors="replace") as fh:
        for i, l in enumerate(fh):
            if l.startswith("Row,"): return i
    return 0
def short(c): return str(c).split("\\")[-1]

for name in ["WADI_14days.csv", "WADI_attackdata.csv"]:
    p = os.path.join(root, name)
    if not os.path.exists(p): print("MISSING", p); continue
    h = header_line(p)
    df = pd.read_csv(p, skiprows=h, nrows=250000, low_memory=False)
    df.columns = [short(c) for c in df.columns]
    print("\n" + "=" * 70); print(name, f"| header on line {h} | first {len(df):,} rows read | {df.shape[1]} columns")
    print("  first 3 columns:", list(df.columns[:3]), "| first timestamp:", df.iloc[0, 1], df.iloc[0, 2])
    sens = df.columns[3:]
    grp = pd.Series([re.match(r"^(\d[AB]?)_", c).group(1) if re.match(r"^(\d[AB]?)_", c) else "other" for c in sens]).value_counts().sort_index()
    print("  columns per group:", grp.to_dict())
    print("  other (no stage prefix):", [c for c in sens if not re.match(r"^\d[AB]?_", c)])
    empty = [c for c in sens if df[c].isna().all()]
    print("  completely empty:", empty)
    nanfrac = df[sens].isna().mean().sort_values(ascending=False)
    print("  columns with some missing values (top 8):", {k: round(v, 3) for k, v in nanfrac.head(8).items() if v > 0})
    const = [c for c in sens if df[c].nunique(dropna=True) <= 1 and c not in empty]
    print(f"  constant in these rows ({len(const)}):", const[:40])
    print("  sensor-type counts:", pd.Series([c.split('_')[1] if len(c.split('_')) > 1 else c for c in sens]).value_counts().to_dict())

xl = os.path.join(root, "attack_description.xlsx")
print("\n" + "=" * 70); print("attack_description.xlsx")
if os.path.exists(xl):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    for sh, d in pd.read_excel(xl, sheet_name=None, header=None).items():
        print(f"--- sheet {sh} ({d.shape[0]} rows x {d.shape[1]} cols)")
        print(d.to_string())
else: print("MISSING", xl)
