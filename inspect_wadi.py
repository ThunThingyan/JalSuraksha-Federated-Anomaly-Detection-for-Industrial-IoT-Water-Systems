"""Step 1 for the second dataset (WADI). Only LOOKS at the files; changes nothing.
Run:  python inspect_wadi.py "D:\\path\\to\\WADI folder"
Then paste the printed output back to Claude."""
import os, sys, re
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "."
found = []
for dp, dn, fn in os.walk(root):
    for f in fn:
        if f.lower().endswith((".csv", ".xlsx", ".xls", ".txt", ".pdf")):
            found.append(os.path.join(dp, f))
print(f"\nFiles under {root}:")
for p in sorted(found):
    print(f"  {os.path.getsize(p)/1e6:9.1f} MB  {os.path.relpath(p, root)}")

for p in sorted(found):
    if not p.lower().endswith(".csv"): continue
    print("\n" + "=" * 70); print(os.path.relpath(p, root))
    with open(p, "r", errors="replace") as fh:
        lines = [next(fh, "") for _ in range(6)]
    for i, l in enumerate(lines): print(f"  raw line {i}: {l[:150].rstrip()}")
    # header row = the first line that mentions 'Row' / 'Date' / 'Time' or has many commas
    hdr = 0
    for i, l in enumerate(lines):
        if re.search(r"(?i)\b(row|date|time)\b", l) and l.count(",") > 20: hdr = i; break
    df = pd.read_csv(p, header=hdr, nrows=2000, low_memory=False)
    with open(p, "r", errors="replace") as fh: n = sum(1 for _ in fh) - hdr - 1
    print(f"  header row index {hdr} | about {n:,} data rows | {df.shape[1]} columns")
    cols = list(df.columns)
    print("  first 8 columns:", cols[:8]); print("  last 4 columns:", cols[-4:])
    pref = pd.Series([re.match(r"^(\d+)_", str(c)).group(1) if re.match(r"^(\d+)_", str(c)) else "?" for c in cols]).value_counts().to_dict()
    print("  columns per name-prefix (stage digit):", pref)
    allnan = [c for c in cols if df[c].isna().all()]
    print(f"  columns that are entirely empty in the first 2000 rows: {len(allnan)}")
    last = pd.read_csv(p, header=hdr, usecols=[cols[-1]], low_memory=False)[cols[-1]]
    print(f"  last column '{cols[-1]}' values (top 5):", last.value_counts(dropna=False).head(5).to_dict())
