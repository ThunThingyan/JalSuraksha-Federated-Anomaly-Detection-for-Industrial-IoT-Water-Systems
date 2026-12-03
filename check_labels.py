"""Compare the labelled attack segments in SWaT_Dataset_Attack_v0 with List_of_attacks_Final.xlsx.
Read-only: prints tables, changes nothing."""
import os, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.environ.get("SWAT_ROOT", r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015")
TOL = pd.Timedelta(seconds=300)     # slack when matching list times to labels

raw = pd.read_excel(os.path.join(ROOT, "List_of_attacks_Final.xlsx"), header=None)
hdr = next(i for i in range(min(15, len(raw)))
           if raw.iloc[i].astype(str).str.contains("start", case=False).any())
cols = [str(c).strip() for c in raw.iloc[hdr]]
df = raw.iloc[hdr + 1:].copy(); df.columns = cols
find = lambda key: next(c for c in cols if key in c.lower())
c_id, c_s, c_e, c_pt = find("attack #") if any("attack #" in c.lower() for c in cols) else cols[0], find("start"), find("end"), find("point")

def to_ts(v):
    if isinstance(v, (pd.Timestamp, dt.datetime)): return pd.Timestamp(v)
    return pd.to_datetime(str(v).strip(), dayfirst=True, errors="coerce")

rows = []
for _, r in df.iterrows():
    if pd.isna(r[c_s]): continue
    s = to_ts(r[c_s])
    if pd.isna(s): continue
    if s < pd.Timestamp("2015-12-28"): s = s.replace(year=s.year + 1)       # list has 2015 typo for Jan 2016 rows
    e = None
    v = r[c_e]
    if not pd.isna(v):
        if isinstance(v, dt.datetime):            # also covers pd.Timestamp
            t = v.time()
        elif isinstance(v, dt.time):              # plain Excel time cell
            t = v
        else:
            t = pd.to_datetime(str(v).strip()).time()
        e = pd.Timestamp.combine(s.date(), t)
        if e < s: e += pd.Timedelta(days=1)
    rows.append({"attack": r[c_id], "start": s, "end": e, "point": str(r[c_pt])[:22]})
atk = pd.DataFrame(rows)
print(f"Parsed {len(atk)} rows from the attack list ({atk.end.notna().sum()} with an end time). First and last:")
print(atk.head(3).to_string(index=False)); print(atk.tail(3).to_string(index=False))

lab = pd.read_csv(os.path.join(ROOT, "Physical", "SWaT_Dataset_Attack_v0_clean.csv"), usecols=["Timestamp", "label"], parse_dates=["Timestamp"])
y = lab.label.values; ts = lab.Timestamp.values
starts = np.where((y == 1) & (np.r_[0, y[:-1]] == 0))[0]
ends = np.where((y == 1) & (np.r_[y[1:], 0] == 0))[0]
seg = pd.DataFrame({"start": pd.to_datetime(ts[starts]), "end": pd.to_datetime(ts[ends])})
seg["seconds"] = (seg.end - seg.start).dt.total_seconds().astype(int) + 1
print(f"\nLabelled attack segments in the data: {len(seg)} ({int(y.sum())} attack seconds)")

def win(a):  # listed window with slack
    return a.start - TOL, (a.end if a.end is not None and not pd.isna(a.end) else a.start) + TOL
seg["listed_attacks"] = [[str(a.attack) for a in atk.itertuples() if win(a)[0] <= s.end and win(a)[1] >= s.start] for s in seg.itertuples()]
atk["segments"] = [[i for i, s in enumerate(seg.itertuples()) if win(a)[0] <= s.end and win(a)[1] >= s.start] for a in atk.itertuples()]
pd.set_option("display.width", 200)
print("\n1) Labelled segments that match NO attack in the list (check these):")
x = seg[seg.listed_attacks.str.len() == 0]; print(x[["start", "end", "seconds"]].to_string() if len(x) else "   none")
print("\n2) Listed attacks (with an end time) that have NO labelled segment:")
x = atk[atk.end.notna() & (atk.segments.str.len() == 0)]; print(x[["attack", "start", "end", "point"]].to_string(index=False) if len(x) else "   none")
print("\n3) Segments that cover several listed attacks (merged back-to-back):")
x = seg[seg.listed_attacks.str.len() > 1]; print(x[["start", "end", "listed_attacks"]].to_string() if len(x) else "   none")
print(f"\nSummary: {len(seg)} segments | {int((seg.listed_attacks.str.len()==0).sum())} unmatched segments | "
      f"{int((atk.end.notna() & (atk.segments.str.len()==0)).sum())} listed attacks with no segment")
