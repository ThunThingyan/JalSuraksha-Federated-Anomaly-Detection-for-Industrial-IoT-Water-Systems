"""Usage: python summarize.py results/sh_stream_no_analysers_inj2-0.0_seeds*.json  (any number of JSON files)
Prints mean, 95% confidence interval, and paired comparison of every policy against 'shfl' (same seeds)."""
import sys, json, glob, numpy as np, pandas as pd
from scipy import stats
files = [f for a in sys.argv[1:] for f in glob.glob(a)]
if not files: sys.exit("no files found")
for f in files:
    df = pd.DataFrame(json.load(open(f))); n = df.seed.nunique()
    print(f"\n=== {f.split(chr(92))[-1].split('/')[-1]} | {n} seeds ===")
    cols = [c for c in ["auroc", "auprc", "false_alarm", "events_detected", "recal_during_attack"] if c in df]
    t = stats.t.ppf(0.975, max(n - 1, 1)); rows = []
    for pol, g in df.groupby("policy", sort=False):
        r = {"policy": pol}
        for c in cols:
            m = g[c].mean(); h = t * g[c].std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            r[c] = f"{m:.3f} +/-{h:.3f}"
        rows.append(r)
    print(pd.DataFrame(rows).set_index("policy").to_string())
    B = "shfl" if "shfl" in set(df.policy) else ("cap2.0" if "cap2.0" in set(df.policy) else None)
    if B and n > 2:
        print(f"\npaired difference vs {B} (policy minus {B}), AUROC and false alarms; p = paired t-test:")
        base = df[df.policy == B].set_index("seed")
        for pol in [p for p in df.policy.unique() if p != B]:
            o = df[df.policy == pol].set_index("seed"); out = []
            for c in ["auroc", "false_alarm"]:
                d = (o[c] - base[c]).dropna()
                p = stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else float("nan")
                out.append(f"{c} {d.mean():+.4f} (p={p:.3f})")
            print(f"  {pol:16s}", " | ".join(out))
