"""Baseline v3: same FedAvg autoencoder as v2, run on two PRE-DECLARED feature sets,
with results broken down over time (12 h blocks of the attack file).
Feature sets are defined by sensor TYPE (all 9 analysers AIT*), not by test results.
Needs fedavg_baseline_v2.py in the same folder."""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import fedavg_baseline_v2 as f

ANALYSERS = ["AIT201", "AIT202", "AIT203", "AIT401", "AIT402", "AIT501", "AIT502", "AIT503", "AIT504"]
FEATURE_SETS = {"all_45": [], "no_analysers": ANALYSERS}      # extra columns to drop

def block_report(ts, y, err, thr, hours=12):
    df = pd.DataFrame({"t": ts, "y": y, "e": err})
    df["block"] = ((df.t - df.t.min()).dt.total_seconds() // (hours * 3600)).astype(int)
    rows = []
    for b, g in df.groupby("block"):
        ok = g[g.y == 0]; at = g[g.y == 1]
        rows.append({"block": int(b), "rows": len(g), "attack_share": float(g.y.mean()),
                     "false_alarm_rate": float((ok.e > thr).mean()) if len(ok) else np.nan,
                     "recall": float((at.e > thr).mean()) if len(at) else np.nan,
                     "auroc": float(roc_auc_score(g.y, g.e)) if 0 < g.y.sum() < len(g) else np.nan})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    t0 = time.time()
    ts = pd.read_csv(os.path.join(f.D, "SWaT_Dataset_Attack_v0_clean.csv"), usecols=["Timestamp"],
                     parse_dates=["Timestamp"])["Timestamp"]
    base_drop = list(f.DROP); summary = {}
    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    for name, extra in FEATURE_SETS.items():
        print(f"\n===== feature set: {name} =====", flush=True)
        f.DROP = base_drop + extra
        feats, Xtr, Xval, Xte, y = f.load_data()
        print(f"{len(feats)} features", flush=True)
        clients = f.make_clients(Xtr, f.N_CLIENTS)
        val_err, test_err, _, _, hist = f.run_training(clients, Xval, Xte)
        res = f.evaluate(val_err, test_err, y)
        res["false_alarm_rate_on_nonattack_rows"] = float((test_err[y == 0] > res["threshold"]).mean())
        res["n_features"] = len(feats)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})
        blocks = block_report(ts, y, test_err, res["threshold"])
        print("\nBy 12-hour block of the attack file:"); print(blocks.to_string(index=False))
        summary[name] = {"overall": res, "blocks": blocks.to_dict(orient="records")}
    print("\n===== comparison =====")
    comp = pd.DataFrame({k: {m: v["overall"][m] for m in ["n_features", "precision", "recall", "f1", "auroc", "auprc",
                              "false_alarm_rate_on_nonattack_rows"]} for k, v in summary.items()})
    print(comp.to_string())
    os.makedirs(f.OUT, exist_ok=True)
    with open(os.path.join(f.OUT, "fedavg_baseline_v3_results.json"), "w") as fh: json.dump(summary, fh, indent=2)
    print(f"\nsaved. total time {(time.time() - t0) / 60:.1f} min")
