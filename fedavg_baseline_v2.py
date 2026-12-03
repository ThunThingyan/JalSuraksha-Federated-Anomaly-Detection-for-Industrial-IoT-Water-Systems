"""FedAvg baseline: autoencoder anomaly detector on SWaT (normal-only training).
Clients = contiguous time blocks of the training data (Plan A, virtual clients)."""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, average_precision_score

# ---------------- settings (edit here) ----------------
D = os.environ.get("SWAT_DIR", r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015\Physical")
OUT = os.environ.get("OUT_DIR", r"D:\Research\Self-Healing FL\results")
SEED = 42
TRIM_ROWS = 21600        # drop first 6 h of start-up
TRAIN_FRAC = 0.8         # chronological split of trimmed normal data
N_CLIENTS = 10
STRIDE = 2               # use every 2nd second (data is 1 Hz and very redundant)
ROUNDS = 100
LOCAL_EPOCHS = 2
BATCH = 256
LR = 1e-3
THRESH_PCT = 99.0        # threshold = this percentile of validation errors
DROP = ["P202", "P401", "P404", "P502", "P601", "P603"]   # constant in both files
# ------------------------------------------------------

def load_data():
    n = pd.read_csv(os.path.join(D, "SWaT_Dataset_Normal_v1_clean.csv"), parse_dates=["Timestamp"])
    a = pd.read_csv(os.path.join(D, "SWaT_Dataset_Attack_v0_clean.csv"), parse_dates=["Timestamp"])
    feats = [c for c in n.columns if c not in DROP + ["Timestamp", "label"]]
    n = n.iloc[TRIM_ROWS:].reset_index(drop=True)
    cut = int(len(n) * TRAIN_FRAC)
    train, val = n.iloc[:cut], n.iloc[cut:]
    sc = StandardScaler().fit(train[feats].values)          # fit on training normal only
    f = lambda df: sc.transform(df[feats].values).astype(np.float32)
    return feats, f(train), f(val), f(a), a["label"].values

def make_clients(X, k):
    blocks = np.array_split(np.arange(len(X)), k)            # contiguous time blocks
    return [X[b][::STRIDE] for b in blocks]

def run_training(clients, Xval, Xtest):
    import torch, torch.nn as nn
    torch.manual_seed(SEED); np.random.seed(SEED)
    d = clients[0].shape[1]
    def new_model():
        return nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                             nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))
    glob = new_model()
    def errors(model, X):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                xb = torch.from_numpy(X[i:i + 8192])
                out.append(((model(xb) - xb) ** 2).mean(1).numpy())
        return np.concatenate(out)
    history = []
    for r in range(1, ROUNDS + 1):
        states, sizes = [], []
        for Xc in clients:
            m = new_model(); m.load_state_dict(glob.state_dict()); m.train()
            opt = torch.optim.Adam(m.parameters(), lr=LR)
            T = torch.from_numpy(Xc)
            for _ in range(LOCAL_EPOCHS):
                perm = torch.randperm(len(T))
                for i in range(0, len(T), BATCH):
                    xb = T[perm[i:i + BATCH]]
                    loss = ((m(xb) - xb) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
            states.append(m.state_dict()); sizes.append(len(Xc))
        w = np.array(sizes, dtype=np.float64); w /= w.sum()              # FedAvg weights by data size
        avg = {k: sum(float(wi) * s[k].float() for wi, s in zip(w, states)) for k in states[0]}
        glob.load_state_dict(avg)
        v = float(errors(glob, Xval).mean()); history.append(v)
        if r % 10 == 0 or r == 1: print(f"round {r:3d}/{ROUNDS}  val reconstruction error {v:.4f}", flush=True)
    def feat_errors(X):
        glob.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                xb = torch.from_numpy(X[i:i + 8192])
                out.append(((glob(xb) - xb) ** 2).numpy())
        return np.concatenate(out)
    fv, ft = feat_errors(Xval), feat_errors(Xtest)
    return fv.mean(1), ft.mean(1), fv.mean(0), ft, history

def evaluate(val_err, test_err, y):
    thr = np.percentile(val_err, THRESH_PCT)
    pred = (test_err > thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"threshold": float(thr), "precision": float(p), "recall": float(r), "f1": float(f1),
            "auroc": float(roc_auc_score(y, test_err)), "auprc": float(average_precision_score(y, test_err)),
            "alarm_rate_on_validation": float((val_err > thr).mean())}

def diagnose(feats, val_err, test_err, val_feat_mean, test_feat, y, thr, top=8):
    print("\n--- diagnostics ---")
    print(f"alarm rate on validation normal rows: {(val_err > thr).mean():.3f}")
    print(f"alarm rate on NON-attack rows of the attack file: {(test_err[y == 0] > thr).mean():.3f}")
    print(f"alarm rate on attack rows (recall): {(test_err[y == 1] > thr).mean():.3f}")
    print(f"median error  validation {np.median(val_err):.3f} | attack-file normal rows {np.median(test_err[y == 0]):.3f} | attack rows {np.median(test_err[y == 1]):.3f}")
    fe = test_feat[y == 0].mean(0)
    order = np.argsort(-fe)[:top]
    print(f"top {top} features by error on NON-attack rows of the attack file (vs validation):")
    for j in order:
        print(f"  {feats[j]:8s} test {fe[j]:8.3f}   validation {val_feat_mean[j]:8.3f}")

if __name__ == "__main__":
    t0 = time.time()
    feats, Xtr, Xval, Xte, y = load_data()
    clients = make_clients(Xtr, N_CLIENTS)
    print(f"features {len(feats)} | train {Xtr.shape} val {Xval.shape} test {Xte.shape} | attack share {y.mean():.3f}")
    print("clients:", len(clients), "rows each (after stride):", [len(c) for c in clients])
    if os.environ.get("SKIP_TRAIN"):
        print("SKIP_TRAIN set: data preparation OK"); raise SystemExit
    val_err, test_err, val_feat_mean, test_feat, hist = run_training(clients, Xval, Xte)
    res = evaluate(val_err, test_err, y)
    diagnose(feats, val_err, test_err, val_feat_mean, test_feat, y, res['threshold'])
    res.update({"seed": SEED, "rounds": ROUNDS, "clients": N_CLIENTS, "stride": STRIDE,
                "trim_rows": TRIM_ROWS, "threshold_percentile": THRESH_PCT, "val_error_history": hist})
    print(json.dumps({k: v for k, v in res.items() if k != "val_error_history"}, indent=2))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fedavg_baseline_v2_results.json"), "w") as fh: json.dump(res, fh, indent=2)
    print(f"saved results. total time {(time.time() - t0) / 60:.1f} min")
