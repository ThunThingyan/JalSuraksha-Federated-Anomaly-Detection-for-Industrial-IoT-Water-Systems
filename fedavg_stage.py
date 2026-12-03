"""Stage-based FedAvg on SWaT + degradation simulator (Plan B).

Clients are plant stages: P1, P2, P3, P4 and P5+P6 (P6 has too few columns on its own).
Each client has PRIVATE input/output layers (stages have different numbers of features)
and a SHARED core that is averaged with FedAvg.

Anomaly score: each stage's reconstruction error is divided by its own validation
99th percentile; the plant score is the MAX over stages; the alarm threshold is the
99th percentile of the plant score on validation data. Test = the whole attack file.

The simulator corrupts ONE client's local training data (or its uploaded update) from
round START onward, in the units of the training standard deviation."""
import os, re, json, time, argparse
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, average_precision_score

D = os.environ.get("SWAT_DIR", r"D:\Research\Self-Healing FL\SWaT_A1A2_Dec2015\Physical")
OUT = os.environ.get("OUT_DIR", r"D:\Research\Self-Healing FL\results")
CONST = ["P202", "P401", "P404", "P502", "P601", "P603"]            # constant in both files
ANALYSERS = ["AIT201", "AIT202", "AIT203", "AIT401", "AIT402", "AIT501", "AIT502", "AIT503", "AIT504"]
TRIM_ROWS, TRAIN_FRAC, STRIDE = 21600, 0.8, 10
ROUNDS, LOCAL_EPOCHS, BATCH, LR, START, THRESH_PCT = 60, 2, 256, 1e-3, 20, 99.0
LAST_NETS = None
DATASET = os.environ.get("DATASET", "swat").lower()                  # swat | wadi   (set DATASET=wadi to use WADI)
STAGE_NAMES = ["P1", "P2", "P3", "P4", "P5+P6"]
SENSOR_RE = re.compile(r"^(AIT|FIT|LIT|PIT|DPIT)")                   # continuous sensors (not pumps/valves)
WADI_DIR = os.environ.get("WADI_DIR", r"D:\Research\Self-Healing FL\WaDi.A1_9 Oct 2017\WADI.A1_9 Oct 2017")
WADI_CLIENTS = os.environ.get("WADI_CLIENTS", "stage").lower()        # stage = 3 plant stages | line = stage 1, the six consumer-tank lines of stage 2, rest of stage 2, stage 3
WADI_DECIM = 5                                                        # keep every 5th second of the 14-day normal file (memory); the attack file stays at 1 Hz
if DATASET == "wadi":
    STAGE_NAMES = ["S1", "S2", "S3"]                                  # replaced by the loader with the clients actually found
    SENSOR_RE = re.compile(r"^\d[AB]?_(AIT|FIT|LT|PIT|DPIT|FIC|FQ)_\d+_PV$")
BATADAL_DIR = os.environ.get("BATADAL_DIR", r"D:\Research\Self-Healing FL\BATADAL")
if DATASET == "batadal":
    STAGE_NAMES = ["LVL", "FLW", "STA", "PRS"]                        # clients by sensor type: tank levels, pump/valve flows, pump/valve states, junction pressures
    SENSOR_RE = re.compile(r"^(L_T|F_|P_J)")                          # continuous signals (states S_* are on/off)
    STRIDE = 1                                                        # hourly data: 8,761 rows only, keep them all
N_STAGES = len(STAGE_NAMES)

# name: (kind, severity)   severity is in training-std units, a fraction of rows, or an update scale
SCENARIOS = {
    "clean": ("none", 0.0),
    "drift": ("drift", 3.0),          # sensors ramp up to +3 std by the last round
    "noise": ("noise", 1.0),          # Gaussian noise with std = 1 training std
    "missing": ("missing", 0.4),      # 40% of sensor readings lost (mean-imputed)
    "stuck": ("stuck", 0.0),          # all sensors frozen at one value
    "poison_data": ("poison_data", 0.2),    # 20% of rows replaced by large outliers
    "poison_model": ("poison_model", 3.0),  # uploaded update is sign-flipped and scaled x3
    "poison_collude": ("poison_collude", 3.0),   # all attackers send the SAME sign-flipped update (their average), x3
    "poison_stealth": ("poison_stealth", 3.0),   # sign-flipped update rescaled to the median honest update size (evades the size screen)
    "poison_cstealth": ("poison_cstealth", 3.0), # both: identical updates, honest-sized
}

POISON_KINDS = ("poison_model", "poison_collude", "poison_stealth", "poison_cstealth")

def stage_of(col):
    s = int(re.search(r"(\d)\d\d$", col).group(1))
    return 4 if s >= 5 else s - 1

def load_data(feature_set, zero_var="drop"):
    if DATASET == "wadi": return load_data_wadi(feature_set, zero_var)
    if DATASET == "batadal": return load_data_batadal(feature_set, zero_var)
    drop = CONST + (ANALYSERS if feature_set == "no_analysers" else [])
    n = pd.read_csv(os.path.join(D, "SWaT_Dataset_Normal_v1_clean.csv"), parse_dates=["Timestamp"])
    a = pd.read_csv(os.path.join(D, "SWaT_Dataset_Attack_v0_clean.csv"), parse_dates=["Timestamp"])
    feats = [c for c in n.columns if c not in drop + ["Timestamp", "label"]]
    n = n.iloc[TRIM_ROWS:].reset_index(drop=True)
    cut = int(len(n) * TRAIN_FRAC)
    train, val = n.iloc[:cut], n.iloc[cut:]
    if zero_var == "drop":                                            # rule uses the TRAINING split only
        zv = [c for c in feats if train[c].nunique() <= 1]
        feats = [c for c in feats if c not in zv]
        print("dropped (no variance in training data):", zv)
    sc = StandardScaler().fit(train[feats].values)                    # training normal only
    f = lambda df: sc.transform(df[feats].values).astype(np.float32)
    stage_idx = [[i for i, c in enumerate(feats) if stage_of(c) == k] for k in range(5)]
    return feats, stage_idx, f(train), f(val), f(a), a["label"].values


# ---------------- WADI ----------------
# Attack list from attack_description.xlsx, with the obvious typos fixed (see notes in the proposal):
# attack 5 is dated 1947 (-> 2017-10-10, time "11.30:40" -> 11:30:40); attacks 11-15 are dated 2017-07-11 (-> 2017-10-11);
# the second row numbered "2" is attack 4; attack 7 has two attack points (14:48:17-14:59:55 and 14:53:44-15:00:32) merged into one.
WADI_ATTACKS = [
    ("2017-10-09 19:25:00", "2017-10-09 19:50:16"), ("2017-10-10 10:24:10", "2017-10-10 10:34:00"),
    ("2017-10-10 10:55:00", "2017-10-10 11:24:00"), ("2017-10-10 11:07:46", "2017-10-10 11:12:15"),
    ("2017-10-10 11:30:40", "2017-10-10 11:44:50"), ("2017-10-10 13:39:30", "2017-10-10 13:50:40"),
    ("2017-10-10 14:48:17", "2017-10-10 15:00:32"), ("2017-10-10 17:40:00", "2017-10-10 17:49:40"),
    ("2017-10-11 10:55:00", "2017-10-11 10:56:27"), ("2017-10-11 11:17:54", "2017-10-11 11:31:20"),
    ("2017-10-11 11:36:31", "2017-10-11 11:47:00"), ("2017-10-11 11:59:00", "2017-10-11 12:05:00"),
    ("2017-10-11 12:07:30", "2017-10-11 12:10:52"), ("2017-10-11 12:16:00", "2017-10-11 12:25:36"),
    ("2017-10-11 15:26:30", "2017-10-11 15:37:00")]

def _wadi_short(c): return str(c).split("\\")[-1]
def _wadi_header(p):
    with open(p, "r", errors="replace") as fh:
        for i, l in enumerate(fh):
            if l.startswith("Row,"): return i
    return 0
def stage_of_wadi(col):
    """Return the client name for a WADI column."""
    m = re.match(r"^(\d)[AB]?_", col)
    st = int(m.group(1)) if m else 2                   # the 2 plant-wide columns (leak pressure, required flow) go with stage 2
    if WADI_CLIENTS == "line" and st == 2:
        ln = re.match(r"^2_[A-Z]+_([1-6])\d\d_", col)  # 2_..._101 to 2_..._601 = consumer-tank line 1..6
        return f"L{ln.group(1)}" if ln else "S2o"
    return f"S{st}"

def load_data_wadi(feature_set, zero_var="drop"):
    pn, pa = os.path.join(WADI_DIR, "WADI_14days.csv"), os.path.join(WADI_DIR, "WADI_attackdata.csv")
    hn, ha = _wadi_header(pn), _wadi_header(pa)
    parts, seen = [], 0
    for ch in pd.read_csv(pn, skiprows=hn, chunksize=200000, low_memory=False):
        ch.columns = [_wadi_short(c) for c in ch.columns]
        idx = np.arange(seen, seen + len(ch)); seen += len(ch)
        parts.append(ch[(idx >= TRIM_ROWS) & (idx % WADI_DECIM == 0)])
    n = pd.concat(parts, ignore_index=True)
    a = pd.read_csv(pa, skiprows=ha, low_memory=False); a.columns = [_wadi_short(c) for c in a.columns]
    txt = a["Date"].astype(str) + " " + a["Time"].astype(str)
    ts = pd.to_datetime(txt, format="%m/%d/%Y %I:%M:%S.%f %p", errors="coerce")
    if ts.isna().any(): ts = pd.to_datetime(txt, errors="coerce")
    if ts.isna().any(): raise SystemExit(f"{int(ts.isna().sum())} attack-file timestamps could not be read")
    gaps = ts.diff().dt.total_seconds().dropna()
    print(f"attack file: {len(a):,} rows, {ts.iloc[0]} to {ts.iloc[-1]}, step != 1 s on {int((gaps != 1).sum())} rows")
    y = np.zeros(len(a), dtype=int)
    for s0, e0 in WADI_ATTACKS: y[((ts >= pd.Timestamp(s0)) & (ts <= pd.Timestamp(e0))).values] = 1
    segs = int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum())
    print(f"labels from the attack list: {int(y.sum()):,} attack seconds ({100*y.mean():.1f}%), {segs} separate labelled segments")
    feats = [c for c in n.columns[3:] if c in a.columns]
    feats = [c for c in feats if c != "PLANT_START_STOP_LOG" and not n[c].isna().all()]
    if feature_set == "no_analysers": feats = [c for c in feats if "_AIT_" not in c]
    extra = [c for c in os.environ.get("WADI_DROP", "").split(",") if c]
    feats = [c for c in feats if c not in extra]
    fill = lambda df: df[feats].astype(np.float64).ffill().bfill().fillna(0.0)
    n, a = fill(n), fill(a)
    cut = int(len(n) * TRAIN_FRAC); train, val = n.iloc[:cut], n.iloc[cut:]
    if zero_var == "drop":
        zv = [c for c in feats if train[c].nunique() <= 1]
        feats = [c for c in feats if c not in zv]
        print(f"dropped (no variance in training data): {len(zv)} columns")
    sc = StandardScaler().fit(train[feats].values)
    f = lambda df: sc.transform(df[feats].values).astype(np.float32)
    Xtr, Xval, Xte = f(train), f(val), f(a)
    shift = pd.Series(np.median(np.abs(Xte[y == 0]), axis=0), index=feats).sort_values(ascending=False)
    print("features whose NON-attack seconds in the attack file sit furthest from the normal file (median |z|; natural shift):")
    print("   " + ", ".join(f"{k}={v:.1f}" for k, v in shift.head(10).items()) + "   (set WADI_DROP=name1,name2 to exclude any of them)")
    order = ["S1", "L1", "L2", "L3", "L4", "L5", "L6", "S2o", "S2", "S3"]
    names = [k for k in order if any(stage_of_wadi(c) == k for c in feats)]
    global STAGE_NAMES, N_STAGES
    STAGE_NAMES, N_STAGES = names, len(names)
    stage_idx = [[i for i, c in enumerate(feats) if stage_of_wadi(c) == k] for k in names]
    return feats, stage_idx, Xtr, Xval, Xte, y

# ---------------- BATADAL (C-Town water distribution network, hourly) ----------------
# Train on training dataset 1 (BATADAL_dataset03.csv, about one year, no attacks); test on BATADAL_test_dataset.csv (3 months).
# The test file carries no labels: attack intervals below are the published list for test attacks 8-14 (checked against the EPyT-Flow benchmark module).
BATADAL_TEST_ATTACKS = [("2017-01-16 09:00", "2017-01-19 06:00"), ("2017-01-30 08:00", "2017-02-02 00:00"), ("2017-02-09 03:00", "2017-02-10 09:00"),
                        ("2017-02-12 01:00", "2017-02-13 07:00"), ("2017-02-24 05:00", "2017-02-28 08:00"), ("2017-03-10 14:00", "2017-03-13 21:00"),
                        ("2017-03-25 20:00", "2017-03-27 01:00")]
def _bat_time(col):
    for fmt in ("%d/%m/%y %H", "%d/%m/%Y %H", "%d/%m/%y %H:%M", "%d/%m/%Y %H:%M"):
        ts = pd.to_datetime(col, format=fmt, errors="coerce")
        if not ts.isna().any(): return ts
    ts = pd.to_datetime(col, dayfirst=True, errors="coerce")
    if ts.isna().any(): raise SystemExit("BATADAL timestamps could not be read")
    return ts
def stage_of_batadal(col):
    return 0 if col.startswith("L_T") else 1 if col.startswith("F_") else 2 if col.startswith("S_") else 3
def load_data_batadal(feature_set, zero_var="drop"):
    rd = lambda f: pd.read_csv(os.path.join(BATADAL_DIR, f)).rename(columns=lambda c: str(c).strip())
    n, a = rd("BATADAL_dataset03.csv"), rd("BATADAL_test_dataset.csv")
    tn, ta = _bat_time(n["DATETIME"]), _bat_time(a["DATETIME"])
    print(f"normal file: {len(n):,} rows, {tn.iloc[0]} to {tn.iloc[-1]} | test file: {len(a):,} rows, {ta.iloc[0]} to {ta.iloc[-1]}")
    print(f"test step != 1 h on {int((ta.diff().dt.total_seconds().dropna() != 3600).sum())} rows")
    y = np.zeros(len(a), dtype=int)
    for s0, e0 in BATADAL_TEST_ATTACKS: y[((ta >= pd.Timestamp(s0)) & (ta <= pd.Timestamp(e0))).values] = 1
    segs = int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum())
    print(f"labels from the attack list: {int(y.sum()):,} attack hours ({100*y.mean():.1f}%), {segs} separate labelled segments (expected 7)")
    feats = [c for c in n.columns if c not in ("DATETIME", "ATT_FLAG") and c in a.columns]
    cut = int(len(n) * TRAIN_FRAC); train, val = n.iloc[:cut], n.iloc[cut:]
    if zero_var == "drop":
        zv = [c for c in feats if train[c].nunique() <= 1]
        feats = [c for c in feats if c not in zv]
        print("dropped (no variance in training data):", zv)
    sc = StandardScaler().fit(train[feats].values.astype(np.float64))
    f = lambda df: sc.transform(df[feats].values.astype(np.float64)).astype(np.float32)
    Xtr, Xval, Xte = f(train), f(val), f(a)
    shift = pd.Series(np.median(np.abs(Xte[y == 0]), axis=0), index=feats).sort_values(ascending=False)
    print("features whose NON-attack hours in the test file sit furthest from the normal file (median |z|; natural shift):")
    print("   " + ", ".join(f"{k}={v:.1f}" for k, v in shift.head(10).items()))
    global STAGE_NAMES, N_STAGES
    names = [k for j, k in enumerate(["LVL", "FLW", "STA", "PRS"]) if any(stage_of_batadal(c) == j for c in feats)]
    STAGE_NAMES, N_STAGES = names, len(names)
    allj = {k: j for j, k in enumerate(["LVL", "FLW", "STA", "PRS"])}
    stage_idx = [[i for i, c in enumerate(feats) if stage_of_batadal(c) == allj[k]] for k in names]
    return feats, stage_idx, Xtr, Xval, Xte, y

def degrade(X, kind, sev, rnd, sensor_idx, rng):
    """Return this round's (possibly corrupted) copy of a client's training matrix."""
    if kind == "none" or kind in POISON_KINDS or rnd < START:
        return X
    Y = X.copy()
    if kind == "poison_data":
        rows = rng.random(len(Y)) < sev
        Y[rows] += rng.normal(0, 4.0, (int(rows.sum()), Y.shape[1])).astype(np.float32)
    elif sensor_idx:
        sub = Y[:, sensor_idx]
        if kind == "noise":
            sub = sub + rng.normal(0, sev, sub.shape).astype(np.float32)
        elif kind == "missing":
            sub[rng.random(sub.shape) < sev] = 0.0
        elif kind == "drift":
            sub = sub + np.float32(sev * min(1.0, (rnd - START + 1) / max(1, ROUNDS - START)))
        elif kind == "stuck":
            sub = np.repeat(sub[:1], len(sub), axis=0)
        Y[:, sensor_idx] = sub
    return Y

def make_core():
    return nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU())

class StageAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU())        # private
        self.core = make_core()                                      # shared
        self.dec = nn.Linear(32, d)                                  # private
    def forward(self, x):
        return self.dec(self.core(self.enc(x)))

MODEL, SEQ = "ae", 16      # --model ae | cnnlstm (Liu-style attention CNN-LSTM autoencoder over windows of SEQ consecutive rows); --seq

class ConvEnc(nn.Module):                                        # private input layer of the CNN-LSTM client: 1-D convolution over time
    def __init__(self, d):
        super().__init__(); self.conv = nn.Conv1d(d, 32, 3, padding=1)
    def forward(self, x):                                        # (B, L, d) -> (B, L, 32)
        return torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)

class SeqCore(nn.Module):                                        # shared core: LSTM + temporal attention (this is what is federated)
    def __init__(self):
        super().__init__(); self.lstm = nn.LSTM(32, 32, batch_first=True); self.att = nn.Linear(32, 1)
    def forward(self, h):
        o, _ = self.lstm(h); w = torch.softmax(self.att(o), dim=1)
        return o + (w * o).sum(1, keepdim=True)

class StageCNNLSTM(nn.Module):
    """Attention CNN-LSTM autoencoder in the style of Liu et al. (IEEE IoT-J 2020): conv (private) -> LSTM + attention (shared) -> linear decoder (private).
    Input and output are windows (B, SEQ, d); the window ends at the current row, so scoring is causal."""
    def __init__(self, d):
        super().__init__(); self.enc = ConvEnc(d); self.core = SeqCore(); self.dec = nn.Linear(32, d)
    def forward(self, x):
        return self.dec(self.core(self.enc(x)))

def batches(T):
    """Training batches of one client: random rows (AE) or random windows of SEQ consecutive rows starting every STRIDE rows (CNN-LSTM)."""
    if MODEL == "cnnlstm":
        starts = torch.arange(0, len(T) - SEQ, STRIDE); ar = torch.arange(SEQ); perm = starts[torch.randperm(len(starts))]
        for i in range(0, len(perm), BATCH): yield T[perm[i:i + BATCH][:, None] + ar]
    else:
        perm = torch.randperm(len(T))
        for i in range(0, len(T), BATCH): yield T[perm[i:i + BATCH]]

AGG = "fedavg"          # fedavg | trimmed | screen  (set with --agg)
TOPK = 1.0             # --topk: share of update entries each client uploads per round (1 = all); Liu-style Top-k sparsification
MU = 0.0                # --mu: FedProx proximal weight (0 = plain FedAvg)
POISON_SCALE = None     # --poison_scale: overrides the x3 strength of the poison_model attack
SCREEN_NORM = 2.0       # screen: flag an update whose size is > 2x the median update size

def _flat(d): return torch.cat([v.flatten().float() for v in d.values()])

def aggregate(states, weights, glob=None):
    """Combine the clients' shared-core models. fedavg = plain weighted mean.
    trimmed = coordinate-wise trimmed mean (drops the highest and lowest client per value).
    screen = SH-FL v1: flag a client whose update is much larger than the typical update (> SCREEN_NORM x median size)
             and leave it out of THIS round only (it can rejoin next round). Direction (cosine) is NOT used: between
             stage clients benign updates are almost orthogonal, so it cannot separate attackers from honest clients.
    Returns (new_global, flagged_client_indices)."""
    w = np.asarray(weights, dtype=np.float64); w = w / w.sum(); flagged = []
    if AGG == "trimmed" and len(states) >= 3:
        out = {}
        for k in states[0]:
            st = torch.stack([s[k].float() for s in states]).sort(0).values
            out[k] = st[1:-1].mean(0)
        return out, flagged
    if AGG in ("median", "krum") and len(states) >= 3:
        if AGG == "median" or len(states) < 4:                           # Krum needs at least 4 clients; with fewer it falls back to the median
            return {k: torch.stack([s[k].float() for s in states]).median(0).values for k in states[0]}, flagged
        V = torch.stack([_flat(s) for s in states]); nS = len(states); m = nS - 1 - 2   # assume at most 1 attacker
        d = torch.cdist(V, V) ** 2
        score = [float(d[i][torch.arange(nS) != i].sort().values[:m].sum()) for i in range(nS)]
        return {k: v.float().clone() for k, v in states[int(np.argmin(score))].items()}, flagged
    if AGG == "screen" and glob is not None and len(states) >= 3:
        norms = torch.stack([_flat({k: s[k] - glob[k] for k in s}).norm() for s in states]); mn = norms.median()
        flagged = [i for i in range(len(states)) if norms[i] > SCREEN_NORM * mn]
        keep = [i for i in range(len(states)) if i not in flagged] or list(range(len(states)))
        w = w[keep] / w[keep].sum(); states = [states[i] for i in keep]
    return {k: sum(float(wi) * s[k].float() for wi, s in zip(w, states)) for k in states[0]}, flagged

def errors(net, X):
    net.eval(); out = []
    if MODEL == "cnnlstm":                                            # error of the LAST row of each window of SEQ consecutive rows (causal); the first SEQ-1 rows use the first window
        T = torch.from_numpy(np.ascontiguousarray(X)); n = len(T); ar = torch.arange(SEQ); E = np.zeros(n, np.float32)
        with torch.no_grad():
            for i in range(0, n - SEQ + 1, 4096):
                idx = torch.arange(i, min(i + 4096, n - SEQ + 1)); xb = T[idx[:, None] + ar]
                e = ((net(xb) - xb) ** 2).mean(2); E[(idx + SEQ - 1).numpy()] = e[:, -1].numpy()
                if i == 0: E[:SEQ - 1] = e[0, :SEQ - 1].numpy()
        return E
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            xb = torch.from_numpy(X[i:i + 8192])
            out.append(((net(xb) - xb) ** 2).mean(1).numpy())
    return np.concatenate(out)

def run_scenario(name, args, data, seed):
    global LAST_NETS
    feats, stage_idx, Xtr, Xval, Xte, y = data
    kind, sev = SCENARIOS[name]
    if name in POISON_KINDS and POISON_SCALE is not None: sev = POISON_SCALE
    victims = [int(v) for v in str(args.victims).split(",")]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    nets = [(StageCNNLSTM if MODEL == "cnnlstm" else StageAE)(len(ix)) for ix in stage_idx]
    glob = {k: v.clone() for k, v in nets[0].core.state_dict().items()}
    Xs = [np.ascontiguousarray((Xtr if MODEL == "cnnlstm" else Xtr[::STRIDE])[:, ix]) for ix in stage_idx]
    sens = [[j for j, i in enumerate(ix) if SENSOR_RE.match(feats[i])] for ix in stage_idx]
    flag_count = [0] * len(nets)
    for r in range(1, ROUNDS + 1):
        states = []
        for k, net in enumerate(nets):
            net.core.load_state_dict(glob); net.train()
            Xk = degrade(Xs[k], kind if k in victims else "none", sev, r, sens[k], rng)
            T = torch.from_numpy(np.ascontiguousarray(Xk))
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            for _ in range(LOCAL_EPOCHS):
                for xb in batches(T):
                    loss = ((net(xb) - xb) ** 2).mean()
                    if MU > 0: loss = loss + 0.5 * MU * sum(((p - glob[n_].detach()) ** 2).sum() for n_, p in net.core.named_parameters())
                    opt.zero_grad(); loss.backward(); opt.step()
            s = {kk: v.clone() for kk, v in net.core.state_dict().items()}
            if TOPK < 1.0:                                                    # keep only the largest-magnitude TOPK share of the update entries
                dd = {kk: s[kk].float() - glob[kk].float() for kk in s}; fl_ = _flat(dd); kk_ = max(1, int(TOPK * fl_.numel()))
                th_ = fl_.abs().kthvalue(fl_.numel() - kk_ + 1).values
                s = {kk: glob[kk].float() + dd[kk] * (dd[kk].abs() >= th_).float() for kk in s}
            if kind in POISON_KINDS and k in victims and r >= START:
                s = {kk: glob[kk] - sev * (s[kk] - glob[kk]) for kk in s}
            states.append(s)
        if kind in ("poison_collude", "poison_stealth", "poison_cstealth") and r >= START:
            att = [k for k in range(len(nets)) if k in victims]; hon = [k for k in range(len(nets)) if k not in victims]
            upd = lambda st: {kk: st[kk].float() - glob[kk].float() for kk in st}
            med = torch.stack([_flat(upd(states[k])).norm() for k in hon]).median() if hon else None
            ups = {k: upd(states[k]) for k in att}
            if kind in ("poison_collude", "poison_cstealth"):                      # colluding attackers all send their average
                avg = {kk: torch.stack([ups[k][kk] for k in att]).mean(0) for kk in ups[att[0]]}
                ups = {k: avg for k in att}
            if kind in ("poison_stealth", "poison_cstealth") and med is not None:   # scale each to the typical honest size
                ups = {k: {kk: v * (med / max(float(_flat(u).norm()), 1e-12)) for kk, v in u.items()} for k, u in ups.items()}
            for k in att: states[k] = {kk: (glob[kk].float() + ups[k][kk]) for kk in glob}
        glob, fl = aggregate(states, [len(x) for x in Xs], glob)
        if r >= START:
            for i in fl: flag_count[i] += 1
    for net in nets: net.core.load_state_dict(glob)
    LAST_NETS = nets                                                   # used by sh_stream.py
    ev = [errors(net, Xval[:, ix]) for net, ix in zip(nets, stage_idx)]
    et = [errors(net, Xte[:, ix]) for net, ix in zip(nets, stage_idx)]
    q = [np.percentile(e, THRESH_PCT) for e in ev]
    pv = np.max([e / qk for e, qk in zip(ev, q)], axis=0)
    pt = np.max([e / qk for e, qk in zip(et, q)], axis=0)
    thr = np.percentile(pv, THRESH_PCT); pred = (pt > thr).astype(int)
    p, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    res = {"scenario": name, "precision": p, "recall": rc, "f1": f1,
           "auroc": roc_auc_score(y, pt), "auprc": average_precision_score(y, pt),
           "false_alarm_nonattack": float((pt[y == 0] > thr).mean())}
    st = np.where((y == 1) & (np.r_[0, y[:-1]] == 0))[0]; en = np.where((y == 1) & (np.r_[y[1:], 0] == 0))[0]
    act = max(1, ROUNDS - START + 1)
    res["flag_victim"] = float(np.mean([flag_count[v] for v in victims]) / act)
    res["flag_others"] = float(np.mean([flag_count[k] for k in range(len(nets)) if k not in victims]) / act)
    res["n_events"] = int(len(st)); res["events_detected"] = float(np.mean([pred[a:b + 1].any() for a, b in zip(st, en)]))
    res["stage_alarm_nonattack"] = {STAGE_NAMES[k]: float((et[k][y == 0] > q[k]).mean()) for k in range(N_STAGES)}
    res["stage_alarm_attack"] = {STAGE_NAMES[k]: float((et[k][y == 1] > q[k]).mean()) for k in range(N_STAGES)}
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res.items()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--victims", default=None, help="comma list of client numbers (SWaT: 0=P1 1=P2 2=P3 3=P4 4=P5+P6; WADI: 0=S1 1=S2 2=S3). Default = the last client")
    ap.add_argument("--zero_var", default="drop", choices=["drop", "keep"], help="drop features with no variance in the training split")
    ap.add_argument("--features", default="no_analysers", choices=["no_analysers", "all_45"])
    ap.add_argument("--seeds", default="42", help="comma list, e.g. 42,123,999")
    ap.add_argument("--agg", default="fedavg", choices=["fedavg", "trimmed", "median", "krum", "screen"], help="how the shared core is combined")
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx proximal weight (default 0 = off)")
    ap.add_argument("--poison_scale", type=float, default=None, help="strength of the model-poisoning attack (default 3.0)")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--stride", type=int, default=STRIDE)
    args = ap.parse_args()
    ROUNDS, STRIDE, AGG, POISON_SCALE, MU = args.rounds, args.stride, args.agg, args.poison_scale, args.mu
    t0 = time.time(); data = load_data(args.features, args.zero_var)
    if args.victims is None: args.victims = str(N_STAGES - 1)
    feats, stage_idx = data[0], data[1]
    print(f"{len(feats)} features | clients: " + ", ".join(f"{STAGE_NAMES[k]}={len(ix)}" for k, ix in enumerate(stage_idx)))
    print(f"degraded client(s) = {[STAGE_NAMES[int(v)] for v in str(args.victims).split(',')]} | degradation starts at round {START} of {ROUNDS} | seeds {args.seeds}", flush=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    results = []
    for seed in seeds:
        for name in args.scenarios.split(","):
            t1 = time.time(); r = run_scenario(name, args, data, seed); r["seed"] = seed; results.append(r)
            print(f"[seed {seed} | {name}] F1 {r['f1']:.3f} AUROC {r['auroc']:.3f} AUPRC {r['auprc']:.3f} "
                  f"false alarms {r['false_alarm_nonattack']:.3f} events detected {r['events_detected']:.2f} "
                  f"| flagged rounds: victim {r['flag_victim']:.2f} others {r['flag_others']:.2f} ({(time.time()-t1)/60:.1f} min)", flush=True)
    pd.set_option("display.width", 220)
    df = pd.DataFrame(results)
    cols = ["f1", "auroc", "auprc", "recall", "false_alarm_nonattack", "events_detected"] + (["flag_victim", "flag_others"] if AGG == "screen" else [])
    g = df.groupby("scenario", sort=False)[cols]; m, sd = g.mean(), g.std(ddof=0)
    summ = pd.DataFrame({c: [f"{a:.3f}" + (f" +/-{b:.3f}" if len(seeds) > 1 else "") for a, b in zip(m[c], sd[c])] for c in cols}, index=m.index)
    print(f"\nResults ({len(seeds)} seed(s); {df.n_events.iloc[0]} attack events; 'events_detected' = share of events with at least one alarm):")
    print(summ.to_string())
    for key, title in [("stage_alarm_nonattack", "NON-attack"), ("stage_alarm_attack", "ATTACK")]:
        t = pd.DataFrame([{"scenario": r["scenario"], **r[key]} for r in results]).groupby("scenario", sort=False).mean()
        print(f"\nShare of {title} seconds on which each stage alone raises an alarm (mean over seeds):")
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"{DATASET + '_' if DATASET != 'swat' else ''}stage_{AGG}_{args.features}_zv{args.zero_var}_v{args.victims.replace(',', '')}_mu{args.mu}_ps{args.poison_scale}_seeds{args.seeds.replace(',', '-')}{'' if args.scenarios == ','.join(SCENARIOS) else '_' + args.scenarios.replace(',', '+')}.json")
    with open(fn, "w") as fh: json.dump(results, fh, indent=2)
    print(f"\nsaved {fn} | total {(time.time()-t0)/60:.1f} min")
