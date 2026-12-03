"""Deployment-time replay of the SWaT attack file: guarded recovery (SH-FL v1) vs baselines.

1. Train the stage-based federated autoencoders on clean normal data (same as fedavg_stage.py).
2. Replay the attack file in time order, in windows of WIN seconds. Each stage client is monitored.
3. Policies decide what to do with a client whose alarm rate stays high:
     none         nothing (static thresholds)
     exclude      drop the client from the plant decision for good (permanent quarantine)
     timeout      drop it for TIMEOUT windows, then readmit with its original threshold
     naive_recal  recalibrate its threshold to recent data (no safeguards)
     shfl         SH-FL v1: lifecycle HEALTHY > WARNING > RECOVERY > REINTEGRATION > HEALTHY, or QUARANTINED
                  Rule 1 (gradual vs abrupt): an episode that STARTS with a sudden jump in the client's error
                          level is treated as attack-like: no recalibration, alarms stay on (QUARANTINED).
                  Rule 2 (capped recalibration): a gradual episode lasting P windows triggers recalibration,
                          but a threshold may grow by at most CAP x per step.
   Recovery here = threshold recalibration; the model weights are not retrained (v1).
Plant alarm = max over included clients of error / client threshold, compared with a threshold taken from
validation data. Test labels are used only for scoring, never for any decision in a policy."""
import os, json, time, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, average_precision_score
import fedavg_stage as fs

WIN, P = 1800, 8                 # window length (s); persistent windows needed before acting
ALARM_HI, JUMP, CAP, PROB, TIMEOUT = 0.10, 3.0, 2.0, 4, 24
FAST_K, LONG = 2.0, 10 ** 9   # "_fast" policies: a client suspect for more than FAST_K x (longest known attack) is drifting, so one UNCAPPED recalibration is allowed
AUTO_CAP = 2.0          # set from --attack_hours / --tol when the policy 'capauto' is used
POLICIES = ["none", "exclude", "timeout", "naive_recal", "shfl"]
BASELINES = ["rollq", "ewma", "cusum", "freeze", "periodic"]   # standard drift-adaptation baselines (threshold level, label-free, causal)
RQ_WIN, EW_ALPHA, CUSUM_K, CUSUM_H, PERIOD = 24, 0.1, 0.5, 4.0, 24   # fixed in advance, not tuned
MU0 = None              # per-client normal error level / q0 (validation), set in main for the CUSUM baseline
ABLATIONS = ["shfl_nojump", "shfl_nocap", "shfl_noguard", "shfl_corr", "shfl_corr_nocap"]
CORR_N, CORR_FRAC = 1, 0.5      # corroboration: at least CORR_N OTHER clients must look suspect in >= CORR_FRAC of the last P windows (fixed in advance, not tuned)   # shfl without the abrupt rule / without the growth cap (add with --policies)
HEALTHY, WARNING, RECOVERY, QUAR, REINT = range(5)
STATE_NAMES = ["HEALTHY", "WARNING", "RECOVERY", "QUARANTINED", "REINTEGRATION"]

def simulate(policy, E, q0, y):
    fast = policy.endswith("_fast")
    if fast: policy = policy[:-5]
    cus_k, cus_h = CUSUM_K, CUSUM_H                # "cusum:K:H" = CUSUM with other settings (for the tuning grid)
    if policy.startswith("cusum:"): _, a_, b_ = policy.split(":"); cus_k, cus_h = float(a_), float(b_); policy = "cusum"
    cap = CAP                                   # policies named capX (e.g. cap1.5) = cap-only recalibration with growth limit X
    if policy == "capauto": cap = AUTO_CAP; policy = "shfl_nojump"
    elif policy.startswith("cap"): cap = float(policy[3:]); policy = "shfl_nojump"
    K, n = len(E), len(E[0]); nw = int(np.ceil(n / WIN))
    win_attack = np.array([y[w * WIN:(w + 1) * WIN].mean() > 0.5 for w in range(nw)])
    q = np.array(q0, float).copy()
    state = [HEALTHY] * K; consec = [0] * K; abrupt = [False] * K; quiet = [0] * K; prob = [0] * K
    excl_until = [-1] * K; prev_level = [None] * K
    susp_hist = np.zeros((nw, K), bool)
    def corroborated(k, w):
        lo = max(0, w - P + 1); others = [j for j in range(K) if j != k]
        return int((susp_hist[lo:w + 1][:, others].mean(0) >= CORR_FRAC).sum()) >= CORR_N
    cus = [0.0] * K; persist = [0] * K
    score = np.zeros(n); recal = []; action = {}
    hist = np.zeros((nw, K), int); excl = np.zeros((nw, K), bool)
    for w in range(nw):
        sl = slice(w * WIN, min(n, (w + 1) * WIN))
        excluded = [policy in ("exclude", "timeout") and w < excl_until[k] for k in range(K)]
        S = np.stack([E[k][sl] / q[k] for k in range(K)])
        inc = [k for k in range(K) if not excluded[k]]
        score[sl] = S[inc].max(0) if inc else 0.0
        for j in range(K): susp_hist[w, j] = float((S[j] > 1.0).mean()) > ALARM_HI
        for k in range(K):
            hist[w, k] = state[k]; excl[w, k] = excluded[k]
            a = float((S[k] > 1.0).mean()); level = float(np.median(E[k][sl]) / q0[k]); susp = a > ALARM_HI
            persist[k] = persist[k] + 1 if susp else 0
            recent = E[k][max(0, (w - P + 1) * WIN):min(n, (w + 1) * WIN)]
            if policy in BASELINES:
                # all baselines score window w with the threshold known BEFORE seeing it, then update
                if policy == "rollq":                       # threshold = 99th pct of the client's own last RQ_WIN windows
                    q[k] = np.percentile(E[k][max(0, (w - RQ_WIN + 1) * WIN):min(n, (w + 1) * WIN)], 99)
                elif policy == "ewma":                      # exponentially weighted average of per-window 99th percentiles
                    q[k] = (1 - EW_ALPHA) * q[k] + EW_ALPHA * np.percentile(E[k][sl], 99)
                elif policy == "freeze":                    # as ewma, but frozen while the window looks suspect
                    if not susp: q[k] = (1 - EW_ALPHA) * q[k] + EW_ALPHA * np.percentile(E[k][sl], 99)
                elif policy == "cusum":                     # CUSUM on the error level; on alarm, recalibrate to recent data (uncapped)
                    cus[k] = max(0.0, cus[k] + level / MU0[k] - 1.0 - cus_k)
                    if cus[k] > cus_h:
                        q[k] = np.percentile(recent, 99); cus[k] = 0.0; recal.append((w, k, bool(win_attack[w]))); action.setdefault(k, w)
                elif policy == "periodic":                  # scheduled refit every PERIOD windows, whatever the state
                    if (w + 1) % PERIOD == 0:
                        q[k] = np.percentile(E[k][max(0, (w - PERIOD + 1) * WIN):min(n, (w + 1) * WIN)], 99); recal.append((w, k, bool(win_attack[w])))
            elif policy in ("exclude", "timeout"):
                if not excluded[k]:
                    consec[k] = consec[k] + 1 if susp else 0
                    if consec[k] >= P:
                        excl_until[k] = 10 ** 9 if policy == "exclude" else w + 1 + TIMEOUT
                        consec[k] = 0; action.setdefault(k, w)
            elif policy == "naive_recal":
                consec[k] = consec[k] + 1 if susp else 0
                if consec[k] >= P:
                    new = np.percentile(recent, 99)
                    if new > q[k]: q[k] = new; recal.append((w, k, bool(win_attack[w]))); action.setdefault(k, w)
                    consec[k] = 0
            elif policy.startswith("shfl"):
                if susp:
                    if consec[k] == 0:                                    # a new episode starts
                        abrupt[k] = policy not in ("shfl_nojump", "shfl_noguard", "shfl_corr", "shfl_corr_nocap") and prev_level[k] is not None and level / max(prev_level[k], 1.0) >= JUMP
                    consec[k] += 1; quiet[k] = 0
                    if state[k] in (HEALTHY, REINT, RECOVERY): state[k] = WARNING
                    if state[k] == WARNING and consec[k] >= P:
                        if (corroborated(k, w) if policy in ("shfl_corr", "shfl_corr_nocap") else abrupt[k]):
                            state[k] = QUAR; action.setdefault(k, w)      # attack-like: keep alarming, no recalibration
                        else:
                            new = np.percentile(recent, 99) if (policy in ("shfl_nocap", "shfl_noguard", "shfl_corr_nocap") or (fast and persist[k] >= LONG)) else min(np.percentile(recent, 99), q[k] * cap)
                            if new > q[k]: q[k] = new; recal.append((w, k, bool(win_attack[w]))); action.setdefault(k, w)
                            state[k] = RECOVERY; consec[k] = 0
                else:
                    consec[k] = 0; quiet[k] += 1
                    if state[k] == WARNING: state[k] = HEALTHY
                    elif state[k] == RECOVERY: state[k] = REINT; prob[k] = 0
                    elif state[k] == QUAR and quiet[k] >= 2: state[k] = REINT; prob[k] = 0
                    elif state[k] == REINT:
                        prob[k] += 1
                        if prob[k] >= PROB: state[k] = HEALTHY
            prev_level[k] = level
    return score, {"recal": recal, "action": action, "hist": hist, "excl": excl, "win_attack": win_attack, "q_final": q}

FT_LR, FT_EPOCHS, FT_BATCH = 1e-4, 1, 256
def simulate_ft(nets0, Xks, q0, y, guard):
    """Weight fine-tuning baseline: every PERIOD windows each client fine-tunes its OWN network (private + core layers, no federation)
    on its last PERIOD windows of unlabelled stream data, then resets its threshold to the 99th percentile of the new model's error on that data.
    guard=True: windows that looked suspect (> ALARM_HI of rows over threshold) are left out of the fine-tuning data."""
    import copy
    torch = fs.torch
    nets = [copy.deepcopy(n) for n in nets0]
    K, n = len(Xks), len(Xks[0]); nw = int(np.ceil(n / WIN))
    win_attack = np.array([y[w * WIN:(w + 1) * WIN].mean() > 0.5 for w in range(nw)])
    q = np.array(q0, float).copy(); susp_hist = np.zeros((nw, K), bool); score = np.zeros(n); recal = []
    for w in range(nw):
        sl = slice(w * WIN, min(n, (w + 1) * WIN))
        S = np.stack([fs.errors(nets[k], Xks[k][sl]) / q[k] for k in range(K)])
        score[sl] = S.max(0)
        for k in range(K): susp_hist[w, k] = float((S[k] > 1.0).mean()) > ALARM_HI
        if (w + 1) % PERIOD == 0:
            lo = max(0, w - PERIOD + 1)
            for k in range(K):
                ws = [v for v in range(lo, w + 1) if not (guard and susp_hist[v, k])]
                if not ws: continue
                X = np.ascontiguousarray(np.concatenate([Xks[k][v * WIN:min(n, (v + 1) * WIN)] for v in ws]))
                T = torch.from_numpy(X); net = nets[k]; net.train(); opt = torch.optim.Adam(net.parameters(), lr=FT_LR)
                for _ in range(FT_EPOCHS):
                    perm = torch.randperm(len(T))
                    for i in range(0, len(T), FT_BATCH):
                        xb = T[perm[i:i + FT_BATCH]]; loss = ((net(xb) - xb) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                q[k] = np.percentile(fs.errors(net, X), fs.THRESH_PCT); recal.append((w, k, bool(win_attack[w])))
    return score, {"recal": recal, "action": {}, "hist": np.zeros((nw, K), int), "excl": np.zeros((nw, K), bool), "win_attack": win_attack, "q_final": q}

def evaluate(score, y, T, log, inject_stage, onset_win):
    pred = (score > T).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    st = np.where((y == 1) & (np.r_[0, y[:-1]] == 0))[0]; en = np.where((y == 1) & (np.r_[y[1:], 0] == 0))[0]
    res = {"precision": p, "recall": r, "f1": f1, "auroc": roc_auc_score(y, score), "auprc": average_precision_score(y, score),
           "false_alarm": float(pred[y == 0].mean()), "events_detected": float(np.mean([pred[a:b + 1].any() for a, b in zip(st, en)])),
           "recalibrations": len(log["recal"]), "recal_during_attack": int(sum(1 for _, _, a in log["recal"] if a)),
           "client_windows_excluded": float(log["excl"].mean())}
    if onset_win is not None:
        w = log["action"].get(inject_stage)
        res["action_latency_windows"] = float(w - onset_win) if w is not None and w >= onset_win else float("nan")
    return {k: float(v) for k, v in res.items()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="no_analysers", choices=["no_analysers", "all_45"])
    ap.add_argument("--seeds", default="42"); ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--win", type=int, default=WIN); ap.add_argument("--p", type=int, default=P)
    ap.add_argument("--inject_stage", type=int, default=2, help="0=P1 1=P2 2=P3 3=P4 4=P5+P6")
    ap.add_argument("--inject_sev", type=float, default=0.0, help="drift ramp (training std) added to that client's sensors; 0 = off")
    ap.add_argument("--inject_kind", default="ramp", choices=["ramp", "step", "noise", "fouling"], help="ramp = linear ageing; step = sudden offset; noise = growing sensor noise; fouling = fast rise that levels off")
    ap.add_argument("--inject_onset", type=float, default=0.3, help="fraction of the stream at which the ramp starts")
    ap.add_argument("--cap", type=float, default=CAP, help="largest allowed growth of a threshold per recalibration step (default 2.0)")
    ap.add_argument("--jump", type=float, default=JUMP, help="error-level jump that marks an episode as attack-like (default 3.0)")
    ap.add_argument("--corr_n", type=int, default=CORR_N, help="clients that must corroborate an anomaly before it is treated as an attack (default 1)")
    ap.add_argument("--corr_frac", type=float, default=CORR_FRAC, help="share of the last windows another client must be suspect to corroborate (default 0.5)")
    ap.add_argument("--attack_hours", type=float, default=0.0, help="capauto: longest attack to protect against, in hours, taken from PRIOR labelled attacks (never the test set)")
    ap.add_argument("--tol", type=float, default=2.0, help="capauto: largest tolerated threshold inflation over that attack (default 2)")
    ap.add_argument("--row_seconds", type=float, default=0.0, help="seconds per data row (default: 1, or 3600 for BATADAL)")
    ap.add_argument("--rq_win", type=int, default=RQ_WIN, help="baselines: windows used by rollq (default 24)")
    ap.add_argument("--period", type=int, default=PERIOD, help="baselines: refit interval of 'periodic' in windows (default 24)")
    ap.add_argument("--ew_alpha", type=float, default=EW_ALPHA, help="baselines: ewma / freeze weight (default 0.1)")
    ap.add_argument("--fast_k", type=float, default=FAST_K, help="_fast policies: uncapped recalibration allowed after this many times the longest known attack of continuous suspicion (default 2)")
    ap.add_argument("--report", action="store_true", help="print a natural-drift report (no injection): per-client error level and frozen-threshold alarm rate on attack-free windows, by third of the stream")
    ap.add_argument("--model", default="ae", choices=["ae", "cnnlstm"], help="client model: ae = small autoencoder (default); cnnlstm = attention CNN-LSTM autoencoder in the style of Liu et al. (use policies without ft/ft_guard)")
    ap.add_argument("--seq", type=int, default=16, help="cnnlstm: window length in rows")
    ap.add_argument("--topk", type=float, default=1.0, help="share of update entries each client uploads per round (Liu-style Top-k sparsification; default 1 = all)")
    ap.add_argument("--tag", default="", help="text added to the result file name so reruns do not overwrite earlier results")
    ap.add_argument("--rounds", type=int, default=fs.ROUNDS); ap.add_argument("--stride", type=int, default=fs.STRIDE)
    args = ap.parse_args(); WIN, P, CAP, JUMP, CORR_N, CORR_FRAC = args.win, args.p, args.cap, args.jump, args.corr_n, args.corr_frac; fs.ROUNDS, fs.STRIDE = args.rounds, args.stride; fs.TOPK = args.topk; fs.MODEL, fs.SEQ = args.model, args.seq; RQ_WIN, PERIOD, EW_ALPHA = args.rq_win, args.period, args.ew_alpha
    t0 = time.time(); data = fs.load_data(args.features, "drop"); feats, stage_idx, Xtr, Xval, Xte, y = data
    rs = args.row_seconds or (3600.0 if fs.DATASET == "batadal" else 1.0)
    if "capauto" in args.policies.split(",") or any(p.endswith("_fast") for p in args.policies.split(",")):
        if args.attack_hours <= 0: raise SystemExit("capauto and *_fast policies need --attack_hours (longest prior attack, hours)")
        D = args.attack_hours * 3600.0 / (WIN * rs)                    # attack length in windows
        LONG = int(np.ceil(args.fast_k * D)); print(f"fast policies: uncapped recalibration after {LONG} consecutive suspect windows ({args.fast_k} x longest attack)")
        AUTO_CAP = args.tol ** (P / D)                                  # cap**(D/P) = tol: one longest attack inflates a threshold at most tol-fold
        print(f"capauto: attack {args.attack_hours} h = {D:.1f} windows, trigger {P} windows, tolerated inflation x{args.tol} -> cap x{AUTO_CAP:.2f}")
    n = len(y); onset = int(args.inject_onset * n) if args.inject_sev > 0 else None
    print(f"{len(feats)} features | window {WIN}s | act after {P} windows | recal cap x{CAP} | jump rule x{JUMP} | corroboration: {CORR_N} client(s) in >= {CORR_FRAC:.0%} of the last windows")
    if onset is not None: print(f"injected drift ({args.inject_kind}): +{args.inject_sev} std on {fs.STAGE_NAMES[args.inject_stage]} sensors from window {onset // WIN}")
    seeds = [int(s) for s in args.seeds.split(",")]; rows = []; occ = []
    for seed in seeds:
        fs.run_scenario("clean", argparse.Namespace(victims=str(fs.N_STAGES - 1)), data, seed); nets = fs.LAST_NETS
        ev = [fs.errors(net, Xval[:, ix]) for net, ix in zip(nets, stage_idx)]
        E = []; Xks = []
        for k, (net, ix) in enumerate(zip(nets, stage_idx)):
            Xk = np.ascontiguousarray(Xte[:, ix])
            if onset is not None and k == args.inject_stage:
                sens = [j for j, i in enumerate(ix) if fs.SENSOR_RE.match(feats[i])]
                frac = np.clip((np.arange(n) - onset) / max(1, n - onset), 0, 1)
                if args.inject_kind == "ramp": add = frac * args.inject_sev
                elif args.inject_kind == "step": add = (np.arange(n) >= onset) * args.inject_sev
                elif args.inject_kind == "fouling": add = (1 - np.exp(-5 * frac)) * args.inject_sev
                if args.inject_kind == "noise":
                    rs = np.random.RandomState(seed); Xk[:, sens] += (rs.randn(n, len(sens)) * (frac * args.inject_sev)[:, None]).astype(np.float32)
                else: Xk[:, sens] += add[:, None].astype(np.float32)
                if seed == seeds[0]: print(f"drift injected on {len(sens)} sensor columns of client {fs.STAGE_NAMES[k]}: {[feats[i] for j, i in enumerate(ix) if j in sens]}")
                if not sens: raise SystemExit("that client has no continuous sensor columns - choose another --inject_stage")
            E.append(fs.errors(net, Xk)); Xks.append(Xk)
        q0 = [np.percentile(e, fs.THRESH_PCT) for e in ev]
        MU0 = [max(float(np.median(e)) / q, 1e-9) for e, q in zip(ev, q0)]
        T = np.percentile(np.max([e / q for e, q in zip(ev, q0)], axis=0), fs.THRESH_PCT)
        if args.report:
            nwr = int(np.ceil(n / WIN)); wa = np.array([y[w * WIN:(w + 1) * WIN].mean() > 0.05 for w in range(nwr)])
            thirds = np.array_split(np.where(~wa)[0], 3)
            print(f"\n[seed {seed}] NATURAL DRIFT REPORT: {int((~wa).sum())} attack-free windows of {nwr}; level = median error / validation 99th pct (1.0 would mean 'at the threshold'); alarm = share of windows with >{ALARM_HI:.0%} of rows over the frozen threshold")
            print(f"{'client':10s} {'level 1st':>10s} {'level 2nd':>10s} {'level 3rd':>10s} {'ratio 3rd/1st':>14s} {'alarm 1st':>10s} {'alarm 2nd':>10s} {'alarm 3rd':>10s}")
            for k in range(len(E)):
                lv = [np.median([np.median(E[k][w * WIN:(w + 1) * WIN]) / q0[k] for w in t]) for t in thirds]
                al = [np.mean([float((E[k][w * WIN:(w + 1) * WIN] / q0[k] > 1.0).mean()) > ALARM_HI for w in t]) for t in thirds]
                print(f"{fs.STAGE_NAMES[k]:10s} {lv[0]:10.3f} {lv[1]:10.3f} {lv[2]:10.3f} {lv[2] / max(lv[0], 1e-9):14.2f} {al[0]:10.2f} {al[1]:10.2f} {al[2]:10.2f}")
        for pol in args.policies.split(","):
            if pol in ("ft", "ft_guard"):
                fs.torch.manual_seed(seed); score, log = simulate_ft(nets, Xks, q0, y, guard=(pol == "ft_guard"))
            else: score, log = simulate(pol, E, q0, y)
            r = evaluate(score, y, T, log, args.inject_stage, None if onset is None else onset // WIN)
            r.update(policy=pol, seed=seed); rows.append(r)
            print(f"[seed {seed} | {pol}] AUROC {r['auroc']:.3f} AUPRC {r['auprc']:.3f} false alarms {r['false_alarm']:.3f} "
                  f"events {r['events_detected']:.2f} recal {int(r['recalibrations'])} (during attack {int(r['recal_during_attack'])})", flush=True)
            if pol == "shfl":
                h = log["hist"]; occ.append(pd.DataFrame({fs.STAGE_NAMES[k]: [(h[:, k] == s).mean() for s in range(5)] for k in range(len(fs.STAGE_NAMES))}, index=STATE_NAMES))
    df = pd.DataFrame(rows); pd.set_option("display.width", 220)
    cols = [c for c in ["f1", "auroc", "auprc", "recall", "false_alarm", "events_detected", "recalibrations", "recal_during_attack",
                        "client_windows_excluded", "action_latency_windows"] if c in df]
    g = df.groupby("policy", sort=False)[cols]; m, sd = g.mean(), g.std(ddof=0)
    out = pd.DataFrame({c: [f"{a:.3f}" + (f" +/-{b:.3f}" if len(seeds) > 1 else "") for a, b in zip(m[c], sd[c])] for c in cols}, index=m.index)
    print(f"\nDeployment replay ({len(seeds)} seed(s), {len(y) // WIN} windows). events = share of attack events with >=1 alarm:")
    print(out.to_string())
    if occ:
        print("\nSH-FL: share of windows each stage client spent in each state (mean over seeds):")
        print(sum(occ).div(len(occ)).to_string(float_format=lambda x: f"{x:.3f}"))
    os.makedirs(fs.OUT, exist_ok=True)
    fn = os.path.join(fs.OUT, f"{fs.DATASET + '_' if fs.DATASET != 'swat' else ''}sh_stream_{args.features}_inj{args.inject_stage}{'' if args.inject_kind == 'ramp' else '-' + args.inject_kind}-{args.inject_sev}_seeds{args.seeds.replace(',', '-')}{('_auto' + str(args.tol) + '_' + str(args.attack_hours) + 'h') if 'capauto' in args.policies.split(',') else ''}{('_' + args.model) if args.model != 'ae' else ''}{('_' + args.tag) if args.tag else ''}.json")
    with open(fn, "w") as fh: json.dump(rows, fh, indent=2)
    print(f"\nsaved {fn} | total {(time.time() - t0) / 60:.1f} min")
