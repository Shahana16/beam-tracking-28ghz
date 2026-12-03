"""
Re-implementation of two published schemes under this study's simulator and cost model
(Sections 4.3 and 6.4). Written from the published descriptions; no code from the original authors.

Lei et al., "Adaptive beam sweeping with supervised learning", IEEE WCL 11(12), 2022:
  a classifier (logistic regression or random forest) decides at each step whether to sweep, from
  the serving-beam index, the time on the beam, the time since the last sweep and the change of
  the serving gain since that sweep. Training label: the best beam changed since the last sweep,
  or the maximum interval L_max was reached. Grid: L_max 10 ... 160 steps x threshold 0.1 ... 0.7
  x classifier.
3GPP BM-Case2 temporal beam prediction (TR 38.843; Bai et al., IEEE OJVT 5, 2024):
  every P steps a fixed set of 8 or 16 beams spread over both panels (Set B) is measured; an LSTM
  over the last Set-B measurements predicts the best of the 64 beams; the top-K predicted beams
  are measured and the strongest is used. Grid: Set-B size x P x window x K.

Simulator conventions as in cost_model_sim.py; the serving beam is always included in a
measurement. Training on TX3 training lanes; selection on TX3 validation (problem (13));
test on TX6, TX12 and the TX3 test lanes.

Run (project root):
  python -u src/literature_baselines.py train   # train on TX3 training lanes
  python -u src/literature_baselines.py dev     # a few settings scored on the training lanes
  python -u src/literature_baselines.py test    # selection on validation, then test
Outputs: models/literature/, results/literature/report.json
"""
import argparse
import hashlib
import itertools
import json
import os
import pickle
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import cost_model as CM
import link_budget as LB
from test_h4_h5 import B, PROFILES, Data, hier_grid, run, summary

N = 32
NB = 2 * N
TRAJ = "data/processed/trajectories"
TRAIN = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_train.npz"
VAL = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_val.npz"
TESTS = {"TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz",
         "TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz"}
EPS = 1.0
LMAX = (10, 20, 40, 80, 160)
DELTA = (0.1, 0.2, 0.3, 0.5, 0.7)
CLFS = ("LR", "RF")
BSIZE = (8, 16)
PER = (1, 2, 4, 8, 16)
WIN = (2, 4, 8)
KS = (1, 2, 4, 8)
MDIR = os.path.join("models", "literature")
SEED = 0


def set_b(nb):
    """|B| beams uniformly spaced over both panels (nb/2 per panel)."""
    per = nb // 2
    idx = np.round(np.linspace(0, N - 1, per)).astype(int)
    return np.r_[idx, N + idx]


class LData(Data):
    def __init__(self, path, lb):
        super().__init__(path, lb)
        self.ends = np.r_[self.starts[1:], len(self.G)]


# ======================================================================== L1 Lei et al.
def lei_features(cur, tib, ls, drsrp):
    oh = np.eye(NB)[cur]
    return np.c_[oh, np.minimum(tib, 400) / 100, np.minimum(ls, 400) / 100, np.clip(drsrp, -60, 30) / 10]


def lei_training_set(d, lmax, rng, n_max=300_000):
    """Paper's sampling: root r, Ls ~ U{0..lmax}; last sweep at s = r-1-Ls picked b = best at s."""
    G = d.G
    best = np.argmax(G, 1)
    # run length of the best beam (for time-in-beam)
    run_start = np.zeros(len(G), np.int64)
    for s0, e0 in zip(d.starts, d.ends):
        rs = s0
        for t in range(s0, e0):
            if t > s0 and best[t] != best[t - 1]:
                rs = t
            run_start[t] = rs
    roots, lss = [], []
    for s0, e0 in zip(d.starts, d.ends):
        L = e0 - s0
        if L < lmax + 3:
            continue
        r = rng.integers(s0 + lmax + 2, e0, max(1, L // 2))
        roots.append(r)
        lss.append(rng.integers(0, lmax + 1, len(r)))
    r = np.concatenate(roots)
    ls = np.concatenate(lss)
    if len(r) > n_max:
        k = rng.choice(len(r), n_max, replace=False)
        r, ls = r[k], ls[k]
    s = r - 1 - ls
    b = best[s]
    g_now = G[r - 1, b]
    g_sw = G[s, b]
    dr = np.where(np.isfinite(g_now) & np.isfinite(g_sw), g_now - g_sw, -60.0)
    tib = (r - 1) - run_start[s]
    y = ((best[r] != b) | (ls + 1 >= lmax)).astype(int)
    ok = np.isfinite(G[s]).any(1) & np.isfinite(G[r]).any(1)
    return lei_features(b[ok], tib[ok], ls[ok], dr[ok]), y[ok]


def lei_train(d, lmax, clf, seed=SEED):
    rng = np.random.default_rng(seed + lmax)
    X, y = lei_training_set(d, lmax, rng)
    if clf == "LR":
        m = LogisticRegression(max_iter=2000, C=1.0)
    else:
        m = RandomForestClassifier(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    m.fit(X, y)
    return m, {"samples": int(len(y)), "positive_share": float(y.mean())}


# ======================================================================== L2 BM-Case2
class LSTMPred(nn.Module):
    def __init__(self, nb, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(nb, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, NB))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1])


def bm2_encode(win):
    """win [n, W, |B|] dB (-inf allowed) -> normalised relative to the window maximum."""
    fin = np.isfinite(win)
    mx = np.where(fin, win, -np.inf).max((1, 2), keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    rel = np.where(fin, np.clip(win - mx, -40, 0), -40.0) / 40
    return rel.astype(np.float32)


def bm2_training_set(d, bidx, P, W, rng, n_max=300_000):
    G = d.G
    rows = []
    for s0, e0 in zip(d.starts, d.ends):
        r = np.arange(s0 + 1, e0)
        rows.append(r)
    r = np.concatenate(rows)
    if len(r) > n_max:
        r = np.sort(rng.choice(r, n_max, replace=False))
    k = np.arange(W)[::-1] * P                                   # offsets: oldest ... current
    traj_start = d.starts[np.searchsorted(d.starts, r, side="right") - 1]
    src = np.maximum(r[:, None] - k[None, :], traj_start[:, None] + 1)   # clamp at trajectory start (repeat)
    win = G[src][:, :, bidx]
    X = bm2_encode(win)
    y = np.argmax(G[r], 1)
    ok = np.isfinite(G[r]).any(1)
    return X[ok], y[ok]


def bm2_train(d, nb, P, W, seed=SEED, epochs=8, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100 * nb + 10 * P + W)
    X, y = bm2_training_set(d, set_b(nb), P, W, rng)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
    net = LSTMPred(nb)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        top = net(Xt[:50_000]).topk(8, 1).indices
    acc = {k: float((top[:, :k] == yt[:50_000, None]).any(1).float().mean()) * 100 for k in KS}
    log(f"    BM-Case2 |B|={nb} P={P} W={W}: train top-1/2/4/8 = " + "/".join(f"{acc[k]:.1f}" for k in KS) + "%")
    return net, acc


# ======================================================================== shared vectorised simulator
def simulate(d, method, prm, model, cost, rng):
    """All trajectories in parallel. Returns beam per row and beams measured per row."""
    D, sigma, n_sym, n_step = cost
    G = d.G
    S = len(G)
    T = len(d.starts)
    s0, e0 = d.starts.astype(np.int64), d.ends.astype(np.int64)
    beam = np.zeros(S, np.int64)
    meas = np.zeros(S, np.int32)
    cur = np.array([int(np.argmax(G[s])) if np.isfinite(G[s]).any() else 0 for s in s0])
    beam[s0] = cur
    first = np.ones(T, bool)
    has_p = np.zeros(T, bool)
    p_tgt = np.zeros(T, np.int64)
    p_t = np.zeros(T, np.int64)
    last_sw = s0.copy()                                   # row of the last full sweep (Lei)
    rsrp_sw = G[s0, cur].copy()                           # serving RSRP at the last sweep (Lei)
    acq = s0.copy()                                       # row when the serving beam was acquired
    if method == "L2":
        bidx = set_b(prm["nb"])
        W = prm["W"]
        buf = np.repeat(G[s0][:, bidx][:, None, :], W, 1)  # initial access fills the window
    n = 1
    maxlen = int((e0 - s0).max())
    while n < maxlen:
        act = (s0 + n) < e0
        if not act.any():
            break
        ia = np.where(act)[0]
        r = s0[ia] + n
        arr = ia[has_p[ia] & (r >= p_t[ia])]
        if len(arr):
            cur[arr] = p_tgt[arr]
            acq[arr] = s0[arr] + n
            has_p[arr] = False
        obs = G[r - 1, beam[r - 1]].copy()
        if sigma > 0:
            f = np.isfinite(obs)
            obs[f] += rng.normal(0, sigma, f.sum())
        dec = ~has_p[ia]
        lost = ~np.isfinite(obs)
        forced = dec & (lost | first[ia])
        M = np.zeros((len(ia), NB), bool)
        M[forced] = True
        full = forced.copy()
        q = dec & ~forced
        if q.any():
            qi = ia[q]
            rq = r[q]
            if method == "L1":
                ls = (rq - 1) - last_sw[qi]
                tib = (rq - 1) - acq[qi]
                dr = np.where(np.isfinite(rsrp_sw[qi]), obs[q] - rsrp_sw[qi], -60.0)
                p1 = model.predict_proba(lei_features(cur[qi], tib, ls, dr))[:, 1]
                sw = (p1 >= prm["delta"]) | (ls + 1 >= prm["lmax"])
                pos = np.where(q)[0][sw]
                M[pos] = True
                full[pos] = True
            else:
                inst = (n % prm["P"]) == 0
                if inst:
                    gB = G[rq][:, bidx].copy()
                    if sigma > 0:
                        f = np.isfinite(gB)
                        gB[f] += rng.normal(0, sigma, f.sum())
                    buf[qi] = np.concatenate([buf[qi, 1:], gB[:, None, :]], 1)
                    with torch.no_grad():
                        top = model(torch.from_numpy(bm2_encode(buf[qi]))).topk(prm["K"], 1).indices.numpy()
                    pos = np.where(q)[0]
                    M[pos[:, None], bidx[None, :]] = True
                    M[pos[:, None], top] = True
        mi = np.where(M.any(1))[0]
        if len(mi):
            ei = ia[mi]
            rr = r[mi]
            M[mi, cur[ei]] = True                                       # serving beam always measured
            g = np.where(M[mi], G[rr], -np.inf)
            if sigma > 0:
                f = np.isfinite(g)
                g[f] += rng.normal(0, sigma, f.sum())
            tgt = np.argmax(g, 1)
            gt = g[np.arange(len(mi)), tgt]
            ok = np.isfinite(gt) & (tgt != cur[ei])
            first[ei] = False
            fl = full[mi]
            last_sw[ei[fl]] = rr[fl]
            sw_e, sw_t, sw_r = ei[ok], tgt[ok], rr[ok]
            if D == 0:
                cur[sw_e] = sw_t
                acq[sw_e] = sw_r
            else:
                has_p[sw_e] = True
                p_tgt[sw_e] = sw_t
                p_t[sw_e] = sw_r + D
            # RSRP reference after a full sweep: the selected beam's measured value
            sel = np.where(ok, gt, g[np.arange(len(mi)), cur[ei]])
            rsrp_sw[ei[fl]] = sel[fl]
        beam[r] = cur[ia]
        meas[r] = M.sum(1)
        n += 1
    return beam, meas


# ======================================================================== storage / settings
def l1_settings():
    return [{"method": "L1", "lmax": a, "delta": b, "clf": c} for a, b, c in itertools.product(LMAX, DELTA, CLFS)]


def l2_settings():
    return [{"method": "L2", "nb": a, "P": b, "W": c, "K": k} for a, b, c, k in itertools.product(BSIZE, PER, WIN, KS)]


def label(s):
    if s["method"] == "L1":
        return f"lei-{s['clf']}-Lmax{s['lmax']}-d{s['delta']:g}"
    return f"bm2-B{s['nb']}-P{s['P']}-W{s['W']}-K{s['K']}"


def model_path(s):
    if s["method"] == "L1":
        return os.path.join(MDIR, f"lei_{s['clf']}_Lmax{s['lmax']}.pkl")
    return os.path.join(MDIR, f"bm2_B{s['nb']}_P{s['P']}_W{s['W']}.pt")


def load_model(s, cache):
    p = model_path(s)
    if p not in cache:
        if s["method"] == "L1":
            cache[p] = pickle.load(open(p, "rb"))
        else:
            net = LSTMPred(s["nb"])
            net.load_state_dict(torch.load(p))
            net.eval()
            cache[p] = net
    return cache[p]


def cost_defaults():
    cm = CM.load()
    return (CM.value(cm, "switch_latency_steps"), CM.value(cm, "measurement_error_db"),
            CM.value(cm, "symbols_per_measured_beam"), CM.value(cm, "symbols_per_step")), CM.value(cm, "decision_step_s")


# ======================================================================== modes
def mode_train(args):
    assert "train" in os.path.basename(args.train), "training may only use TRAINING trajectories"
    lb = LB.load()
    d = LData(args.train, lb)
    os.makedirs(MDIR, exist_ok=True)
    t0 = time.time()
    info = {}
    for lmax, clf in itertools.product(LMAX, CLFS):
        p = model_path({"method": "L1", "lmax": lmax, "clf": clf})
        if os.path.exists(p):
            print(f"(cached) {p}")
            continue
        m, inf = lei_train(d, lmax, clf)
        pickle.dump(m, open(p, "wb"))
        info[os.path.basename(p)] = inf
        print(f"  Lei {clf} Lmax={lmax}: {inf} [{(time.time()-t0)/60:.1f} min]", flush=True)
    for nb, P, W in itertools.product(BSIZE, PER, WIN):
        p = model_path({"method": "L2", "nb": nb, "P": P, "W": W})
        if os.path.exists(p):
            print(f"(cached) {p}")
            continue
        net, acc = bm2_train(d, nb, P, W, epochs=args.epochs, log=lambda s: print(s, flush=True))
        torch.save(net.state_dict(), p)
        info[os.path.basename(p)] = acc
        print(f"  saved {p} [{(time.time()-t0)/60:.1f} min]", flush=True)
    with open(os.path.join(MDIR, "train_info.json"), "a") as f:
        f.write(json.dumps(info) + "\n")


def mode_dev(args):
    assert "train" in os.path.basename(args.train), "development scores TRAINING trajectories only"
    lb = LB.load()
    cost, dt = cost_defaults()
    d = LData(args.train, lb)
    cache = {}
    picks = [s for s in l1_settings() if s["lmax"] in (20, 80) and s["delta"] in (0.3,)] + \
            [s for s in l2_settings() if s["nb"] == 16 and s["P"] in (2, 8) and s["W"] == 4 and s["K"] in (2, 8)]
    for s in picks:
        if not os.path.exists(model_path(s)):
            continue
        b, m = simulate(d, s["method"], s, load_model(s, cache), cost, np.random.default_rng(0))
        sm = summary(d, b, m, cost[2], cost[3], dt)[0]
        print(f"  DEV (TRAIN) {label(s):<28} " + "; ".join(f"{p} bad {v['bad_pct']:.2f}% {v['meas_per_s']:.0f}/s"
                                                          for p, v in sm.items()), flush=True)


def freeze_info(allow_dirty):
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "literature_baselines.py")
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", p], cwd=here) != 0
        tracked = subprocess.call(["git", "ls-files", "--error-unmatch", p], cwd=here,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except Exception:
        commit, dirty, tracked = None, True, False
    if (dirty or not tracked) and not allow_dirty:
        raise SystemExit("src/literature_baselines.py is not committed (or has uncommitted changes). Commit it first.")
    return {"sha256": sha, "git_commit": commit, "dirty_or_untracked": bool(dirty or not tracked)}


def boot_saving(d, m, ms_h, ms_p, dt, rng):
    nh, npp = d.per_traj(ms_h.astype(float), m), d.per_traj(ms_p.astype(float), m)
    st = d.per_traj(np.ones(len(m)), m) * dt
    keep = st > 0
    nh, npp = nh[keep], npp[keep]
    idx = rng.integers(0, len(nh), (B, len(nh)))
    return np.percentile(100 * (1 - npp[idx].sum(1) / np.maximum(nh[idx].sum(1), 1e-12)), [2.5, 97.5]).tolist()


def mode_test(args):
    fr = freeze_info(args.allow_dirty)
    lb = LB.load()
    cost, dt = cost_defaults()
    D, sig, n_sym, n_step = cost
    t0 = time.time()
    rng = np.random.default_rng(2026)
    h45 = json.load(open(args.h45_report))["validation"]["Hstar"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    val = LData(args.val, lb)
    cache = {}
    rep = {"label": "secondary comparison with published approaches (designed before running); no thresholds",
           "freeze": fr, "eps_pct": EPS, "methods": {}}
    for meth, sets in (("L1", l1_settings()), ("L2", l2_settings())):
        vs = {}
        for i, s in enumerate(sets):
            if not os.path.exists(model_path(s)):
                continue
            b, m = simulate(val, meth, s, load_model(s, cache), cost, np.random.default_rng(0))
            vs[label(s)] = (s, summary(val, b, m, n_sym, n_step, dt)[0])
            if (i + 1) % 10 == 0:
                print(f"  {meth} validation {i+1}/{len(sets)} [{(time.time()-t0)/60:.1f} min]", flush=True)
        sel = {}
        for p in PROFILES:
            ok = [(v[p]["meas_per_s"], l) for l, (s, v) in vs.items() if p in v and v[p]["bad_pct"] <= EPS]
            best_bad = min((v[p]["bad_pct"], l) for l, (s, v) in vs.items() if p in v)
            sel[p] = {"setting": min(ok)[1] if ok else None, "lowest_val_bad": best_bad}
        print(f"\n##### {meth}: selection {json.dumps({p: v['setting'] for p, v in sel.items()})}")
        mrep = {"selection": sel, "validation": {l: v for l, (s, v) in vs.items()}, "tests": {}}
        tests = dict(x.split("=", 1) for x in args.tests) if args.tests else TESTS
        for name, path in tests.items():
            if not os.path.exists(path):
                continue
            d = LData(path, lb)
            res = {}
            hc = {}
            print(f"  === {name}")
            for pi, p in enumerate(PROFILES):
                lab = sel[p]["setting"]
                if lab is None:
                    res[p] = {"meets_eps_on_validation": False, "lowest_val_bad": sel[p]["lowest_val_bad"]}
                    print(f"    {p:<13} cannot meet 1% on validation (best {sel[p]['lowest_val_bad'][0]:.2f}%, "
                          f"{sel[p]['lowest_val_bad'][1]})")
                    continue
                s = vs[lab][0]
                if h45[p] not in hc:
                    hc[h45[p]] = run(d.G, d.starts, *hlab[h45[p]], D, sig)
                bh, mh = hc[h45[p]]
                bp, mp = simulate(d, meth, s, load_model(s, cache), cost, np.random.default_rng(0))
                mm = (d.prof == pi) & d.covered
                sh = summary(d, bh, mh, 1, n_step, dt)[0][p]
                sp = summary(d, bp, mp, 1, n_step, dt)[0][p]
                se4 = summary(d, bp, mp, 4, n_step, dt)[0][p]["se_pct_ideal"]
                sav = 100 * (1 - sp["meas_per_s"] / sh["meas_per_s"])
                ci = boot_saving(d, mm, mh, mp, dt, rng)
                res[p] = {"meets_eps_on_validation": True, "setting": lab, "metrics": sp, "se_pct_ideal_4sym": se4,
                          "Hstar": h45[p], "Hstar_metrics": sh, "saving_vs_Hstar_pct": sav, "saving_ci95_pct": ci,
                          "meets_eps_on_test": sp["bad_pct"] <= EPS}
                print(f"    {p:<13} {lab:<28} bad {sp['bad_pct']:5.2f}% {sp['meas_per_s']:6.0f}/s | H* {sh['meas_per_s']:6.0f}/s "
                      f"bad {sh['bad_pct']:.2f}% | saving {sav:6.1f}% CI [{ci[0]:.1f}, {ci[1]:.1f}]", flush=True)
            mrep["tests"][name] = res
        rep["methods"][meth] = mrep
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"\nSaved {args.out}/report.json [{(time.time()-t0)/60:.1f} min]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "dev", "test"))
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--h45-report", default="results/h4_h5/report.json")
    ap.add_argument("--out", default="results/literature")
    ap.add_argument("--allow-dirty", action="store_true", help="test runs on non-project data only")
    ap.add_argument("--tests", nargs="*", default=None, help="NAME=path overrides (test runs only)")
    args = ap.parse_args()
    {"train": mode_train, "dev": mode_dev, "test": mode_test}[args.mode](args)


if __name__ == "__main__":
    main()
