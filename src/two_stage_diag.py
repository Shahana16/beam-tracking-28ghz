"""
Causes of the two-stage scheme's misaligned steps (Section 6.4).

The setting closest to the target (main variant, K = 8, lambda = 0.1, seeds 0-2) and H* are run on
the TX3 training and validation lanes at the default cost. Each misaligned step is attributed to
one cause: no signal; latency (a measurement in the last D steps has not taken effect yet);
candidates (at the last measurement the selected beam was already > 3 dB below the best, so the
best beam was not among the measured beams); timing (the selected beam was good at the last
measurement, the best beam changed later and no new measurement was made). Broken down by profile,
distance to the base station and lanes; also the candidate-miss rate per measurement.

Run (project root):  python -u src/two_stage_diag.py
Output: results/two_stage_diag/report.json
"""
import json
import os
import time

import numpy as np

import link_budget as LB
import literature_baselines as LBL
import two_stage as TS
from test_h4_h5 import PROFILES, hier_grid, run

TX3 = np.array([235.504, 589.504])
SETS = {"val": f"{LBL.TRAJ}/o1_28_tx3_rx0_traj_v1_val.npz",
        "train": f"{LBL.TRAJ}/o1_28_tx3_rx0_traj_v1_train.npz"}
K, LAM, SEEDS = 8, 0.1, (0, 1, 2)
DBINS = [("<20 m", 0, 20), ("20-50 m", 20, 50), (">50 m", 50, 1e9)]
CAUSES = ("nosignal", "latency", "candidates", "timing")


def attribute(d, beam, meas, D):
    S = len(beam)
    g = d.G[np.arange(S), beam]
    bad = d.covered & ((~np.isfinite(g)) | (d.gbest - g > 3.0))
    cause = np.full(S, -1)
    tid = d.tid
    mrow = meas > 0
    # last measurement row at or before each row, within the trajectory
    idx = np.where(mrow, np.arange(S), -1)
    last = np.maximum.accumulate(idx)
    start = np.zeros(S, np.int64)
    start[d.starts] = d.starts
    start = np.maximum.accumulate(start)
    last = np.where(last >= start, last, -1)
    # last *effective* measurement: s <= t - D
    shift = np.full(S, -1)
    shift[D:] = last[:-D] if D > 0 else last
    shift = np.where(shift >= start, shift, -1)
    pend = (last >= 0) & (last > np.arange(S) - D) if D > 0 else np.zeros(S, bool)
    for t in np.where(bad)[0]:
        if not np.isfinite(g[t]):
            cause[t] = 0
        elif pend[t]:
            cause[t] = 1
        else:
            s = shift[t]
            if s < 0:
                cause[t] = 3
            else:
                c = beam[min(s + D, S - 1)]
                cause[t] = 2 if d.G[s, c] < d.gbest[s] - 3.0 else 3
    # per-measurement candidate miss (selected beam > 3 dB below best at the measurement step)
    ms = np.where(mrow & d.covered)[0]
    ms = ms[(ms + D < S) & (tid[np.minimum(ms + D, S - 1)] == tid[ms])]
    sel = beam[ms + D]
    miss = d.G[ms, sel] < d.gbest[ms] - 3.0
    return bad, cause, ms, miss


def breakdown(d, bad, cause, ms, miss, dist, dt):
    out = {}
    for pi, p in enumerate(PROFILES):
        m = d.covered & (d.prof == pi)
        nb = int(bad[m].sum())
        r = {"bad_pct": round(100 * nb / max(m.sum(), 1), 3),
             "meas_per_s": round(float((d.prof[ms] == pi).sum()) / 1, 1)}  # replaced below
        r["cause_share_pct"] = {c: round(100 * float((cause[m & bad] == k).sum()) / max(nb, 1), 1)
                                for k, c in enumerate(CAUSES)}
        r["by_distance"] = {}
        for lab, lo, hi in DBINS:
            mm = m & (dist >= lo) & (dist < hi)
            r["by_distance"][lab] = {"steps_pct": round(100 * mm.sum() / max(m.sum(), 1), 2),
                                     "bad_pct": round(100 * float(bad[mm].sum()) / max(mm.sum(), 1), 3),
                                     "share_of_bad_pct": round(100 * float(bad[mm].sum()) / max(nb, 1), 1)}
        pm = d.prof[ms] == pi
        r["meas_events"] = int(pm.sum())
        r["candidate_miss_per_meas_pct"] = round(100 * float(miss[pm].mean()) if pm.any() else 0, 2)
        # concentration: share of misaligned steps in the worst 10% of trajectories of this profile
        tr = np.unique(d.tid[m])
        per = np.bincount(d.tid[m & bad], minlength=d.ntraj)[tr]
        k = max(1, len(tr) // 10)
        r["worst10pct_traj_share_of_bad_pct"] = round(100 * float(np.sort(per)[::-1][:k].sum()) / max(nb, 1), 1)
        out[p] = r
    return out


def main():
    lb = LB.load()
    cost, dt = TS.cost_defaults()
    D, sig, n_sym, n_step = cost
    h45 = json.load(open("results/h4_h5/report.json"))["validation"]["Hstar"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    t0 = time.time()
    rep = {"label": "two-stage diagnosis, exploratory (the project log 2026-11-27)", "setting": {"K": K, "lambda": LAM},
           "cost": {"D": D, "sigma": sig}, "results": {}}
    for name, path in SETS.items():
        d = TS.TSData(path, lb)
        dist = np.hypot(*(d.pos - TX3).T)
        res = {}
        for p_i, p in enumerate(PROFILES):
            b, m = run(d.G, d.starts, *hlab[h45[p]], D, sig)
            res.setdefault("Hstar", {})[p] = breakdown(d, *attribute(d, b, m, D), dist, dt)[p]
            res["Hstar"][p]["meas_per_s"] = round(float(m[d.prof == p_i].sum()) / ((d.prof == p_i).sum() * dt), 1)
        for s in SEEDS:
            mlp, q = TS.load_mlp("P", s), TS.load_dqn("P", K, LAM, s)
            b, m = TS.evaluate(d, mlp, q, K, "P", cost)
            br = breakdown(d, *attribute(d, b, m, D), dist, dt)
            for p_i, p in enumerate(PROFILES):
                br[p]["meas_per_s"] = round(float(m[d.prof == p_i].sum()) / ((d.prof == p_i).sum() * dt), 1)
            res[f"two-stage-s{s}"] = br
            print(f"  {name} seed {s} done [{(time.time()-t0)/60:.1f} min]", flush=True)
        rep["results"][name] = res
        print(f"=== {name}", flush=True)
        for sch, v in res.items():
            for p in PROFILES:
                r = v[p]
                cs = " ".join(f"{c[:4]} {r['cause_share_pct'][c]:4.1f}" for c in CAUSES)
                bd = " ".join(f"{k} {x['bad_pct']:.2f}%" for k, x in r["by_distance"].items())
                print(f"  {sch:<14} {p[:4]} bad {r['bad_pct']:5.2f}% {r['meas_per_s']:6.0f}/s | {cs} | "
                      f"candmiss/meas {r['candidate_miss_per_meas_pct']:5.2f}% | {bd} | worst10% {r['worst10pct_traj_share_of_bad_pct']}%",
                      flush=True)
    os.makedirs("results/two_stage_diag", exist_ok=True)
    json.dump(rep, open("results/two_stage_diag/report.json", "w"), indent=1)
    print("saved results/two_stage_diag/report.json")


if __name__ == "__main__":
    main()
