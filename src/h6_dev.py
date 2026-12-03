"""
Development of path-pair tracking on the TX3 training lanes only (Section 4.2).

For each mobility profile: the cheapest hierarchical setting and the cheapest PPT setting with at
most 1 % misaligned steps on the training lanes, and the genie-timed reference. Used to design PPT
before any validation or test data were touched.

Run (project root):
  python src/h6_dev.py                 # development subset of the PPT grid
  python src/h6_dev.py --full          # full grid (slow)
  python src/h6_dev.py --max-traj 60   # first 60 trajectories per profile
Output: results/h6_dev/report.json
"""
import argparse
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from ppt import grid as ppt_grid, label as ppt_label, simulate_ppt
from test_h4_h5 import PROFILES, Data, hier_grid, run, summary

TRAIN = "data/processed/trajectories/o1_28_tx3_rx0_traj_v1_train.npz"
EPS = 1.0


def dev_subset():
    return [p for p in ppt_grid() if p["P_c"] in (2, 4, 8, 16, 32) and p["delta"] in (0.5, 1.0)
            and p["P_f"] in (64, 256, 512)]


def subsample(path, max_traj, lb):
    d = Data(path, lb)
    if not max_traj:
        return d
    keep_tid = []
    for pi in range(3):
        tids = np.unique(d.tid[d.prof == pi])[:max_traj]
        keep_tid.extend(tids.tolist())
    m = np.isin(d.tid, keep_tid)
    for k in ("G", "prof", "tid", "covered", "gbest", "se_ideal"):
        setattr(d, k, getattr(d, k)[m])
    T = np.load(path)
    d.starts = np.where(T["step"][m] == 0)[0]
    return d


def cheapest(res):
    out = {}
    for p in PROFILES:
        ok = [(r[p]["meas_per_s"], lab) for lab, r in res.items() if p in r and r[p]["bad_pct"] <= EPS]
        out[p] = min(ok)[1] if ok else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--max-traj", type=int, default=None)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--out", default="results/h6_dev")
    args = ap.parse_args()
    assert "train" in os.path.basename(args.train), "H6 development may only use TRAINING trajectories"
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    lb, cm = LB.load(), CM.load()
    dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
    D, n_sym, sig = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
    d = subsample(args.train, args.max_traj, lb)
    print(f"TX3 TRAIN: {len(d.G):,} steps ({'all' if not args.max_traj else args.max_traj} trajectories/profile)")

    hier = {l: summary(d, *run(d.G, d.starts, k, p, D, sig), n_sym, n_step, dt)[0] for l, k, p in hier_grid()}
    print(f"  hierarchical grid done [{(time.time()-t0)/60:.1f} min]")
    grid = ppt_grid() if args.full else dev_subset()
    rng = np.random.default_rng(0)
    ppt, split, why = {}, {}, {}
    for i, p in enumerate(grid):
        st = {"_prof": d.prof}
        b_, m_ = simulate_ppt(d.G, d.starts, p, D, sig, rng, stats=st)
        why[ppt_label(p)] = st
        ppt[ppt_label(p)] = summary(d, b_, m_, n_sym, n_step, dt)[0]
        split[ppt_label(p)] = {PROFILES[pi]: float(m_[(d.prof == pi) & (m_ == 64)].sum() / max(m_[d.prof == pi].sum(), 1) * 100)
                               for pi in range(3)}
        if (i + 1) % 12 == 0:
            print(f"  PPT {i+1}/{len(grid)} [{(time.time()-t0)/60:.1f} min]", flush=True)
    genie = summary(d, *run(d.G, d.starts, "genie_full", {}, D, sig), n_sym, n_step, dt)[0]

    hs, ps = cheapest(hier), cheapest(ppt)
    rep = {"label": "DEVELOPMENT on TX3 train only - not a hypothesis test", "grid_size": len(grid), "profiles": {}}
    print(f"\n{'profile':<13} {'hier (train-tuned)':>28} {'PPT (train-tuned)':>34} {'genie':>16} {'saving':>8}")
    for p in PROFILES:
        h = hier[hs[p]][p] if hs[p] else None
        q = ppt[ps[p]][p] if ps[p] else None
        g = genie[p]
        save = (1 - q["meas_per_s"] / h["meas_per_s"]) * 100 if (h and q) else float("nan")
        rep["profiles"][p] = {"hier": hs[p], "hier_metrics": h, "ppt": ps[p], "ppt_metrics": q, "genie": g,
                              "ppt_saving_vs_hier_pct": save}
        fh = f"{h['meas_per_s']:6.0f}/s {h['bad_pct']:.2f}%" if h else "none <= 1%"
        fq = f"{q['meas_per_s']:6.0f}/s {q['bad_pct']:.2f}%" if q else "none <= 1%"
        print(f"{p:<13} {fh:>28} {fq:>34} {g['meas_per_s']:6.0f}/s {g['bad_pct']:.2f}% {save:7.1f}%")
        if ps[p]:
            w = why[ps[p]].get(PROFILES.index(p), {})
            tot = max(sum(w.values()), 1)
            print(f"{'':13}   PPT setting: {ps[p]}   (hier: {hs[p]});  full sweeps = "
                  f"{split[ps[p]][p]:.0f}% of PPT's measurements, triggered by "
                  + ", ".join(f"{k} {100*v/tot:.0f}%" for k, v in sorted(w.items())))
    print("\nH6 bar for reference: >= 20% fewer beams/s than H*(1%) while meeting 1% (on unseen placements).")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({**rep, "all_ppt": ppt, "all_hier": hier}, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json  [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
