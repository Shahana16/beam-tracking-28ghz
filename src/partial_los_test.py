"""
Partial line-of-sight test at TX6 with receiver set 2 (Section 6.6).

The settings selected at TX3 are run unchanged (default cost): ideal and genie-timed references,
H*, PPT, Lei et al. and BM-Case2 (three seeds) and the two-stage variant with the previous best
beam as input. Reported per profile and separately for steps with and without line-of-sight:
misaligned steps, beams per second, spectral efficiency, outage (SNR below -10 dB) and its excess
over the ideal reference. The same code is first run on the TX6 / RX0 test set and must reproduce
the published values.

Run (project root):  python -u src/partial_los_test.py
Output: results/partial_los/report.json
"""
import json
import os
import time

import numpy as np

import link_budget as LB
import literature_baselines as LBL
import two_stage as TS
from ppt import grid as ppt_grid, label as ppt_label, simulate_ppt
from test_h4_h5 import PROFILES, hier_grid, run

TRAJ = "data/processed/trajectories"
SETS = {"TX6_RX0": (f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz", "data/processed/o1_28_tx6_rx0_beamgains_v1.npz"),
        "TX6_RX2": (f"{TRAJ}/o1_28_tx6_rx2_traj_v1_testonly_test.npz", "data/processed/o1_28_tx6_rx2_beamgains_v1.npz")}
SEED_DIR = {0: "models/literature", 1: "models/literature_s1", 2: "models/literature_s2"}
OUT_THR = -10.0


def metrics(d, beam, meas, lb, mask_extra, dt, n_step):
    rows = np.arange(len(beam))
    g = d.G[rows, beam]
    bad = (~np.isfinite(g)) | (d.gbest - g > 3.0)
    snr = LB.snr_db(np.where(np.isfinite(g), g, np.nan), lb)
    eta = meas * 1 / n_step
    se = (1 - eta) * np.log2(1 + 10 ** (np.clip(np.nan_to_num(snr, nan=-300), -50, 80) / 10))
    out = {}
    for pi, p in enumerate(PROFILES):
        r = {}
        for part, extra in (("all", np.ones(len(beam), bool)), ("LoS", mask_extra), ("NLoS", ~mask_extra)):
            m = (d.prof == pi) & d.covered & extra
            if not m.any():
                continue
            r[part] = {"steps": int(m.sum()),
                       "bad_pct": round(float(100 * bad[m].mean()), 3),
                       "meas_per_s": round(float(meas[m].sum() / (m.sum() * dt)), 1),
                       "se_pct_ideal": round(float(100 * se[m].sum() / d.se_ideal[m].sum()), 2),
                       "outage_pct": round(float(100 * (~(snr[m] >= OUT_THR)).mean()), 3)}
        out[p] = r
    return out


def main():
    lb = LB.load()
    cost, dt = LBL.cost_defaults()
    D, sig, n_sym, n_step = cost
    hstar = json.load(open("results/h4_h5/report.json"))["validation"]["Hstar"]
    pstar = json.load(open("results/h6/report.json"))["validation"]["PPTstar"]
    lit = json.load(open("results/literature_seeds/report.json"))["methods"]
    h7 = json.load(open("results/h7/report.json"))["variants"]["O"]["selection"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    plab = {ppt_label(p): p for p in ppt_grid()}
    lsets = {LBL.label(s): s for s in LBL.l1_settings() + LBL.l2_settings()}
    t0 = time.time()
    rep = {"label": "partial line-of-sight test TX6/RX2, exploratory (the project log 2026-11-30)",
           "outage_threshold_db": OUT_THR, "sets": {}}
    caches = {s: {} for s in SEED_DIR}
    for name, (path, grid_path) in SETS.items():
        if not os.path.exists(path):
            print(f"(skip {name})")
            continue
        d = TS.TSData(path, lb)
        if os.path.exists(grid_path):
            los = np.isfinite(np.load(grid_path)["los_power_dbw"])[np.load(path)["anchor_idx"]]
        else:                                  # TX6/RX0: every grid user has LoS (survey: 100%)
            los = np.ones(len(d.G), bool)
        res = {"nlos_step_pct": round(float(100 * (~los).mean()), 2)}
        res["ideal"] = metrics(d, d.G.argmax(1), np.zeros(len(d.G)), lb, los, dt, n_step)
        b, m = run(d.G, d.starts, "genie_full", {}, D, sig)
        res["genie"] = metrics(d, b, m, lb, los, dt, n_step)
        for fam, labels in (("Hstar", hstar), ("PPT", pstar)):
            res[fam] = {}
            for p in PROFILES:
                lab = labels[p]
                b, m = run(d.G, d.starts, *hlab[lab], D, sig) if fam == "Hstar" else \
                    simulate_ppt(d.G, d.starts, plab[lab], D, sig, np.random.default_rng(0))
                res[fam][p] = {"setting": lab, **metrics(d, b, m, lb, los, dt, n_step)[p]}
        for meth, key in (("L1", "Lei"), ("L2", "BM-Case2")):
            res[key] = {}
            for p in PROFILES:
                sel = lit[meth]["selection"][p]
                if sel["setting"] is None:
                    continue
                st = lsets[sel["setting"]]
                per = {}
                for s, md in SEED_DIR.items():
                    LBL.MDIR = md
                    b, m = LBL.simulate(d, meth, st, LBL.load_model(st, caches[s]), cost, np.random.default_rng(0))
                    per[s] = metrics(d, b, m, lb, los, dt, n_step)[p]
                res[key][p] = {"setting": sel["setting"], "decisive_seed": sel["decisive_seed"],
                               **per[sel["decisive_seed"]], "all_seeds": per}
        res["TwoStage-O"] = {}
        for p in PROFILES:
            s = h7[p]
            if s is None:
                continue
            b, m = TS.evaluate(d, TS.load_mlp("O", s["decisive_seed"]), TS.load_dqn("O", s["K"], s["lam"], s["decisive_seed"]),
                               s["K"], "O", cost)
            res["TwoStage-O"][p] = metrics(d, b, m, lb, los, dt, n_step)[p]
        rep["sets"][name] = res
        print(f"\n=== {name}  (NLoS steps {res['nlos_step_pct']}%)  [{(time.time()-t0)/60:.1f} min]", flush=True)
        print("  scheme       profile   | all: bad%  beams/s  SE%  outage% | LoS: bad% outage% | NLoS: bad% outage%")
        for sch in ("ideal", "genie", "Hstar", "PPT", "Lei", "BM-Case2", "TwoStage-O"):
            for p in PROFILES:
                if p not in res[sch]:
                    continue
                r = res[sch][p]
                a, l, n = r["all"], r.get("LoS", {}), r.get("NLoS", {})
                print(f"  {sch:<12} {p[:4]:<8} | {a['bad_pct']:6.2f} {a['meas_per_s']:7.0f} {a['se_pct_ideal']:6.2f} {a['outage_pct']:6.3f} "
                      f"| {l.get('bad_pct', float('nan')):6.2f} {l.get('outage_pct', float('nan')):6.3f} "
                      f"| {n.get('bad_pct', float('nan')):6.2f} {n.get('outage_pct', float('nan')):6.3f}", flush=True)
    os.makedirs("results/partial_los", exist_ok=True)
    json.dump(rep, open("results/partial_los/report.json", "w"), indent=1)
    print("saved results/partial_los/report.json")


if __name__ == "__main__":
    main()
