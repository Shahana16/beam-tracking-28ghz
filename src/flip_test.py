"""
Beam-index relabelling test at the mirrored placement (Section 6.4).

TX6 mirrors TX3 across the street. Mirroring changes the sign of u on both panels, which on the DFT
grid u_b = -1 + 2b/32 maps beam b to beam (32 - b) mod 32 on the same panel. Relabelling the beam
axis of the test gains with this mapping is equivalent to flipping the indices of the TX3-trained
models; the cost model and all metrics are unchanged by a consistent relabelling.

The selected settings and trained models are run unchanged (no retraining, no reselection, default
cost): BM-Case2 and Lei et al. (three seeds), the two-stage variant with the previous best beam as
input, and the hierarchical sweep H* as a control that does not depend on beam indices. Each is
run on the test sets as stored (must reproduce the published values) and relabelled.

Run (project root):  python -u src/flip_test.py
Output: results/flip_test/report.json
"""
import json
import os
import time

import numpy as np

import link_budget as LB
import literature_baselines as LBL
import two_stage as TS
from test_h4_h5 import PROFILES, hier_grid, run, summary

N = 32
PERM = np.array([p * N + (N - b) % N for p in range(2) for b in range(N)])
TESTS = {"TX3": f"{LBL.TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz",
         "TX6": f"{LBL.TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{LBL.TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz"}
SEED_DIR = {0: "models/literature", 1: "models/literature_s1", 2: "models/literature_s2"}


def flip(d):
    """Relabel the beam axis in place (PERM is an involution); gbest, coverage and SE are unchanged."""
    d.G = d.G[:, PERM]
    return d


def metrics(d, beam, meas, n_step, dt):
    s = summary(d, beam, meas, 1, n_step, dt)[0]
    return {p: {"bad_pct": round(s[p]["bad_pct"], 3), "meas_per_s": round(s[p]["meas_per_s"], 1),
                "se_pct_ideal": round(s[p]["se_pct_ideal"], 2)} for p in s}


def main():
    assert (PERM[PERM] == np.arange(64)).all()
    lb = LB.load()
    cost, dt = LBL.cost_defaults()
    D, sig, n_sym, n_step = cost
    h45 = json.load(open("results/h4_h5/report.json"))["validation"]["Hstar"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    lit = json.load(open("results/literature_seeds/report.json"))["methods"]
    h7 = json.load(open("results/h7/report.json"))["variants"]["O"]["selection"]
    t0 = time.time()
    rep = {"label": "beam-flip test, exploratory (the project log 2026-11-27); frozen selected policies, default cost",
           "perm": "beam b -> (32 - b) mod 32, same panel", "results": {}}
    caches = {s: {} for s in SEED_DIR}
    for name, path in TESTS.items():
        for mode in ("orig", "flip"):
            key = f"{name}_{mode}"
            d = TS.TSData(path, lb)
            d.ends = np.r_[d.starts[1:], len(d.G)]
            if mode == "flip":
                flip(d)
            out = {}
            # H* control
            for p in PROFILES:
                b, m = run(d.G, d.starts, *hlab[h45[p]], D, sig)
                out.setdefault("Hstar", {})[p] = metrics(d, b, m, n_step, dt)[p]
            # literature schemes, all seeds
            for meth, tag in (("L1", "Lei"), ("L2", "BM-Case2")):
                by_lab = {LBL.label(s): s for s in (LBL.l1_settings() if meth == "L1" else LBL.l2_settings())}
                for p in PROFILES:
                    sel = lit[meth]["selection"][p]
                    if sel["setting"] is None:
                        continue
                    st = by_lab[sel["setting"]]
                    per = {}
                    for s, md in SEED_DIR.items():
                        LBL.MDIR = md
                        b, m = LBL.simulate(d, meth, st, LBL.load_model(st, caches[s]), cost, np.random.default_rng(0))
                        per[s] = metrics(d, b, m, n_step, dt)[p]
                    out.setdefault(tag, {})[p] = {"setting": sel["setting"], "decisive_seed": sel["decisive_seed"],
                                                  "decisive": per[sel["decisive_seed"]], "all_seeds": per}
            # two-stage variant O (oracle previous best beam; diagnostic)
            for p in PROFILES:
                s = h7[p]
                if s is None:
                    continue
                mlp = TS.load_mlp("O", s["decisive_seed"])
                q = TS.load_dqn("O", s["K"], s["lam"], s["decisive_seed"])
                b, m = TS.evaluate(d, mlp, q, s["K"], "O", cost)
                out.setdefault("TwoStage-O", {})[p] = metrics(d, b, m, n_step, dt)[p]
            rep["results"][key] = out
            print(f"=== {key} [{(time.time()-t0)/60:.1f} min]", flush=True)
            for sch, v in out.items():
                row = []
                for p in PROFILES:
                    if p in v:
                        r = v[p].get("decisive", v[p])
                        row.append(f"{p[:4]} {r['bad_pct']:6.2f}% {r['meas_per_s']:7.0f}/s")
                print(f"   {sch:<11} " + " | ".join(row), flush=True)
    os.makedirs("results/flip_test", exist_ok=True)
    json.dump(rep, open("results/flip_test/report.json", "w"), indent=1)
    print("saved results/flip_test/report.json")


if __name__ == "__main__":
    main()
