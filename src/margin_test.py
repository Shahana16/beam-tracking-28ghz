"""
Path-pair tracking selected with a safety margin (Section 6.3).

The full grids of the hierarchical sweep (132 settings) and PPT (960 settings) are run on TX3
validation data. For each selection target e (1.0, 0.9, 0.8, 0.7, 0.6, 0.5 %) both schemes are
selected with the same rule and tested on TX6, TX12 and the TX3 test lanes against the unchanged
criteria: PPT misalignment <= 1 %, at least 20 % fewer beams per second than the hierarchical
sweep, and a 95 % paired-bootstrap interval of the rate difference that excludes zero.
Check: e = 1.0 % reproduces the selection of Section 6.3.

Run (project root):  python -u src/margin_test.py
Output: results/margin_test/report.json (validation results cached in val.json)
"""
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from ppt import grid as ppt_grid, label as ppt_label
from test_h4_h5 import PROFILES, Data, hier_grid, run, select, summary
from test_h6 import DECISIVE, TESTS, VAL, boot_rate_diff, run_ppt

TARGETS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
PRIMARY = 0.8
EPS, SAVE = 1.0, 20.0
OUT = "results/margin_test"


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    lb, cm = LB.load(), CM.load()
    dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
    D, n_sym, sig = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
    H = hier_grid()
    hlab = {l: (k, p) for l, k, p in H}
    plab = {ppt_label(p): p for p in ppt_grid()}
    vpath = os.path.join(OUT, "val.json")
    shards = [os.path.join(OUT, f"val_ppt_{i}.json") for i in (0, 1)]
    if not os.path.exists(vpath) and all(os.path.exists(s) for s in shards + [os.path.join(OUT, "val_hier.json")]):
        pv = {}
        for s in shards:                                   # written by margin_val_shard.py (2 cores)
            pv.update(json.load(open(s)))
        assert len(pv) == len(plab)
        json.dump({"hier": json.load(open(os.path.join(OUT, "val_hier.json"))), "ppt": pv}, open(vpath, "w"))
    if os.path.exists(vpath):
        cache = json.load(open(vpath))
        hv, pv = cache["hier"], cache["ppt"]
    else:
        val = Data(VAL, lb)
        hv = {l: summary(val, *run(val.G, val.starts, k, p, D, sig), n_sym, n_step, dt)[0] for l, k, p in H}
        print(f"hierarchical validation done [{(time.time()-t0)/60:.1f} min]", flush=True)
        pv = {}
        for i, (lab, prm) in enumerate(plab.items()):
            pv[lab] = summary(val, *run_ppt(val, prm, D, sig), n_sym, n_step, dt)[0]
            if (i + 1) % 80 == 0:
                print(f"  PPT validation {i+1}/{len(plab)} [{(time.time()-t0)/60:.1f} min]", flush=True)
        json.dump({"hier": hv, "ppt": pv}, open(vpath, "w"), default=float)
    h6 = json.load(open("results/h6/report.json"))["validation"]
    sel = {}
    for e in TARGETS:
        hs, ps = select(hv, e), select(pv, e)
        sel[e] = {p: (hs[p], ps[p]) for p in PROFILES}
    check = all(sel[1.0][p] == (h6["Hstar"][p], h6["PPTstar"][p]) for p in PROFILES)
    print(f"e = 1.0 reproduces the H6 selection: {check}")
    for e in TARGETS:
        print(f"  e={e}: " + "; ".join(f"{p[:4]} H* {sel[e][p][0]} | PPT* {sel[e][p][1]}" for p in PROFILES))
    rep = {"label": "PPT safety-margin reselection, exploratory (the project log 2026-11-28)", "primary_target": PRIMARY,
           "h6_selection_reproduced": check, "selection": {str(e): sel[e] for e in TARGETS},
           "val": {str(e): {p: {"Hstar": hv[sel[e][p][0]][p] if sel[e][p][0] else None,
                                "PPT": pv[sel[e][p][1]][p] if sel[e][p][1] else None} for p in PROFILES}
                   for e in TARGETS},
           "tests": {}}
    h1 = {p: sel[1.0][p][0] for p in PROFILES}
    rng = np.random.default_rng(2026)
    for name, path in TESTS.items():
        d = Data(path, lb)
        runs = {}

        def get(lab):
            if lab not in runs:
                runs[lab] = run(d.G, d.starts, *hlab[lab], D, sig) if lab in hlab else run_ppt(d, plab[lab], D, sig)
            return runs[lab]
        res = {}
        for e in TARGETS:
            res[str(e)] = {}
            for pi, p in enumerate(PROFILES):
                hl, pl = sel[e][p]
                if hl is None or pl is None:
                    res[str(e)][p] = {"evaluable": False}
                    continue
                bh, mh = get(hl)
                bp, mp = get(pl)
                b1, m1 = get(h1[p])
                m = (d.prof == pi) & d.covered
                sh, sp, s1 = (summary(d, b, mm, 1, n_step, dt)[0][p] for b, mm in ((bh, mh), (bp, mp), (b1, m1)))
                saving = 100 * (1 - sp["meas_per_s"] / sh["meas_per_s"])
                ci_diff, ci_rel = boot_rate_diff(d, m, mh, mp, dt, rng)
                c1, c2, c3 = sp["bad_pct"] <= EPS, saving >= SAVE, ci_diff[0] > 0
                res[str(e)][p] = {"evaluable": True, "Hstar": hl, "PPT": pl, "Hstar_metrics": sh, "PPT_metrics": sp,
                                  "saving_pct": saving, "saving_ci95_pct": ci_rel, "rate_diff_ci95_per_s": ci_diff,
                                  "saving_vs_Hstar1_pct": 100 * (1 - sp["meas_per_s"] / s1["meas_per_s"]),
                                  "c1": c1, "c2": c2, "c3": c3, "pass": c1 and c2 and c3,
                                  "Hstar_meets_eps": sh["bad_pct"] <= EPS}
        rep["tests"][name] = res
        print(f"\n=== {name} ({'decisive' if name in DECISIVE else 'reported'}) [{(time.time()-t0)/60:.1f} min]", flush=True)
        for e in TARGETS:
            row = []
            for p in PROFILES:
                r = res[str(e)][p]
                if not r["evaluable"]:
                    row.append(f"{p[:4]} n/a")
                    continue
                row.append(f"{p[:4]} PPT {r['PPT_metrics']['bad_pct']:.2f}% {r['PPT_metrics']['meas_per_s']:5.0f}/s "
                           f"H* {r['Hstar_metrics']['bad_pct']:.2f}% {r['Hstar_metrics']['meas_per_s']:5.0f}/s "
                           f"sav {r['saving_pct']:5.1f}% [{r['saving_ci95_pct'][0]:.1f},{r['saving_ci95_pct'][1]:.1f}] "
                           f"vsH1 {r['saving_vs_Hstar1_pct']:5.1f}% {'PASS' if r['pass'] else 'fail'}")
            print(f"  e={e}: " + " | ".join(row), flush=True)
    verdict = {}
    for e in TARGETS:
        pairs = [rep["tests"][n][str(e)][p] for n in DECISIVE for p in PROFILES]
        verdict[str(e)] = f"{sum(r.get('pass', False) for r in pairs)}/6 decisive pairs pass"
    rep["verdict"] = verdict
    print("\n" + json.dumps(verdict, indent=1))
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    print(f"saved {OUT}/report.json [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
