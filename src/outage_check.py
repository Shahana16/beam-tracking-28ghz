"""
Absolute outage of the selected schemes (Section 6.5).

Share of steps in which the serving beam's SNR is below -10 dB (lowest NR CQI entry plus a 3 dB
margin; -13 and -5 dB as sensitivity), or in which it has no signal. Schemes as selected before:
ideal, genie-timed, H*, PPT, Lei et al. and BM-Case2. Default cost; TX6, TX12 and TX3 test lanes.
Reported per profile: outage, its excess over the ideal reference, and misaligned steps.

Run (project root):  python -u src/outage_check.py
Output: results/outage/report.json, results/outage/outage.csv
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
import literature_baselines as LBL
from ppt import grid as ppt_grid, label as ppt_label, simulate_ppt
from test_h4_h5 import PROFILES, TESTS, hier_grid, run

THRESHOLDS = (-13.0, -10.0, -5.0)


def outage_stats(d, beam, lb, thr_list):
    rows = np.arange(len(beam))
    g = d.G[rows, beam]
    snr = LB.snr_db(np.where(np.isfinite(g), g, np.nan), lb)
    bad = (~np.isfinite(g)) | (d.gbest - g > 3.0)
    out = {}
    for pi, p in enumerate(PROFILES):
        m = (d.prof == pi) & d.covered
        if not m.any():
            continue
        out[p] = {"bad_pct": float(100 * bad[m].mean())}
        for t in thr_list:
            out[p][f"outage_pct_{t:g}dB"] = float(100 * (~(snr[m] >= t)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", nargs="*", default=None, help="NAME=path overrides (test runs only)")
    args = ap.parse_args()
    tests = dict(x.split("=", 1) for x in args.tests) if args.tests else TESTS
    lb, cm = LB.load(), CM.load()
    D, sig = CM.value(cm, "switch_latency_steps"), CM.value(cm, "measurement_error_db")
    cost, _ = LBL.cost_defaults()
    hstar = json.load(open("results/h4_h5/report.json"))["validation"]["Hstar"]
    pstar = json.load(open("results/h6/report.json"))["validation"]["PPTstar"]
    lit = json.load(open("results/literature/report.json"))["methods"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    plab = {ppt_label(p): p for p in ppt_grid()}
    lsets = {LBL.label(s): s for s in LBL.l1_settings() + LBL.l2_settings()}
    cache = {}
    t0 = time.time()
    rep = {"label": "absolute outage of the selected policies (secondary, descriptive)",
           "thresholds_db": list(THRESHOLDS), "tests": {}}
    rows_csv = []
    for name, path in tests.items():
        if not os.path.exists(path):
            continue
        d = LBL.LData(path, lb)
        res = {}
        res["ideal"] = outage_stats(d, d.G.argmax(1), lb, THRESHOLDS)
        res["genie"] = outage_stats(d, run(d.G, d.starts, "genie_full", {}, D, sig)[0], lb, THRESHOLDS)
        for fam, labels in (("Hstar", hstar), ("PPT", pstar)):
            per = {}
            for p in PROFILES:
                lab = labels.get(p)
                if lab is None:
                    continue
                if (fam, lab) not in cache:
                    if fam == "Hstar":
                        cache[(fam, lab)] = run(d.G, d.starts, *hlab[lab], D, sig)[0]
                    else:
                        cache[(fam, lab)] = simulate_ppt(d.G, d.starts, plab[lab], D, sig, np.random.default_rng(0))[0]
                per[p] = outage_stats(d, cache[(fam, lab)], lb, THRESHOLDS)[p]
            res[fam] = per
        for meth, key in (("L1", "Lei"), ("L2", "BM-Case2")):
            per = {}
            for p in PROFILES:
                lab = lit[meth]["selection"][p]["setting"]
                if lab is None:
                    continue
                ck = (key, lab)
                if ck not in cache:
                    s = lsets[lab]
                    cache[ck] = LBL.simulate(d, meth, s, LBL.load_model(s, {}), cost, np.random.default_rng(0))[0]
                per[p] = outage_stats(d, cache[ck], lb, THRESHOLDS)[p]
            res[key] = per
        cache.clear()
        rep["tests"][name] = res
        print(f"\n=== {name}  (outage % at -10 dB  |  excess over ideal, pts  |  bad-step %)   [{(time.time()-t0)/60:.1f} min]")
        for pol in ("ideal", "genie", "Hstar", "PPT", "Lei", "BM-Case2"):
            cells = []
            for p in PROFILES:
                v = res[pol].get(p)
                if v is None:
                    cells.append("not selected")
                    continue
                ex = v["outage_pct_-10dB"] - res["ideal"][p]["outage_pct_-10dB"]
                cells.append(f"{v['outage_pct_-10dB']:5.2f}% | {ex:+5.2f} | {v['bad_pct']:5.2f}%")
                rows_csv.append([name, pol, p, v["bad_pct"]] + [v[f"outage_pct_{t:g}dB"] for t in THRESHOLDS] + [ex])
            print(f"  {pol:<9} " + "   ".join(f"{c:<26}" for c in cells))
    os.makedirs("results/outage", exist_ok=True)
    with open("results/outage/report.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    with open("results/outage/outage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["placement", "policy", "profile", "bad_pct"] + [f"outage_pct_{t:g}dB" for t in THRESHOLDS]
                   + ["excess_outage_pts_-10dB"])
        w.writerows(rows_csv)
    print(f"\nSaved results/outage/report.json and outage.csv  [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
