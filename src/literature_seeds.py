"""
The two literature schemes with three training seeds (Section 6.4, Table 5).

Seed 0 reuses the models of literature_baselines.py; seeds 1 and 2 are trained here. Selection on
TX3 validation: per profile, the setting with the lowest mean measurement rate among those whose
mean misalignment over the three seeds is at most 1 %; the seed with the median validation rate
is reported, and all seeds are stored.

Run (project root):
  python -u src/literature_seeds.py train   # seeds 1 and 2 on TX3 training lanes
  python -u src/literature_seeds.py test    # selection on validation, then TX6, TX12, TX3 test
Output: results/literature_seeds/report.json
"""
import argparse
import itertools
import json
import os
import pickle
import time

import numpy as np
import torch

import link_budget as LB
import literature_baselines as LBL
from test_h4_h5 import PROFILES, hier_grid, run, summary

SEEDS = (0, 1, 2)
EPS = 1.0


def seed_dir(s):
    return os.path.join("models", "literature") if s == 0 else os.path.join("models", f"literature_s{s}")


def use_seed(s):
    LBL.MDIR = seed_dir(s)


def mode_train(args):
    assert "train" in os.path.basename(args.train), "training may only use TRAINING trajectories"
    d = LBL.LData(args.train, LB.load())
    t0 = time.time()
    for s in SEEDS:
        if s == 0:
            continue
        use_seed(s)
        os.makedirs(LBL.MDIR, exist_ok=True)
        for lmax, clf in itertools.product(LBL.LMAX, LBL.CLFS):
            p = LBL.model_path({"method": "L1", "lmax": lmax, "clf": clf})
            if os.path.exists(p):
                print(f"(cached) {p}")
                continue
            m, inf = LBL.lei_train(d, lmax, clf, seed=s)
            pickle.dump(m, open(p, "wb"))
            print(f"  seed {s} Lei {clf} Lmax={lmax}: {inf} [{(time.time()-t0)/60:.1f} min]", flush=True)
        for nb, P, W in itertools.product(LBL.BSIZE, LBL.PER, LBL.WIN):
            p = LBL.model_path({"method": "L2", "nb": nb, "P": P, "W": W})
            if os.path.exists(p):
                print(f"(cached) {p}")
                continue
            net, acc = LBL.bm2_train(d, nb, P, W, seed=s, epochs=args.epochs, log=lambda x: print(f"  seed {s}" + x, flush=True))
            torch.save(net.state_dict(), p)
            print(f"  saved {p} [{(time.time()-t0)/60:.1f} min]", flush=True)


def mode_test(args):
    lb = LB.load()
    cost, dt = LBL.cost_defaults()
    D, sig, n_sym, n_step = cost
    t0 = time.time()
    rng = np.random.default_rng(2026)
    h45 = json.load(open(args.h45_report))["validation"]["Hstar"]
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    val = LBL.LData(args.val, lb)
    tests = dict(x.split("=", 1) for x in args.tests) if args.tests else LBL.TESTS
    rep = {"label": "literature baselines, 3 training seeds, H7 selection rule (secondary; no thresholds)",
           "seeds": list(SEEDS), "methods": {}}
    caches = {s: {} for s in SEEDS}
    for meth, sets in (("L1", LBL.l1_settings()), ("L2", LBL.l2_settings())):
        vs = {}
        for i, st in enumerate(sets):
            for s in SEEDS:
                use_seed(s)
                if not os.path.exists(LBL.model_path(st)):
                    continue
                b, m = LBL.simulate(val, meth, st, LBL.load_model(st, caches[s]), cost, np.random.default_rng(0))
                vs[(LBL.label(st), s)] = summary(val, b, m, n_sym, n_step, dt)[0]
            if (i + 1) % 10 == 0:
                print(f"  {meth} validation {i+1}/{len(sets)} [{(time.time()-t0)/60:.1f} min]", flush=True)
        by_lab = {LBL.label(st): st for st in sets}
        sel = {}
        for p in PROFILES:
            cand, best_bad = [], None
            for lab in by_lab:
                rs = [vs[(lab, s)][p] for s in SEEDS if (lab, s) in vs and p in vs[(lab, s)]]
                if len(rs) < len(SEEDS):
                    continue
                mb, mr = float(np.mean([r["bad_pct"] for r in rs])), float(np.mean([r["meas_per_s"] for r in rs]))
                best_bad = mb if best_bad is None else min(best_bad, mb)
                if mb <= EPS:
                    cand.append((mr, lab))
            if not cand:
                sel[p] = {"setting": None, "lowest_mean_val_bad": best_bad}
                continue
            _, lab = min(cand)
            rates = sorted((vs[(lab, s)][p]["meas_per_s"], s) for s in SEEDS)
            sel[p] = {"setting": lab, "decisive_seed": rates[len(rates) // 2][1]}
        print(f"\n##### {meth} (3 seeds): selection " + json.dumps({p: (v['setting'], v.get('decisive_seed')) for p, v in sel.items()}))
        mrep = {"selection": sel, "tests": {}}
        for name, path in tests.items():
            if not os.path.exists(path):
                continue
            d = LBL.LData(path, lb)
            res, hc = {}, {}
            print(f"  === {name}")
            for pi, p in enumerate(PROFILES):
                if sel[p]["setting"] is None:
                    res[p] = {"selected": False, "lowest_mean_val_bad": sel[p]["lowest_mean_val_bad"]}
                    print(f"    {p:<13} no setting meets 1% on validation (mean over seeds; best {sel[p]['lowest_mean_val_bad']:.2f}%)")
                    continue
                st = by_lab[sel[p]["setting"]]
                if h45[p] not in hc:
                    hc[h45[p]] = run(d.G, d.starts, *hlab[h45[p]], D, sig)
                bh, mh = hc[h45[p]]
                sh = summary(d, bh, mh, 1, n_step, dt)[0][p]
                per = {}
                for s in SEEDS:
                    use_seed(s)
                    bp, mp = LBL.simulate(d, meth, st, LBL.load_model(st, caches[s]), cost, np.random.default_rng(0))
                    per[s] = (summary(d, bp, mp, 1, n_step, dt)[0][p], mp)
                s0 = sel[p]["decisive_seed"]
                sp, mp0 = per[s0]
                mm = (d.prof == pi) & d.covered
                ci = LBL.boot_saving(d, mm, mh, mp0, dt, rng)
                sav = 100 * (1 - sp["meas_per_s"] / sh["meas_per_s"])
                res[p] = {"selected": True, "setting": sel[p]["setting"], "decisive_seed": s0, "metrics": sp,
                          "Hstar_metrics": sh, "saving_vs_Hstar_pct": sav, "saving_ci95_pct": ci,
                          "all_seeds": {str(s): v[0] for s, v in per.items()}}
                print(f"    {p:<13} {sel[p]['setting']:<26} seed {s0}: bad {sp['bad_pct']:5.2f}% {sp['meas_per_s']:6.0f}/s "
                      f"({sp['meas_per_s']/sh['meas_per_s']:.1f}x H*) | seeds: "
                      + ", ".join(f"{v[0]['bad_pct']:.2f}%/{v[0]['meas_per_s']:.0f}" for v in per.values()), flush=True)
            mrep["tests"][name] = res
        rep["methods"][meth] = mrep
    use_seed(0)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"\nSaved {args.out}/report.json [{(time.time()-t0)/60:.1f} min]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "test"))
    ap.add_argument("--train", default=LBL.TRAIN)
    ap.add_argument("--val", default=LBL.VAL)
    ap.add_argument("--tests", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--h45-report", default="results/h4_h5/report.json")
    ap.add_argument("--out", default="results/literature_seeds")
    args = ap.parse_args()
    {"train": mode_train, "test": mode_test}[args.mode](args)


if __name__ == "__main__":
    main()
