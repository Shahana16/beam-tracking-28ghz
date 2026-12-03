"""
Path-pair tracking against the tuned hierarchical sweep (Section 6.3, Table 4).

1. Selection on TX3 validation data (default cost): H* and PPT, each the setting with the lowest
   validation measurement rate with at most 1 % misaligned steps, per mobility profile.
2. Test on TX6 and TX12 (and the TX3 test lanes), per profile: PPT misalignment <= 1 %, at least
   20 % fewer beams per second than H*, and a 95 % paired-bootstrap interval (10,000 resamples
   over trajectories) of the rate difference that excludes zero. Also reported: spectral
   efficiency at one and four symbols per beam and switches per second.
The script refuses to run if src/ppt.py has uncommitted changes, and records its checksum.

Run (project root):  python src/test_h6.py
Output: results/h6/report.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from ppt import grid as ppt_grid, label as ppt_label, simulate_ppt
from test_h4_h5 import B, PROFILES, Data, hier_grid, run, select, summary

TRAJ = "data/processed/trajectories"
VAL = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_val.npz"
TESTS = {"TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz",
         "TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz"}
DECISIVE = ("TX6", "TX12")
EPS = 1.0
SAVE = 20.0


def freeze_info(allow_dirty):
    here = os.path.dirname(os.path.abspath(__file__))
    ppt_path = os.path.join(here, "ppt.py")
    sha = hashlib.sha256(open(ppt_path, "rb").read()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", ppt_path], cwd=here) != 0
        tracked = subprocess.call(["git", "ls-files", "--error-unmatch", ppt_path], cwd=here,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except Exception:
        commit, dirty, tracked = None, True, False
    if (dirty or not tracked) and not allow_dirty:
        raise SystemExit("src/ppt.py is not committed (or has uncommitted changes). Commit the frozen "
                         "method first: the H6 run must be traceable to a commit.")
    return {"ppt_sha256": sha, "git_commit": commit, "ppt_dirty_or_untracked": bool(dirty or not tracked)}


def run_ppt(d, prm, D, sig):
    return simulate_ppt(d.G, d.starts, prm, D, sig, np.random.default_rng(0))


def boot_rate_diff(d, m, ms_h, ms_p, dt, rng):
    """95% CI of (rate_H - rate_P) in beams/s and of the relative saving (%), paired by trajectory."""
    nh = d.per_traj(ms_h.astype(float), m)
    npp = d.per_traj(ms_p.astype(float), m)
    st = d.per_traj(np.ones(len(m)), m) * dt
    keep = st > 0
    nh, npp, st = nh[keep], npp[keep], st[keep]
    idx = rng.integers(0, len(st), (B, len(st)))
    sh, sp, ss = nh[idx].sum(1), npp[idx].sum(1), st[idx].sum(1)
    diff = (sh - sp) / ss
    rel = 100 * (1 - sp / np.maximum(sh, 1e-12))
    return np.percentile(diff, [2.5, 97.5]).tolist(), np.percentile(rel, [2.5, 97.5]).tolist()


def switches_per_s(d, beam, m, dt):
    sw = np.r_[False, beam[1:] != beam[:-1]] & np.r_[False, d.tid[1:] == d.tid[:-1]]
    return float(sw[m].sum() / (m.sum() * dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--out", default="results/h6")
    ap.add_argument("--allow-dirty", action="store_true", help="test runs only")
    ap.add_argument("--tests", nargs="*", default=None, help="NAME=path overrides (test runs only)")
    args = ap.parse_args()
    fr = freeze_info(args.allow_dirty)
    tests = dict(s.split("=", 1) for s in args.tests) if args.tests else TESTS
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    lb, cm = LB.load(), CM.load()
    dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
    D, n_sym, sig = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
    rng = np.random.default_rng(2026)
    rep = {"preregistration": "the project log H6 + amendments 2026-10-05/16/18", "freeze": fr,
           "eps_pct": EPS, "required_saving_pct": SAVE, "default_cost": {"D": D, "n_sym": n_sym, "sigma": sig}}
    print(f"Frozen method: ppt.py sha256 {fr['ppt_sha256'][:12]}, commit {fr['git_commit']}")

    # ---------- selection on validation
    val = Data(args.val, lb)
    H = hier_grid()
    hv = {l: summary(val, *run(val.G, val.starts, k, p, D, sig), n_sym, n_step, dt)[0] for l, k, p in H}
    hstar = select(hv, EPS)
    print(f"H*(1%) on validation: { {p: hstar[p] for p in PROFILES} }  [{(time.time()-t0)/60:.1f} min]")
    PG = ppt_grid()
    pv, plab = {}, {}
    for i, prm in enumerate(PG):
        lab = ppt_label(prm)
        plab[lab] = prm
        pv[lab] = summary(val, *run_ppt(val, prm, D, sig), n_sym, n_step, dt)[0]
        if (i + 1) % 80 == 0:
            print(f"  PPT validation {i+1}/{len(PG)} [{(time.time()-t0)/60:.1f} min]", flush=True)
    pstar = select(pv, EPS)
    print(f"PPT*(1%) on validation: { {p: pstar[p] for p in PROFILES} }")
    rep["validation"] = {
        "Hstar": {p: hstar[p] for p in PROFILES}, "PPTstar": {p: pstar[p] for p in PROFILES},
        "Hstar_val": {p: hv[hstar[p]][p] for p in PROFILES if hstar[p]},
        "PPTstar_val": {p: pv[pstar[p]][p] for p in PROFILES if pstar[p]},
        "ppt_grid_size": len(PG)}
    hlab = {l: (k, p) for l, k, p in H}

    # ---------- test
    verdict = True
    rep["tests"] = {}
    for name, path in tests.items():
        if not os.path.exists(path):
            print(f"(skip {name}: {path} missing)")
            if name in DECISIVE:
                verdict = False
            continue
        d = Data(path, lb)
        res = {}
        print(f"\n=== {name} ({'decisive' if name in DECISIVE else 'reported only'})")
        cache = {}
        for pi, p in enumerate(PROFILES):
            if hstar[p] is None or pstar[p] is None:
                print(f"  {p}: no validation setting meets 1% (H* {hstar[p]}, PPT* {pstar[p]}) -> not evaluable")
                res[p] = {"evaluable": False}
                if name in DECISIVE:
                    verdict = False
                continue
            if hstar[p] not in cache:
                cache[hstar[p]] = run(d.G, d.starts, *hlab[hstar[p]], D, sig)
            if pstar[p] not in cache:
                cache[pstar[p]] = run_ppt(d, plab[pstar[p]], D, sig)
            bh, mh = cache[hstar[p]]
            bp, mp = cache[pstar[p]]
            m = (d.prof == pi) & d.covered
            sh1, sp1 = summary(d, bh, mh, 1, n_step, dt)[0][p], summary(d, bp, mp, 1, n_step, dt)[0][p]
            se4h, se4p = summary(d, bh, mh, 4, n_step, dt)[0][p]["se_pct_ideal"], summary(d, bp, mp, 4, n_step, dt)[0][p]["se_pct_ideal"]
            saving = 100 * (1 - sp1["meas_per_s"] / sh1["meas_per_s"])
            ci_diff, ci_rel = boot_rate_diff(d, m, mh, mp, dt, rng)
            c1 = sp1["bad_pct"] <= EPS
            c2 = saving >= SAVE
            c3 = ci_diff[0] > 0
            ok = c1 and c2 and c3
            if name in DECISIVE:
                verdict &= ok
            res[p] = {"evaluable": True, "Hstar": hstar[p], "PPTstar": pstar[p],
                      "Hstar_metrics": {**sh1, "se_pct_ideal_4sym": se4h, "switches_per_s": switches_per_s(d, bh, m, dt)},
                      "PPT_metrics": {**sp1, "se_pct_ideal_4sym": se4p, "switches_per_s": switches_per_s(d, bp, m, dt)},
                      "saving_pct": saving, "saving_ci95_pct": ci_rel, "rate_diff_ci95_per_s": ci_diff,
                      "c1_meets_eps": c1, "c2_saving_ge_20": c2, "c3_ci_excludes_zero": c3, "pass": ok,
                      "Hstar_meets_eps": sh1["bad_pct"] <= EPS}
            print(f"  {p:<13} H*: {sh1['meas_per_s']:6.0f}/s bad {sh1['bad_pct']:.2f}% | PPT*: {sp1['meas_per_s']:6.0f}/s "
                  f"bad {sp1['bad_pct']:.2f}% | saving {saving:5.1f}% CI [{ci_rel[0]:.1f}, {ci_rel[1]:.1f}]")
            print(f"  {'':13} (1) eps {'ok' if c1 else 'FAIL'}  (2) >=20% {'ok' if c2 else 'FAIL'}  "
                  f"(3) CI>0 {'ok' if c3 else 'FAIL'}  -> {'PASS' if ok else 'FAIL'}   "
                  f"[SE 1sym {sh1['se_pct_ideal']:.2f}/{sp1['se_pct_ideal']:.2f}%, 4sym {se4h:.2f}/{se4p:.2f}%]")
        rep["tests"][name] = res
        print(f"  [{(time.time()-t0)/60:.1f} min]")
    rep["verdict_primary"] = ("H6 holds (all six profile x placement pairs at TX6, TX12 pass)" if verdict
                              else "H6 FAILS (see per-pair results)")
    print(f"\nVERDICT (pre-registered): {rep['verdict_primary']}")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json  [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
