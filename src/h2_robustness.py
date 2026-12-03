"""
Robustness of the direct-wall share to the analysis definitions (Section 5.4, Fig. 3).

The share of direct-wall switches among non-local changes of vehicles is recomputed with one
definition changed at a time, plus one variant that combines all strict choices:
  non-local threshold |d index|          2 (primary), 3, 4
  class margin between the two classes   0 (primary), 1, 3 dB; ambiguous changes either dropped
                                         ("clear only") or counted as not direct-wall ("lower bound")
  abrupt changes only                    new best beam ahead by >= 0, 0.5, 1, 3 dB
  persistent changes only                1 (primary), 3, 5 steps
  exclusion rules                        on (primary), off
Reported per variant and placement: share with 95 % bootstrap interval over trajectories (10,000
resamples) and the number of changes. Check: the primary variant reproduces results/h1_h2.

Run (project root):  python src/h2_robustness.py
Output: results/h2_robustness/report.json
"""
import argparse
import json
import os

import numpy as np

from test_h1_h2 import ATTR, B, DEFAULT_SETS, N, boot_ratio, events, per_traj_sums

PRIMARY = {"thr": 2, "m": 0.0, "mode": "clear", "g": 0.0, "k": 1, "excl": True}


def variants():
    v = [("primary", {})]
    v += [(f"A_dIndex>={t}", {"thr": t}) for t in (3, 4)]
    v += [(f"B_margin{m:g}dB_{mode}", {"m": m, "mode": mode}) for m in (1.0, 3.0) for mode in ("clear", "conservative")]
    v += [(f"C_gap>={g:g}dB", {"g": g}) for g in (0.5, 1.0, 3.0)]
    v += [(f"D_persist{k}", {"k": k}) for k in (3, 5)]
    v += [("E_no_exclusions", {"excl": False})]
    v += [("X_combined_conservative", {"thr": 3, "m": 3.0, "mode": "conservative", "g": 1.0, "k": 3})]
    return [(n, {**PRIMARY, **o}) for n, o in v]


def group_db(contrib_db, best):
    """Class-group levels (LoS group, wall, other) in dB at each step's best beam -> [S,3]."""
    rows = np.arange(len(best))
    c = contrib_db[rows, :, np.maximum(best, 0)].astype(np.float64)          # [S,4]
    lin = np.where(np.isfinite(c), 10 ** (c / 10), 0.0)
    grp = np.stack([lin[:, 0] + lin[:, 1], lin[:, 2], lin[:, 3]], 1)
    with np.errstate(divide="ignore"):
        return 10 * np.log10(grp)


def dominance_margin(gdb):
    s = np.sort(np.where(np.isfinite(gdb), gdb, -np.inf), 1)
    with np.errstate(invalid="ignore"):
        m = s[:, -1] - s[:, -2]
    return np.where(np.isfinite(s[:, -1]), np.nan_to_num(m, nan=np.inf, posinf=np.inf), -np.inf)


def persistent(best, tid, k):
    """True at t if best[t+j] stays on best[t]'s panel within +/-1 index for j = 1..k-1 (same trajectory)."""
    S = len(best)
    ok = np.ones(S, bool)
    p0, b0 = best // N, best % N
    for j in range(1, k):
        nxt = np.r_[best[j:], np.full(j, -1)]
        same = np.r_[tid[j:], np.full(j, -1)] == tid
        ok &= same & (nxt >= 0) & (nxt // N == p0) & (np.abs(nxt % N - b0) <= 1)
    return ok


def analyse(traj_path, attr_path, rng, n_boot=B):
    T = np.load(traj_path)
    A = np.load(attr_path)
    assert np.array_equal(T["traj_id"], A["traj_id"]) and np.array_equal(T["step"], A["step"]), "misaligned files"
    S = len(T["traj_id"])
    G = T["gain_db"].astype(np.float64).reshape(S, -1)
    G = np.where(np.isnan(G), -np.inf, G)
    covered, best = A["covered"], A["best_beam64"].astype(np.int64)
    dom = A["dominant_class"].astype(np.int64)
    step, prof = T["step"], T["profile_id"]
    tid = T["traj_id"].astype(np.int64)
    ntraj = int(tid.max()) + 1
    u_los, los_panel = A["u_los"], A["los_panel"].astype(np.int64)

    marg = dominance_margin(group_db(A["contrib_db"], best))
    prev = np.r_[-1, best[:-1]]
    rows = np.arange(S)
    with np.errstate(invalid="ignore"):
        gap = G[rows, np.maximum(best, 0)] - G[rows, np.maximum(prev, 0)]
    gap = np.where(np.isnan(gap), np.inf, gap)                                # -inf - -inf etc.
    prev_dom, prev_marg = np.r_[-1, dom[:-1]], np.r_[-np.inf, marg[:-1]]
    lw = ((prev_dom == 0) & (dom == 1)) | ((prev_dom == 1) & (dom == 0))
    pers = {k: persistent(best, tid, k) for k in (1, 3, 5)}
    ev = {t: events(best, covered, step, u_los, los_panel, t) for t in (2, 3, 4)}
    veh = np.isin(prof, [1, 2])
    ones = np.ones(S)

    out = {}
    for name, v in variants():
        ok, nl, ea, eb = ev[v["thr"]]
        keep = ok & (~ea & ~eb if v["excl"] else True) & (gap >= v["g"]) & pers[v["k"]]
        clear = np.minimum(marg, prev_marg) >= v["m"]
        res = {"settings": v}
        for grp, m_prof in (("vehicles", veh), ("slow_vehicle", prof == 1), ("fast_vehicle", prof == 2)):
            kp = keep & m_prof
            base = kp & nl
            if v["mode"] == "clear":
                base = base & clear
                num = lw
            else:
                num = lw & clear
            r = {"nonlocal_events": int(base.sum()),
                 "ambiguous_events": int((kp & nl & ~clear).sum()),
                 "nonlocal_share_of_kept_switches_pct": float(100 * (kp & nl).sum() / max(kp.sum(), 1))}
            if grp == "vehicles":
                est, ci = boot_ratio(per_traj_sums(num.astype(float), base, tid, ntraj),
                                     per_traj_sums(ones, base, tid, ntraj), rng, n_boot)
                r.update(loswall_share_pct=100 * est, ci95_pct=[100 * c for c in ci])
            else:
                r["loswall_share_pct"] = float(100 * (num & base).sum() / max(base.sum(), 1))
            res[grp] = r
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None, help="NAME=trajectory.npz (default TX3, TX6, TX12 tests)")
    ap.add_argument("--attr-dir", default=ATTR)
    ap.add_argument("--h1h2-report", default="results/h1_h2/report.json")
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--out", default="results/h2_robustness")
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.sets) if args.sets else DEFAULT_SETS
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(2026)
    ref = json.load(open(args.h1h2_report)) if os.path.exists(args.h1h2_report) else None
    rep = {"label": "EXPLORATORY - post hoc robustness of H2; changes no verdict",
           "decision_rule": "robust if lower 95% bound of vehicles' LoS<->wall share >= 50% in every variant at every placement",
           "bootstrap_resamples": args.boot, "sets": {}}
    robust, repro = True, True
    for name, tp in sets.items():
        apth = os.path.join(args.attr_dir, os.path.splitext(os.path.basename(tp))[0] + "_pathattr_v1.npz")
        print(f"\n=== {name}", flush=True)
        r = analyse(tp, apth, rng, args.boot)
        rep["sets"][name] = r
        if ref and name in ref.get("sets", {}):
            want = ref["sets"][name]["H2_primary_dIndex>=2"]["vehicles"]
            got = r["primary"]["vehicles"]
            same = (abs(want["loswall_share_of_nonlocal_pct"] - got["loswall_share_pct"]) < 1e-6
                    and want["nonlocal_kept_events"] == got["nonlocal_events"])
            repro &= same
            print(f"  primary reproduces results/h1_h2: {'yes' if same else 'NO - investigate before using this report'}")
        print(f"  {'variant':<32} {'veh. LoS<->wall %':>17} {'95% CI':>16} {'n':>6} {'ambig':>6} "
              f"{'non-local %':>11} {'slow %':>7} {'fast %':>7}")
        for vn, x in r.items():
            vv = x["vehicles"]
            lo = vv["ci95_pct"][0]
            robust &= bool(np.isfinite(lo) and lo >= 50)
            print(f"  {vn:<32} {vv['loswall_share_pct']:17.1f} [{vv['ci95_pct'][0]:5.1f}, {vv['ci95_pct'][1]:5.1f}] "
                  f"{vv['nonlocal_events']:6d} {vv['ambiguous_events']:6d} {vv['nonlocal_share_of_kept_switches_pct']:11.1f} "
                  f"{x['slow_vehicle']['loswall_share_pct']:7.1f} {x['fast_vehicle']['loswall_share_pct']:7.1f}")
    rep["primary_reproduces_h1h2"] = repro if ref else None
    rep["verdict"] = "ROBUST" if robust else "NOT ROBUST in at least one variant (see table)"
    print(f"\nRobustness (exploratory, rule fixed in advance): {rep['verdict']}")
    if ref and not repro:
        print("WARNING: primary variant does not reproduce the H2 report - do not use these results.")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json")


if __name__ == "__main__":
    main()
