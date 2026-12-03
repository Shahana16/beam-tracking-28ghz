"""
Planned ground-reflection analysis (Section 5.4; not evaluable, not used in the results).

For each attenuation of the ground-reflected paths (none, Ament roughness loss with sigma 0.34 mm
and 1.0 mm, constant 3, 6 and 10 dB, removal), the 64 beam gains and the class contributions are
recomputed along the vehicle trajectories exactly as in the trajectory generator, and the
direct-to-wall changes are compared with the original ones (matched within +/- 2 steps).
Ament loss: 17.37 (k sigma sin psi)^2 dB per ground path, psi = departure depression angle.
Check: without attenuation the stored gains and changes must be reproduced; this check failed at
TX12 by a single change at a 0.0003 dB tie, so the analysis is not used.

Run (project root, after attribute_paths.py and test_h1_h2.py):  python src/test_h3.py
Output: results/h3/report.json
"""
import argparse
import json
import os
import time

import numpy as np

import attribute_paths as AP
from generate_trajectories import RayMap
from geometry_check import load_mat
from test_h1_h2 import B, DEFAULT_SETS, boot_ratio, events

LAM_MM = 299792458 / 28e9 * 1e3
K_MM = 2 * np.pi / LAM_MM
VARIANTS = [("R0", ("const", 0.0)), ("ament_0.34mm", ("ament", 0.34)), ("ament_1.0mm_Rstar", ("ament", 1.0)),
            ("const_3dB", ("const", 3.0)), ("const_6dB", ("const", 6.0)), ("const_10dB", ("const", 10.0)),
            ("removed", ("inf", None))]
WINDOW = 2


def ground_factor(kind, val, cls, aod_el):
    ground = cls == 1
    f = np.ones(cls.shape)
    if kind == "const":
        f[ground] = 10 ** (-val / 20)
    elif kind == "ament":
        psi = np.radians(np.clip(aod_el - 90.0, 0, 90))
        loss_db = 17.372 * (K_MM * val * np.sin(psi)) ** 2
        f[ground] = 10 ** (-loss_db[ground] / 20)
    elif kind == "inf":
        f[ground] = 0.0
    return f


def lw_events(G, Cl, steps, prof, covered_mask_fn, u_los, los_panel):
    """LoS->wall, non-excluded events of vehicles. Returns boolean per step and best beam."""
    Gm = np.where(np.isnan(G), -np.inf, G)
    covered = np.isfinite(Gm).any(1)
    best = np.where(covered, Gm.argmax(1), -1)
    rows = np.arange(len(best))
    cb = Cl[rows, :, np.maximum(best, 0)]
    dom = np.where(covered, np.stack([cb[:, 0] + cb[:, 1], cb[:, 2], cb[:, 3]], 1).argmax(1), -1)
    ok, nl, ea, eb = events(best, covered, steps, u_los, los_panel, 2)
    prev = np.r_[-1, dom[:-1]]
    ev = ok & ~ea & ~eb & (prev == 0) & (dom == 1) & np.isin(prof, [1, 2])
    return ev, nl, best, Gm


def match(orig, cf, tid):
    """orig, cf: boolean per step. Returns retained (per original event) and created (per cf event)."""
    idx_o, idx_c = np.where(orig)[0], np.where(cf)[0]
    retained = np.zeros(len(idx_o), bool)
    for i, t in enumerate(idx_o):
        lo, hi = np.searchsorted(idx_c, [t - WINDOW, t + WINDOW + 1])
        retained[i] = np.any(tid[idx_c[lo:hi]] == tid[t])
    created = np.ones(len(idx_c), bool)
    for j, t in enumerate(idx_c):
        lo, hi = np.searchsorted(idx_o, [t - WINDOW, t + WINDOW + 1])
        created[j] = not np.any(tid[idx_o[lo:hi]] == tid[t])
    return idx_o, retained, idx_c, created


def run_set(name, traj_path, attr_dir, raw_dir, rng, data_override=None):
    tx = int(name.replace("TX", ""))
    scene = f"t{tx:03d}_tx000_r000"
    data = data_override or f"data/processed/o1_28_tx{tx}_rx0_beamgains_v1.npz"
    T = np.load(traj_path)
    A = np.load(os.path.join(attr_dir, os.path.splitext(os.path.basename(traj_path))[0] + "_pathattr_v1.npz"))
    veh = np.isin(T["profile_id"], [1, 2])                      # whole vehicle trajectories
    sel = np.where(veh)[0]
    tid, steps, prof = T["traj_id"][sel].astype(np.int64), T["step"][sel], T["profile_id"][sel]
    G_frozen = T["gain_db"][sel].astype(np.float64).reshape(len(sel), -1)
    u_los, los_panel = A["u_los"][sel], A["los_panel"][sel].astype(np.int64)
    print(f"\n=== {name}: {len(sel):,} vehicle steps")
    rm = RayMap(raw_dir, scene, data)
    cls, info = AP.classify(raw_dir, scene, rm)
    aod_el = np.nan_to_num(load_mat(os.path.join(raw_dir, f"aod_el_{scene}.mat")).astype(np.float64), nan=90.0)
    z_rx = float(np.median(rm.rx[:, 2]))
    xyz = np.c_[T["pos_xy"][sel].astype(np.float64), np.full(len(sel), z_rx)]
    amp0 = rm.amp.copy()
    out = {"vehicle_steps": int(len(sel)), "classifier": info["classifier"], "variants": {}}
    base = None
    ntraj = int(tid.max()) + 1
    for vname, (kind, val) in VARIANTS:
        t0 = time.time()
        rm.amp = amp0 * ground_factor(kind, val, cls, aod_el)
        G = np.empty((len(sel), 2, 32), np.float32)
        for s in range(0, len(sel), 50000):
            G[s:s + 50000] = rm.gains_at(xyz[s:s + 50000])
        G = G.reshape(len(sel), -1).astype(np.float64)
        Cl = AP.contributions(rm, cls, xyz)
        ev, nl, best, Gm = lw_events(G, Cl, steps, prof, None, u_los, los_panel)
        rec = {"events_LoS_to_wall": int(ev.sum()), "of_which_nonlocal": int((ev & nl).sum())}
        if vname == "R0":
            ref = np.where(np.isnan(G_frozen), -np.inf, G_frozen)
            m = np.isfinite(ref) & (ref > ref.max(1, keepdims=True) - 40)
            e = np.abs(Gm - ref)
            err = float(np.max(e[m]))
            p99 = float(np.percentile(e[m], 99))
            bb = ref.argmax(1)
            okb = np.isfinite(ref.max(1))
            err_best = float(np.max(e[np.arange(len(bb)), bb][okb]))
            ev_f, _, _, _ = lw_events(G_frozen, Cl, steps, prof, None, u_los, los_panel)
            same = bool(np.array_equal(ev, ev_f))
            rec.update({"check_max_abs_gain_err_db_within_40db": err, "check_p99_abs_err_db_within_40db": p99,
                        "check_max_abs_err_best_beam_db": err_best, "check_events_identical_to_frozen": same})
            # positions are stored as float32 (~0.06 mm), so all-beam exactness is not attainable;
            # the check requires identical events and a best-beam error below 0.02 dB (p99/max reported)
            rec["check_PASS"] = bool(same and err_best < 0.02)
            base = ev
            print(f"  R0 check: best-beam max err {err_best:.4f} dB, p99 {p99:.4f} dB (max {err:.3f}), "
                  f"events identical {same}"
                  f" -> {'PASS' if rec['check_PASS'] else 'FAIL'};  N(0) = {int(ev.sum())}")
        else:
            io, ret, ic, cre = match(base, ev, tid)
            rec["retained"] = int(ret.sum())
            rec["retained_pct_of_N0"] = float(100 * ret.mean()) if len(ret) else float("nan")
            rec["created"] = int(cre.sum())
            num = np.bincount(tid[io], weights=ret.astype(float), minlength=ntraj)
            den = np.bincount(tid[io], minlength=ntraj).astype(float)
            est, ci = boot_ratio(num, den, rng)
            rec["retained_pct_ci95"] = [100 * c for c in ci]
            rec["_per_traj_retained"] = num.tolist()
            rec["_per_traj_N0"] = den.tolist()
            print(f"  {vname:<20} retained {rec['retained']:>5} ({rec['retained_pct_of_N0']:5.1f}% of N(0), "
                  f"CI [{ci[0]*100:.1f}, {ci[1]*100:.1f}]), created {rec['created']:>5}   [{(time.time()-t0)/60:.1f} min]")
        out["variants"][vname] = rec
    rm.amp = amp0
    # clauses
    N0 = out["variants"]["R0"]["events_LoS_to_wall"]
    r_inf = out["variants"]["removed"]["retained"]
    r_star = out["variants"]["ament_1.0mm_Rstar"]["retained"]
    c1 = (N0 - r_inf) / N0 if N0 else float("nan")
    c2_lhs, c2_rhs = r_star - r_inf, 0.5 * (N0 - r_inf)
    # bootstrap for clause 1 (eliminated fraction)
    vr = out["variants"]["removed"]
    num = np.array(vr["_per_traj_N0"]) - np.array(vr["_per_traj_retained"])
    est1, ci1 = boot_ratio(num, np.array(vr["_per_traj_N0"]), rng)
    out["H3"] = {"N0": N0, "Ret_inf": r_inf, "Ret_Rstar": r_star,
                 "clause1_eliminated_share": c1, "clause1_ci95": ci1, "clause1_holds": bool(c1 >= 0.5),
                 "clause2_lhs": c2_lhs, "clause2_rhs": c2_rhs, "clause2_holds": bool(c2_lhs >= c2_rhs),
                 "R0_check_PASS": out["variants"]["R0"]["check_PASS"]}
    print(f"  H3 clause 1: eliminated by removal {100*c1:.1f}% CI [{100*ci1[0]:.1f}, {100*ci1[1]:.1f}] "
          f"-> {'holds' if c1 >= 0.5 else 'FAILS'}")
    print(f"  H3 clause 2: Ret(R*) - Ret(inf) = {c2_lhs} vs 0.5 (N0 - Ret(inf)) = {c2_rhs:.1f} "
          f"-> {'holds' if c2_lhs >= c2_rhs else 'FAILS'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None, help="NAME=trajectory.npz (NAME = TX<number>)")
    ap.add_argument("--attr-dir", default="data/processed/analysis")
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--out", default="results/h3")
    ap.add_argument("--data", default=None, help="test runs only: beam-gain dataset override")
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.sets) if args.sets else DEFAULT_SETS
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(2026)
    report = {"preregistration": "the project log 13.4, 13.11 H3 + amendments 2026-10-04", "window_steps": WINDOW,
              "bootstrap_resamples": B, "sets": {}}
    ok = True
    for name, tp in sets.items():
        r = run_set(name, tp, args.attr_dir, args.raw_dir, rng, args.data)
        report["sets"][name] = r
        h = r["H3"]
        ok &= h["clause1_holds"] and h["clause2_holds"] and h["R0_check_PASS"]
    checks = all(r["H3"]["R0_check_PASS"] for r in report["sets"].values())
    if not checks:
        report["verdict_primary"] = "INVALID: R0 reproduction check failed - no H3 conclusion may be drawn"
    else:
        report["verdict_primary"] = "H3 holds at every placement" if ok else "H3 FAILS at >= 1 placement (see clauses)"
    print(f"\nVERDICT (pre-registered): {report['verdict_primary']}")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json")


if __name__ == "__main__":
    main()
