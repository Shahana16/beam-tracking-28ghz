"""
Diagnostics for the planned ground-reflection analysis (test_h3.py; Section 5.4).

A. Reproduction check: which direct-to-wall changes differ between the stored gains and the gains
   recomputed without attenuation, and how close the deciding quantities (best-beam margin,
   class margin) were at those steps. A difference is a near-tie if a margin is below 0.05 dB.
B. Changes created when the ground reflection is removed: distance in steps to the nearest
   original change in the same trajectory.

Run (project root):  python src/diag_h3.py
Output: results/h3_diag/report.json
"""
import argparse
import json
import os

import numpy as np

import attribute_paths as AP
from generate_trajectories import RayMap
from geometry_check import load_mat
from test_h1_h2 import DEFAULT_SETS, events
from test_h3 import ground_factor

TIE_DB = 0.05


def compute(rm, cls, aod_el, amp0, kind, val, xyz):
    rm.amp = amp0 * ground_factor(kind, val, cls, aod_el)
    G = np.empty((len(xyz), 2, 32), np.float32)
    for s in range(0, len(xyz), 50000):
        G[s:s + 50000] = rm.gains_at(xyz[s:s + 50000])
    Cl = AP.contributions(rm, cls, xyz)
    rm.amp = amp0
    return G.reshape(len(xyz), -1).astype(np.float64), Cl


def state(G, Cl, steps, prof, u_los, los_panel):
    Gm = np.where(np.isnan(G), -np.inf, G)
    covered = np.isfinite(Gm).any(1)
    best = np.where(covered, Gm.argmax(1), -1)
    srt = np.sort(Gm, 1)
    margin = srt[:, -1] - srt[:, -2]
    rows = np.arange(len(best))
    cb = Cl[rows, :, np.maximum(best, 0)]
    grp = np.stack([cb[:, 0] + cb[:, 1], cb[:, 2], cb[:, 3]], 1)
    dom = np.where(covered, grp.argmax(1), -1)
    with np.errstate(divide="ignore"):
        dmargin = np.abs(10 * np.log10(np.maximum(grp[:, 0], 1e-300)) - 10 * np.log10(np.maximum(grp[:, 1], 1e-300)))
    ok, nl, ea, eb = events(best, covered, steps, u_los, los_panel, 2)
    prev = np.r_[-1, dom[:-1]]
    ev = ok & ~ea & ~eb & (prev == 0) & (dom == 1) & np.isin(prof, [1, 2])
    return ev, best, margin, dmargin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr-dir", default="data/processed/analysis")
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--out", default="results/h3_diag")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--data", default=None)
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.sets) if args.sets else DEFAULT_SETS
    os.makedirs(args.out, exist_ok=True)
    rep = {"label": "EXPLORATORY - post hoc, not pre-registered; changes no verdict", "tie_threshold_db": TIE_DB,
           "sets": {}}
    for name, tp in sets.items():
        tx = int(name.replace("TX", ""))
        scene = f"t{tx:03d}_tx000_r000"
        T = np.load(tp)
        A = np.load(os.path.join(args.attr_dir, os.path.splitext(os.path.basename(tp))[0] + "_pathattr_v1.npz"))
        sel = np.where(np.isin(T["profile_id"], [1, 2]))[0]
        tid, steps, prof = T["traj_id"][sel].astype(np.int64), T["step"][sel], T["profile_id"][sel]
        u_los, lp = A["u_los"][sel], A["los_panel"][sel].astype(np.int64)
        rm = RayMap(args.raw_dir, scene, args.data or f"data/processed/o1_28_tx{tx}_rx0_beamgains_v1.npz")
        cls, _ = AP.classify(args.raw_dir, scene, rm)
        aod_el = np.nan_to_num(load_mat(os.path.join(args.raw_dir, f"aod_el_{scene}.mat")).astype(np.float64), nan=90.0)
        xyz = np.c_[T["pos_xy"][sel].astype(np.float64), np.full(len(sel), float(np.median(rm.rx[:, 2])))]
        amp0 = rm.amp.copy()
        print(f"\n=== {name}")
        G0, C0 = compute(rm, cls, aod_el, amp0, "const", 0.0, xyz)
        Gf = T["gain_db"][sel].astype(np.float64).reshape(len(sel), -1)
        ev_r, best_r, mar_r, dm_r = state(G0, C0, steps, prof, u_los, lp)
        ev_f, best_f, mar_f, dm_f = state(Gf, C0, steps, prof, u_los, lp)
        diff = np.where(ev_r != ev_f)[0]
        rows = []
        for t in diff:
            tt = [t - 1, t]
            near = bool(min(mar_f[tt].min(), mar_r[tt].min(), dm_f[tt].min(), dm_r[tt].min()) < TIE_DB)
            rows.append({"step_index": int(t), "traj": int(tid[t]), "in_frozen": bool(ev_f[t]), "in_recomputed": bool(ev_r[t]),
                         "best_beam_frozen_tm1_t": [int(best_f[t - 1]), int(best_f[t])],
                         "best_beam_recomp_tm1_t": [int(best_r[t - 1]), int(best_r[t])],
                         "best_margin_db_frozen": mar_f[tt].round(4).tolist(), "best_margin_db_recomp": mar_r[tt].round(4).tolist(),
                         "class_margin_db": dm_r[tt].round(4).tolist(), "near_tie": near})
        nt = sum(r["near_tie"] for r in rows)
        print(f"  A. differing events: {len(rows)} (frozen {int(ev_f.sum())}, recomputed {int(ev_r.sum())}); "
              f"near-ties (< {TIE_DB} dB): {nt}/{len(rows)}")
        for r in rows[:10]:
            print(f"     step {r['step_index']}: frozen {r['in_frozen']}, recomputed {r['in_recomputed']}, "
                  f"best margins frozen {r['best_margin_db_frozen']} recomputed {r['best_margin_db_recomp']}, "
                  f"class margin {r['class_margin_db']}, near-tie {r['near_tie']}")
        # B. displacement of created events (ground removed)
        Gx, Cx = compute(rm, cls, aod_el, amp0, "inf", None, xyz)
        ev_x, _, _, _ = state(Gx, Cx, steps, prof, u_los, lp)
        io, ix = np.where(ev_r)[0], np.where(ev_x)[0]
        dist = []
        for t in ix:
            same = io[tid[io] == tid[t]]
            dist.append(int(np.min(np.abs(same - t))) if len(same) else -1)
        dist = np.array(dist)
        created = (dist > 2) | (dist == -1)
        bins = {"3-5": ((dist >= 3) & (dist <= 5)).sum(), "6-10": ((dist >= 6) & (dist <= 10)).sum(),
                "11-20": ((dist >= 11) & (dist <= 20)).sum(), "21-100": ((dist >= 21) & (dist <= 100)).sum(),
                ">100": (dist > 100).sum(), "no_original_in_trajectory": (dist == -1).sum()}
        bins = {k: int(v) for k, v in bins.items()}
        print(f"  B. ground removed: {len(ix)} LoS->wall events, {int(created.sum())} created (> 2 steps from any original)")
        print(f"     distance of created events to nearest original (steps): {bins}")
        rep["sets"][name] = {"A_differing_events": rows, "A_near_ties": nt, "A_frozen_events": int(ev_f.sum()),
                             "A_recomputed_events": int(ev_r.sum()), "B_removed_events": int(len(ix)),
                             "B_created": int(created.sum()), "B_created_distance_bins": bins}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"\nSaved {args.out}/report.json  (EXPLORATORY)")


if __name__ == "__main__":
    main()
