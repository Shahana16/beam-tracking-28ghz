"""
Why is the direct-wall attribution ambiguous for many changes at TX12? (Section 5.4)

Tested explanation: at TX12 the direct path and the wall reflections leave the base station in
nearly the same direction and fall into the same or neighbouring beams. From the path-attribution
files, at both steps of every non-local vehicle change (and, for context, at all vehicle steps):
the peak beam of the direct-path group, the peak beam of the wall reflection, their separation
(same, adjacent, two or more beams apart, other panel), their distance in u, and the wall level in
the direct-path beam. Changes are split into clear and ambiguous with a 1 dB class margin.

Run (project root):  python -u src/diag_h2_separability.py
Output: results/diag_h2_separability/report.json
"""
import argparse
import json
import os

import numpy as np

from h2_robustness import dominance_margin, group_db
from test_h1_h2 import ATTR, DEFAULT_SETS, N, events

U_DFT = -1 + 2 * np.arange(N) / N          # DFT codebook of the dataset (generate_trajectories.U_DFT)
MARGIN = 1.0


def peaks(contrib_db, rows):
    c = contrib_db[rows].astype(np.float64)                         # [n,4,64]
    lin = np.where(np.isfinite(c), 10 ** (c / 10), 0.0)
    los, wall = lin[:, 0] + lin[:, 1], lin[:, 2]
    has_l, has_w = los.max(1) > 0, wall.max(1) > 0
    bl, bw = los.argmax(1), wall.argmax(1)
    r = np.arange(len(rows))
    with np.errstate(divide="ignore"):
        leak = 10 * np.log10(wall[r, bl]) - 10 * np.log10(los[r, bl])
    return bl, bw, has_l, has_w, leak


def describe(contrib_db, rows):
    if len(rows) == 0:
        return {"steps": 0}
    bl, bw, hl, hw, leak = peaks(contrib_db, rows)
    both = hl & hw
    pl, pw = bl // N, bw // N
    d = np.abs(bl % N - bw % N)
    same_panel = both & (pl == pw)
    du = np.abs(U_DFT[bl % N] - U_DFT[bw % N])
    nb = max(both.sum(), 1)
    lk = leak[both & np.isfinite(leak)]
    return {"steps": int(len(rows)),
            "no_wall_path_pct": float(100 * (hl & ~hw).mean()),
            "no_los_path_pct": float(100 * (~hl).mean()),
            "steps_with_both_paths": int(both.sum()),
            "same_beam_pct": float(100 * (same_panel & (d == 0)).sum() / nb),
            "adjacent_beam_pct": float(100 * (same_panel & (d == 1)).sum() / nb),
            "same_or_adjacent_pct": float(100 * (same_panel & (d <= 1)).sum() / nb),
            "two_plus_beams_same_panel_pct": float(100 * (same_panel & (d >= 2)).sum() / nb),
            "other_panel_pct": float(100 * (both & (pl != pw)).sum() / nb),
            "median_du_same_panel": float(np.median(du[same_panel])) if same_panel.any() else None,
            "leakage_db_p25_p50_p75": np.percentile(lk, [25, 50, 75]).round(2).tolist() if len(lk) else None}


def analyse(traj_path, attr_path):
    T = np.load(traj_path)
    A = np.load(attr_path)
    assert np.array_equal(T["traj_id"], A["traj_id"]) and np.array_equal(T["step"], A["step"]), "misaligned files"
    covered, best = A["covered"], A["best_beam64"].astype(np.int64)
    dom, prof, step = A["dominant_class"].astype(np.int64), T["profile_id"], T["step"]
    C = A["contrib_db"]
    ok, nl, ea, eb = events(best, covered, step, A["u_los"], A["los_panel"].astype(np.int64), 2)
    veh = np.isin(prof, [1, 2])
    ev = np.where(ok & nl & ~ea & ~eb & veh)[0]
    marg = dominance_margin(group_db(C, best))
    clear = np.minimum(marg[ev], marg[ev - 1]) >= MARGIN
    prev_dom = dom[ev - 1]
    lw = ((prev_dom == 0) & (dom[ev] == 1)) | ((prev_dom == 1) & (dom[ev] == 0))
    out = {"events": int(len(ev)), "ambiguous_events_1dB": int((~clear).sum())}
    for name, e in (("all_events", ev), ("clear_events", ev[clear]), ("ambiguous_events", ev[~clear]),
                    ("clear_loswall_events", ev[clear & lw])):
        out[name] = describe(C, np.unique(np.r_[e - 1, e]))
    allveh = np.where(covered & veh)[0]
    rng = np.random.default_rng(0)
    if len(allveh) > 200_000:
        allveh = np.sort(rng.choice(allveh, 200_000, replace=False))
    out["context_all_covered_vehicle_steps"] = describe(C, allveh)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None, help="NAME=trajectory.npz (default TX3, TX6, TX12 tests)")
    ap.add_argument("--attr-dir", default=ATTR)
    ap.add_argument("--out", default="results/diag_h2_separability")
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.sets) if args.sets else DEFAULT_SETS
    os.makedirs(args.out, exist_ok=True)
    rep = {"label": "EXPLORATORY diagnostic - post hoc; changes no verdict", "margin_db": MARGIN, "sets": {}}
    cols = ("steps", "same_beam_pct", "adjacent_beam_pct", "two_plus_beams_same_panel_pct", "other_panel_pct",
            "no_wall_path_pct", "median_du_same_panel", "leakage_db_p25_p50_p75")
    print("Peaks of LoS-group vs wall contribution, at both steps of non-local vehicle switch events")
    for name, tp in sets.items():
        apth = os.path.join(args.attr_dir, os.path.splitext(os.path.basename(tp))[0] + "_pathattr_v1.npz")
        r = analyse(tp, apth)
        rep["sets"][name] = r
        print(f"\n=== {name}: {r['events']} events, {r['ambiguous_events_1dB']} ambiguous at {MARGIN:g} dB")
        print(f"  {'group':<34}{'steps':>7}{'same':>7}{'adj.':>7}{'>=2':>7}{'o.pan':>7}{'nowall':>7}{'med|du|':>9}  leakage dB p25/p50/p75")
        for g in ("all_events", "clear_events", "ambiguous_events", "clear_loswall_events", "context_all_covered_vehicle_steps"):
            x = r[g]
            if not x["steps"]:
                print(f"  {g:<34}{0:>7}")
                continue
            du = f"{x['median_du_same_panel']:.3f}" if x["median_du_same_panel"] is not None else "  -"
            print(f"  {g:<34}{x['steps']:7d}{x['same_beam_pct']:7.1f}{x['adjacent_beam_pct']:7.1f}"
                  f"{x['two_plus_beams_same_panel_pct']:7.1f}{x['other_panel_pct']:7.1f}{x['no_wall_path_pct']:7.1f}"
                  f"{du:>9}  {x['leakage_db_p25_p50_p75']}")
    print("\n(same/adj./>=2/o.pan: % of steps with both a LoS-group and a wall path; one beam spacing in u = 0.0625)")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json")


if __name__ == "__main__":
    main()
