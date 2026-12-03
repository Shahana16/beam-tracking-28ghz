"""
Trade-off curves of measurement rate against misalignment on the test sets (Section 6.3).

For the hierarchical sweep (all settings) and PPT (a thinned grid, or all 960 settings with
--full), with the genie-timed reference: per profile and placement, the Pareto front, the settings
selected on validation, and the lowest test measurement rate each scheme reaches with misalignment
at most 0.5, 1 and 2 %. Both schemes are tuned on the same test data, so neither is favoured; the
comparison is descriptive.

Run (project root):
  python src/tradeoff_curves.py            # thinned PPT grid
  python src/tradeoff_curves.py --full     # all 960 PPT settings
  python src/tradeoff_curves.py --replot   # figures from saved results
Output: results/tradeoff/
"""
import argparse
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from ppt import grid as ppt_grid, label as ppt_label, simulate_ppt
from test_h4_h5 import PROFILES, Data, hier_grid, run, summary

TRAJ = "data/processed/trajectories"
TESTS = {"TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz",
         "TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz"}
EPS_LEVELS = [0.5, 1.0, 2.0]
C_HIER, C_PPT = "#2a78d6", "#eb6834"        # validated categorical slots 1, 2 (light surface)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def thinned():
    return [p for p in ppt_grid() if p["delta_f"] == 3.0 and p["P_f"] in (32, 64, 128, 256, 512)
            and p["delta"] in (0.5, 1.0, 3.0) and p["P_c"] in (1, 2, 4, 8, 16, 32)
            and not (p["J"] == 1 and p["W"] == 1)]


def pareto(pts):
    """pts: list of (x, y, label); minimise both. Returns front sorted by x."""
    front, best = [], np.inf
    for x, y, lab in sorted(pts):
        if y < best:
            front.append((x, y, lab))
            best = y
    return front


def compute(args, sel):
    lb, cm = LB.load(), CM.load()
    dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
    D, n_sym, sig = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
    grid = ppt_grid() if args.full else thinned()
    labs = {ppt_label(p) for p in grid}
    for p in ppt_grid():                       # always include the validation-selected settings
        if ppt_label(p) in sel["PPTstar"].values() and ppt_label(p) not in labs:
            grid.append(p)
            labs.add(ppt_label(p))
    points = {}
    t0 = time.time()
    HG = hier_grid()
    print(f"Trade-off curves (EXPLORATORY): {len(HG)} hierarchical + {len(grid)} PPT settings per placement", flush=True)
    for name, path in TESTS.items():
        if args.sets and name not in args.sets:
            continue
        print(f"\n=== {name}: loading {path}", flush=True)
        d = Data(path, lb)
        out = {"hier": {}, "ppt": {}}
        for i, (lab, k, prm) in enumerate(HG):
            out["hier"][lab] = summary(d, *run(d.G, d.starts, k, prm, D, sig), n_sym, n_step, dt)[0]
            if (i + 1) % 40 == 0 or i + 1 == len(HG):
                print(f"  {name}: hierarchical {i+1}/{len(HG)} [{(time.time()-t0)/60:.1f} min]", flush=True)
        out["genie"] = summary(d, *run(d.G, d.starts, "genie_full", {}, D, sig), n_sym, n_step, dt)[0]
        for i, prm in enumerate(grid):
            b, m = simulate_ppt(d.G, d.starts, prm, D, sig, np.random.default_rng(0))
            out["ppt"][ppt_label(prm)] = summary(d, b, m, n_sym, n_step, dt)[0]
            if (i + 1) % 20 == 0 or i + 1 == len(grid):
                print(f"  {name}: PPT {i+1}/{len(grid)} [{(time.time()-t0)/60:.1f} min]", flush=True)
        points[name] = out
        print(f"{name} done [{(time.time()-t0)/60:.1f} min]", flush=True)
    return points


def summarise(points, sel):
    summ = {}
    for name, out in points.items():
        summ[name] = {}
        for p in PROFILES:
            row = {}
            for eps in EPS_LEVELS:
                best = {}
                for fam in ("hier", "ppt"):
                    ok = [r[p]["meas_per_s"] for r in out[fam].values() if p in r and r[p]["bad_pct"] <= eps]
                    best[fam] = min(ok) if ok else None
                sav = (100 * (1 - best["ppt"] / best["hier"])) if (best["hier"] and best["ppt"]) else None
                row[f"eps{eps:g}"] = {"hier_min_rate": best["hier"], "ppt_min_rate": best["ppt"], "ppt_saving_pct": sav}
            hp = [(r[p]["meas_per_s"], r[p]["bad_pct"]) for r in out["hier"].values() if p in r]
            pp = [(r[p]["meas_per_s"], r[p]["bad_pct"]) for r in out["ppt"].values() if p in r]
            hf = pareto([(x, y, "") for x, y in hp])
            # share of the hierarchical front dominated by some PPT setting
            dom = sum(any(px <= hx and py <= hy for px, py in pp) for hx, hy, _ in hf)
            row["hier_front_points"] = len(hf)
            row["hier_front_points_dominated_by_ppt"] = int(dom)
            summ[name][p] = row
    return summ


def plot(points, sel, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in TESTS if n in points]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.4 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        out = points[name]
        for j, p in enumerate(PROFILES):
            ax = axes[i, j]
            for fam, col, mk, lab in (("hier", C_HIER, "o", "Hierarchical (tuned family)"),
                                      ("ppt", C_PPT, "s", "Path-pair tracking")):
                pts = [(r[p]["meas_per_s"], max(r[p]["bad_pct"], 0.01), l) for l, r in out[fam].items() if p in r]
                ax.scatter([x for x, _, _ in pts], [y for _, y, _ in pts], s=6, color=col, alpha=0.18,
                           linewidths=0, zorder=1)
                fr = pareto(pts)
                ax.step([x for x, _, _ in fr], [y for _, y, _ in fr], where="post", color=col, lw=2, zorder=3,
                        label=lab)
                star = sel["Hstar" if fam == "hier" else "PPTstar"].get(p)
                if star in out[fam]:
                    r = out[fam][star][p]
                    ax.plot(r["meas_per_s"], max(r["bad_pct"], 0.01), mk, ms=8, mfc=col, mec="white", mew=2,
                            zorder=5, label=("validation-selected " + ("H*(1%)" if fam == "hier" else "PPT*(1%)")))
            g = out["genie"][p]
            ax.plot(g["meas_per_s"], max(g["bad_pct"], 0.01), "*", ms=11, color=INK, mec="white", mew=1, zorder=6,
                    label="genie-timed reference")
            ax.axhline(1.0, color=MUTED, lw=1, ls="--", zorder=0)
            ax.text(0.99, 1.0, "1% target", color=MUTED, fontsize=7,
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom")
            ax.set_xscale("log")
            ax.set_yscale("log")
            from matplotlib.ticker import FuncFormatter, NullFormatter
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                axis.set_minor_formatter(NullFormatter())
            ax.set_ylim(0.008, 60)
            ax.grid(True, which="major", color=GRID, lw=0.8)
            ax.tick_params(colors=MUTED, labelsize=8)
            for s in ax.spines.values():
                s.set_color(GRID)
            ax.set_title(f"{name} - {p.replace('_', ' ')}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("% steps > 3 dB below best (log)", fontsize=8, color=INK)
            if i == len(names) - 1:
                ax.set_xlabel("Beams measured per second (log)", fontsize=8, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("Trade-off curves on test sets (exploratory, post hoc): Pareto fronts over all settings",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"tradeoff_test.{ext}"), dpi=200)
    print(f"Saved {out_dir}/tradeoff_test.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--replot", action="store_true")
    ap.add_argument("--sets", nargs="*", default=None, help="subset of TX6 TX12 TX3")
    ap.add_argument("--h6-report", default="results/h6/report.json")
    ap.add_argument("--out", default="results/tradeoff")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sel = json.load(open(args.h6_report))["validation"]
    pj = os.path.join(args.out, "points.json")
    if args.replot:
        points = json.load(open(pj))
    else:
        points = compute(args, sel)
        with open(pj, "w") as f:
            json.dump(points, f)
    summ = summarise(points, sel)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"label": "EXPLORATORY - post hoc, not pre-registered; changes no verdict",
                   "grid": "full" if args.full else "thinned", "summary": summ}, f, indent=1, default=float)
    print("\nEqual-footing comparison (both families tuned on the same test data; descriptive):")
    for name, s in summ.items():
        for p, row in s.items():
            cells = []
            for eps in EPS_LEVELS:
                r = row[f"eps{eps:g}"]
                cells.append(f"eps {eps:g}%: " + (f"{r['ppt_saving_pct']:5.1f}%" if r["ppt_saving_pct"] is not None else "  n/a"))
            print(f"  {name:<5} {p:<13} PPT saving  " + "   ".join(cells) +
                  f"   | hier front points dominated by PPT: {row['hier_front_points_dominated_by_ppt']}/{row['hier_front_points']}")
    plot(points, sel, args.out)


if __name__ == "__main__":
    main()
