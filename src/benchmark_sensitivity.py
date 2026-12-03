"""
Benchmark of the conventional schemes under different cost assumptions (Sections 6.1, 6.2; Fig. 4).

Schemes: hierarchical sweep (132 settings), periodic full sweep (P = 1 ... 64), reactive full sweep
(drop threshold 0.5 ... 6 dB), neighbour tracking (k <= 3, 30 settings) and the genie-timed
reference. Cost conditions: switching latency D = 0, 1, 2 steps and measurement error 0 or 1 dB;
one or four symbols per beam (this changes only the spectral efficiency). Reliability targets
0.5, 1 and 2 %.

For every condition, scheme, mobility profile and target, the setting with the lowest validation
measurement rate that meets the target on TX3 validation data is selected (problem (13)) and
evaluated on TX6, TX12 and the TX3 test lanes. Check: at the default cost and 1 % the hierarchical
selection must equal the one in results/h4_h5/report.json.

Run (project root):
  python -u src/benchmark_sensitivity.py                     # corrected simulator -> results/benchmark_fixed
  python -u src/benchmark_sensitivity.py --pipeline frozen   # first run, before the D >= 2 fix -> results/benchmark
  python -u src/benchmark_sensitivity.py --replot            # tables and figures from saved results
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from test_h4_h5 import PROFILES, TESTS, VAL, Data, hier_grid, neigh_grid, run, summary

CONDS = [(D, s) for s in (0.0, 1.0) for D in (0, 1, 2)]
EPS_LEVELS = (0.5, 1.0, 2.0)
NSYM = (1, 4)
FAMILIES = ("hierarchical", "periodic_full", "reactive_full", "neighbour")
FAM_LABEL = {"hierarchical": "Hierarchical", "periodic_full": "Periodic full sweep",
             "reactive_full": "Reactive full sweep", "neighbour": "Neighbour tracking (k<=3)"}
FAM_STYLE = {"hierarchical": ("#2a78d6", "o"), "periodic_full": ("#eb6834", "s"),
             "reactive_full": ("#1baf7a", "^"), "neighbour": ("#eda100", "D")}   # validated, light surface
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
PLACEMENTS = ("TX6", "TX12", "TX3")


def settings():
    s = [("hierarchical", l, k, p) for l, k, p in hier_grid()]
    s += [("periodic_full", f"per-P{P}", "periodic_full", {"P": P}) for P in (1, 2, 4, 8, 16, 32, 64)]
    s += [("reactive_full", f"rea-d{d:g}", "reactive_full", {"delta": d}) for d in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)]
    s += [("neighbour", l, k, p) for l, k, p in neigh_grid()]
    return s


def select(val, fam_of, eps):
    out = {}
    for f in FAMILIES:
        for p in PROFILES:
            rows = [(r[p]["meas_per_s"], r[p]["bad_pct"], l) for l, r in val.items() if fam_of[l] == f and p in r]
            ok = [x for x in rows if x[1] <= eps]
            out[(f, p)] = {"setting": min(ok)[2] if ok else None,
                           "min_val_bad_pct": min(x[1] for x in rows) if rows else None}
    return out


def run_condition(D, sig, data, sets, cm_vals, path, t0, nb=True):
    if os.path.exists(path):
        print(f"  (cached) {path}", flush=True)
        return json.load(open(path))
    n_step, dt = cm_vals
    val, tests = data
    fam_of = {l: f for f, l, _, _ in sets}
    spec = {l: (k, p) for _, l, k, p in sets}
    vs = {}
    for i, (f, l, k, p) in enumerate(sets):
        vs[l] = summary(val, *run(val.G, val.starts, k, p, D, sig, nb), 1, n_step, dt)[0]
        if (i + 1) % 25 == 0 or i + 1 == len(sets):
            print(f"  D={D} sigma={sig:g}: validation {i+1}/{len(sets)} [{(time.time()-t0)/60:.1f} min]", flush=True)
    sel = {f"{eps:g}": {f"{f}|{p}": v for (f, p), v in select(vs, fam_of, eps).items()} for eps in EPS_LEVELS}
    need = sorted({v["setting"] for e in sel.values() for v in e.values() if v["setting"]})
    res = {"D": D, "sigma": sig, "selection": sel, "validation": {l: vs[l] for l in need}, "tests": {}}
    for name, d in tests.items():
        out = {}
        gb, gm = run(d.G, d.starts, "genie_full", {}, D, sig, nb)
        out["genie"] = {f"sym{n}": summary(d, gb, gm, n, n_step, dt)[0] for n in NSYM}
        for l in need:
            b, m = run(d.G, d.starts, *spec[l], D, sig, nb)
            out[l] = {f"sym{n}": summary(d, b, m, n, n_step, dt)[0] for n in NSYM}
        res["tests"][name] = out
        print(f"  D={D} sigma={sig:g}: {name} done ({len(need)} selected settings) [{(time.time()-t0)/60:.1f} min]", flush=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


def table(results):
    rows = []
    for (D, sig), r in results.items():
        for eps in EPS_LEVELS:
            for key, v in r["selection"][f"{eps:g}"].items():
                fam, p = key.split("|")
                for name, t in r["tests"].items():
                    g = t["genie"]
                    base = {"D": D, "sigma_db": sig, "eps_pct": eps, "family": fam, "profile": p, "placement": name,
                            "setting": v["setting"], "min_val_bad_pct": v["min_val_bad_pct"],
                            "genie_meas_per_s": g["sym1"][p]["meas_per_s"], "genie_bad_pct": g["sym1"][p]["bad_pct"]}
                    if v["setting"] is None:
                        rows.append({**base, "meets_eps_on_validation": False})
                        continue
                    s = t[v["setting"]]
                    vv = r["validation"][v["setting"]][p]
                    row = {**base, "meets_eps_on_validation": True, "val_bad_pct": vv["bad_pct"],
                           "val_meas_per_s": vv["meas_per_s"], "test_bad_pct": s["sym1"][p]["bad_pct"],
                           "test_meas_per_s": s["sym1"][p]["meas_per_s"],
                           "meets_eps_on_test": s["sym1"][p]["bad_pct"] <= eps,
                           "rate_ratio_vs_genie": s["sym1"][p]["meas_per_s"] / max(g["sym1"][p]["meas_per_s"], 1e-9)}
                    for n in NSYM:
                        row[f"se_pct_ideal_sym{n}"] = s[f"sym{n}"][p]["se_pct_ideal"]
                        row[f"se_gap_vs_genie_pts_sym{n}"] = g[f"sym{n}"][p]["se_pct_ideal"] - s[f"sym{n}"][p]["se_pct_ideal"]
                    rows.append(row)
    return rows


def legend_handles(genie=True):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=FAM_STYLE[f][1], ms=7, mfc=FAM_STYLE[f][0], mec=FAM_STYLE[f][0], label=FAM_LABEL[f])
         for f in FAMILIES]
    if genie:
        h.append(Line2D([], [], color=INK, lw=1.2, ls="--", label="genie-timed reference"))
    return h


def plot_rate_vs_eps(rows, out_dir, D=1, sig=0.0, names=("TX6", "TX12")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig, axes = plt.subplots(len(PROFILES), len(names), figsize=(4.2 * len(names), 2.9 * len(PROFILES)), squeeze=False)
    for i, p in enumerate(PROFILES):
        for j, name in enumerate(names):
            ax = axes[i, j]
            sub = [r for r in rows if r["D"] == D and r["sigma_db"] == sig and r["profile"] == p and r["placement"] == name]
            for fi, fam in enumerate(FAMILIES):
                col, mk = FAM_STYLE[fam]
                for ei, eps in enumerate(EPS_LEVELS):
                    r = next((x for x in sub if x["family"] == fam and x["eps_pct"] == eps), None)
                    x = ei + (fi - 1.5) * 0.15
                    if r is None:
                        continue
                    if not r["meets_eps_on_validation"]:
                        ax.text(x, 0.97, "×", transform=ax.get_xaxis_transform(), ha="center", va="top",
                                color=col, fontsize=10, fontweight="bold")
                        continue
                    filled = r["meets_eps_on_test"]
                    ax.plot(x, r["test_meas_per_s"], mk, ms=8, mfc=col if filled else "white", mec=col, mew=2,
                            label=FAM_LABEL[fam] if (i == 0 and j == 0 and ei == 0) else None, zorder=3)
            if sub:
                ax.axhline(sub[0]["genie_meas_per_s"], color=INK, lw=1.2, ls="--", zorder=1,
                           label="genie-timed reference" if (i == 0 and j == 0) else None)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(range(len(EPS_LEVELS)))
            ax.set_xticklabels([f"{e:g}%" for e in EPS_LEVELS])
            ax.set_xlim(-0.6, len(EPS_LEVELS) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.tick_params(colors=MUTED, labelsize=8)
            for s_ in ax.spines.values():
                s_.set_color(GRID)
            ax.set_title(f"{name} - {p.replace('_', ' ')}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("Beams measured per second (log)", fontsize=8, color=INK)
            if i == len(PROFILES) - 1:
                ax.set_xlabel("Reliability target ε (% steps > 3 dB below best)", fontsize=8, color=INK)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"Measurement rate needed per reliability target (D = {D}, error {sig:g} dB; selected on TX3 validation)\n"
                 "filled: meets ε on test; hollow: misses ε on test; ×: no setting meets ε on validation",
                 fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig_rate_vs_eps.{ext}"), dpi=200)
    plt.close(fig)


def plot_se_vs_cost(rows, out_dir, eps=1.0, names=("TX6", "TX12")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [(D, s) for s in (0.0, 1.0) for D in (0, 1, 2)]
    fig, axes = plt.subplots(len(PROFILES), len(names), figsize=(4.6 * len(names), 2.9 * len(PROFILES)), squeeze=False)
    for i, p in enumerate(PROFILES):
        for j, name in enumerate(names):
            ax = axes[i, j]
            for fi, fam in enumerate(FAMILIES):
                col, mk = FAM_STYLE[fam]
                for ci, (D, s) in enumerate(conds):
                    r = next((x for x in rows if x["D"] == D and x["sigma_db"] == s and x["eps_pct"] == eps and
                              x["family"] == fam and x["profile"] == p and x["placement"] == name), None)
                    x = ci + (fi - 1.5) * 0.15
                    if r is None or not r["meets_eps_on_validation"]:
                        ax.text(x, 0.97, "×", transform=ax.get_xaxis_transform(), ha="center", va="top",
                                color=col, fontsize=10, fontweight="bold")
                        continue
                    for n, fill in ((1, True), (4, False)):
                        ax.plot(x, r[f"se_gap_vs_genie_pts_sym{n}"], mk, ms=7, mfc=col if fill else "white", mec=col, mew=1.8,
                                label=(f"{FAM_LABEL[fam]}" if n == 1 else None) if (i == 0 and j == 0 and ci == 0) else None,
                                zorder=3)
            ax.axhline(0, color=INK, lw=1, ls="--", zorder=1)
            ax.axhline(1, color=MUTED, lw=0.8, ls=":", zorder=1)
            ax.text(0.99, 1, "1 pt", color=MUTED, fontsize=7, transform=ax.get_yaxis_transform(), ha="right", va="bottom")
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels([f"D={D}\n{s:g} dB" for D, s in conds], fontsize=7)
            ax.set_xlim(-0.6, len(conds) - 0.4)
            ax.grid(True, axis="y", color=GRID, lw=0.8)
            ax.tick_params(colors=MUTED, labelsize=8)
            for s_ in ax.spines.values():
                s_.set_color(GRID)
            ax.set_title(f"{name} - {p.replace('_', ' ')}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("SE gap to genie timing (points)", fontsize=8, color=INK)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"Spectral-efficiency gap to genie timing at ε = {eps:g}% across cost assumptions\n"
                 "filled: 1 symbol per beam; hollow: 4 symbols per beam; ×: no setting meets ε on validation",
                 fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"fig_se_vs_cost.{ext}"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default results/benchmark_fixed (fixed) or results/benchmark (frozen)")
    ap.add_argument("--pipeline", choices=("fixed", "frozen"), default="fixed",
                    help="fixed (amendment 2026-10-22): a measurement confirming the serving beam does not occupy "
                         "the switch pipeline; frozen: behaviour of the first run (differs only at D >= 2)")
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--tests", nargs="*", default=None, help="NAME=path overrides (test runs only)")
    ap.add_argument("--h45-report", default="results/h4_h5/report.json")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    nb = args.pipeline == "frozen"
    args.out = args.out or ("results/benchmark" if nb else "results/benchmark_fixed")
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    cm = CM.load()
    n_step, dt = CM.value(cm, "symbols_per_step"), CM.value(cm, "decision_step_s")
    paths = {c: os.path.join(args.out, f"cond_D{c[0]}_sig{c[1]:g}.json") for c in CONDS}
    if args.replot:
        results = {c: json.load(open(p)) for c, p in paths.items() if os.path.exists(p)}
    else:
        lb = LB.load()
        tests = dict(s.split("=", 1) for s in args.tests) if args.tests else TESTS
        data = (Data(args.val, lb), {n: Data(tests[n], lb) for n in PLACEMENTS if n in tests})
        sets = settings()
        print(f"Benchmark: {len(sets)} settings x {len(CONDS)} cost conditions (validation), "
              f"selected settings on {list(data[1])}", flush=True)
        results = {}
        for c in CONDS:
            results[c] = run_condition(*c, data, sets, (n_step, dt), paths[c], t0, nb)
    # check against the H*(1%) selection of test_h4_h5.py
    if (1, 0.0) in results and os.path.exists(args.h45_report):
        want = json.load(open(args.h45_report))["validation"]["Hstar"]
        got = {p: results[(1, 0.0)]["selection"]["1"][f"hierarchical|{p}"]["setting"] for p in PROFILES}
        same = all(want.get(p) == got[p] for p in PROFILES)
        print(f"Sanity: hierarchical selection at D=1, sigma=0, eps=1% equals H*(1%) of H4/H5: {'yes' if same else 'NO'}")
        if not same:
            print(f"  expected {want}\n  got      {got}\n  -> investigate before using these results")
    rows = table(results)
    with open(os.path.join(args.out, "table.csv"), "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # console summary: default cost, eps = 1 %
    print("\nDefault cost (D=1, error 0 dB), eps = 1%: test measurement rate / bad steps / SE gap to genie (1 sym, 4 sym)")
    for name in [n for n in PLACEMENTS if any(r["placement"] == n for r in rows)]:
        print(f"=== {name}")
        for p in PROFILES:
            g = next(r for r in rows if r["placement"] == name and r["profile"] == p and r["D"] == 1 and r["sigma_db"] == 0)
            print(f"  {p:<13} genie {g['genie_meas_per_s']:6.0f}/s")
            for fam in FAMILIES:
                r = next((x for x in rows if x["placement"] == name and x["profile"] == p and x["D"] == 1 and
                          x["sigma_db"] == 0 and x["eps_pct"] == 1.0 and x["family"] == fam), None)
                if r is None:
                    continue
                if not r["meets_eps_on_validation"]:
                    print(f"    {FAM_LABEL[fam]:<27} cannot meet 1% on validation (best {r['min_val_bad_pct']:.2f}%)")
                    continue
                print(f"    {FAM_LABEL[fam]:<27} {r['test_meas_per_s']:6.0f}/s ({r['rate_ratio_vs_genie']:.2f}x genie)  "
                      f"bad {r['test_bad_pct']:5.2f}% {'ok ' if r['meets_eps_on_test'] else 'MISS'}  "
                      f"SE gap {r['se_gap_vs_genie_pts_sym1']:5.2f} / {r['se_gap_vs_genie_pts_sym4']:5.2f} pts")
    summ = {"label": "secondary benchmark (designed before running); selection on TX3 validation; no thresholds",
            "conditions_done": [list(c) for c in results]}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    if (1, 0.0) in results:
        plot_rate_vs_eps(rows, args.out)
    plot_se_vs_cost(rows, args.out)
    print(f"\nSaved {args.out}/table.csv and figures  [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
