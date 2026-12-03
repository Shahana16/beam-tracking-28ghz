"""
Figures and tables of the paper drawn from saved results (no simulation).

  fig_benchmark_<TX>   Fig. 4: measurement rate and SE gap to the genie-timed reference of the
                       conventional schemes for each cost condition (results/benchmark_fixed)
  fig_h2_robustness    Fig. 3: direct-wall share of non-local vehicle changes per definition
                       and placement (results/h2_robustness)
  tab_unreachable.tex  best validation misalignment of the schemes that cannot meet 1 %

Run (project root):  python src/paper_figures.py [--placement TX6]
Output: results/paper/
"""
import argparse
import csv
import json
import os

import numpy as np

PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
PNAME = {"pedestrian": "Pedestrian", "slow_vehicle": "Slow vehicle", "fast_vehicle": "Fast vehicle"}
CONDS = [(0, 0.0), (1, 0.0), (2, 0.0), (0, 1.0), (1, 1.0), (2, 1.0)]
C_H, C_P, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3dd"   # validated slots 1, 2
PLACE = ["TX3", "TX6", "TX12"]
FLOOR = 0.1          # SE gaps below 0.1 pt (including negative) are drawn at 0.1 on the log axis - say so in the caption
C_PLACE = {"TX3": "#2a78d6", "TX6": "#eb6834", "TX12": "#1baf7a"}                    # validated slots 1-3
M_PLACE = {"TX3": "o", "TX6": "s", "TX12": "^"}


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.tick_params(colors=MUTED, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)


def load_table(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in list(r.items()):
            if v in ("True", "False"):
                r[k] = v == "True"
            else:
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
    return rows


def pick(rows, **kw):
    return next((r for r in rows if all(r[k] == v for k, v in kw.items())), None)


def fig_benchmark(rows, placement, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.8), sharex=True)
    xs = np.arange(len(CONDS))
    for j, p in enumerate(PROFILES):
        a1, a2 = axes[0, j], axes[1, j]
        g = [pick(rows, D=float(D), sigma_db=s, eps_pct=1.0, family="hierarchical", profile=p, placement=placement)
             for D, s in CONDS]
        a1.plot(xs, [r["genie_meas_per_s"] for r in g], "*", ms=8, color=INK, mec="white", mew=0.6, zorder=4)
        for fam, col, mk, dx in (("hierarchical", C_H, "o", -0.12), ("periodic_full", C_P, "s", 0.12)):
            for i, (D, s) in enumerate(CONDS):
                r = pick(rows, D=float(D), sigma_db=s, eps_pct=1.0, family=fam, profile=p, placement=placement)
                if r is None or not r["meets_eps_on_validation"]:
                    for ax in (a1, a2):
                        ax.text(i + dx, 0.96, "×", transform=ax.get_xaxis_transform(), ha="center", va="top",
                                color=col, fontsize=9, fontweight="bold")
                    continue
                a1.plot(i + dx, r["test_meas_per_s"], mk, ms=6, mfc=col, mec=col, mew=1.5, zorder=3)
                if not r["meets_eps_on_test"]:
                    a1.annotate("†", (i + dx, r["test_meas_per_s"]), xytext=(3, 2), textcoords="offset points",
                                fontsize=7, color=INK)
                g1 = max(r["se_gap_vs_genie_pts_sym1"], FLOOR)
                g4 = max(r["se_gap_vs_genie_pts_sym4"], FLOOR)
                a2.plot([i + dx] * 2, [g1, g4], color=col, lw=0.8, zorder=2)
                a2.plot(i + dx, g1, mk, ms=6, mfc=col, mec=col, mew=1.5, zorder=3)
                a2.plot(i + dx, g4, mk, ms=6, mfc="white", mec=col, mew=1.5, zorder=3)
        a1.set_yscale("log")
        a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a1.yaxis.set_minor_formatter(NullFormatter())
        a2.set_yscale("log")
        a2.set_ylim(FLOOR * 0.8, max(a2.get_ylim()[1], 2) * 1.6)
        a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a2.yaxis.set_minor_formatter(NullFormatter())
        a2.axhline(1, color=MUTED, lw=0.7, ls=":", zorder=1)
        a2.axhline(0, color=INK, lw=0.7, zorder=1)
        a1.set_title(PNAME[p], fontsize=8, color=INK)
        a2.set_xticks(xs)
        a2.set_xticklabels([f"{5 * D} ms\n{s:g} dB" for D, s in CONDS], fontsize=6.5)
        a2.set_xlim(-0.5, len(CONDS) - 0.5)
        style(a1)
        style(a2)
        for i in (2.5,):
            a1.axvline(i, color=GRID, lw=0.8)
            a2.axvline(i, color=GRID, lw=0.8)
    fig.text(0.5, 0.115, "Switching latency / measurement error", ha="center", fontsize=7, color=INK)
    axes[0, 0].set_ylabel("Beams measured / s", fontsize=7.5, color=INK)
    axes[1, 0].set_ylabel("SE gap to genie-timed reference (pts, log)", fontsize=7.5, color=INK)
    h = [Line2D([], [], ls="", marker="o", ms=6, mfc=C_H, mec=C_H, label="Hierarchical"),
         Line2D([], [], ls="", marker="s", ms=6, mfc=C_P, mec=C_P, label="Periodic full sweep"),
         Line2D([], [], ls="", marker="*", ms=8, color=INK, label="Genie-timed reference"),
         Line2D([], [], ls="", marker="o", ms=6, mfc=MUTED, mec=MUTED, label="1 symbol/beam"),
         Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=MUTED, label="4 symbols/beam"),
         Line2D([], [], ls="", marker="$×$", ms=6, color=MUTED, label="no setting meets 1%"),
         Line2D([], [], ls="", marker="$†$", ms=6, color=INK, label="misses 1% on test")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=6.5, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.6, w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_benchmark_{placement}.{ext}"), dpi=300)
    plt.close(fig)


VARIANT_LABEL = {
    "primary": "Primary definition", "A_dIndex>=3": "Non-local |Δ| ≥ 3", "A_dIndex>=4": "Non-local |Δ| ≥ 4",
    "B_margin1dB_clear": "Class margin 1 dB, clear only", "B_margin1dB_conservative": "Class margin 1 dB, lower bound",
    "B_margin3dB_clear": "Class margin 3 dB, clear only", "B_margin3dB_conservative": "Class margin 3 dB, lower bound",
    "C_gap>=0.5dB": "Abrupt switches (gap ≥ 0.5 dB)", "C_gap>=1dB": "Abrupt switches (gap ≥ 1 dB)",
    "C_gap>=3dB": "Abrupt switches (gap ≥ 3 dB)", "D_persist3": "Persists ≥ 3 steps", "D_persist5": "Persists ≥ 5 steps",
    "E_no_exclusions": "No exclusion rules", "X_combined_conservative": "All strictest combined"}


def fig_h2(rep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = [s for s in PLACE if s in rep["sets"]] or list(rep["sets"])
    variants = list(rep["sets"][sets[0]])
    fig, ax = plt.subplots(figsize=(3.5, 0.26 * len(variants) + 0.9))
    y = np.arange(len(variants))[::-1]
    off = np.linspace(0.22, -0.22, len(sets))
    for k, s in enumerate(sets):
        col, mk = C_PLACE.get(s, INK), M_PLACE.get(s, "o")
        for yi, v in zip(y, variants):
            r = rep["sets"][s][v]["vehicles"]
            lo, hi = r["ci95_pct"]
            ax.plot([lo, hi], [yi + off[k]] * 2, color=col, lw=1.2, zorder=2)
            ax.plot(r["loswall_share_pct"], yi + off[k], mk, ms=4.5, mfc=col, mec="white", mew=0.5, zorder=3,
                    label=s if v == variants[0] else None)
    ax.axvline(50, color=INK, lw=0.8, ls="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([VARIANT_LABEL.get(v, v) for v in variants], fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Direct–wall share of non-local\nvehicle switches (%, 95% CI)", fontsize=7, color=INK)
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    ax.tick_params(colors=MUTED, labelsize=6.5)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, frameon=False, ncol=len(sets),
              handletextpad=0.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_h2_robustness.{ext}"), dpi=300)
    plt.close(fig)


def tab_unreachable(rows, out, placement):
    lines = [r"\begin{tabular}{lccc}", r"\hline",
             r"Family & Pedestrian & Slow vehicle & Fast vehicle \\", r"\hline"]
    for fam, name in (("reactive_full", "Reactive full sweep"), ("neighbour", r"Neighbour tracking ($k\le3$)")):
        cells = []
        for p in PROFILES:
            r = pick(rows, D=1.0, sigma_db=0.0, eps_pct=1.0, family=fam, profile=p, placement=placement)
            cells.append("--" if r is None else f"{r['min_val_bad_pct']:.1f}\\%")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out, "tab_unreachable.tex"), "w") as f:
        f.write("% lowest validation bad-step fraction over each family's whole grid, default cost (D = 1, 0 dB)\n")
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="results/benchmark_fixed/table.csv")
    ap.add_argument("--h2", default="results/h2_robustness/report.json")
    ap.add_argument("--placements", nargs="*", default=["TX6", "TX12"])
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(args.bench):
        rows = load_table(args.bench)
        for pl in args.placements:
            if any(r["placement"] == pl for r in rows):
                fig_benchmark(rows, pl, args.out)
                print(f"  fig_benchmark_{pl}")
        tab_unreachable(rows, args.out, args.placements[0])
        print("  tab_unreachable.tex")
    if os.path.exists(args.h2):
        fig_h2(json.load(open(args.h2)), args.out)
        print("  fig_h2_robustness")
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
