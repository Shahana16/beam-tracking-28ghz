"""
Comparison of all schemes at the unseen placements TX6 and TX12 (Section 6.4, Fig. 5), drawn
only from saved result files (no simulation).

Run (project root):  python src/paper_comparison.py
Outputs (results/paper/): tab_comparison.tex, comparison.csv, fig_comparison.pdf/.png
"""
import csv
import json
import os

import numpy as np

PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
PSHORT = {"pedestrian": "Ped.", "slow_vehicle": "Slow", "fast_vehicle": "Fast"}
PLACES = ["TX6", "TX12"]
ROT = {"TX6": "runs/rotA/results", "TX12": "runs/rotB/results"}
EPS = 1.0
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
# method key -> (label, colour, marker, filled)  colours: validated categorical slots 1-5 (light)
METHODS = [
    ("hstar", "Tuned hierarchical sweep $H^*$", "#2a78d6", "o", True),
    ("ppt", "Path-pair tracking (PPT)", "#eb6834", "s", True),
    ("lei", "Lei et al., 3 seeds", "#1baf7a", "^", True),
    ("lei2", "Lei et al., two placements", "#1baf7a", "^", False),
    ("bm2", "BM-Case2, 3 seeds", "#eda100", "D", True),
    ("bm22", "BM-Case2, two placements", "#eda100", "D", False),
    ("ts", "Two-stage scheme", "#e87ba4", "P", True),
    ("ts2", "Two-stage, two placements", "#e87ba4", "P", False),
    ("tsO", "Two-stage, oracle input", "#e87ba4", "X", True),
]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def cell(m, rate_h=None, note=None):
    """Normalise to {bad, rate, selected, note}."""
    if m is None:
        return {"selected": False, "bad": None, "rate": None, "se": None, "note": note}
    return {"selected": True, "bad": m["bad_pct"], "rate": m["meas_per_s"], "se": m.get("se_pct_ideal"), "note": note}


def collect():
    h6 = load("results/h6/report.json")
    h45 = load("results/h4_h5/report.json")
    h7 = load("results/h7/report.json")
    lit = load("results/literature/report.json")
    lit3 = load("results/literature_seeds/report.json")       # three seeds (preferred)
    out = {}
    for pl in PLACES:
        h8ts = load(f"{ROT[pl]}/h8_two_stage/report.json")
        h8lit = load(f"{ROT[pl]}/h8_literature/report.json")
        for p in PROFILES:
            c = {}
            t6 = (h6 or {}).get("tests", {}).get(pl, {}).get(p, {})
            c["hstar"] = cell(t6.get("Hstar_metrics"))
            c["ppt"] = cell(t6.get("PPT_metrics"))
            g = (h45 or {}).get("tests", {}).get(pl, {}).get("genie", {}).get(p)
            c["genie"] = cell(g)

            def ts_cell(rep, v):
                if rep is None or v not in rep.get("variants", {}):
                    return cell(None, note="missing")
                r = rep["variants"][v]["tests"].get(pl, {}).get(p)
                if r is None or not r.get("evaluable", False):
                    va = rep["variants"][v].get("validation_all", {})
                    best = min((x[p]["bad_pct"] for x in va.values() if p in x), default=None)
                    return cell(None, note=f"val {best:.2f}%" if best is not None else "n/a")
                return cell(r["two_stage_metrics"])

            def lit_cell(rep, m):
                if rep is None:
                    return cell(None, note="missing")
                r = rep["methods"][m]["tests"].get(pl, {}).get(p)
                if r is None:
                    return cell(None, note="missing")
                if not r.get("meets_eps_on_validation", False):
                    return cell(None, note=f"val {r['lowest_val_bad'][0]:.2f}%")
                return cell(r["metrics"])

            c["ts"] = ts_cell(h7, "P")
            c["tsO"] = ts_cell(h7, "O")
            c["ts2"] = ts_cell(h8ts, "P")
            def lit3_cell(rep, m):
                r = rep["methods"][m]["tests"].get(pl, {}).get(p)
                if r is None:
                    return cell(None, note="missing")
                if not r.get("selected", False):
                    return cell(None, note=f"val {r['lowest_mean_val_bad']:.2f}%")
                return cell(r["metrics"])

            c["lei"] = lit3_cell(lit3, "L1") if lit3 else lit_cell(lit, "L1")
            c["bm2"] = lit3_cell(lit3, "L2") if lit3 else lit_cell(lit, "L2")
            c["lei2"] = lit_cell(h8lit, "L1")
            c["bm22"] = lit_cell(h8lit, "L2")
            out[(pl, p)] = c
    return out


def fmt(c, h):
    if not c["selected"]:
        return r"\textit{n.s.}" + (f" ({c['note']})" if c["note"] and c["note"].startswith("val") else "")
    s = f"{c['bad']:.2f}\\,/\\,{c['rate'] / h['rate']:.1f}$\\times$"
    return r"\textbf{" + s + "}" if c["bad"] <= EPS else s


def table(data, out_dir):
    cols = [(pl, p) for pl in PLACES for p in PROFILES]
    L = [r"% bad steps (%) / beams-per-second relative to H*; bold: meets eps = 1%;",
         r"% n.s.: no setting met 1% on validation (lowest validation bad-step fraction in brackets)",
         r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\hline",
         r" & \multicolumn{3}{c}{TX6 (mirrored)} & \multicolumn{3}{c}{TX12} \\",
         "Method & " + " & ".join(PSHORT[p] for _, p in cols) + r" \\", r"\hline"]
    for key, lab, *_ in METHODS:
        row = [fmt(data[c][key], data[c]["hstar"]) for c in cols]
        L.append(lab.replace("[WCL 2022]", r"\cite{lei2022}") + " & " + " & ".join(row) + r" \\")
    L.append(r"\hline")
    L.append("Genie-timed reference & " + " & ".join(
        f"{data[c]['genie']['bad']:.2f}\\,/\\,{data[c]['genie']['rate'] / data[c]['hstar']['rate']:.2f}$\\times$"
        for c in cols) + r" \\")
    L += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out_dir, "tab_comparison.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    S = [r"% spectral efficiency, % of ideal (1 symbol per measured beam); n.s.: not selectable",
         r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\hline",
         r" & \multicolumn{3}{c}{TX6 (mirrored)} & \multicolumn{3}{c}{TX12} \\",
         "Method & " + " & ".join(PSHORT[p] for _, p in cols) + r" \\", r"\hline"]
    for key, lab, *_ in METHODS + [("genie", "Genie-timed reference")]:
        row = [(r"\textit{n.s.}" if not data[c][key]["selected"] else
                "--" if data[c][key]["se"] is None else f"{data[c][key]['se']:.1f}") for c in cols]
        S.append(lab.replace("[WCL 2022]", r"\cite{lei2022}") + " & " + " & ".join(row) + r" \\")
    S += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(out_dir, "tab_comparison_se.tex"), "w") as f:
        f.write("\n".join(S) + "\n")
    with open(os.path.join(out_dir, "comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["placement", "profile", "method", "selected", "bad_pct", "beams_per_s", "rate_vs_Hstar", "se_pct_ideal", "note"])
        for (pl, p), c in data.items():
            for key in [m[0] for m in METHODS] + ["genie"]:
                x = c[key]
                w.writerow([pl, p, key, x["selected"], x["bad"], x["rate"],
                            (x["rate"] / c["hstar"]["rate"]) if x["selected"] else None, x["se"], x["note"]])


def figure(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig, axes = plt.subplots(len(PLACES), 3, figsize=(7.0, 4.9), squeeze=False)
    for i, pl in enumerate(PLACES):
        for j, p in enumerate(PROFILES):
            ax = axes[i, j]
            c = data[(pl, p)]
            ns = []
            for key, lab, col, mk, filled in METHODS:
                x = c[key]
                if not x["selected"]:
                    ns.append(lab)
                    continue
                ax.plot(x["rate"], max(x["bad"], 0.03), mk, ms=7, mfc=col if filled else "white", mec=col, mew=1.6, zorder=3)
            g = c["genie"]
            ax.plot(g["rate"], max(g["bad"], 0.03), "*", ms=10, color=INK, mec="white", mew=0.5, zorder=4)
            ax.axhline(EPS, color=INK, lw=1.2, ls="--", zorder=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                axis.set_minor_formatter(NullFormatter())
            ax.set_ylim(0.025, 60)
            ax.grid(True, which="major", color=GRID, lw=0.7)
            ax.tick_params(colors=MUTED, labelsize=7)
            for s in ax.spines.values():
                s.set_color(GRID)
            ax.set_title(f"{pl} – {p.replace('_', ' ')}", fontsize=8, color=INK)
            if j == 0:
                ax.set_ylabel("Misaligned steps [%] (log)", fontsize=7.5, color=INK)
            if i == len(PLACES) - 1:
                ax.set_xlabel("Beams measured per second (log)", fontsize=7.5, color=INK)
    shown = {k for c in data.values() for k, *_ in METHODS if c[k]["selected"]}
    h = [Line2D([], [], ls="", marker=mk, ms=6, mfc=col if f else "white", mec=col, mew=1.4, label=lab.split(" [")[0])
         for k, lab, col, mk, f in METHODS if k in shown]
    h.append(Line2D([], [], ls="", marker="*", ms=9, color=INK, label="Genie-timed reference"))
    fig.text(0.5, 0.005, "Schemes with no setting meeting 1% on validation are not drawn.",
             ha="center", fontsize=6, color=MUTED)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=6.3, frameon=False, columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.8, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_comparison.{ext}"), dpi=300)
    plt.close(fig)


def main():
    out = "results/paper"
    os.makedirs(out, exist_ok=True)
    data = collect()
    table(data, out)
    figure(data, out)
    print("Bad steps % / beams-per-second relative to H* (n.s. = no setting met 1% on validation)")
    for pl in PLACES:
        print(f"=== {pl}")
        for key, lab, *_ in METHODS:
            cells = []
            for p in PROFILES:
                c = data[(pl, p)][key]
                h = data[(pl, p)]["hstar"]
                cells.append(f"{c['bad']:5.2f}%/{c['rate'] / h['rate']:4.1f}x" if c["selected"] else f"n.s. ({c['note']})")
            print(f"  {lab.split(' [')[0]:<32} " + "   ".join(f"{s:<18}" for s in cells))
    print(f"Saved {out}/tab_comparison.tex, comparison.csv, fig_comparison.pdf/.png")


if __name__ == "__main__":
    main()
