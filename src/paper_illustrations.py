"""
Illustration figures (no new results).

  fig_scenario   Fig. 1: top view of the user grid, the lane bands and the three placements
  fig_example    Fig. 2: one fast-vehicle trajectory at TX3 with the best beam coloured by the
                 dominant propagation class and the gains of the direct-path and wall beams

Run (project root):  python src/paper_illustrations.py [--traj ID]
Output: results/paper/fig_scenario.pdf/.png, results/paper/fig_example.pdf/.png
"""
import argparse
import os

import numpy as np

N = 32
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
C_LOS, C_WALL, C_OTHER = "#2a78d6", "#eb6834", "#6b6a64"      # validated slots 1, 2 + neutral
C_TX = {"TX3": "#2a78d6", "TX6": "#eb6834", "TX12": "#1baf7a"}
BANDS_FALLBACK = [{"split": "train", "x": (242.4, 245.4)}, {"split": "test", "x": (247.4, 250.4)},
                  {"split": "val", "x": (252.4, 255.4)}, {"split": "train", "x": (257.4, 278.4)}]
SPLIT_COL = {"train": "#cde2fb", "val": "#fde4b8", "test": "#f9cdbd"}


def style(ax):
    ax.tick_params(colors=MUTED, labelsize=7)
    for s in ax.spines.values():
        s.set_color(GRID)


def tx_position(raw_dir, tx_set):
    from geometry_check import load_mat
    p = os.path.join(raw_dir, f"tx_pos_t{tx_set:03d}_tx000_r000.mat")
    return load_mat(p).reshape(-1)[:3].astype(float)


def fig_scenario(args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from generate_trajectories import BANDS
    except Exception:
        BANDS = BANDS_FALLBACK
    Z = np.load(args.grid)
    rx = Z["rx_pos"]
    sub = np.random.default_rng(0).choice(len(rx), min(len(rx), 40_000), replace=False)
    fig, ax = plt.subplots(figsize=(3.4, 4.0))
    ax.scatter(rx[sub, 0], rx[sub, 1], s=0.3, color="#d9d8d2", linewidths=0, zorder=1, rasterized=True)
    ymin, ymax = rx[:, 1].min(), rx[:, 1].max()
    seen = set()
    for b in BANDS:
        x0, x1 = b["x"]
        ax.fill_betweenx([ymin, ymax], x0, x1, color=SPLIT_COL[b["split"]], alpha=0.9, lw=0, zorder=2,
                         label=None if b["split"] in seen else f"{b['split']} lanes")
        seen.add(b["split"])
    for name, ts in (("TX3", 3), ("TX6", 6), ("TX12", 12)):
        try:
            x, y, z = tx_position(args.raw_dir, ts)
        except Exception as e:
            print(f"  (could not read {name} position: {e})")
            continue
        ax.plot(x, y, "^", ms=9, mfc=C_TX[name], mec=INK, mew=0.8, zorder=4)
        ax.annotate(f"{name} ({z:.0f} m)", (x, y), xytext=(0, -14) if name == "TX12" else (6, 4),
                    textcoords="offset points", fontsize=7, color=INK, ha="center" if name == "TX12" else "left",
                    va="top" if name == "TX12" else "bottom")
    ax.set_xlabel("x (m)", fontsize=7.5, color=INK)
    ax.set_ylabel("y (m)", fontsize=7.5, color=INK)
    ax.set_xlim(rx[:, 0].min() - 45, rx[:, 0].max() + 45)
    # axes are not to scale: say so in the caption
    style(ax)
    ax.legend(loc="lower left", fontsize=6.5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_scenario.{ext}"), dpi=300)
    plt.close(fig)


def pick_trajectory(T, A):
    from test_h1_h2 import events
    best = A["best_beam64"].astype(np.int64)
    dom = A["dominant_class"].astype(np.int64)
    ok, nl, ea, eb = events(best, A["covered"], T["step"], A["u_los"], A["los_panel"].astype(np.int64), 2)
    prev = np.r_[-1, dom[:-1]]
    lw = ok & nl & ~ea & ~eb & (((prev == 0) & (dom == 1)) | ((prev == 1) & (dom == 0)))
    fast = T["profile_id"] == 2
    tid = T["traj_id"]
    counts = np.bincount(tid[lw & fast], minlength=int(tid.max()) + 1)
    cand = np.unique(tid[fast])
    cand = cand[counts[cand] > 0]
    med = np.median(counts[cand])
    return int(cand[np.argmin(np.abs(counts[cand] - med))]), lw


def fig_example(args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    T = np.load(args.traj_file)
    A = np.load(args.attr_file)
    k, lw = pick_trajectory(T, A)
    if args.traj is not None:
        k = args.traj
    m = T["traj_id"] == k
    rows = np.where(m)[0]
    t = T["step"][rows] * 0.005
    best = A["best_beam64"][rows].astype(int)
    dom = A["dominant_class"][rows].astype(int)
    C = A["contrib_db"][rows].astype(np.float64)                     # [n,4,64] incoherent, per class
    lin = np.where(np.isfinite(C), 10 ** (C / 10), 0.0)
    b_los = (lin[:, 0] + lin[:, 1]).argmax(1)                         # beam pointing at the direct path
    b_wall = lin[:, 2].argmax(1)                                      # beam pointing at the wall reflection
    G = T["gain_db"][rows].reshape(len(rows), -1).astype(float)      # coherent gains (what a UE measures)
    r = np.arange(len(rows))
    g_los, g_wall = G[r, b_los], G[r, b_wall]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    col = np.array([C_LOS, C_WALL, C_OTHER, "#ffffff"])[np.where(dom >= 0, dom, 3)]
    y = np.where(best >= N, best - N + 0.0, best) + np.where(best >= N, 38, 0)      # north panel drawn above the south panel
    a1.scatter(t, y, c=col, s=4, linewidths=0, zorder=3)
    sw_t = t[lw[rows]]
    a1.plot(sw_t, np.full(len(sw_t), 72), "|", ms=7, color=INK, mew=1.0, zorder=4)
    for tt in sw_t:
        a2.axvline(tt, color=GRID, lw=0.6, zorder=1)
    a1.axhline(34.5, color=MUTED, lw=0.8, zorder=1)
    a1.set_ylim(-2, 75)
    a1.set_yticks([0, 16, 31, 38, 54, 69])
    a1.set_yticklabels(["S 0", "S 16", "S 31", "N 0", "N 16", "N 31"])
    a1.set_ylabel("Best beam\n(panel, index)", fontsize=7.5, color=INK)
    a2.plot(t, g_los, color=C_LOS, lw=1.2, label="beam towards the direct path")
    a2.plot(t, g_wall, color=C_WALL, lw=1.2, label="beam towards the wall reflection")
    a2.set_ylabel("Beam gain (dB)", fontsize=7.5, color=INK)
    a2.set_xlabel("Time (s)", fontsize=7.5, color=INK)
    for ax in (a1, a2):
        style(ax)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
    h = [Line2D([], [], ls="", marker="o", ms=5, color=C_LOS, label="direct path dominant"),
         Line2D([], [], ls="", marker="o", ms=5, color=C_WALL, label="wall reflection dominant"),
         Line2D([], [], ls="", marker="o", ms=5, color=C_OTHER, label="other"),
         Line2D([], [], ls="", marker="|", ms=7, mew=1.0, color=INK, label="non-local direct↔wall switch")]
    a1.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=4, fontsize=6.5, frameon=False)
    a2.legend(loc="lower right", fontsize=6.3, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_example.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  example trajectory: id {k}, {len(rows)} steps, {int(lw[rows].sum())} non-local direct<->wall switches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--grid", default="data/processed/o1_28_tx3_rx0_beamgains_v1.npz")
    ap.add_argument("--traj-file", default="data/processed/trajectories/o1_28_tx3_rx0_traj_v1_test.npz")
    ap.add_argument("--attr-file", default="data/processed/analysis/o1_28_tx3_rx0_traj_v1_test_pathattr_v1.npz")
    ap.add_argument("--traj", type=int, default=None)
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(args.grid):
        fig_scenario(args, args.out)
        print("  fig_scenario")
    if os.path.exists(args.traj_file) and os.path.exists(args.attr_file):
        fig_example(args, args.out)
        print("  fig_example")
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
