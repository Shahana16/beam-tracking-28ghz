"""
SNR statistics and simple timing rules (Sections 3.3 and 3.5).

 [1] Best-beam SNR over all users of the TX3 dataset (percentiles, per panel).
 [2] Simple re-selection rules on the test trajectories with perfect beam choice, so that only the
     timing differs: best beam every step, never, every N steps, and after a drop of d dB.
     Per profile: loss, re-selections per second, spectral efficiency and the share of steps below
     each SNR threshold of a sweep.
Since transmit power, noise figure and threshold enter only through their combination, the
threshold sweep is also the sensitivity analysis for all three.

Run (project root):  python src/snr_study.py
Output: results/snr_study/report.json and two figures
"""
import argparse
import json
import os

import numpy as np

import link_budget as LB

PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
DT = 0.005
THRESHOLDS = [-15, -10, -5, 0, 5, 10]
LOSS_CAP_DB = 60.0          # loss when the held beam has no signal at all (panel lost)


def flat64(g):
    return np.where(np.isnan(g), -np.inf, g.astype(np.float64)).reshape(len(g), -1)


def run_policy(G, tid, step, name, param=None):
    """G [S,64] gains (dB, -inf = none). Returns chosen beam index per step and switch flags."""
    S = len(G)
    best = G.argmax(1)
    if name == "oracle":
        beam = best.copy()
        sw = np.r_[False, (beam[1:] != beam[:-1]) & (tid[1:] == tid[:-1])]
        return beam, sw
    if name == "never":
        start = step == 0
        idx = np.maximum.accumulate(np.where(start, np.arange(S), 0))
        return best[idx], np.zeros(S, bool)
    if name == "fixed":
        upd = step % param == 0
        idx = np.maximum.accumulate(np.where(upd, np.arange(S), 0))
        sw = upd & (step > 0)
        return best[idx], sw
    if name == "reactive":
        beam = np.empty(S, np.int64)
        sw = np.zeros(S, bool)
        ref = 0.0
        for t in range(S):
            if step[t] == 0:
                beam[t] = best[t]
                ref = G[t, beam[t]]
                continue
            prev = G[t - 1, beam[t - 1]]                    # measured at the previous step
            if (not np.isfinite(prev)) or prev < ref - param:
                beam[t] = best[t]
                sw[t] = True
                ref = G[t, beam[t]]
            else:
                beam[t] = beam[t - 1]
        return beam, sw
    raise ValueError(name)


def evaluate(G, beam, sw, prof, lb):
    rows = {}
    g_cur = G[np.arange(len(G)), beam]
    g_best = G.max(1)
    loss = np.where(np.isfinite(g_cur), g_best - g_cur, LOSS_CAP_DB)
    snr = LB.snr_db(np.where(np.isfinite(g_cur), g_cur, np.nan), lb)
    se = np.log2(1 + 10 ** (np.clip(snr, -50, 80) / 10))
    for pi, name in enumerate(PROFILES):
        m = prof == pi
        if not m.any():
            continue
        r = {"loss_db_mean": float(loss[m].mean()), "loss_db_p95": float(np.percentile(loss[m], 95)),
             "steps_loss_gt3db_pct": float(np.mean(loss[m] > 3) * 100),
             "steps_no_signal_pct": float(np.mean(~np.isfinite(g_cur[m])) * 100),
             "reselections_per_s": float(sw[m].mean() / DT),
             "spectral_eff_mean": float(se[m].mean())}
        for th in THRESHOLDS:
            r[f"pct_steps_snr_below_{th}dB"] = float(np.mean(snr[m] < th) * 100)
        rows[name] = r
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/o1_28_tx3_rx0_beamgains_v1.npz")
    ap.add_argument("--traj", default="data/processed/trajectories/o1_28_tx3_rx0_traj_v1_test.npz")
    ap.add_argument("--config", default=LB.CONFIG)
    ap.add_argument("--out", default="results/snr_study")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lb = LB.load(args.config)
    print("Link budget:", LB.describe(lb))
    if lb["placeholders"]:
        print("  NOTE: placeholder values still in use for:", ", ".join(lb["placeholders"]))
    rep = {"link_budget": {k: v for k, v in lb.items()}}

    # [1] best-beam SNR over all users
    Z = np.load(args.data)
    best_g = Z["best_gain_db"].astype(np.float64)
    snr_best = LB.snr_db(best_g, lb)
    pct = [0.1, 1, 5, 50, 95, 99]
    rep["best_beam_snr_db"] = {"percentiles": dict(zip(map(str, pct), np.percentile(snr_best, pct).round(2).tolist())),
                               "per_panel_median": {p: float(np.median(snr_best[Z["best_panel"] == i]))
                                                    for i, p in enumerate(["south", "north"])},
                               "users_below_threshold_pct": {str(t): float(np.mean(snr_best < t) * 100) for t in THRESHOLDS}}
    print("\n[1] Best-beam SNR over all users (dB), percentiles 0.1/1/5/50/95/99:")
    print("   ", rep["best_beam_snr_db"]["percentiles"])
    print("    users whose BEST beam is below each threshold (%):", rep["best_beam_snr_db"]["users_below_threshold_pct"])

    # [2] policies on test trajectories
    T = np.load(args.traj)
    G = flat64(T["gain_db"])
    tid, step, prof = T["traj_id"], T["step"], T["profile_id"]
    policies = [("oracle", "oracle", None), ("never", "never", None),
                ("fixed-20ms", "fixed", 4), ("fixed-80ms", "fixed", 16), ("fixed-320ms", "fixed", 64),
                ("reactive-3dB", "reactive", 3.0), ("reactive-6dB", "reactive", 6.0)]
    rep["policies"] = {}
    print(f"\n[2] Policies on {len(np.unique(tid))} test trajectories ({len(G):,} steps); perfect beam selection")
    for label, name, param in policies:
        beam, sw = run_policy(G, tid, step, name, param)
        rep["policies"][label] = evaluate(G, beam, sw, prof, lb)
    for prof_name in PROFILES:
        print(f"\n  {prof_name}")
        print(f"    {'policy':<14} {'loss mean':>9} {'p95':>6} {'>3dB%':>6} {'resel/s':>7} {'SE':>6} | "
              + " ".join(f"<{t}dB%".rjust(8) for t in THRESHOLDS))
        for label in rep["policies"]:
            r = rep["policies"][label].get(prof_name)
            if r is None:
                continue
            print(f"    {label:<14} {r['loss_db_mean']:9.2f} {r['loss_db_p95']:6.2f} {r['steps_loss_gt3db_pct']:6.2f} "
                  f"{r['reselections_per_s']:7.1f} {r['spectral_eff_mean']:6.2f} | "
                  + " ".join(f"{r[f'pct_steps_snr_below_{t}dB']:8.3f}" for t in THRESHOLDS))
    print("\n[3] P_tx, NF and the threshold enter only via (P_tx - NF - threshold): +X dB of P_tx or -X dB of NF")
    print("    equals lowering the threshold by X dB, so the threshold sweep above is the sensitivity analysis.")

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        s = np.sort(snr_best[np.isfinite(snr_best)])
        ax.plot(s, np.arange(1, len(s) + 1) / len(s))
        ax.axvline(lb["failure_threshold_db"], ls="--", c="k", lw=0.8)
        ax.set_xlabel("Best-beam SNR (dB)")
        ax.set_ylabel("CDF over users")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "best_beam_snr_cdf.png"), dpi=200)
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for label in rep["policies"]:
            r = rep["policies"][label].get("fast_vehicle")
            if r:
                ax.semilogy(THRESHOLDS, [max(r[f"pct_steps_snr_below_{t}dB"], 1e-3) for t in THRESHOLDS],
                            "o-", ms=3, label=label)
        ax.set_xlabel("Failure threshold (dB)")
        ax.set_ylabel("Steps below threshold (%)")
        ax.set_title("Fast vehicles, test split", fontsize=9)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "failure_vs_threshold_fast.png"), dpi=200)
    except ImportError:
        pass
    print(f"\nSaved {args.out}/report.json, best_beam_snr_cdf.png, failure_vs_threshold_fast.png")


if __name__ == "__main__":
    main()
