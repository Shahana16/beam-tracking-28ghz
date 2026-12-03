"""
Survey of all O1_28 transmitter and receiver sets (used to choose the placements and the partially
blocked street). Raw path data only; no panels or channels.

For every pair: users without any path, share with a line-of-sight path, a configuration-free SNR
estimate (ideal 32-element array, incoherent power; for ranking only), multipath richness, angular
spread, and non-line-of-sight users with a low SNR estimate.

Run (project root):  python src/scenario_survey.py
Output: results/scenario_survey/survey.csv, report.json, survey.png
"""
import argparse
import json
import os

import numpy as np

import link_budget as LB
from geometry_check import load_mat

N_ANT = 32


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def files_for(raw_dir, tx, rx):
    tag = f"t{tx:03d}_tx000_r{rx:03d}"
    names = ["power", "inter", "aod_az", "delay", "rx_pos", "tx_pos"]
    paths = {n: os.path.join(raw_dir, f"{n}_{tag}.mat") for n in names}
    return tag, paths if all(os.path.exists(p) for p in paths.values()) else None


def survey_pair(paths, lb, n_sample, rng):
    P = load_mat(paths["power"]).astype(np.float64)
    n_all = len(P)
    idx = np.sort(rng.choice(n_all, min(n_sample, n_all), replace=False))
    P = P[idx]
    inter = load_mat(paths["inter"])[idx]
    az = load_mat(paths["aod_az"]).astype(np.float64)[idx]
    tau = load_mat(paths["delay"]).astype(np.float64)[idx]
    rx = load_mat(paths["rx_pos"])
    tx = load_mat(paths["tx_pos"]).reshape(-1)[:3]
    rx_s = rx[idx]
    valid = ~np.isnan(P)
    has = valid.any(1)
    los = (valid & (inter == 0)).any(1)
    lin = np.where(valid, 10 ** (np.nan_to_num(P, nan=-400) / 10), 0.0)
    tot = lin.sum(1)
    with np.errstate(divide="ignore"):
        tot_db = np.where(tot > 0, 10 * np.log10(tot), -np.inf)
    snr = lb["p_tx_dbm"] + tot_db + 10 * np.log10(N_ANT) - lb["noise_dbm"]
    strongest = lin.max(1)
    n10 = (lin >= strongest[:, None] * 0.1).sum(1)
    share = np.where(tot > 0, strongest / np.maximum(tot, 1e-300), np.nan)
    w = lin / np.maximum(tot[:, None], 1e-300)
    az_ref = np.take_along_axis(np.nan_to_num(az), lin.argmax(1)[:, None], 1)
    daz = wrap(np.nan_to_num(az) - az_ref)
    spread = np.sqrt((w * daz ** 2).sum(1) - (w * daz).sum(1) ** 2)
    first = np.where(valid, tau, np.inf).min(1)
    ex = np.where(valid, tau - first[:, None], 0.0)
    mu = (w * ex).sum(1)
    rms_ns = np.sqrt(np.maximum((w * (ex - mu[:, None]) ** 2).sum(1), 0)) * 1e9
    d2 = np.hypot(rx_s[:, 0] - tx[0], rx_s[:, 1] - tx[1])
    c = has
    snr_c = snr[c]
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float("nan")
    return {
        "n_users": int(n_all), "sampled": int(len(idx)),
        "tx_pos": [float(v) for v in tx], "rx_x_range": [float(rx[:, 0].min()), float(rx[:, 0].max())],
        "rx_y_range": [float(rx[:, 1].min()), float(rx[:, 1].max())],
        "no_path_pct": float((~has).mean() * 100),
        "los_pct_of_covered": float(los[c].mean() * 100) if c.any() else float("nan"),
        "snr_est_p1": q(snr_c, 1), "snr_est_p5": q(snr_c, 5), "snr_est_p50": q(snr_c, 50),
        "snr_est_below_10db_pct": float(np.mean(snr_c < 10) * 100) if c.any() else float("nan"),
        "snr_est_below_0db_pct": float(np.mean(snr_c < 0) * 100) if c.any() else float("nan"),
        "nlos_low_snr_pct": float(np.mean((~los[c]) & (snr_c < 10)) * 100) if c.any() else float("nan"),
        "paths_within_10db_median": q(n10[c], 50),
        "strongest_path_share_median": q(share[c], 50),
        "aod_spread_deg_median": q(spread[c], 50), "aod_spread_deg_p90": q(spread[c], 90),
        "rms_delay_spread_ns_median": q(rms_ns[c], 50),
        "dist_2d_m_p50": q(d2[c], 50), "dist_2d_m_p95": q(d2[c], 95),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--tx-sets", type=int, nargs="+", default=list(range(3, 21)))
    ap.add_argument("--rx-sets", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-sample", type=int, default=30000)
    ap.add_argument("--config", default=LB.CONFIG)
    ap.add_argument("--out", default="results/scenario_survey")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lb = LB.load(args.config)
    print("Link budget:", LB.describe(lb))
    rows = []
    rng = np.random.default_rng(0)
    hdr = (f"{'pair':<16} {'users':>7} {'nopath%':>7} {'LoS%':>6} {'SNRp1':>6} {'SNRp5':>6} {'SNRp50':>6} "
           f"{'<10dB%':>7} {'NLoS<10%':>8} {'n10':>4} {'share':>6} {'AoDspr':>6} {'d50':>5}")
    print("\n" + hdr)
    for rx in args.rx_sets:
        for tx in args.tx_sets:
            tag, paths = files_for(args.raw_dir, tx, rx)
            if paths is None:
                continue
            r = survey_pair(paths, lb, args.n_sample, rng)
            r.update({"pair": tag, "tx_set": tx, "rx_set": rx})
            rows.append(r)
            print(f"{tag:<16} {r['n_users']:>7} {r['no_path_pct']:7.2f} {r['los_pct_of_covered']:6.1f} "
                  f"{r['snr_est_p1']:6.1f} {r['snr_est_p5']:6.1f} {r['snr_est_p50']:6.1f} "
                  f"{r['snr_est_below_10db_pct']:7.2f} {r['nlos_low_snr_pct']:8.2f} "
                  f"{r['paths_within_10db_median']:4.0f} {r['strongest_path_share_median']:6.2f} "
                  f"{r['aod_spread_deg_median']:6.1f} {r['dist_2d_m_p50']:5.0f}", flush=True)
    if not rows:
        print(f"No TX/RX pair files found in {args.raw_dir}")
        return
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "survey.csv"), "w") as f:
        f.write(",".join(k for k in keys if not isinstance(rows[0][k], list)) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys if not isinstance(rows[0][k], list)) + "\n")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump({"link_budget": LB.describe(lb), "pairs": rows}, f, indent=2, default=float)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for rxs, mk in zip(sorted({r["rx_set"] for r in rows}), "o^s"):
            sel = [r for r in rows if r["rx_set"] == rxs]
            ax.scatter([r["los_pct_of_covered"] for r in sel], [r["snr_est_p5"] for r in sel],
                       marker=mk, label=f"RX set {rxs}")
            for r in sel:
                ax.annotate(str(r["tx_set"]), (r["los_pct_of_covered"], r["snr_est_p5"]), fontsize=6)
        ref = [r for r in rows if r["tx_set"] == 3 and r["rx_set"] == 0]
        if ref:
            ax.scatter(ref[0]["los_pct_of_covered"], ref[0]["snr_est_p5"], s=160, facecolors="none",
                       edgecolors="k", label="current (TX 3 / RX 0)")
        ax.set_xlabel("LoS users (% of covered)")
        ax.set_ylabel("5th-percentile SNR estimate (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "survey.png"), dpi=180)
    except ImportError:
        pass
    print(f"\nSaved {args.out}/survey.csv, report.json, survey.png")


if __name__ == "__main__":
    main()
