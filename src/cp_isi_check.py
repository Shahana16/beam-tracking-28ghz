"""
Cyclic-prefix check (Section 3.2): is the assumption of no inter-symbol interference valid?

For every user and its serving beam, each path contributes its power times the beam gain towards
it. The receiver window [t_s, t_s + CP] starts at the path arrival time that captures the most
beamformed energy; power arriving outside the window is counted as interference, and the
resulting SINR is compared with the SNR of the link budget. NR normal cyclic prefix: 1.17 us at
60 kHz and 0.59 us at 120 kHz subcarrier spacing; extended cyclic prefix 4.17 us at 60 kHz.

Run (project root):  python src/cp_isi_check.py
"""
import argparse
import json
import os

import numpy as np

import link_budget as LB
from geometry_check import load_mat

N_ANT = 32
U_DFT = -1 + 2 * np.arange(N_ANT) / N_ANT
PANEL_ROT = [-90, 90]                                   # index 0 south, 1 north
TC = 1 / (480e3 * 4096)                                # NR basic time unit (TS 38.211)
CP_OPTIONS = {"120kHz_normalCP": 144 * 64 * 2 ** -3 * TC,   # 0.586 us
              "60kHz_normalCP": 144 * 64 * 2 ** -2 * TC,    # 1.172 us
              "60kHz_extendedCP": 512 * 64 * 2 ** -2 * TC}  # 4.167 us
EARLY_TOL_S = 1e-9      # paths up to 1 ns "before" the timing reference are delay rounding, not ISI


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def dirichlet_gain(du):
    """|w_b^H a(u)|^2 for a 32-ULA, du = u_path - u_beam (max 32 at du = 0, period 2)."""
    x = np.pi * du / 2
    num, den = np.sin(N_ANT * x), np.sin(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(np.abs(den) < 1e-12, float(N_ANT ** 2), (num / den) ** 2)
    return g / N_ANT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--data", default="data/processed/o1_28_tx3_rx0_beamgains_v1.npz")
    ap.add_argument("--config", default=LB.CONFIG)
    ap.add_argument("--out", default="results/cp_isi_check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lb = LB.load(args.config)
    print("Link budget:", LB.describe(lb))

    from deepmimo.generator.geometry import _apply_fov_batch, _rotate_angles_batch
    P = load_mat(os.path.join(args.raw_dir, f"power_{args.scene}.mat"))
    tau = load_mat(os.path.join(args.raw_dir, f"delay_{args.scene}.mat")).astype(np.float64)
    az = load_mat(os.path.join(args.raw_dir, f"aod_az_{args.scene}.mat"))
    el = load_mat(os.path.join(args.raw_dir, f"aod_el_{args.scene}.mat"))
    Z = np.load(args.data)
    panel, beam = Z["best_panel"].astype(int), Z["best_beam"].astype(int)
    G_best = Z["best_gain_db"].astype(np.float64)
    valid = ~np.isnan(P)
    p_lin = np.where(valid, 10 ** (np.nan_to_num(P.astype(np.float64), nan=-400) / 10), 0.0)

    # beamformed per-path power toward the serving beam (FoV mask identical to the dataset)
    w = np.zeros_like(p_lin)
    for pi, g in enumerate(PANEL_ROT):
        rows = panel == pi
        th_r, ph_r = _rotate_angles_batch(np.array([0, 0, g]), el[rows], az[rows])
        fov = valid[rows] & np.asarray(_apply_fov_batch(np.array([180, 180]), th_r, ph_r))
        u = np.sin(np.radians(np.nan_to_num(el[rows].astype(np.float64), nan=90))) * \
            np.sin(np.radians(wrap(np.nan_to_num(az[rows].astype(np.float64)) - g)))
        du = u - U_DFT[beam[rows]][:, None]
        w[rows] = np.where(fov, p_lin[rows] * dirichlet_gain(du), 0.0)

    rep = {"link_budget": LB.describe(lb), "cp_options_s": CP_OPTIONS,
           "timing_rule": "energy-maximising window start, chosen per user and per CP length"}
    tot = w.sum(1)
    ok = tot > 0
    t_valid = np.where(valid, tau, np.nan)
    first = np.nanmin(np.where(w > 0, tau, np.nan), 1)
    rep["max_excess_delay_us_beamformed_paths"] = float(np.nanmax(np.where(w > 0, tau - first[:, None], np.nan)) * 1e6)

    def in_window_fraction(weights, cp, chunk=40000):
        """max over window starts (path arrival times) of captured energy / total energy."""
        out = np.zeros(len(weights))
        for s0 in range(0, len(weights), chunk):
            wt = weights[s0:s0 + chunk]
            tt = np.nan_to_num(t_valid[s0:s0 + chunk], nan=np.inf)
            start_t = np.where(wt > 0, tt, np.nan)                                  # candidates [U,L]
            rel = tt[:, None, :] - start_t[:, :, None]                               # [U,cand,L]
            inside = (rel >= -EARLY_TOL_S) & (rel <= cp)
            cap = np.where(np.isnan(start_t), -1.0, (wt[:, None, :] * inside).sum(2))
            tw = wt.sum(1)
            out[s0:s0 + chunk] = np.where(tw > 0, cap.max(1) / np.maximum(tw, 1e-300), 1.0)
        return out

    snr = LB.snr_db(G_best, lb)
    noise_mw = 10 ** (lb["noise_dbm"] / 10)
    sig_mw_total = 10 ** ((lb["p_tx_dbm"] + G_best) / 10)
    pct = lambda x, q=(50, 95, 99, 99.9): [round(float(v), 3) for v in np.percentile(x, q)]
    print(f"\n  max excess delay among paths reaching the serving beam: "
          f"{rep['max_excess_delay_us_beamformed_paths']:.3f} us")
    print(f"\n  {'CP option':<18} {'CP (us)':>7} | {'users w/ ISI power':>18} | "
          f"{'ISI fraction dB p50/p95/p99/p99.9 (affected)':>45} | {'omni ISI>0':>10} | "
          f"{'SNR-SINR loss dB p95/p99/p99.9':>30} | {'loss>1dB':>8} | {'loss>3dB':>8}")
    for name, cp in CP_OPTIONS.items():
        f = np.clip(1 - in_window_fraction(w, cp), 0, 1)
        f[~ok] = 0
        f[f < 1e-12] = 0
        f_omni = np.clip(1 - in_window_fraction(p_lin, cp), 0, 1)
        f_omni[f_omni < 1e-12] = 0
        s_mw = sig_mw_total * (1 - f)
        i_mw = sig_mw_total * f
        sinr = 10 * np.log10(np.maximum(s_mw, 1e-300)) - 10 * np.log10(noise_mw + i_mw)
        loss = snr - sinr
        has = f > 0
        f_db = 10 * np.log10(np.maximum(f, 1e-300))
        r = {"cp_us": cp * 1e6, "users_with_isi_power_pct": float(has.mean() * 100),
             "isi_fraction_db_p50_p95_p99_p999_among_affected": pct(f_db[has]) if has.any() else None,
             "omni_users_with_isi_power_pct": float((f_omni > 0).mean() * 100),
             "snr_minus_sinr_db_p95_p99_p999": pct(loss, (95, 99, 99.9)),
             "users_loss_gt_1db_pct": float(np.mean(loss > 1) * 100),
             "users_loss_gt_3db_pct": float(np.mean(loss > 3) * 100),
             "sinr_db_p1_p50": pct(sinr, (1, 50))}
        rep[name] = r
        lf = r["isi_fraction_db_p50_p95_p99_p999_among_affected"]
        print(f"  {name:<18} {cp*1e6:7.3f} | {r['users_with_isi_power_pct']:17.2f}% | "
              f"{str(lf):>45} | {r['omni_users_with_isi_power_pct']:9.2f}% | "
              f"{str(r['snr_minus_sinr_db_p95_p99_p999']):>30} | {r['users_loss_gt_1db_pct']:7.3f}% | "
              f"{r['users_loss_gt_3db_pct']:7.3f}%")
    with open(os.path.join(args.out, "report.json"), "w") as fjs:
        json.dump(rep, fjs, indent=2, default=float)
    print(f"\nSaved {args.out}/report.json")


if __name__ == "__main__":
    main()