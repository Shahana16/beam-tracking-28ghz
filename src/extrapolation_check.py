"""
Channel between grid points (Section 3.3): can the rays of a grid point be moved to a nearby
user position by adjusting their phases and delays?

 [1] Direction convention of the arrival angles (receiver towards source or the reverse).
 [2] Phase convention and precision: line-of-sight phase change between grid neighbours against
     the exact path-length change, for both signs.
 [3] Beam-gain test: from user A, predict the 64 beam gains of a neighbour B with
       phi' = phi + s 360 (u . dr) / lambda,   tau' = tau - (u . dr) / c
     (power and departure angle held) and compare with B's ray-traced gains; baseline: A's gains
     used unchanged. Reported against distance to the base station, along and across the street.

Run (project root):  python src/extrapolation_check.py
"""
import argparse
import json
import os

import numpy as np

from geometry_check import load_mat

C0 = 299_792_458.0
FC = 28e9
LAM = C0 / FC
N_ANT, N_SC, BW = 32, 512, 100e6
SUBCARRIERS = np.arange(0, N_SC, N_SC // 64)
U_DFT = -1 + 2 * np.arange(N_ANT) / N_ANT
PANELS = [("south", -90), ("north", 90)]
DATA = "data/processed/o1_28_tx3_rx0_beamgains_v1.npz"


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def load(raw_dir, scene):
    names = ["power", "phase", "aod_az", "aod_el", "aoa_az", "aoa_el", "delay", "inter",
             "rx_pos", "tx_pos"]
    D = {n: load_mat(os.path.join(raw_dir, f"{n}_{scene}.mat")).astype(float) for n in names}
    for n in names:
        print(f"  {n:<7} {D[n].shape}")
    return D


def unit(az_deg, zen_deg):
    az, zen = np.radians(az_deg), np.radians(zen_deg)
    return np.stack([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)], -1)


def panel_gains(P, ph_deg, az, zen, tau, gamma):
    """[U,L] arrays -> G_b dB [U,32]; same model as the generator (verified == DeepMIMO)."""
    valid = ~np.isnan(P)
    local = wrap(np.nan_to_num(az) - gamma)
    mask = valid & (np.abs(local) <= 90.0)
    u = np.sin(np.radians(np.nan_to_num(zen))) * np.sin(np.radians(local))
    amp = np.where(mask, np.sqrt(10 ** (np.nan_to_num(P, nan=-400) / 10) / N_SC)
                   * np.exp(1j * np.radians(np.nan_to_num(ph_deg))), 0)
    A = np.exp(1j * np.pi * np.arange(N_ANT)[None, None, :] * u[:, :, None]) * amp[:, :, None]  # [U,L,N]
    F = np.exp(-2j * np.pi * SUBCARRIERS[None, None, :] * BW * np.nan_to_num(tau)[:, :, None] / N_SC)
    H = np.matmul(A.transpose(0, 2, 1), F)                                                     # [U,N,K]
    W = np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)
    G = N_SC * (np.abs(np.einsum("unk,nb->ubk", H.conj(), W)) ** 2).mean(2)
    with np.errstate(divide="ignore"):
        g = 10 * np.log10(G)
    g[~np.isfinite(g)] = np.nan
    return g


def flat64(g2):
    return np.where(np.isnan(g2), -np.inf, g2).reshape(len(g2), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n-pairs", type=int, default=20000)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--out", default="results/extrapolation_check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    D = load(args.raw_dir, args.scene)
    Z = np.load(args.data)
    rx, tx = D["rx_pos"], D["tx_pos"].reshape(3)
    rep = {}

    # ------------------------------------------------ [1] AoA convention (LoS paths)
    to_tx = tx[None, :] - rx
    r = np.linalg.norm(to_tx, axis=1)
    az_rt = np.degrees(np.arctan2(to_tx[:, 1], to_tx[:, 0]))
    zen_rt = np.degrees(np.arccos(to_tx[:, 2] / r))
    los = D["inter"][:, 0] == 0
    a0, e0 = D["aoa_az"][:, 0], D["aoa_el"][:, 0]
    m_rx_to_tx = np.mean((np.abs(wrap(a0 - az_rt)) < 0.5) & (np.abs(e0 - zen_rt) < 0.5) & los) / los.mean()
    m_tx_to_rx = np.mean((np.abs(wrap(a0 - az_rt - 180)) < 0.5) & (np.abs(e0 - (180 - zen_rt)) < 0.5) & los) / los.mean()
    flip = m_tx_to_rx > m_rx_to_tx
    rep["aoa_convention"] = {"points_from_rx_toward_tx_pct": float(m_rx_to_tx * 100),
                             "points_from_tx_toward_rx_pct": float(m_tx_to_rx * 100),
                             "used": "tx_to_rx (flipped)" if flip else "rx_to_tx"}
    print(f"\n[1] LoS AoA matches direction RX->TX for {m_rx_to_tx*100:.2f}% of users, "
          f"TX->RX for {m_tx_to_rx*100:.2f}%  -> using {rep['aoa_convention']['used']}")

    # ------------------------------------------------ neighbour pairs
    xs = np.unique(np.round(rx[:, 0], 3))
    ys = np.unique(np.round(rx[:, 1], 3))
    ix = np.searchsorted(xs, np.round(rx[:, 0], 3))
    iy = np.searchsorted(ys, np.round(rx[:, 1], 3))
    grid = np.full((len(xs), len(ys)), -1, np.int64)
    grid[ix, iy] = np.arange(len(rx))
    rng = np.random.default_rng(0)
    pairs = {}
    for name, (dx, dy) in {"y": (0, 1), "x": (1, 0)}.items():
        A = rng.choice(len(rx), args.n_pairs * 2, replace=False)
        ok = (ix[A] + dx < len(xs)) & (iy[A] + dy < len(ys))
        A = A[ok][: args.n_pairs]
        pairs[name] = (A, grid[ix[A] + dx, iy[A] + dy])

    # ------------------------------------------------ [2] LoS phase sign and precision
    dist = np.linalg.norm(rx - tx[None, :], axis=1)
    rep["los_phase"] = {}
    sign = None
    for name, (A, B) in pairs.items():
        dL = dist[B] - dist[A]
        dphi = wrap(D["phase"][B, 0] - D["phase"][A, 0])
        e_minus = np.abs(wrap(dphi + 360 * dL / LAM))       # phi = phi0 - 2 pi L / lambda
        e_plus = np.abs(wrap(dphi - 360 * dL / LAM))        # phi = phi0 + 2 pi L / lambda
        rep["los_phase"][name] = {
            "err_deg_if_minus_convention_p50_p95_p99": np.percentile(e_minus, [50, 95, 99]).round(3).tolist(),
            "err_deg_if_plus_convention_p50_p95_p99": np.percentile(e_plus, [50, 95, 99]).round(3).tolist()}
        print(f"\n[2] LoS phase change, step along {name}: |error| (deg) p50/p95/p99")
        print(f"    phase = -2pi L/lambda: {rep['los_phase'][name]['err_deg_if_minus_convention_p50_p95_p99']}")
        print(f"    phase = +2pi L/lambda: {rep['los_phase'][name]['err_deg_if_plus_convention_p50_p95_p99']}")
        if name == "y":
            sign = -1.0 if np.median(e_minus) < np.median(e_plus) else +1.0
    rep["phase_sign_used"] = "minus" if sign < 0 else "plus"
    print(f"    -> convention used: phase {'-' if sign < 0 else '+'}2pi L/lambda")

    # ------------------------------------------------ [3] beam-gain extrapolation test
    print("\n[3] Predict neighbour B's beam gains from A (0.2 m step)")
    G_store = Z["gain_db"]
    rep["beam_test"] = {}
    for name, (A, B) in pairs.items():
        res = {k: [] for k in ["d", "lab_ex", "lab_hold", "err_ex", "err_hold"]}
        for s in range(0, len(A), args.chunk):
            a, b = A[s:s + args.chunk], B[s:s + args.chunk]
            dr = rx[b] - rx[a]                                            # [U,3]
            aoa_u = unit(np.nan_to_num(D["aoa_az"][a]), np.nan_to_num(D["aoa_el"][a]))   # [U,L,3]
            if flip:
                aoa_u = -aoa_u
            proj = np.einsum("ulc,uc->ul", aoa_u, dr)                    # u_l . dr  (m)
            # path length change dL = -proj ; phase change = sign * 360 * dL / lambda
            ph = D["phase"][a] + sign * 360.0 * (-proj) / LAM
            tau = D["delay"][a] - proj / C0
            g_ex = np.stack([panel_gains(D["power"][a], ph, D["aod_az"][a], D["aod_el"][a], tau, g)
                             for _, g in PANELS], 1)
            f_ex, f_true, f_hold = flat64(g_ex), flat64(G_store[b]), flat64(G_store[a])
            lb = f_true.argmax(1)
            res["lab_ex"].append(f_ex.argmax(1) == lb)
            res["lab_hold"].append(f_hold.argmax(1) == lb)
            gt = f_true[np.arange(len(b)), lb]
            res["err_ex"].append(np.abs(f_ex.max(1) - gt))
            res["err_hold"].append(np.abs(f_hold.max(1) - gt))
            res["d"].append(np.hypot(*(rx[a, :2] - tx[None, :2]).T))
        res = {k: np.concatenate(v) for k, v in res.items()}
        out = {"pairs": int(len(res["d"])), "by_distance": {}}
        print(f"  step along {name} ({len(res['d']):,} pairs)")
        print(f"    {'dist to TX':>12} {'n':>6} | {'label ok: extrap / hold':>24} | "
              f"{'best-gain |err| p50/p95 (dB): extrap / hold':>44}")
        bins = [0, 20, 30, 50, 100, 200, 400]
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (res["d"] >= lo) & (res["d"] < hi)
            if m.sum() < 20:
                continue
            row = {"n": int(m.sum()),
                   "label_ok_extrap_pct": float(res["lab_ex"][m].mean() * 100),
                   "label_ok_hold_pct": float(res["lab_hold"][m].mean() * 100),
                   "best_gain_err_extrap_db_p50_p95": np.percentile(res["err_ex"][m], [50, 95]).round(3).tolist(),
                   "best_gain_err_hold_db_p50_p95": np.percentile(res["err_hold"][m], [50, 95]).round(3).tolist()}
            out["by_distance"][f"{lo}-{hi} m"] = row
            print(f"    {lo:>5}-{hi:<4} m {row['n']:>6} | {row['label_ok_extrap_pct']:9.1f}% / "
                  f"{row['label_ok_hold_pct']:5.1f}%      | {str(row['best_gain_err_extrap_db_p50_p95']):>20} / "
                  f"{str(row['best_gain_err_hold_db_p50_p95'])}")
        out["overall"] = {"label_ok_extrap_pct": float(res["lab_ex"].mean() * 100),
                          "label_ok_hold_pct": float(res["lab_hold"].mean() * 100),
                          "best_gain_err_extrap_db_p50_p95_p99": np.percentile(res["err_ex"], [50, 95, 99]).round(3).tolist(),
                          "best_gain_err_hold_db_p50_p95_p99": np.percentile(res["err_hold"], [50, 95, 99]).round(3).tolist()}
        print(f"    overall: label ok {out['overall']['label_ok_extrap_pct']:.2f}% (extrap) vs "
              f"{out['overall']['label_ok_hold_pct']:.2f}% (hold); best-gain |err| p50/p95/p99 "
              f"{out['overall']['best_gain_err_extrap_db_p50_p95_p99']} vs "
              f"{out['overall']['best_gain_err_hold_db_p50_p95_p99']} dB")
        rep["beam_test"][name] = out

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\nSaved {args.out}/report.json")


if __name__ == "__main__":
    main()