"""
Stability of the best beam over 0.2 m (Section 3.1).

For configurations A and B (see label_diagnostics.py), narrowband and wideband: balance of best
beams, probability that the best beam changes between grid neighbours 0.2 m apart (along and
across the street), loss when the neighbour's best beam is used, and narrowband-wideband agreement.

Usage (project root):  python src/label_stability.py --raw-dir deepmimo_scenarios/o1_28
"""
import argparse
import json
import os

import numpy as np

from geometry_check import load_scene
from label_diagnostics import N, K, U_DFT, path_u

DEFAULT_RAW = "deepmimo_scenarios/o1_28"


def grid_index(rx):
    """Map each RX to integer grid coordinates (robust to file ordering)."""
    xs = np.unique(np.round(rx[:, 0], 3))
    ys = np.unique(np.round(rx[:, 1], 3))
    ix = np.searchsorted(xs, np.round(rx[:, 0], 3))
    iy = np.searchsorted(ys, np.round(rx[:, 1], 3))
    grid = np.full((len(xs), len(ys)), -1, dtype=np.int64)
    grid[ix, iy] = np.arange(len(rx))
    return ix, iy, grid, np.median(np.diff(xs)), np.median(np.diff(ys))


def gains(D, idx, axis, front=None, n_sub=1, bw=100e6, chunk=500):
    """Mean over subcarriers of |w_k^H h(f)|^2; DeepMIMO amplitude sqrt(P_lin)."""
    W = np.exp(1j * np.pi * np.arange(N)[:, None] * U_DFT[None, :]) / np.sqrt(N)
    f = (np.arange(n_sub) - (n_sub - 1) / 2) * (bw / n_sub) if n_sub > 1 else np.zeros(1)
    out = np.empty((len(idx), K))
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        amp = np.sqrt(np.nan_to_num(10 ** (D["power"][j] / 10), nan=0.0))
        ph = np.radians(np.nan_to_num(D["phase"][j]))
        az = np.nan_to_num(D["aod_az"][j])
        zen = np.nan_to_num(D["aod_el"][j], nan=90.0)
        tau = np.nan_to_num(D["delay"][j])
        if front is not None:
            amp = amp * (np.sign(np.sin(np.radians(az))) == front[s:s + chunk, None])
        u = path_u(az, zen, axis)
        H = np.zeros((len(j), len(f), N), np.complex128)
        nidx = np.arange(N)[None, :]
        for l in range(amp.shape[1]):
            if not amp[:, l].any():
                continue
            c = (amp[:, l] * np.exp(1j * ph[:, l]))[:, None] * \
                np.exp(-2j * np.pi * f[None, :] * tau[:, l][:, None])      # (B, S)
            a = np.exp(1j * np.pi * nidx * u[:, l][:, None])               # (B, N)
            H += c[:, :, None] * a[:, None, :]
        out[s:s + chunk] = (np.abs(H @ W.conj()) ** 2).mean(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=DEFAULT_RAW)
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--n-sample", type=int, default=6000)
    ap.add_argument("--bw", type=float, default=100e6)
    ap.add_argument("--n-sub", type=int, default=64)
    ap.add_argument("--out", default="results/label_stability")
    args = ap.parse_args()
    out = os.path.join(args.out, args.scene)
    os.makedirs(out, exist_ok=True)

    D = load_scene(args.raw_dir, args.scene)
    rx = D["rx_pos"]
    ix, iy, grid, dx, dy = grid_index(rx)
    print(f"\n  grid {grid.shape[0]} x {grid.shape[1]}, spacing dx={dx:.3f} m, dy={dy:.3f} m, "
          f"filled {np.mean(grid >= 0)*100:.1f}%")

    rng = np.random.default_rng(1)
    base = rng.choice(len(rx), min(args.n_sample, len(rx)), replace=False)
    nx = np.where(ix[base] + 1 < grid.shape[0], grid[np.minimum(ix[base] + 1, grid.shape[0] - 1), iy[base]], -1)
    ny = np.where(iy[base] + 1 < grid.shape[1], grid[ix[base], np.minimum(iy[base] + 1, grid.shape[1] - 1)], -1)
    allidx = np.unique(np.concatenate([base, nx[nx >= 0], ny[ny >= 0]]))
    pos = {v: k for k, v in enumerate(allidx)}
    d_all = rx[allidx] - D["tx_pos"].reshape(1, 3)

    configs = {"A": ("y", None),
               "B": ("x", np.where(d_all[:, 1] >= 0, 1, -1))}
    bands = {"narrowband": 1, f"wideband{int(args.bw/1e6)}MHz": args.n_sub}
    res, labels = {}, {}
    print(f"  {len(base):,} base users, {len(allidx):,} users incl. neighbours\n")
    for cname, (axis, front) in configs.items():
        for bname, nsub in bands.items():
            G = gains(D, allidx, axis, front, n_sub=nsub, bw=args.bw)
            lab = G.argmax(1)
            labels[(cname, bname)] = lab
            hb = np.bincount(lab[[pos[b] for b in base]], minlength=K)
            p = hb / hb.sum()
            ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
            r = {"max_share_pct": float(p.max() * 100), "entropy_bits": ent}
            for dname, nb in [("x", nx), ("y", ny)]:
                ok = nb >= 0
                i = np.array([pos[b] for b in base[ok]])
                j = np.array([pos[n] for n in nb[ok]])
                change = lab[i] != lab[j]
                loss = 10 * np.log10(G[i, lab[i]] / np.maximum(G[i, lab[j]], 1e-300))
                r[f"p_change_{dname}_pct"] = float(change.mean() * 100)
                r[f"stale_loss_{dname}_db_mean"] = float(loss.mean())
                r[f"stale_loss_{dname}_db_p95"] = float(np.percentile(loss, 95))
                r[f"stale_loss_{dname}_gt3db_pct"] = float(np.mean(loss > 3) * 100)
            res[f"{cname}|{bname}"] = r
            print(f"  {cname} {bname:<16} max share {r['max_share_pct']:5.1f}%  entropy {ent:4.2f}  "
                  f"| change per grid step  x {r['p_change_x_pct']:5.1f}%  y {r['p_change_y_pct']:5.1f}%  "
                  f"| stale loss y: mean {r['stale_loss_y_db_mean']:4.2f} dB, "
                  f">3 dB in {r['stale_loss_y_gt3db_pct']:4.1f}%")
        a, b = labels[(cname, "narrowband")], labels[(cname, list(bands)[1])]
        res[f"{cname}|narrow_vs_wide_agreement_pct"] = float(np.mean(a == b) * 100)
        print(f"  {cname} narrowband vs wideband label agreement: "
              f"{res[f'{cname}|narrow_vs_wide_agreement_pct']:.1f}%\n")

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out}/report.json")


if __name__ == "__main__":
    main()