"""
Follow-up to geometry_check.py (Section 3.1): why is the best beam of some line-of-sight users
different from their geometric direction, and which array configuration gives physically sensible
best beams?
  A: one 32-element ULA along y, facing +x (most users near end-fire)
  B: two 32-element ULAs along x, facing north and south, each radiating into its front
     half-space only (the configuration used in the paper)

Usage (project root):  python src/label_diagnostics.py --raw-dir deepmimo_scenarios/o1_28
"""
import argparse
import json
import os

import numpy as np

from geometry_check import load_scene, wrap180

N, K = 32, 32
U_DFT = -1 + 2 * np.arange(K) / K          # orthogonal DFT beams in u-space


def circ_du(a, b):
    """distance in u-space, periodic with period 2 (u=-1 and u=+1 coincide)."""
    return np.abs(((a - b + 1) % 2) - 1)


def path_u(az, zen, axis):
    s = np.sin(np.radians(zen))
    return s * (np.sin(np.radians(az)) if axis == "y" else np.cos(np.radians(az)))


def gains(D, idx, axis, front=None, chunk=2000):
    """Narrowband |w_k^H h|^2 (subcarrier 0, DeepMIMO amplitude sqrt(P_lin)).
    front: None (no backplane) or +1/-1 per user: only paths with
    sign(sin(az)) == front contribute (panel facing +y or -y)."""
    W = np.exp(1j * np.pi * np.arange(N)[:, None] * U_DFT[None, :]) / np.sqrt(N)
    out = np.empty((len(idx), K))
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        amp = np.sqrt(np.nan_to_num(10 ** (D["power"][j] / 10), nan=0.0))
        ph = np.radians(np.nan_to_num(D["phase"][j]))
        az = np.nan_to_num(D["aod_az"][j])
        zen = np.nan_to_num(D["aod_el"][j], nan=90.0)
        if front is not None:
            amp = amp * (np.sign(np.sin(np.radians(az))) == front[s:s + chunk, None])
        u = path_u(az, zen, axis)                                   # (B, L)
        A = np.exp(1j * np.pi * np.arange(N)[None, None, :] * u[:, :, None])  # (B, L, N)
        h = ((amp * np.exp(1j * ph))[:, :, None] * A).sum(1)        # (B, N)
        out[s:s + chunk] = np.abs(h @ W.conj()) ** 2
    return out


def summarize(name, G, u_geo, res):
    lab = G.argmax(1)
    hist = np.bincount(lab, minlength=K)
    p = hist / hist.sum()
    ent = -(p[p > 0] * np.log2(p[p > 0])).sum()
    du = circ_du(U_DFT[lab], u_geo)
    step = 2 / K
    off = np.rint(du / step).astype(int)
    r = {"max_share_pct": float(p.max() * 100), "entropy_bits": float(ent),
         "beams_used": int((hist > 0).sum()),
         "match_exact_pct": float(np.mean(off == 0) * 100),
         "match_within1_pct": float(np.mean(off <= 1) * 100),
         "far_mismatch_pct": float(np.mean(off >= 3) * 100),
         "pct_outside_60deg": float(np.mean(np.abs(u_geo) > np.sin(np.radians(60))) * 100),
         "hist": hist.tolist()}
    res[name] = r
    print(f"  {name:<34} max share {r['max_share_pct']:5.1f}%  entropy {ent:4.2f}/5 bits  "
          f"exact {r['match_exact_pct']:5.1f}%  within+-1 {r['match_within1_pct']:5.1f}%  "
          f"far(>=3) {r['far_mismatch_pct']:4.1f}%  outside+-60 {r['pct_outside_60deg']:5.1f}%")
    return lab, off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--out", default="results/label_diagnostics")
    args = ap.parse_args()
    out = os.path.join(args.out, args.scene)
    os.makedirs(out, exist_ok=True)

    D = load_scene(args.raw_dir, args.scene)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(D["rx_pos"]), min(args.n_sample, len(D["rx_pos"])), replace=False))
    d = D["rx_pos"][idx] - D["tx_pos"].reshape(1, 3)
    r3 = np.linalg.norm(d, axis=1)
    az_g = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    zen_g = np.degrees(np.arccos(d[:, 2] / r3))
    res = {}

    # ------------------------------------------------ 1) path power structure
    P = D["power"][idx]
    rank0 = (np.nan_to_num(P, nan=-np.inf) > P[:, [0]]).sum(1)      # 0 = LoS strongest
    P_sorted = -np.sort(-np.nan_to_num(P, nan=-np.inf), 1)
    second = np.where(rank0 == 0, P_sorted[:, 1], P_sorted[:, 0])
    gap = P[:, 0] - second                                          # LoS minus strongest other (dB)
    n_paths = (~np.isnan(P)).sum(1)
    res["los_strongest_pct"] = float(np.mean(rank0 == 0) * 100)
    res["los_minus_strongest_other_db_pctiles"] = np.percentile(gap[np.isfinite(gap)],
                                                                [5, 25, 50, 75, 95]).round(2).tolist()
    res["n_valid_paths_median"] = float(np.median(n_paths))
    print(f"\n[1] LoS is the strongest path for {res['los_strongest_pct']:.1f}% of users")
    print(f"    LoS - strongest other path (dB), 5/25/50/75/95 pct: "
          f"{res['los_minus_strongest_other_db_pctiles']}")
    # paths with almost the same direction as LoS (e.g. ground reflection)
    same_dir = np.zeros(len(idx), int)
    for l in range(1, P.shape[1]):
        ok = ~np.isnan(D["aod_az"][idx, l])
        du = circ_du(path_u(D["aod_az"][idx, l], D["aod_el"][idx, l], "y"),
                     path_u(D["aod_az"][idx, 0], D["aod_el"][idx, 0], "y"))
        same_dir += (ok & (du < 2 / N)).astype(int)
    res["users_with_extra_path_in_LoS_beam_pct"] = float(np.mean(same_dir > 0) * 100)
    print(f"    users with >=1 extra path inside the LoS beam (e.g. ground bounce): "
          f"{res['users_with_extra_path_in_LoS_beam_pct']:.1f}%")

    # ------------------------------------------------ 2) config A (current)
    print("\n[2] Array configurations (narrowband, DFT codebook)")
    uA = path_u(az_g, zen_g, "y")
    GA = gains(D, idx, "y")
    labA, offA = summarize("A: 1 panel, ULA along y", GA, uA, res)

    # mismatch anatomy for config A
    absu = np.abs(uA)
    bins = [0, 0.5, 0.866, 0.95, 1.01]
    print("    config A: exact-match rate by |u| (0 = broadside, 1 = endfire):")
    res["A_match_by_abs_u"] = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (absu >= lo) & (absu < hi)
        if m.any():
            v = float(np.mean(offA[m] == 0) * 100)
            res["A_match_by_abs_u"][f"{lo}-{hi}"] = v
            print(f"      |u| in [{lo:.3f},{hi:.3f}):  {m.mean()*100:5.1f}% of users,  exact {v:5.1f}%")
    m_los = rank0 == 0
    print(f"    exact match when LoS strongest: {np.mean(offA[m_los] == 0)*100:5.1f}%   "
          f"when not: {np.mean(offA[~m_los] == 0)*100 if (~m_los).any() else float('nan'):5.1f}%")

    # ------------------------------------------------ 3) config B (two panels along x)
    front = np.where(d[:, 1] >= 0, 1, -1)              # north users -> panel facing +y
    uB = path_u(az_g, zen_g, "x")
    GB = gains(D, idx, "x", front=front)
    labB, _ = summarize("B: 2 panels (N/S), ULA along x", GB, uB, res)
    loss = 10 * np.log10(GA.max(1) / np.maximum(GB.max(1), 1e-30))
    res["B_vs_A_best_gain_db_pctiles"] = np.percentile(-loss, [5, 25, 50, 75, 95]).round(2).tolist()
    print(f"    best-beam gain B minus A (dB), 5/25/50/75/95 pct: {res['B_vs_A_best_gain_db_pctiles']}")

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(res, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rx, tx = D["rx_pos"][idx], D["tx_pos"].ravel()
        fig, ax = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
        for a, lab, t in [(ax[0], labA, "A: 1 panel, ULA along y"),
                          (ax[1], labB, "B: 2 panels, ULA along x")]:
            sc = a.scatter(rx[:, 0], rx[:, 1], c=lab, s=1, cmap="turbo", vmin=0, vmax=K - 1)
            a.set_title(t, fontsize=9)
            fig.colorbar(sc, ax=a, label="best beam")
        sc = ax[2].scatter(rx[:, 0], rx[:, 1], c=np.minimum(offA, 4), s=1, cmap="magma_r")
        ax[2].set_title("A: beam offset from geometry (4 = 4+)", fontsize=9)
        fig.colorbar(sc, ax=ax[2], label="beams off")
        for a in ax:
            a.plot(tx[0], tx[1], "k^", ms=9)
            a.set_xlabel("x (m)")
        ax[0].set_ylabel("y (m)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "configs.png"), dpi=150)
        fig2, ax2 = plt.subplots(1, 2, figsize=(10, 3.2))
        ax2[0].bar(range(K), res["A: 1 panel, ULA along y"]["hist"])
        ax2[1].bar(range(K), res["B: 2 panels (N/S), ULA along x"]["hist"])
        ax2[0].set_title("Label histogram, config A")
        ax2[1].set_title("Label histogram, config B")
        fig2.tight_layout()
        fig2.savefig(os.path.join(out, "label_hist.png"), dpi=150)
    except ImportError:
        pass
    print(f"\nSaved {out}/report.json, configs.png, label_hist.png")


if __name__ == "__main__":
    main()