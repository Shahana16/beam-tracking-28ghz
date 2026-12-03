"""
Angle conventions, steering vector and codebook (Sections 3.1 and 3.2), checked on the raw
ray-tracing data before any beam gains are computed. Reads the raw data only.

Usage (project root):
  python src/geometry_check.py --raw-dir deepmimo_scenarios/o1_28 --scene t003_tx000_r000
Output: results/geometry_check/<scene>/report.json and figures (random subset of users)
"""
import argparse
import inspect
import json
import os

import numpy as np
import scipy.io

N_ANT = 32
K = 32


# ----------------------------------------------------------------- loading
def load_mat(path):
    try:
        d = scipy.io.loadmat(path)
        keys = [k for k in d if not k.startswith("__")]
        arr = d[keys[0]]
    except NotImplementedError:                      # MATLAB v7.3 (HDF5)
        import h5py
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            arr = np.array(f[keys[0]]).T
    if len(keys) != 1:
        print(f"  note: {os.path.basename(path)} has keys {keys}; using '{keys[0]}'")
    return np.asarray(arr)


def load_scene(raw_dir, scene):
    names = ["power", "phase", "aod_az", "aod_el", "delay", "inter", "rx_pos", "tx_pos"]
    out = {}
    for n in names:
        p = os.path.join(raw_dir, f"{n}_{scene}.mat")
        if os.path.exists(p):
            out[n] = load_mat(p).astype(float)
            print(f"  {n:<7} {out[n].shape}")
        else:
            print(f"  {n:<7} (missing)")
    return out


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------- step A
def geometry_check(D):
    """Compare path-0 / strongest-path AoD with the geometric TX->RX direction."""
    d = D["rx_pos"] - D["tx_pos"].reshape(1, 3)
    r = np.linalg.norm(d, axis=1)
    az_geo = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    zen_geo = np.degrees(np.arccos(d[:, 2] / r))
    cands = {
        "az=atan2(dy,dx), el=zenith":        (az_geo, zen_geo),
        "az=atan2(dy,dx), el=elev(90-zen)":  (az_geo, 90 - zen_geo),
        "az=atan2(dx,dy), el=zenith":        (np.degrees(np.arctan2(d[:, 0], d[:, 1])), zen_geo),
    }
    az0, el0 = D["aod_az"][:, 0], D["aod_el"][:, 0]
    valid0 = ~np.isnan(az0)
    res = {}
    if "inter" in D:
        codes, cnt = np.unique(D["inter"][:, 0][~np.isnan(D["inter"][:, 0])], return_counts=True)
        res["path0_interaction_codes"] = {str(int(c)): int(n) for c, n in zip(codes, cnt)}
    print("\n[A] Geometric direction vs path-0 AoD (fraction of users within 0.5 deg):")
    best_name, best_frac = None, -1
    for name, (a, e) in cands.items():
        ok = valid0 & (np.abs(wrap180(az0 - a)) < 0.5) & (np.abs(el0 - e) < 0.5)
        frac = ok.sum() / valid0.sum() * 100
        print(f"    {name:<36} {frac:6.2f}%")
        res[f"match_{name}"] = frac
        if frac > best_frac:
            best_name, best_frac = name, frac
    res["best_convention"] = best_name
    los = valid0 & (np.abs(wrap180(az0 - az_geo)) < 0.5) & (np.abs(el0 - zen_geo) < 0.5)
    res["los_user_fraction_pct"] = float(los.mean() * 100)
    print(f"    -> selected: {best_name}.  Path 0 looks LoS for {los.mean()*100:.1f}% of users.")
    return res, los, az_geo, zen_geo, d


# ----------------------------------------------------------------- step B
PROJ = {   # projection of the unit direction on the array axis
    "y-axis, theta=zenith":  lambda ph, th: np.sin(th) * np.sin(ph),
    "x-axis, theta=zenith":  lambda ph, th: np.sin(th) * np.cos(ph),
    "z-axis, theta=zenith":  lambda ph, th: np.cos(th),
    "y-axis, theta=elev":    lambda ph, th: np.cos(th) * np.sin(ph),
    "x-axis, theta=elev":    lambda ph, th: np.cos(th) * np.cos(ph),
}


def manual_sv(u, n=N_ANT, sign=+1):
    return np.exp(sign * 1j * np.pi * np.arange(n)[:, None] * np.atleast_1d(u)[None, :])


def steering_check():
    """Find which (axis, angle meaning, units, sign) DeepMIMO's steering_vec uses."""
    out = {}
    try:
        import deepmimo
        print("\n[B] deepmimo.steering_vec signature:", inspect.signature(deepmimo.steering_vec))
    except Exception as e:                                  # noqa: BLE001
        print(f"\n[B] deepmimo not importable here ({e}); skipping native steering test")
        return {"skipped": str(e)}
    tests = [(30.0, 90.0), (-50.0, 70.0), (20.0, 110.0)]
    scores = {}
    for phi, th in tests:
        v = None
        for arr in [np.array([N_ANT, 1]), (N_ANT, 1), [N_ANT, 1]]:
            try:
                v = np.asarray(deepmimo.steering_vec(arr, phi=phi, theta=th, spacing=0.5)).ravel()
                break
            except Exception as e:                          # noqa: BLE001
                last = e
        if v is None:
            print(f"    steering_vec call failed: {last}")
            return {"error": str(last)}
        for pname, f in PROJ.items():
            for units, conv in [("deg", np.radians), ("rad", lambda x: x)]:
                for sign in (+1, -1):
                    u = f(conv(phi), conv(th))
                    c = manual_sv(u, len(v), sign).ravel()
                    corr = abs(np.vdot(c, v)) / (np.linalg.norm(c) * np.linalg.norm(v) + 1e-15)
                    key = f"{pname} | {units} | sign {'+' if sign > 0 else '-'}"
                    scores[key] = scores.get(key, 0.0) + corr / len(tests)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    print("    best matching manual model (1.0 = identical up to global phase):")
    for k_, s in ranked[:4]:
        print(f"      {s:.6f}  {k_}")
    out["ranking_top5"] = ranked[:5]
    out["best"] = ranked[0][0]

    # Reproduce the suspected degenerate codebook (theta default = 0)
    try:
        import deepmimo
        W0 = np.stack([np.asarray(deepmimo.steering_vec(np.array([N_ANT, 1]), phi=a, theta=0,
                                                        spacing=0.5)).ravel()
                       for a in np.linspace(-60, 60, K)], 1)
        Wn = W0 / np.linalg.norm(W0, axis=0, keepdims=True)
        gram = np.abs(Wn.conj().T @ Wn)
        off = gram[~np.eye(K, dtype=bool)].min()
        out["theta0_codebook_min_offdiag_corr"] = float(off)
        print(f"    codebook built with theta=0: min |corr| between different beams = {off:.4f}"
              f"{'   <-- all beams identical: explains 100% beam 0' if off > 0.999 else ''}")
    except Exception as e:                                  # noqa: BLE001
        print(f"    theta=0 codebook test failed: {e}")
    return out


# ----------------------------------------------------------------- step C
def codebooks():
    psi = np.linspace(-60, 60, K)                    # what was used before
    return {
        "angle_grid_+-60": np.sin(np.radians(psi)),  # broadside angle -> spatial frequency u
        "dft_full":        -1 + 2 * np.arange(K) / K,  # orthogonal DFT beams, u in [-1, 1)
    }


def beam_gains(D, idx, u_beams, sign=+1, n_sub=1, bw=100e6, chunk=2000):
    """|w_k^H h|^2 for users idx. h built per path with DeepMIMO amplitude sqrt(P_lin)
    (the 1/sqrt(N_sub) factor is a constant and omitted). n_sub>1 averages the gain
    over n_sub subcarriers spanning bw (wideband label)."""
    W = manual_sv(u_beams, N_ANT, sign) / np.sqrt(N_ANT)            # (N, K)
    f = (np.arange(n_sub) - (n_sub - 1) / 2) * (bw / n_sub) if n_sub > 1 else np.zeros(1)
    out = np.empty((len(idx), len(u_beams)), np.float64)
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        P = 10 ** (D["power"][j] / 10)                                 # dBW -> W
        amp = np.sqrt(np.nan_to_num(P, nan=0.0))
        ph = np.radians(np.nan_to_num(D["phase"][j]))
        u = np.sin(np.radians(np.nan_to_num(D["aod_el"][j], nan=90))) * \
            np.sin(np.radians(np.nan_to_num(D["aod_az"][j])))        # (B, L)  y-axis ULA
        tau = np.nan_to_num(D["delay"][j]) if "delay" in D else np.zeros_like(amp)
        H = np.zeros((len(j), n_sub, N_ANT), np.complex128)
        for l in range(amp.shape[1]):
            coef = (amp[:, l] * np.exp(1j * ph[:, l]))[:, None] * \
                np.exp(-2j * np.pi * f[None, :] * tau[:, l][:, None])  # (B, S)
            a = np.exp(sign * 1j * np.pi * np.arange(N_ANT)[None, :] * u[:, l][:, None])  # (B, N)
            H += coef[:, :, None] * a[:, None, :]
        G = np.abs(H @ W.conj()) ** 2                                # (B, S, K)
        out[s:s + chunk] = G.mean(1)
    return out


def label_study(D, idx, los, u_geo, sign, out_dir):
    res = {}
    print(f"\n[C] Beam labels on {len(idx):,} random users")
    print(f"    users outside +-60 deg (|u_geo| > sin60): {np.mean(np.abs(u_geo[idx]) > np.sin(np.radians(60)))*100:.1f}%")
    res["pct_outside_60"] = float(np.mean(np.abs(u_geo[idx]) > np.sin(np.radians(60))) * 100)
    labels = {}
    for name, ub in codebooks().items():
        for n_sub in (1, 64):
            G = beam_gains(D, idx, ub, sign=sign, n_sub=n_sub)
            Gs = np.sort(G, 1)
            lab = G.argmax(1)
            tie = np.mean(np.isclose(Gs[:, -1], Gs[:, -2], rtol=1e-9, atol=0.0))
            key = f"{name}|{'narrowband' if n_sub == 1 else 'wideband64'}"
            labels[key] = lab
            hist = np.bincount(lab, minlength=K)
            l_mask = los[idx]
            spacing = 2 / K if name == "dft_full" else np.nan
            match = np.nan
            if name == "dft_full" and l_mask.any():
                # u is periodic with period 2 for half-wavelength spacing (u=-1 == u=+1)
                du = np.abs(((ub[lab[l_mask]] - u_geo[idx][l_mask] + 1) % 2) - 1)
                match = float(np.mean(du <= spacing / 2 + 1e-9) * 100)
            res[key] = {"hist": hist.tolist(), "exact_tie_pct": float(tie * 100),
                        "los_beam_matches_geometry_pct": match,
                        "median_top1_top2_margin_db": float(np.median(
                            10 * np.log10(Gs[:, -1] / np.maximum(Gs[:, -2], 1e-30))))}
            print(f"    {key:<32} beams used {np.sum(hist > 0):2d}/32   max share "
                  f"{hist.max()/len(lab)*100:5.1f}%   ties {tie*100:5.2f}%"
                  + (f"   LoS beam==geometry {match:5.1f}%" if not np.isnan(match) else ""))
    a = labels["dft_full|narrowband"]
    b = labels["dft_full|wideband64"]
    res["narrow_vs_wide_agreement_pct"] = float(np.mean(a == b) * 100)
    print(f"    narrowband vs wideband DFT label agreement: {res['narrow_vs_wide_agreement_pct']:.1f}%")
    return res, labels


def plots(D, idx, labels, u_geo, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rx, tx = D["rx_pos"], D["tx_pos"].ravel()
    fig, ax = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    sc = ax[0].scatter(rx[idx, 0], rx[idx, 1], c=u_geo[idx], s=1, cmap="coolwarm")
    fig.colorbar(sc, ax=ax[0], label="geometric u = sin(zen) sin(az)")
    for a_, key in zip(ax[1:], ["dft_full|narrowband", "angle_grid_+-60|narrowband"]):
        sc = a_.scatter(rx[idx, 0], rx[idx, 1], c=labels[key], s=1, cmap="turbo", vmin=0, vmax=K - 1)
        a_.set_title(key, fontsize=9)
        fig.colorbar(sc, ax=a_, label="best beam")
    for a_ in ax:
        a_.plot(tx[0], tx[1], "k^", ms=9)
        a_.set_xlabel("x (m)")
    ax[0].set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "beam_map.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--out", default="results/geometry_check")
    args = ap.parse_args()
    out_dir = os.path.join(args.out, args.scene)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading {args.scene} from {args.raw_dir}")
    D = load_scene(args.raw_dir, args.scene)
    report = {"scene": args.scene}

    report["A_geometry"], los, az_geo, zen_geo, _ = geometry_check(D)
    report["B_steering"] = steering_check()
    u_geo = np.sin(np.radians(zen_geo)) * np.sin(np.radians(az_geo))

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(D["rx_pos"]), min(args.n_sample, len(D["rx_pos"])), replace=False))
    # h and w are built with the same manual steering model, so they are mutually
    # consistent. Whether that model matches DeepMIMO's native channel is checked
    # separately against native channels for a few users (next step).
    sign = +1
    report["C_labels"], labels = label_study(D, idx, los, u_geo, sign, out_dir)
    plots(D, idx, labels, u_geo, out_dir)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved {out_dir}/report.json and beam_map.png")


if __name__ == "__main__":
    main()