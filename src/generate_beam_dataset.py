"""
Per-user beam-gain dataset (Sections 3.1 and 3.2).

  * DeepMIMO 4.0.5 channels of scenario O1_28 for one transmitter set and one receiver set.
  * Two base-station panels, each a 32-element half-wavelength ULA, facing south (rotation
    [0, 0, -90]) and north ([0, 0, +90]); each panel radiates into its front half-space only.
  * DFT codebook (2): u_b = -1 + 2b/32, w_b = a(u_b) / sqrt(32), b = 0 ... 31.
  * OFDM grid of 512 subcarriers over 100 MHz; gains averaged in linear power over 64 uniformly
    spaced subcarriers. Stored quantity (4): G_b = 10 log10(N_sc mean_k |w_b^H h_k|^2) in dB,
    the beamformed channel gain relative to a 0 dBW isotropic transmitter. No transmit power,
    noise or SNR is stored; the SNR is computed later with link_budget.py.

Built-in validation (the dataset is marked VALID only if all pass):
  V1 independent closed-form recomputation on random users: gain error and best-beam agreement
  V2 coherent upper bound 10^(G_b/10) <= 32 (sum_l sqrt(P_l))^2 for every user and panel
  V3 coverage: users without any path are recorded (covered flag)
  V4 best-beam statistics and stability over neighbouring grid points

Outputs: data/processed/<tag>.npz and .json, results/generator_validation/<tag>.json
Usage (project root):
  python src/generate_beam_dataset.py --max-users 20000      # quick test
  python src/generate_beam_dataset.py --tx-set 6 --rx-set 0  # full dataset for one pair
"""
import argparse
import contextlib
import datetime
import hashlib
import importlib
import io
import json
import os
import platform
import time

import numpy as np

import deepmimo

# ----------------------------------------------------------------- configuration
N_ANT = 32
U_DFT = -1 + 2 * np.arange(N_ANT) / N_ANT
PANELS = [("south", -90), ("north", 90)]          # index 0 = south, 1 = north
FOV = [180, 180]
N_SC = 512
BW = 100e6
N_LABEL_SC = 64
SUBCARRIERS = np.arange(0, N_SC, N_SC // N_LABEL_SC)
K_STRONGEST = 4
C0 = 299_792_458.0

SCHEMA = {
    "user_idx": "index of the user in the DeepMIMO RX set (int32)",
    "rx_pos": "UE position x, y, z in metres (float32, [U,3])",
    "grid_ix, grid_iy": "integer grid coordinates (0.2 m spacing in O1 r000)",
    "gain_db": "G_b in dB, [U, 2 panels, 32 beams] (float32); NaN = panel has no path",
    "n_paths_panel": "paths inside each panel's FoV, [U,2] (int8)",
    "best_panel, best_beam": "argmax of gain_db over all 64 (panel, beam) pairs (meaningless if not covered)",
    "covered": "True if at least one panel receives a path (uncovered users: best_gain_db = -inf)",
    "best_gain_db": "max gain_db (float32)",
    "margin_db": "best minus second-best of the 64 (panel, beam) gains (float32)",
    "los_*": "LoS path: power_dbw, aod_az_deg, aod_zen_deg, delay_ns (NaN if no LoS)",
    "strong_*": f"{K_STRONGEST} strongest paths by power: power_dbw, aod_az_deg, aod_zen_deg, "
                "delay_ns, inter (DeepMIMO interaction code), [U,K]",
    "total_power_dbw": "incoherent sum of all path powers (dBW, 0 dBW TX reference)",
    "rms_delay_spread_ns": "power-weighted RMS delay spread over all paths",
    "n_paths": "total valid paths (int8)",
}


def block_downloads():
    mod = importlib.import_module("deepmimo.datasets.load")

    def _no(*a, **k):
        raise RuntimeError("Download blocked: local scenario not found.")
    mod.download = _no


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def chan_params(gamma):
    p = deepmimo.ChannelParameters()
    p["bs_antenna"]["shape"] = np.array([N_ANT, 1])
    p["bs_antenna"]["spacing"] = 0.5
    p["bs_antenna"]["rotation"] = np.array([0, 0, gamma])
    p["ue_antenna"]["shape"] = np.array([1, 1])
    p["ofdm"]["subcarriers"] = N_SC
    p["ofdm"]["bandwidth"] = BW
    p["ofdm"]["selected_subcarriers"] = SUBCARRIERS
    p["doppler"] = 0
    p["freq_domain"] = 1
    p["num_paths"] = 25
    return p


W = np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)   # [N, B]


def gains_db_from_H(H):
    """H [U, N_ant, K] -> G_b dB [U, B] = 10log10(N_sc * mean_k |w_b^H h_k|^2); NaN if zero."""
    G = N_SC * (np.abs(np.einsum("unk,nb->ubk", H.conj(), W)) ** 2).mean(2)
    with np.errstate(divide="ignore"):
        out = 10 * np.log10(G)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def native_panel_gains(ds, idxs, gamma):
    p = chan_params(gamma)
    sub = ds.trim(idxs=idxs)
    sub.set_channel_params(p)                 # rotation BEFORE FoV trim (verified requirement)
    subF = sub.trim(bs_fov=FOV)
    pw = np.asarray(subF["power"])
    n_kept = (~np.isnan(pw)).sum(1).astype(np.int8) if pw.ndim == 2 and pw.shape[1] else \
        np.zeros(len(idxs), np.int8)
    if n_kept.sum() == 0:              # every user in this chunk is behind the panel
        return np.full((len(idxs), N_ANT), np.nan, np.float32), n_kept
    with contextlib.redirect_stderr(io.StringIO()):        # silence DeepMIMO progress bars
        H = np.asarray(subF.compute_channels(p))
    H = H.reshape(len(idxs), -1, N_ANT, len(SUBCARRIERS))[:, 0]
    return gains_db_from_H(H), n_kept


def manual_panel_gains(P, ph, az, zen, tau, gamma):
    """Independent closed-form model (no DeepMIMO code). Arrays [U, L] in raw units."""
    valid = ~np.isnan(P)
    local = wrap(np.nan_to_num(az) - gamma)
    mask = valid & (np.abs(local) <= 90.0)
    u = np.sin(np.radians(np.nan_to_num(zen))) * np.sin(np.radians(local))
    amp = np.where(mask, np.sqrt(10 ** (np.nan_to_num(P, nan=-400) / 10) / N_SC)
                   * np.exp(1j * np.radians(np.nan_to_num(ph))), 0)
    A = np.exp(1j * np.pi * np.arange(N_ANT)[None, None, :] * u[:, :, None])
    F = np.exp(-2j * np.pi * SUBCARRIERS[None, None, :] * BW * np.nan_to_num(tau)[:, :, None] / N_SC)
    H = np.einsum("ul,uln,ulk->unk", amp, A, F)
    bound = N_ANT * np.where(mask, np.sqrt(10 ** (np.nan_to_num(P, nan=-400) / 10)), 0).sum(1) ** 2
    return gains_db_from_H(H), mask, bound


def path_features(P, az, zen, tau, inter):
    U = P.shape[0]
    valid = ~np.isnan(P)
    f = {"n_paths": valid.sum(1).astype(np.int8)}
    lin = np.where(valid, 10 ** (np.nan_to_num(P, nan=-400) / 10), 0.0)
    tot = lin.sum(1)
    with np.errstate(divide="ignore"):
        f["total_power_dbw"] = np.where(tot > 0, 10 * np.log10(tot), np.nan).astype(np.float32)
    w = lin / np.maximum(tot[:, None], 1e-300)
    t = np.where(valid, np.nan_to_num(tau), 0.0)
    first = np.where(valid, t, np.inf).min(1)
    ex = np.where(valid, t - first[:, None], 0.0)
    mu = (w * ex).sum(1)
    f["rms_delay_spread_ns"] = (np.sqrt((w * (ex - mu[:, None]) ** 2).sum(1)) * 1e9).astype(np.float32)
    is_los = (inter[:, 0] == 0) & valid[:, 0]
    for name, arr, scale in [("power_dbw", P, 1), ("aod_az_deg", az, 1), ("aod_zen_deg", zen, 1),
                             ("delay_ns", tau, 1e9)]:
        f[f"los_{name}"] = np.where(is_los, arr[:, 0] * scale, np.nan).astype(np.float32)
    order = np.argsort(np.where(valid, -np.nan_to_num(P, nan=-400), np.inf), axis=1)[:, :K_STRONGEST]
    take = lambda a: np.take_along_axis(a, order, 1)
    for name, arr, scale in [("power_dbw", P, 1), ("aod_az_deg", az, 1), ("aod_zen_deg", zen, 1),
                             ("delay_ns", tau, 1e9), ("inter", inter, 1)]:
        f[f"strong_{name}"] = (take(arr) * scale).astype(np.float32)
    return f


def grid_index(rx):
    xs = np.unique(np.round(rx[:, 0], 3))
    ys = np.unique(np.round(rx[:, 1], 3))
    ix = np.searchsorted(xs, np.round(rx[:, 0], 3))
    iy = np.searchsorted(ys, np.round(rx[:, 1], 3))
    return ix.astype(np.int32), iy.astype(np.int32)


# ----------------------------------------------------------------- main generation
def generate(ds, user_idx, chunk=5000, verbose=True):
    U = len(user_idx)
    gain = np.full((U, 2, N_ANT), np.nan, np.float32)
    npan = np.zeros((U, 2), np.int8)
    t0 = time.time()
    for s in range(0, U, chunk):
        idx = user_idx[s:s + chunk]
        for pi, (_, gamma) in enumerate(PANELS):
            gain[s:s + chunk, pi], npan[s:s + chunk, pi] = native_panel_gains(ds, idx, gamma)
        if verbose:
            done = min(s + chunk, U)
            eta = (time.time() - t0) / done * (U - done)
            print(f"  {done:>7,}/{U:,} users  ({(time.time()-t0)/60:5.1f} min elapsed, "
                  f"~{eta/60:4.1f} min left)", flush=True)
    return gain, npan


def labels(gain):
    flat = np.where(np.isnan(gain), -np.inf, gain).reshape(len(gain), -1)    # [U, 64]
    order = np.argsort(-flat, axis=1)
    best, second = order[:, 0], order[:, 1]
    bg = flat[np.arange(len(flat)), best]
    sg = flat[np.arange(len(flat)), second]
    return (best // N_ANT).astype(np.int8), (best % N_ANT).astype(np.int8), \
        bg.astype(np.float32), (bg - sg).astype(np.float32), flat


def validate(ds_arrays, user_idx, gain, npan, best_panel, best_beam, best_gain, flat, ix, iy,
             n_check=400, seed=0):
    rep = {}
    P, ph, az, zen, tau = ds_arrays
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(user_idx), min(n_check, len(user_idx)), replace=False))
    u_sel = user_idx[sel]

    # V1 independent recomputation
    v1 = {}
    for pi, (name, gamma) in enumerate(PANELS):
        gm, mask, _ = manual_panel_gains(P[u_sel], ph[u_sel], az[u_sel], zen[u_sel], tau[u_sel], gamma)
        gs = gain[sel, pi]
        has = ~np.all(np.isnan(gs), 1)
        same_cov = bool(np.array_equal(has, ~np.all(np.isnan(gm), 1)))
        npath_ok = bool(np.array_equal(npan[sel, pi], mask.sum(1).astype(np.int8)))
        rel = gs[has] >= (np.nanmax(gs[has], 1, keepdims=True) - 40)   # beams within 40 dB of best
        err = np.abs(gs[has] - gm[has])[rel]
        lab = np.nanargmax(np.where(np.isnan(gs[has]), -np.inf, gs[has]), 1) == \
            np.nanargmax(np.where(np.isnan(gm[has]), -np.inf, gm[has]), 1)
        v1[name] = {"users": int(has.sum()), "same_coverage": same_cov, "path_count_match": npath_ok,
                    "max_abs_err_db": float(err.max()) if err.size else 0.0,
                    "p99_abs_err_db": float(np.percentile(err, 99)) if err.size else 0.0,
                    "label_agreement_pct": float(lab.mean() * 100) if lab.size else 100.0}
    v1["PASS"] = all(v["same_coverage"] and v["path_count_match"] and v["max_abs_err_db"] < 0.01
                     and v["label_agreement_pct"] == 100.0 for k, v in v1.items() if k != "PASS")
    rep["V1_independent_recomputation"] = v1

    # V2 coherent upper bound for ALL users and both panels (chunked)
    worst, viol = -np.inf, 0
    for s in range(0, len(user_idx), 20000):
        u = user_idx[s:s + 20000]
        for pi, (_, gamma) in enumerate(PANELS):
            valid = ~np.isnan(P[u])
            mask = valid & (np.abs(wrap(np.nan_to_num(az[u]) - gamma)) <= 90.0)
            bound = N_ANT * np.where(mask, np.sqrt(10 ** (np.nan_to_num(P[u], nan=-400) / 10)), 0).sum(1) ** 2
            g = gain[s:s + 20000, pi]
            has = bound > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                excess = np.nanmax(g[has], 1) - 10 * np.log10(bound[has])
            if excess.size:
                worst = max(worst, float(np.nanmax(excess)))
                viol += int(np.sum(excess > 1e-3))
    rep["V2_coherent_bound"] = {"max_excess_over_bound_db": worst, "violations": viol, "PASS": viol == 0}

    # V3 coverage / sanity
    # users with no path in either panel are recorded as uncovered (covered=False), not an error:
    # e.g. a base station at the end of the street, or users behind both panels
    covered = ~np.all(np.isnan(gain.reshape(len(gain), -1)), 1)
    no_cov = int((~covered).sum())
    rep["V3_coverage"] = {"users_without_any_path": no_cov,
                          "uncovered_pct": float(no_cov / len(gain) * 100),
                          "panels_with_any_path_pct": {PANELS[i][0]: float(np.mean(npan[:, i] > 0) * 100) for i in range(2)},
                          "nan_in_best_gain_of_covered": int(np.sum(~np.isfinite(best_gain[covered]))),
                          "panel_share_pct": {PANELS[i][0]: float(np.mean(best_panel == i) * 100) for i in range(2)},
                          "users_served_by_both_panels_pct": float(np.mean((npan > 0).all(1)) * 100),
                          "best_gain_db_p1_p50_p99": [float(v) for v in np.percentile(best_gain[np.isfinite(best_gain)], [1, 50, 99])]}
    rep["V3_coverage"]["PASS"] = bool(rep["V3_coverage"]["nan_in_best_gain_of_covered"] == 0 and covered.any())

    # V4 label statistics and spatial stability
    lab = best_panel.astype(int) * N_ANT + best_beam
    h = np.bincount(lab[covered], minlength=2 * N_ANT) / max(covered.sum(), 1)
    ent = float(-(h[h > 0] * np.log2(h[h > 0])).sum())
    grid = {(a, b): i for i, (a, b) in enumerate(zip(ix.tolist(), iy.tolist()))}
    stab = {}
    for dname, (dx, dy) in {"x": (1, 0), "y": (0, 1)}.items():
        pairs = [(i, grid[(a + dx, b + dy)]) for i, (a, b) in enumerate(zip(ix.tolist(), iy.tolist()))
                 if (a + dx, b + dy) in grid and covered[i] and covered[grid[(a + dx, b + dy)]]]
        if not pairs:
            continue
        pi_, pj = np.array(pairs).T
        ch = lab[pi_] != lab[pj]
        loss = flat[pi_, lab[pi_]] - flat[pi_, lab[pj]]
        loss = loss[np.isfinite(loss)]
        stab[dname] = {"pairs": len(pairs), "label_change_pct": float(ch.mean() * 100),
                       "stale_loss_db_mean": float(loss.mean()),
                       "stale_loss_gt3db_pct": float(np.mean(loss > 3) * 100)}
    rep["V4_labels"] = {"entropy_bits_of_6": ent, "max_share_pct": float(h.max() * 100),
                        "labels_used": int((h > 0).sum()), "stability_0p2m": stab}
    rep["VALID"] = bool(v1["PASS"] and rep["V2_coherent_bound"]["PASS"] and rep["V3_coverage"]["PASS"])
    return rep


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(ds, args, scen_params=None):
    rx_all = np.asarray(ds["rx_pos"])
    n_all = len(rx_all)
    user_idx = np.arange(n_all if args.max_users is None else min(args.max_users, n_all), dtype=np.int64)
    print(f"\nGenerating {len(user_idx):,} of {n_all:,} users, panels {PANELS}, "
          f"{len(SUBCARRIERS)}/{N_SC} subcarriers @ {BW/1e6:.0f} MHz")
    gain, npan = generate(ds, user_idx, chunk=args.chunk)
    best_panel, best_beam, best_gain, margin, flat = labels(gain)

    P = np.asarray(ds["power"], dtype=np.float64)
    ph = np.asarray(ds["phase"], dtype=np.float64)
    az = np.asarray(ds["aod_az"], dtype=np.float64)
    zen = np.asarray(ds["aod_el"], dtype=np.float64)          # zenith (verified)
    tau = np.asarray(ds["delay"], dtype=np.float64)
    inter = np.asarray(ds["inter"], dtype=np.float64)
    feats = path_features(P[user_idx], az[user_idx], zen[user_idx], tau[user_idx], inter[user_idx])
    rx = rx_all[user_idx].astype(np.float32)
    ix, iy = grid_index(rx_all.astype(np.float64))
    ix, iy = ix[user_idx], iy[user_idx]

    print("\nValidating ...")
    rep = validate((P, ph, az, zen, tau), user_idx, gain, npan, best_panel, best_beam,
                   best_gain, flat, ix, iy, n_check=args.n_check)
    for k, v in rep.items():
        print(f"  {k}: {json.dumps(v, default=float)}")

    tag = args.tag or (f"{args.scen}_tx{args.tx_set}_rx{args.rx_set}_beamgains_v1"
                       + ("" if args.max_users is None else f"_first{len(user_idx)}"))
    os.makedirs(args.out_dir, exist_ok=True)
    npz = os.path.join(args.out_dir, tag + ".npz")
    np.savez(npz, user_idx=user_idx.astype(np.int32), rx_pos=rx, grid_ix=ix, grid_iy=iy,
             gain_db=gain, n_paths_panel=npan, best_panel=best_panel, best_beam=best_beam,
             best_gain_db=best_gain, margin_db=margin,
             covered=~np.all(np.isnan(gain.reshape(len(gain), -1)), 1), **feats)
    meta = {
        "tag": tag, "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "VALID": rep["VALID"], "npz_sha256": sha256_file(npz),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "software": {"deepmimo": deepmimo.__version__, "numpy": np.__version__,
                     "python": platform.python_version()},
        "scenario": {"name": args.scen, "tx_set": args.tx_set, "rx_set": args.rx_set,
                     "tx_set_original_name": scen_params.get("tx_name") if scen_params else None,
                     "n_users_total": int(n_all), "n_users_generated": int(len(user_idx))},
        "array": {"type": "ULA", "n_ant": N_ANT, "spacing_wavelengths": 0.5,
                  "deepmimo_shape": [N_ANT, 1], "element_pattern": "isotropic",
                  "panels": {n: {"rotation_deg": [0, 0, g], "boresight_global_az_deg": g,
                                 "fov_deg": FOV} for n, g in PANELS},
                  "fov_note": "rotation set via set_channel_params BEFORE trim(bs_fov)"},
        "codebook": {"type": "DFT", "u_b": "-1 + 2b/32", "w_b": "a(u_b)/sqrt(32)",
                     "a(u)": "exp(+j*pi*n*u), n=0..31",
                     "local_u": "sin(zenith) * sin(global_az - panel_rotation_gamma)",
                     "beam_global_az_deg_at_horizon": "asin(u_b) + gamma"},
        "ofdm": {"simulation_bandwidth_hz": BW, "n_subcarriers": N_SC,
                 "selected_subcarriers": SUBCARRIERS.tolist(), "averaging": "linear power",
                 "raytracing_waveform_bandwidth_hz": 1e6,
                 "note": "100 MHz grid is a simulation choice; ray-traced path gains assumed "
                         "frequency-flat across it; no ISI (CP >= delay spread assumed)"},
        "power_reference": {"definition": "G_b = 10log10(N_sc * mean_k |w_b^H h_k|^2) dB",
                            "meaning": "beamformed channel gain relative to a 0 dBW isotropic "
                                       "transmitter (path powers = -FSPL - ~0.14 dB/km, verified)",
                            "no_snr_stored": True},
        "conventions": {"aod_az": "global, atan2(dy,dx), deg", "aod_el": "zenith angle, deg",
                        "delay": "absolute time of arrival, s"},
        "schema": SCHEMA, "validation": rep,
    }
    with open(os.path.join(args.out_dir, tag + ".json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    os.makedirs("results/generator_validation", exist_ok=True)
    with open(os.path.join("results/generator_validation", tag + ".json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\nSaved {npz}  ({os.path.getsize(npz)/1e6:.1f} MB)  VALID={rep['VALID']}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="o1_28")
    ap.add_argument("--scen-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--tx-set", type=int, default=3)
    ap.add_argument("--rx-set", type=int, default=0)
    ap.add_argument("--max-users", type=int, default=None, help="first N users only (test run)")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--n-check", type=int, default=400)
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    block_downloads()
    params = json.load(open(os.path.join(args.scen_dir, "params.json")))
    tx_name = None
    for v in params.get("txrx_sets", {}).values():
        if isinstance(v, dict) and v.get("id") == args.tx_set and v.get("is_tx"):
            tx_name = v.get("name")
    print(f"Loading {args.scen}: TX set {args.tx_set} ({tx_name}) / RX set {args.rx_set} ...")
    ds = deepmimo.load(args.scen, tx_sets={args.tx_set: [0]}, rx_sets={args.rx_set: "all"},
                       max_paths=25)
    run(ds, args, {"tx_name": tx_name})


if __name__ == "__main__":
    main()
