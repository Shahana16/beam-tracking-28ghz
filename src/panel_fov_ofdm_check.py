"""
Panel orientation, field of view and OFDM assumptions (Sections 3.1 and 3.2), checked before
the dataset design was fixed.

 [1] DeepMIMO rotation: which global direction is boresight and which is the array axis.
 [2] DeepMIMO field of view: which azimuths are kept with bs_fov = [180, 180].
 [3] Two panels on real data: the paths kept are exactly those in the front half-space, and the
     DeepMIMO channel after trimming equals the manual channel with that mask.
 [4] Delays at 100 MHz / 512 subcarriers: maximum delay against the symbol duration, dropped
     paths, RMS delay spread, 64 against 512 subcarriers, linear-power against dB averaging.

Run (project root):  python src/panel_fov_ofdm_check.py
"""
import argparse
import importlib
import json
import os

import numpy as np

import deepmimo
from deepmimo.generator.geometry import _apply_fov_batch, _rotate_angles_batch

N_ANT, N_SC_DEFAULT = 32, 512
U_DFT = -1 + 2 * np.arange(N_ANT) / N_ANT
PANELS = {"south": np.array([0, 0, -90]), "north": np.array([0, 0, 90])}
FOV = [180, 180]


def block_downloads():
    mod = importlib.import_module("deepmimo.datasets.load")

    def _no(*a, **k):
        raise RuntimeError("Download blocked.")
    mod.download = _no


def wrap(a):
    return (a + 180) % 360 - 180


# ------------------------------------------------------------------ [1] rotation
def check_rotation():
    print("\n[1] DeepMIMO rotation semantics (probe directions, zenith 90 deg)")
    az = np.arange(-180, 180, 1.0)
    theta = np.full((1, len(az)), 90.0)      # DeepMIMO's rotation takes DEGREES in,
    phi = az[None, :]                        # returns RADIANS (verified in its source)
    out = {}
    for g in [0, -90, 90, 180]:
        th_r, ph_r = _rotate_angles_batch(np.array([0, 0, g]), theta, phi)
        ph_local = np.degrees(np.asarray(ph_r)).ravel()
        bore = az[np.argmin(np.abs(wrap(ph_local)))]
        axis_plus = az[np.argmin(np.abs(wrap(ph_local - 90)))]
        zen_change = float(np.max(np.abs(np.asarray(th_r).ravel() - np.pi / 2)))
        out[str(g)] = {"boresight_global_az": float(bore), "array_axis_plus_end_global_az": float(axis_plus),
                       "max_zenith_change_rad": zen_change}
        print(f"    rotation [0,0,{g:>4}]: boresight (local phi=0) at global az {bore:7.1f} deg; "
              f"array +axis end at {axis_plus:7.1f} deg; zenith changed by {zen_change:.1e}")
    return out


# ------------------------------------------------------------------ [2] FoV
def check_fov():
    print("\n[2] DeepMIMO FoV semantics, bs_fov=[180,180] (probe azimuths, zenith 60/90/120 deg)")
    out = {}
    az = np.arange(-180, 180, 5.0)
    for name, rot in PANELS.items():
        rows = {}
        for zen in [60, 90, 120]:
            theta = np.full((1, len(az)), float(zen))   # degrees in
            phi = az[None, :]
            th_r, ph_r = _rotate_angles_batch(rot, theta, phi)
            keep = np.asarray(_apply_fov_batch(np.array(FOV), th_r, ph_r)).ravel()
            kept = az[keep]
            rows[str(zen)] = {"n_kept": int(keep.sum()), "kept_min": float(kept.min()) if len(kept) else None,
                              "kept_max": float(kept.max()) if len(kept) else None,
                              "kept_global_az": kept.tolist()}
        out[name] = rows
        r = rows["90"]
        print(f"    {name} panel {rot.tolist()}: kept {r['n_kept']}/{len(az)} probe azimuths, "
              f"range [{r['kept_min']}, {r['kept_max']}] deg (zenith 90); "
              f"same at zenith 60/120: {rows['60']['kept_global_az'] == rows['120']['kept_global_az'] == r['kept_global_az']}")
    return out


# ------------------------------------------------------------------ helpers
def chan_params(rot, n_sc, bw, subcarriers):
    p = deepmimo.ChannelParameters()
    p["bs_antenna"]["shape"] = np.array([N_ANT, 1])
    p["bs_antenna"]["spacing"] = 0.5
    p["bs_antenna"]["rotation"] = rot
    p["ue_antenna"]["shape"] = np.array([1, 1])
    p["ofdm"]["subcarriers"] = n_sc
    p["ofdm"]["bandwidth"] = bw
    p["ofdm"]["selected_subcarriers"] = np.asarray(subcarriers)
    p["doppler"] = 0
    p["freq_domain"] = 1
    p["num_paths"] = 25
    return p


def fov_trimmed(ds, idxs, rot, p):
    sub = ds.trim(idxs=idxs)
    sub.set_channel_params(p)            # rotation must be set BEFORE the FoV trim
    return sub.trim(bs_fov=FOV)


def beam_gains(H):
    """H [U, N_ant, K] -> mean over subcarriers of |w_b^H h_k|^2 (LINEAR), [U, B]."""
    W = np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)
    return (np.abs(np.einsum("unk,nb->ubk", H.conj(), W)) ** 2).mean(2)


def native(sub, p, n_users, k):
    H = np.asarray(sub.compute_channels(p))
    return H.reshape(n_users, -1, N_ANT, k)[:, 0]


# ------------------------------------------------------------------ [3] real data
def check_panels(ds, idxs, bw, n_sc):
    print(f"\n[3] Real data: FoV trim per panel on {len(idxs)} users")
    out = {}
    az = np.asarray(ds["aod_az"])[idxs]
    zen = np.asarray(ds["aod_el"])[idxs]
    P = np.asarray(ds["power"])[idxs]
    ph = np.asarray(ds["phase"])[idxs]
    tau = np.asarray(ds["delay"])[idxs]
    valid = ~np.isnan(P)
    dy = np.asarray(ds["rx_pos"])[idxs, 1] - np.asarray(ds["tx_pos"]).reshape(-1)[1]
    sc = np.array([0, 37, 256, 511])
    for name, rot in PANELS.items():
        g = rot[2]
        p = chan_params(rot, n_sc, bw, sc)
        subF = fov_trimmed(ds, idxs, rot, p)
        # expected mask: global az within +-90 deg of boresight (= g), inclusive
        local = wrap(az - g)
        exp_mask = valid & (np.abs(local) <= 90)
        P_kept = np.asarray(subF["power"])
        n_kept = (~np.isnan(P_kept)).sum(1)
        pw_kept = np.nansum(10 ** (P_kept / 10), 1)
        pw_exp = np.nansum(np.where(exp_mask, 10 ** (P / 10), 0), 1)
        cnt_ok = float(np.mean(n_kept == exp_mask.sum(1)) * 100)
        pw_err = float(np.nanmax(np.abs(pw_kept - pw_exp) / np.maximum(pw_exp, 1e-300)))
        los_kept = exp_mask[:, 0]
        front_side = (dy < 0) if name == "south" else (dy > 0)
        # manual channel with expected mask, local u = sin(zen) sin(az_local)
        u = np.sin(np.radians(zen)) * np.sin(np.radians(local))
        amp = np.where(exp_mask, np.sqrt(np.nan_to_num(10 ** (P / 10)) / n_sc)
                       * np.exp(1j * np.radians(np.nan_to_num(ph))), 0)
        A = np.exp(1j * np.pi * np.arange(N_ANT)[None, None, :] * np.nan_to_num(u)[:, :, None])
        F = np.exp(-2j * np.pi * sc[None, None, :] * bw * np.nan_to_num(tau)[:, :, None] / n_sc)
        Hm = np.einsum("ul,uln,ulk->unk", amp, A, F)
        Hn = native(subF, p, len(idxs), len(sc))
        nz = np.linalg.norm(Hn.reshape(len(idxs), -1), axis=1) > 0
        rel = np.linalg.norm((Hn - Hm).reshape(len(idxs), -1), axis=1)[nz] / \
            np.linalg.norm(Hn.reshape(len(idxs), -1), axis=1)[nz]
        same = beam_gains(Hn)[nz].argmax(1) == beam_gains(Hm)[nz].argmax(1)
        # global pointing of selected beams (zenith 90)
        point = {int(b): float(wrap(np.degrees(np.arcsin(U_DFT[b])) + g)) for b in [1, 8, 16, 24, 31]}
        r = {"rotation": rot.tolist(), "path_count_match_pct": cnt_ok, "kept_power_max_rel_err": pw_err,
             "users_with_no_paths_pct": float(np.mean(n_kept == 0) * 100),
             "LoS_kept_on_front_side_pct": float(np.mean(los_kept[front_side]) * 100) if front_side.any() else None,
             "LoS_kept_on_back_side_pct": float(np.mean(los_kept[~front_side]) * 100) if (~front_side).any() else None,
             "native_vs_manual_rel_err_max": float(rel.max()) if len(rel) else None,
             "best_beam_agreement_pct": float(same.mean() * 100) if len(same) else None,
             "beam_global_azimuth_deg": point}
        r["PASS"] = bool(cnt_ok == 100 and pw_err < 1e-6 and r["native_vs_manual_rel_err_max"] is not None
                         and r["native_vs_manual_rel_err_max"] < 1e-3 and r["best_beam_agreement_pct"] == 100)
        out[name] = r
        print(f"    {name:<5} {rot.tolist()}: kept-path count matches expectation for {cnt_ok:.1f}% of users, "
              f"kept power rel err {pw_err:.1e}")
        print(f"          LoS kept: front-side users {r['LoS_kept_on_front_side_pct']}%, "
              f"back-side users {r['LoS_kept_on_back_side_pct']}%;  users left with no paths "
              f"{r['users_with_no_paths_pct']:.1f}%")
        print(f"          native (after FoV) vs manual: max rel err {r['native_vs_manual_rel_err_max']:.1e}, "
              f"best-beam agreement {r['best_beam_agreement_pct']:.0f}%")
        print(f"          beam -> global azimuth (deg): {point}   -> {'PASS' if r['PASS'] else 'FAIL'}")
    return out


# ------------------------------------------------------------------ [4] delay / OFDM
def check_ofdm(ds, idxs_small, bw, n_sc, n_label=64):
    print(f"\n[4] Delay / OFDM assumptions at the simulation grid: BW={bw/1e6:.0f} MHz, N={n_sc} "
          f"(raw ray-tracing waveform bandwidth is NOT used)")
    ts = 1 / bw
    T_sym = n_sc * ts
    D = np.asarray(ds["delay"])
    P = np.asarray(ds["power"])
    valid = ~np.isnan(D)
    dmax = float(np.nanmax(D))
    drop = float(np.mean((D[valid] / ts) >= n_sc) * 100)
    first = np.nanmin(D, 1)
    excess = D - first[:, None]
    w = np.where(valid, 10 ** (np.nan_to_num(P, nan=-400) / 10), 0)
    w = w / w.sum(1, keepdims=True)
    mean_ex = (w * np.nan_to_num(excess)).sum(1)
    rms = np.sqrt((w * (np.nan_to_num(excess) - mean_ex[:, None]) ** 2).sum(1))
    pct = lambda x: np.percentile(x, [5, 50, 95]).tolist()
    out = {"bandwidth_hz": bw, "n_subcarriers": n_sc, "sample_period_s": ts, "symbol_duration_s": T_sym,
           "subcarrier_spacing_hz": bw / n_sc, "max_abs_delay_s": dmax,
           "max_excess_delay_s": float(np.nanmax(excess)),
           "paths_dropped_by_deepmimo_pct": drop,
           "rms_delay_spread_s_p5_p50_p95": pct(rms),
           "coherence_bw_hz_approx_1_over_5rms_p5_p50_p95": pct(1 / (5 * np.maximum(rms, 1e-12)))}
    print(f"    symbol duration {T_sym*1e6:.2f} us; max absolute delay {dmax*1e6:.2f} us; "
          f"max excess delay {out['max_excess_delay_s']*1e6:.2f} us; paths DeepMIMO would drop: {drop:.3f}%")
    print(f"    RMS delay spread (ns) p5/p50/p95: {[round(v*1e9,1) for v in out['rms_delay_spread_s_p5_p50_p95']]}")
    print(f"    coherence BW ~1/(5 rms) (MHz) p5/p50/p95: "
          f"{[round(v/1e6,2) for v in out['coherence_bw_hz_approx_1_over_5rms_p5_p50_p95']]}; "
          f"label sampling spacing {bw/n_label/1e6:.3f} MHz, full spacing {bw/n_sc/1e3:.1f} kHz")

    # 64-of-512 sampling vs all 512, linear vs dB averaging (south panel, FoV applied)
    rot = PANELS["south"]
    sc_all = np.arange(n_sc)
    sc_lab = np.arange(0, n_sc, n_sc // n_label)
    agree64, agree_db, dgain = [], [], []
    for s in range(0, len(idxs_small), 250):
        ch = idxs_small[s:s + 250]
        p = chan_params(rot, n_sc, bw, sc_all)
        subF = fov_trimmed(ds, ch, rot, p)
        H = native(subF, p, len(ch), n_sc)
        W = np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)
        G = np.abs(np.einsum("unk,nb->ubk", H.conj(), W)) ** 2               # [U, B, K] linear
        ok = G.sum((1, 2)) > 0
        g_all = G.mean(2)[ok]
        g64 = G[:, :, sc_lab].mean(2)[ok]
        g_db = (10 * np.log10(np.maximum(G[:, :, sc_lab], 1e-300))).mean(2)[ok]
        agree64.append(g_all.argmax(1) == g64.argmax(1))
        agree_db.append(g64.argmax(1) == g_db.argmax(1))
        dgain.append(10 * np.log10(g64.max(1) / g_all.max(1)))
    agree64, agree_db, dgain = map(np.concatenate, (agree64, agree_db, dgain))
    out["label_agreement_64_vs_512_pct"] = float(agree64.mean() * 100)
    out["best_gain_diff_64_vs_512_db_p5_p50_p95"] = pct(dgain)
    out["label_agreement_linear_vs_db_averaging_pct"] = float(agree_db.mean() * 100)
    print(f"    labels from 64 sampled subcarriers vs all {n_sc}: agreement {out['label_agreement_64_vs_512_pct']:.1f}%, "
          f"best-gain difference (dB) p5/p50/p95 {[round(v,3) for v in out['best_gain_diff_64_vs_512_db_p5_p50_p95']]}")
    print(f"    labels from linear-power averaging vs dB averaging: agreement "
          f"{out['label_agreement_linear_vs_db_averaging_pct']:.1f}%  (linear is used)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="o1_28")
    ap.add_argument("--tx-set", type=int, default=3)
    ap.add_argument("--rx-set", type=int, default=0)
    ap.add_argument("--bw", type=float, default=100e6)
    ap.add_argument("--n-sc", type=int, default=N_SC_DEFAULT)
    ap.add_argument("--n-users", type=int, default=3000)
    ap.add_argument("--n-users-ofdm", type=int, default=1000)
    ap.add_argument("--out", default="results/panel_fov_ofdm_check")
    args = ap.parse_args()
    block_downloads()
    os.makedirs(args.out, exist_ok=True)

    rep = {"rotation": check_rotation(), "fov_probe": check_fov()}
    print(f"\nloading TX set {args.tx_set} / RX set {args.rx_set} ...")
    ds = deepmimo.load(args.scen, tx_sets={args.tx_set: [0]}, rx_sets={args.rx_set: "all"}, max_paths=25)
    rng = np.random.default_rng(11)
    n = len(np.asarray(ds["rx_pos"]))
    idxs = np.sort(rng.choice(n, min(args.n_users, n), replace=False))
    rep["panels"] = check_panels(ds, idxs, args.bw, args.n_sc)
    rep["ofdm"] = check_ofdm(ds, idxs[: args.n_users_ofdm], args.bw, args.n_sc)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\nSaved {args.out}/report.json")


if __name__ == "__main__":
    main()