"""
Absolute power reference (Section 3.2), established before any SNR is computed.

 [1] Power, antenna, frequency and bandwidth fields of the ray tracer's params.json.
 [2] Free-space test on all TX3 users: line-of-sight path power plus free-space loss should be
     constant; its slope with distance gives the atmospheric loss.
 [3] Delays: c times the line-of-sight delay against the geometric distance.
 [4] Excess loss of single-bounce reflected paths.
 [5] DeepMIMO normalisation: N_sc mean_k |h_k|^2 against sum_l P_l, and the realised array gain.

Run (project root):  python src/power_calibration_check.py
"""
import argparse
import importlib
import json
import os

import numpy as np

import deepmimo
from geometry_check import load_scene

C0 = 299_792_458.0
KEYWORDS = ["power", "gain", "antenna", "pattern", "freq", "bandwidth", "waveform",
            "atmos", "humid", "temperat", "polar", "dbm", "dbw", "loss"]


def block_downloads():
    mod = importlib.import_module("deepmimo.datasets.load")

    def _no(*a, **k):
        raise RuntimeError("Download blocked.")
    mod.download = _no


def scan(obj, path="", out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if any(w in str(k).lower() for w in KEYWORDS) and not isinstance(v, (dict, list)):
                out.append((p, v))
            scan(v, p, out)
    elif isinstance(obj, list) and len(obj) < 50:
        for i, v in enumerate(obj):
            scan(v, f"{path}[{i}]", out)
    return out


def params_report(scen_dir, tx_set):
    p = json.load(open(os.path.join(scen_dir, "params.json")))
    print("\n[1] params.json")
    print("  rt_params:")
    print("  " + json.dumps(p.get("rt_params", {}), indent=1, default=str)[:4000].replace("\n", "\n  "))
    sets = p.get("txrx_sets", {})
    for k, v in sets.items():
        if isinstance(v, dict) and v.get("id") == tx_set and v.get("is_tx"):
            print(f"  TX set {tx_set} entry ({k}):")
            print("  " + json.dumps(v, indent=1, default=str)[:3000].replace("\n", "\n  "))
    hits = scan(p)
    uniq = {}
    for path, v in hits:
        key = path.split(".")[-1]
        uniq.setdefault((key, str(v)), path)
    print("  power/antenna/frequency-related fields (unique key=value, first location):")
    for (key, v), path in sorted(uniq.items())[:80]:
        print(f"    {path} = {v}")
    freq = None
    for path, v in hits:
        if "freq" in path.lower() and isinstance(v, (int, float)) and v > 1e9:
            freq = float(v)
            break
    return p, freq


def pct(x, q=(1, 5, 50, 95, 99)):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return [round(float(v), 3) for v in np.percentile(x, q)] if len(x) else []


def los_tests(raw, freq):
    lam = C0 / freq
    d_vec = raw["rx_pos"] - raw["tx_pos"].reshape(1, 3)
    d = np.linalg.norm(d_vec, axis=1)
    los = raw["inter"][:, 0] == 0
    fspl = 20 * np.log10(4 * np.pi * d / lam)
    off = raw["power"][:, 0] + fspl
    res = {"wavelength_m": lam, "los_users_pct": float(los.mean() * 100)}
    o = off[los]
    res["offset_db_p1_p5_p50_p95_p99"] = pct(o)
    res["offset_db_mean_std"] = [float(o.mean()), float(o.std())]
    A = np.c_[np.ones(los.sum()), d[los] / 1000]
    coef, *_ = np.linalg.lstsq(A, o, rcond=None)
    res["fit_offset_at_0m_db"] = float(coef[0])
    res["fit_slope_db_per_km"] = float(coef[1])
    res["fit_residual_std_db"] = float(np.std(o - A @ coef))
    bins = [0, 50, 100, 150, 200, 250, 300, 400]
    res["offset_by_distance"] = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = los & (d >= lo) & (d < hi)
        if m.any():
            res["offset_by_distance"][f"{lo}-{hi} m"] = [int(m.sum()), round(float(np.median(off[m])), 3),
                                                         round(float(np.std(off[m])), 3)]
    print(f"\n[2] LoS free-space test (f = {freq/1e9:.3f} GHz, lambda = {lam*1e3:.3f} mm), "
          f"LoS users {res['los_users_pct']:.1f}%")
    print(f"    offset = P_LoS + FSPL (dB), p1/p5/p50/p95/p99: {res['offset_db_p1_p5_p50_p95_p99']}")
    print(f"    linear fit: offset(0 m) = {coef[0]:+.3f} dB, slope = {coef[1]:+.3f} dB/km, "
          f"residual std {res['fit_residual_std_db']:.3f} dB")
    print("    by distance [n, median dB, std dB]:")
    for k, v in res["offset_by_distance"].items():
        print(f"      {k:>9}: {v}")

    tau0 = raw["delay"][:, 0]
    derr = C0 * tau0[los] - d[los]
    res["delay_los_c_tau_minus_d_m_p1_p50_p99"] = pct(derr, (1, 50, 99))
    print(f"\n[3] Delay semantics: c*tau_LoS - distance (m) p1/p50/p99: "
          f"{res['delay_los_c_tau_minus_d_m_p1_p50_p99']}  (~0 => absolute time of arrival)")

    P = raw["power"]
    D = raw["delay"]
    excess = P + 20 * np.log10(4 * np.pi * np.maximum(C0 * D, 1e-3) / lam)
    inter = raw["inter"]
    single = inter == 1
    res["single_bounce_excess_loss_db_p5_p50_p95"] = pct(-excess[single], (5, 50, 95))
    res["los_excess_loss_db_p5_p50_p95"] = pct(-excess[:, 0][los], (5, 50, 95))
    print(f"\n[4] Excess loss beyond free space over the unfolded path length c*tau (dB), p5/p50/p95:")
    print(f"    LoS paths:            {res['los_excess_loss_db_p5_p50_p95']}  (should be ~0)")
    print(f"    single-bounce paths:  {res['single_bounce_excess_loss_db_p5_p50_p95']}  "
          f"(= reflection loss -20log10|Gamma| for specular paths)")
    return res


def normalization_test(ds, n_users, bw, n_sc):
    print(f"\n[5] DeepMIMO normalization (native channels, {n_users} users, BW {bw/1e6:.0f} MHz, "
          f"all {n_sc} subcarriers)")
    rng = np.random.default_rng(5)
    idxs = np.sort(rng.choice(len(np.asarray(ds["rx_pos"])), n_users, replace=False))
    sub = ds.trim(idxs=idxs)
    P = np.asarray(sub["power"])
    sumP = np.nansum(10 ** (P / 10), 1)
    out = {}
    for name, shape in [("single_antenna", [1, 1]), ("ula32_configA", [32, 1])]:
        p = deepmimo.ChannelParameters()
        p["bs_antenna"]["shape"] = np.array(shape)
        p["bs_antenna"]["rotation"] = np.array([0, 0, 0])
        p["ue_antenna"]["shape"] = np.array([1, 1])
        p["ofdm"]["subcarriers"] = n_sc
        p["ofdm"]["bandwidth"] = bw
        p["ofdm"]["selected_subcarriers"] = np.arange(n_sc)
        p["doppler"] = 0
        p["freq_domain"] = 1
        p["num_paths"] = 25
        H = np.asarray(sub.compute_channels(p)).reshape(n_users, -1, shape[0], n_sc)[:, 0]  # [U, Nt, K]
        if shape[0] == 1:
            g = n_sc * (np.abs(H[:, 0, :]) ** 2).mean(1)
            r = 10 * np.log10(g / sumP)
            out[name] = {"Nsc_mean_h2_over_sumP_db_p5_p50_p95": pct(r, (5, 50, 95))}
            print(f"    single antenna: 10log10( N_sc*mean|h_k|^2 / sum_l P_l ) p5/p50/p95: "
                  f"{out[name]['Nsc_mean_h2_over_sumP_db_p5_p50_p95']}  (0 dB => amplitude sqrt(P/N_sc))")
        else:
            U = -1 + 2 * np.arange(32) / 32
            W = np.exp(1j * np.pi * np.arange(32)[:, None] * U[None, :]) / np.sqrt(32)
            G = n_sc * (np.abs(np.einsum("unk,nb->ubk", H.conj(), W)) ** 2).mean(2)
            r = 10 * np.log10(G.max(1) / sumP)
            out[name] = {"best_beam_gain_over_sumP_db_p5_p50_p95_max": pct(r, (5, 50, 95, 100))}
            print(f"    32-ULA: 10log10( N_sc*mean|w_b^H h_k|^2 (best b) / sum_l P_l ) p5/p50/p95/max: "
                  f"{out[name]['best_beam_gain_over_sumP_db_p5_p50_p95_max']}  (15.05 dB = full array gain on one path; coherent\n    same-beam path pairs can exceed it, out-of-beam power lowers it)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default="o1_28")
    ap.add_argument("--scen-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--scene-id", default="t003_tx000_r000")
    ap.add_argument("--tx-set", type=int, default=3)
    ap.add_argument("--rx-set", type=int, default=0)
    ap.add_argument("--freq", type=float, default=None, help="override carrier frequency (Hz)")
    ap.add_argument("--n-users", type=int, default=500)
    ap.add_argument("--bw", type=float, default=100e6)
    ap.add_argument("--n-sc", type=int, default=512)
    ap.add_argument("--out", default="results/power_calibration")
    args = ap.parse_args()
    block_downloads()
    os.makedirs(args.out, exist_ok=True)

    _, freq_json = params_report(args.scen_dir, args.tx_set)
    freq = args.freq or freq_json or 28e9
    print(f"\n  carrier frequency used: {freq/1e9:.4f} GHz "
          f"({'--freq' if args.freq else 'params.json' if freq_json else 'default'})")
    raw = load_scene(args.scen_dir, args.scene_id)
    rep = {"carrier_hz": freq, "los": los_tests(raw, freq)}
    del raw
    ds = deepmimo.load(args.scen, tx_sets={args.tx_set: [0]}, rx_sets={args.rx_set: "all"},
                       max_paths=25)
    rep["normalization"] = normalization_test(ds, args.n_users, args.bw, args.n_sc)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    print(f"\nSaved {args.out}/report.json")


if __name__ == "__main__":
    main()