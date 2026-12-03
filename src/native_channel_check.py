"""
DeepMIMO channel against the manual channel model (Section 3.2).

For about 12 users of TX3: (1) DeepMIMO's loaded path data equal the raw files; (2) the DeepMIMO
channel equals the manual channel
  h[n, k] = sum_l sqrt(P_l / N_sc) e^{j phase_l} e^{-j 2 pi k BW tau_l / N_sc} e^{+j pi n u_l}
for two array orientations on several subcarriers of the 100 MHz grid; (3) both give the same
best DFT beam.

Run (project root):  python src/native_channel_check.py
"""
import importlib
import json
import os

import numpy as np

import deepmimo
from geometry_check import load_scene

SCEN = "o1_28"
SCEN_DIR = "deepmimo_scenarios/o1_28"
SCENE_ID = "t003_tx000_r000"
N_ANT, N_SC, BW = 32, 512, 100e6
SUBCARRIERS = np.array([0, 1, 37, 128, 300, 511])
U_DFT = -1 + 2 * np.arange(32) / 32
CONFIGS = {"A": np.array([0, 0, 0]), "B": np.array([0, 0, -90])}


def block_downloads():
    mod = importlib.import_module("deepmimo.datasets.load")

    def _no(*a, **k):
        raise RuntimeError("Download blocked: local scenario not found.")
    mod.download = _no


def manual_channel(raw, idxs, config):
    P = raw["power"][idxs]
    out = np.zeros((len(idxs), N_ANT, len(SUBCARRIERS)), np.complex128)
    n = np.arange(N_ANT)
    for i in range(len(idxs)):
        for l in np.where(~np.isnan(P[i]))[0]:
            az = np.radians(raw["aod_az"][idxs[i], l])
            zen = np.radians(raw["aod_el"][idxs[i], l])
            u = np.sin(zen) * (np.sin(az) if config == "A" else np.cos(az))
            amp = np.sqrt(10 ** (P[i, l] / 10) / N_SC) * np.exp(1j * np.radians(raw["phase"][idxs[i], l]))
            freq = np.exp(-2j * np.pi * SUBCARRIERS * BW * raw["delay"][idxs[i], l] / N_SC)
            out[i] += amp * np.outer(np.exp(1j * np.pi * n * u), freq)
    return out


def channel_params(rotation):
    p = deepmimo.ChannelParameters()
    p["bs_antenna"]["shape"] = np.array([N_ANT, 1])
    p["bs_antenna"]["spacing"] = 0.5
    p["bs_antenna"]["rotation"] = rotation
    p["ue_antenna"]["shape"] = np.array([1, 1])
    p["ofdm"]["subcarriers"] = N_SC
    p["ofdm"]["bandwidth"] = BW
    p["ofdm"]["selected_subcarriers"] = SUBCARRIERS
    p["doppler"] = 0
    p["freq_domain"] = 1
    p["num_paths"] = 25
    return p


def native_channel(ds_full, idxs, rotation):
    sub = ds_full.trim(idxs=idxs)
    H = np.asarray(sub.compute_channels(channel_params(rotation)))
    return H.reshape(len(idxs), -1, N_ANT, len(SUBCARRIERS))[:, 0]       # [U, N_ant, K]


def data_consistency(ds_full, raw, idxs):
    res = {}
    for key in ["power", "phase", "delay", "aod_az", "aod_el"]:
        a = np.asarray(ds_full[key])[idxs]
        b = raw[key][idxs]
        L = min(a.shape[1], b.shape[1])
        a, b = a[:, :L], b[:, :L]
        same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        diff = float(np.nanmax(np.abs(a - b))) if np.any(~np.isnan(a)) else 0.0
        extra = int(np.sum(~np.isnan(np.asarray(ds_full[key])[idxs][:, L:]))) if a.shape[1] < np.asarray(ds_full[key]).shape[1] else 0
        res[key] = {"max_abs_diff": diff, "same_nan_pattern": same_nan, "extra_paths_in_deepmimo": extra}
    res["rx_pos_max_diff_m"] = float(np.max(np.abs(np.asarray(ds_full["rx_pos"])[idxs] - raw["rx_pos"][idxs])))
    return res


def compare(ds_full, raw, idxs):
    report = {"users": [int(i) for i in idxs], "consistency": data_consistency(ds_full, raw, idxs)}
    print("\n[1] DeepMIMO-loaded path data vs raw .mat files (selected users):")
    for k, v in report["consistency"].items():
        print(f"    {k:<18} {v}")
    W = np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)
    for cname, rot in CONFIGS.items():
        Hn = native_channel(ds_full, idxs, rot)
        Hm = manual_channel(raw, idxs, cname)
        rel = np.linalg.norm((Hn - Hm).reshape(len(idxs), -1), axis=1) / \
            np.linalg.norm(Hn.reshape(len(idxs), -1), axis=1)
        rel_conj = np.linalg.norm((Hn - Hm.conj()).reshape(len(idxs), -1), axis=1) / \
            np.linalg.norm(Hn.reshape(len(idxs), -1), axis=1)
        Gn = (np.abs(np.einsum("unk,nb->ubk", Hn.conj(), W)) ** 2).mean(2)
        Gm = (np.abs(np.einsum("unk,nb->ubk", Hm.conj(), W)) ** 2).mean(2)
        same = Gn.argmax(1) == Gm.argmax(1)
        r = {"rel_error_max": float(rel.max()), "rel_error_median": float(np.median(rel)),
             "rel_error_if_conjugated_median": float(np.median(rel_conj)),
             "best_beam_agreement_pct": float(same.mean() * 100),
             "native_best_beams": Gn.argmax(1).tolist(), "manual_best_beams": Gm.argmax(1).tolist(),
             "native_channel_norm_median": float(np.median(np.linalg.norm(Hn.reshape(len(idxs), -1), axis=1)))}
        r["PASS"] = bool(r["rel_error_max"] < 1e-3 and r["best_beam_agreement_pct"] == 100.0)
        report[f"config_{cname}"] = r
        print(f"\n[2] config {cname} (rotation {rot.tolist()}):")
        print(f"    relative error native vs manual: max {r['rel_error_max']:.2e}, "
              f"median {r['rel_error_median']:.2e}   (if manual were conjugated: "
              f"{r['rel_error_if_conjugated_median']:.2e})")
        print(f"    best-beam agreement: {r['best_beam_agreement_pct']:.0f}%   "
              f"native {r['native_best_beams']}")
        print(f"    -> {'PASS' if r['PASS'] else 'FAIL'}")
    return report


def main():
    block_downloads()
    assert os.path.exists(os.path.join(SCEN_DIR, "params.json")), "run from the project root"
    raw = load_scene(SCEN_DIR, SCENE_ID)
    rng = np.random.default_rng(7)
    fixed = [0, 8062, 44810, 195737, 196982]
    idxs = np.unique(np.concatenate([fixed, rng.choice(len(raw["rx_pos"]), 7, replace=False)]))
    print("\nloading TX set 3 / RX set 0 with DeepMIMO ...")
    ds = deepmimo.load(SCEN, tx_sets={3: [0]}, rx_sets={0: "all"}, max_paths=25)
    report = compare(ds, raw, idxs)
    os.makedirs("results/native_check", exist_ok=True)
    with open("results/native_check/report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved results/native_check/report.json")


if __name__ == "__main__":
    main()