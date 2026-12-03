"""
Propagation-class attribution along trajectories (Section 5.1).

Each ray-traced path is put into one class: direct path, ground reflection (single reflection
with interaction height below 0.5 m), wall reflection (single reflection at 0.5 m or higher) or
other. For every trajectory step and every one of the 64 beams, the contribution of a class is

    sum over the 4 surrounding grid points of (bilinear weight)
      x sum over that point's paths of the class, inside the panel's field of view,
        of (path power x beam gain in the path direction),

with the DFT beam gain |w_b^H a(u)|^2. These are per-path (incoherent) contributions, so they do
not depend on the path phases. The direct path and the ground reflection form the direct-path
group. The dominant class of a step is the class with the largest contribution through the best
beam. The geometric line-of-sight direction of each panel is stored as well; Section 5.1 uses it
to exclude changes caused only by the motion of the line-of-sight direction.

Interaction heights come from inter_pos_<scene>.mat; a geometric classifier is also computed and
compared with it. Checks: at grid points with a single path the contribution must equal the stored
gain (< 0.01 dB); agreement of the two classifiers.

Run once per test set (project root):
  python src/attribute_paths.py --tx-set 3  --traj data/processed/trajectories/o1_28_tx3_rx0_traj_v1_test.npz
  python src/attribute_paths.py --tx-set 6  --traj data/processed/trajectories/o1_28_tx6_rx0_traj_v1_testonly_test.npz
  python src/attribute_paths.py --tx-set 12 --traj data/processed/trajectories/o1_28_tx12_rx0_traj_v1_testonly_test.npz
Output: data/processed/analysis/<trajectory name>_pathattr_v1.npz and .json
"""
import argparse
import datetime
import hashlib
import json
import os
import time

import numpy as np

from geometry_check import load_mat
from generate_trajectories import N_ANT, N_SC, PANELS, U_DFT, RayMap, wrap

CLASSES = ["los", "ground", "wall", "other"]
DOM = ["los_group", "wall", "other"]
GROUND_Z = 0.5


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dirichlet(d):
    """|w_b^H a(u)|^2 for d = u - u_b (32-element DFT beam, unit-norm weights)."""
    num = np.sin(N_ANT * np.pi * d / 2) ** 2
    den = N_ANT * np.sin(np.pi * d / 2) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(den < 1e-12, float(N_ANT), num / np.maximum(den, 1e-300))
    return g


def los_direction(tx, xyz):
    d = xyz - tx[None, :]
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    zen = np.degrees(np.arccos(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1)))
    return az, zen


def classify(raw_dir, scene, rm):
    inter = load_mat(os.path.join(raw_dir, f"inter_{scene}.mat")).astype(np.float64)
    aod_az = np.nan_to_num(load_mat(os.path.join(raw_dir, f"aod_az_{scene}.mat")).astype(np.float64))
    aod_el = np.nan_to_num(load_mat(os.path.join(raw_dir, f"aod_el_{scene}.mat")).astype(np.float64), nan=90.0)
    valid = rm.amp > 0
    single = (inter == 1) & valid
    los = (inter == 0) & valid
    # geometric classifier
    az_los, zen_los = los_direction(rm.tx, rm.rx)
    ground_geo = single & (np.abs(wrap(aod_az - az_los[:, None])) < 0.5) & (aod_el > zen_los[:, None] + 0.05)
    info = {"interaction_codes": {str(int(k)): int(v) for k, v in
                                  zip(*np.unique(inter[valid], return_counts=True))}}
    p = os.path.join(raw_dir, f"inter_pos_{scene}.mat")
    if os.path.exists(p):
        ip = load_mat(p)
        info["inter_pos_shape"] = list(ip.shape)
        if ip.ndim == 4:
            z0 = ip[:, :, 0, 2]
        elif ip.ndim == 3 and ip.shape[-1] == 3:
            z0 = ip[:, :, 2]
        else:
            raise ValueError(f"unexpected inter_pos shape {ip.shape}")
        z0 = np.asarray(z0, np.float64)
        del ip
        ground = single & (np.nan_to_num(z0, nan=1e9) < GROUND_Z)
        info["classifier"] = "interaction height (inter_pos), as pre-registered"
        n = int(single.sum())
        agree = int((ground == ground_geo)[single].sum())
        info["C2_height_vs_geometry_agreement_pct_of_single_reflections"] = 100.0 * agree / max(n, 1)
        info["C2_PASS"] = bool(agree / max(n, 1) > 0.99)
    else:
        ground = ground_geo
        info["classifier"] = "GEOMETRIC FALLBACK (inter_pos file not found) - report as deviation"
    cls = np.full(inter.shape, 3, np.int8)
    cls[los] = 0
    cls[single & ground] = 1
    cls[single & ~ground] = 2
    cls[~valid] = -1
    info["path_class_counts"] = {CLASSES[k]: int((cls == k).sum()) for k in range(4)}
    return cls, info


def contributions(rm, cls, xyz, chunk=4000):
    """-> [S, 4 classes, 64 beams] linear incoherent contributions."""
    S = len(xyz)
    out = np.zeros((S, 4, 2 * N_ANT), np.float64)
    P_all = N_SC * rm.amp ** 2                                      # linear path power (W, re 0 dBW)
    for s in range(0, S, chunk):
        idx, w = rm.corners(xyz[s:s + chunk, :2])
        for c in range(4):
            a = idx[:, c]
            P = P_all[a]
            oh = (cls[a][:, :, None] == np.arange(4)[None, None, :]).astype(np.float64)   # [n,L,4]
            for p in range(2):
                D = dirichlet(rm.u_local[p][a][:, :, None] - U_DFT[None, None, :])         # [n,L,32]
                contrib = P[:, :, None] * D * rm.fov[p][a][:, :, None]
                out[s:s + chunk, :, p * N_ANT:(p + 1) * N_ANT] += \
                    w[:, c, None, None] * np.einsum("nlb,nlk->nkb", contrib, oh)
    return out


def single_path_check(rm, cls, n=20000, rng=None):
    rng = rng or np.random.default_rng(0)
    errs = []
    for p in range(2):
        one = np.where(rm.fov[p].sum(1) == 1)[0]
        if len(one) == 0:
            continue
        pick = rng.choice(one, min(n, len(one)), replace=False)
        P = N_SC * rm.amp[pick] ** 2
        D = dirichlet(rm.u_local[p][pick][:, :, None] - U_DFT[None, None, :])
        inc = (P[:, :, None] * D * rm.fov[p][pick][:, :, None]).sum(1)
        with np.errstate(divide="ignore"):
            inc_db = 10 * np.log10(inc)
        ref = rm.gain_frozen[pick, p].astype(np.float64)
        m = np.isfinite(ref) & np.isfinite(inc_db) & (ref > np.nanmax(ref, 1, keepdims=True) - 40)
        errs.append(np.abs(inc_db - ref)[m])
    e = np.concatenate(errs) if errs else np.array([np.nan])
    return {"beam_values_checked": int(len(e)),
            "max_abs_err_db_within_40db_of_best": float(np.nanmax(e)),
            "PASS": bool(np.nanmax(e) < 0.01)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--tx-set", type=int, required=True)
    ap.add_argument("--rx-set", type=int, default=0)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--data", default=None, help="default: data/processed/o1_28_tx{T}_rx{R}_beamgains_v1.npz")
    ap.add_argument("--out-dir", default="data/processed/analysis")
    args = ap.parse_args()
    scene = f"t{args.tx_set:03d}_tx000_r{args.rx_set:03d}"
    data = args.data or f"data/processed/o1_28_tx{args.tx_set}_rx{args.rx_set}_beamgains_v1.npz"
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"Loading ray map {scene} ...")
    rm = RayMap(args.raw_dir, scene, data)
    cls, info = classify(args.raw_dir, scene, rm)
    print(f"  classifier: {info['classifier']}")
    print(f"  path classes: {info['path_class_counts']}")
    if "C2_PASS" in info:
        print(f"  C2 height vs geometry agreement: {info['C2_height_vs_geometry_agreement_pct_of_single_reflections']:.2f}%")
    c1 = single_path_check(rm, cls)
    print(f"  C1 single-path exactness: {c1}")

    T = np.load(args.traj)
    z_rx = float(np.median(rm.rx[:, 2]))
    xyz = np.c_[T["pos_xy"].astype(np.float64), np.full(len(T["pos_xy"]), z_rx)]
    G = T["gain_db"].astype(np.float64).reshape(len(xyz), -1)
    covered = ~np.all(np.isnan(G), 1)
    best = np.where(covered, np.nanargmax(np.where(np.isnan(G), -np.inf, G), 1), -1)
    print(f"Attributing {len(xyz):,} steps ...")
    C = contributions(rm, cls, xyz)
    with np.errstate(divide="ignore"):
        Cdb = 10 * np.log10(C)
    Cdb[~np.isfinite(Cdb)] = np.nan
    rows = np.arange(len(xyz))
    cb = C[rows, :, np.maximum(best, 0)]                                  # [S,4] at the best beam
    grp = np.stack([cb[:, 0] + cb[:, 1], cb[:, 2], cb[:, 3]], 1)
    dom = np.where(covered, grp.argmax(1), -1).astype(np.int8)
    # geometric LoS direction per step, per panel
    az, zen = los_direction(rm.tx, xyz)
    u_los = np.stack([np.sin(np.radians(zen)) * np.sin(np.radians(wrap(az - g))) for _, g in PANELS], 1)
    los_panel = np.argmin(np.stack([np.abs(wrap(az - g)) for _, g in PANELS], 1), 1).astype(np.int8)
    # C3 diagnostic: coherent (trajectory) - incoherent total at the best beam
    inc_tot = C.sum(1)[rows, np.maximum(best, 0)]
    with np.errstate(divide="ignore"):
        c3 = G[rows, np.maximum(best, 0)] - 10 * np.log10(inc_tot)
    c3 = c3[covered & np.isfinite(c3)]
    prof_names = ["pedestrian", "slow_vehicle", "fast_vehicle"]
    dom_share = {}
    for pi, pn in enumerate(prof_names):
        m = (T["profile_id"] == pi) & covered
        if m.any():
            dom_share[pn] = {DOM[k]: float((dom[m] == k).mean() * 100) for k in range(3)}
    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "preregistration": "the project log 13.3 (attribution), 13.2 (LoS direction for exclusions)",
        "trajectories": args.traj, "trajectories_sha256": sha256_file(args.traj),
        "scene": scene, "rx_height_m": z_rx, "classification": info,
        "C1_single_path_exactness": c1,
        "C3_coherent_minus_incoherent_at_best_beam_db_p5_p50_p95":
            np.percentile(c3, [5, 50, 95]).round(3).tolist() if len(c3) else None,
        "dominant_class_share_pct_by_profile": dom_share,
        "uncovered_steps": int((~covered).sum()),
    }
    print(f"  C3 coherent - incoherent at best beam (dB) p5/p50/p95: {report['C3_coherent_minus_incoherent_at_best_beam_db_p5_p50_p95']}")
    for pn, v in dom_share.items():
        print(f"  dominant class at best beam, {pn:<13} " + "  ".join(f"{k} {x:5.1f}%" for k, x in v.items()))
    name = os.path.splitext(os.path.basename(args.traj))[0] + "_pathattr_v1"
    npz = os.path.join(args.out_dir, name + ".npz")
    np.savez_compressed(npz, traj_id=T["traj_id"], step=T["step"], profile_id=T["profile_id"],
                        best_beam64=best.astype(np.int16), covered=covered, dominant_class=dom,
                        contrib_db=Cdb.astype(np.float16), u_los=u_los.astype(np.float32), los_panel=los_panel,
                        class_names=np.array(CLASSES), dominant_names=np.array(DOM))
    report["output"] = npz
    report["output_sha256"] = sha256_file(npz)
    report["fields"] = {
        "contrib_db": "[S,4,64] dB, incoherent class contributions (los, ground, wall, other) per beam (panel*32+beam)",
        "dominant_class": "0 LoS group, 1 wall, 2 other at the best beam; -1 uncovered",
        "u_los": "[S,2] geometric LoS direction in each panel's u coordinate",
        "los_panel": "panel facing the geometric LoS direction (0 south, 1 north)"}
    with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    ok = c1["PASS"] and info.get("C2_PASS", True)
    print(f"\nSaved {npz} ({os.path.getsize(npz)/1e6:.0f} MB)  checks {'PASS' if ok else 'FAIL'}  "
          f"[{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
