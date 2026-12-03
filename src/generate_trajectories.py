"""
User trajectories and their beam gains (Section 3.3).

Channel at a user position: the rays of the four surrounding grid points are moved to the exact
position by adjusting phase and delay with the path-length change (power and departure angle
held), and the four resulting beam gains are combined with bilinear weights in linear power
(--mode bilinear, default; --mode nearest uses only the nearest grid point). Beam gains are
computed exactly as in the dataset (field of view per panel, DFT codebook, 64 of 512 subcarriers
at 100 MHz).

Mobility (5 ms steps): pedestrians 0.5-2 m/s (10 s episodes, heading wander inside the lane band),
slow vehicles 2-10 m/s and fast vehicles 10-30 m/s (2 s episodes, fixed lane, fluctuating speed).
At TX3 the lanes are split into disjoint bands for training, validation and testing; --test-only
generates test trajectories across the full street width for the other placements. Users move
along y by default; --street-axis x is used for the cross street of Section 6.6.

Validation stored with the data: V0 zero offset reproduces the dataset gains; V1 consistency when
the anchor grid point changes; V2 share of steps within 20 m of the base station; leave-one-out
test of the blending.

Usage (project root):
  python src/generate_trajectories.py --quick                         # small test run
  python src/generate_trajectories.py                                 # TX3 train / validation / test
  python src/generate_trajectories.py --tx-set 6 --test-only          # test set of another placement
"""
import argparse
import datetime
import hashlib
import json
import os
import time

import numpy as np

from geometry_check import load_mat

C0 = 299_792_458.0
FC = 28e9
LAM = C0 / FC
N_ANT, N_SC, BW = 32, 512, 100e6
SUBCARRIERS = np.arange(0, N_SC, N_SC // 64)
U_DFT = -1 + 2 * np.arange(N_ANT) / N_ANT
W_H = (np.exp(1j * np.pi * np.arange(N_ANT)[:, None] * U_DFT[None, :]) / np.sqrt(N_ANT)).conj().T
PANELS = [("south", -90), ("north", 90)]
DT = 0.005
NEAR_TX_M = 20.0

PROFILES = {   # speed range m/s, OU speed sigma m/s, episode duration s
    "pedestrian":   {"v": (0.5, 2.0), "v_sigma": 0.1, "duration_s": 10.0},
    "slow_vehicle": {"v": (2.0, 10.0), "v_sigma": 0.5, "duration_s": 2.0},
    "fast_vehicle": {"v": (10.0, 30.0), "v_sigma": 1.0, "duration_s": 2.0},
}
# lane bands across the street (absolute x, metres); 2 m guards between different splits.
# The BS is at x = 235.5 m, so only lanes with x < ~255.5 m ever come within 20 m
# (horizontal) of it: every split gets one band in that zone.
BANDS = [
    {"split": "train", "x": (242.4, 245.4)},
    {"split": "test",  "x": (247.4, 250.4)},
    {"split": "val",   "x": (252.4, 255.4)},
    {"split": "train", "x": (257.4, 278.4)},
]
STREET_AXIS = "y"   # "y": motion along y, lanes across x (default); "x": motion along x, lanes across y
COUNTS = {   # trajectories per split and profile
    "train": {"pedestrian": 150, "slow_vehicle": 500, "fast_vehicle": 500},
    "val":   {"pedestrian": 30,  "slow_vehicle": 100, "fast_vehicle": 100},
    "test":  {"pedestrian": 60,  "slow_vehicle": 200, "fast_vehicle": 200},
}


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def unit(az_deg, zen_deg):
    az, zen = np.radians(az_deg), np.radians(zen_deg)
    return np.stack([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)], -1)


# ----------------------------------------------------------------- channel model
class RayMap:
    def __init__(self, raw_dir, scene, data_path):
        names = ["power", "phase", "aod_az", "aod_el", "aoa_az", "aoa_el", "delay", "rx_pos", "tx_pos"]
        D = {n: load_mat(os.path.join(raw_dir, f"{n}_{scene}.mat")) for n in names}
        self.rx = D["rx_pos"].astype(np.float64)
        self.tx = D["tx_pos"].reshape(3).astype(np.float64)
        P = D["power"].astype(np.float64)
        valid = ~np.isnan(P)
        self.amp = np.where(valid, np.sqrt(10 ** (np.nan_to_num(P, nan=-400) / 10) / N_SC), 0)
        self.phase = np.nan_to_num(D["phase"]).astype(np.float64)
        self.delay = np.nan_to_num(D["delay"]).astype(np.float64)
        self.aoa_u = unit(np.nan_to_num(D["aoa_az"]), np.nan_to_num(D["aoa_el"], nan=90.0)).astype(np.float64)
        aod_az = np.nan_to_num(D["aod_az"])
        zen = np.radians(np.nan_to_num(D["aod_el"], nan=90.0))
        # FoV mask from DeepMIMO's own rotation and FoV functions (identical to the beam-gain dataset)
        from deepmimo.generator.geometry import _apply_fov_batch, _rotate_angles_batch
        # pass the angles in their NATIVE dtype, exactly as DeepMIMO's loader does, so that
        # paths exactly on the +-90 deg FoV boundary round identically
        self.u_local, self.fov = [], []
        for _, g in PANELS:
            local = wrap(aod_az - g)
            th_r, ph_r = _rotate_angles_batch(np.array([0, 0, g]), D["aod_el"], D["aod_az"])
            self.fov.append(valid & np.asarray(_apply_fov_batch(np.array([180, 180]), th_r, ph_r)))
            self.u_local.append((np.sin(zen) * np.sin(np.radians(local))).astype(np.float64))
        Z = np.load(data_path)
        self.gain_frozen = Z["gain_db"]
        self.npan_frozen = Z["n_paths_panel"]
        self.xs = np.unique(np.round(self.rx[:, 0], 3))
        self.ys = np.unique(np.round(self.rx[:, 1], 3))
        ix = np.searchsorted(self.xs, np.round(self.rx[:, 0], 3))
        iy = np.searchsorted(self.ys, np.round(self.rx[:, 1], 3))
        self.grid = np.full((len(self.xs), len(self.ys)), -1, np.int64)
        self.grid[ix, iy] = np.arange(len(self.rx))
        self.dx, self.dy = float(np.median(np.diff(self.xs))), float(np.median(np.diff(self.ys)))
        self.fov_count_mismatch = [int((self.fov[p].sum(1) != self.npan_frozen[:, p]).sum()) for p in range(2)]
        print(f"  FoV path-count mismatch vs frozen dataset (south, north): {self.fov_count_mismatch}")

    def anchor(self, xy):
        ix = np.clip(np.rint((xy[:, 0] - self.xs[0]) / self.dx).astype(int), 0, len(self.xs) - 1)
        iy = np.clip(np.rint((xy[:, 1] - self.ys[0]) / self.dy).astype(int), 0, len(self.ys) - 1)
        return self.grid[ix, iy]

    def corners(self, xy):
        fx = (xy[:, 0] - self.xs[0]) / self.dx
        fy = (xy[:, 1] - self.ys[0]) / self.dy
        x0 = np.clip(np.floor(fx).astype(int), 0, len(self.xs) - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, len(self.ys) - 2)
        tx_, ty_ = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        idx = np.stack([self.grid[x0, y0], self.grid[x0 + 1, y0],
                        self.grid[x0, y0 + 1], self.grid[x0 + 1, y0 + 1]], 1)       # [S,4]
        w = np.stack([(1 - tx_) * (1 - ty_), tx_ * (1 - ty_), (1 - tx_) * ty_, tx_ * ty_], 1)
        return idx, w

    def gains_at(self, xyz, mode="bilinear"):
        """Beam gains at arbitrary positions. 'nearest': one anchor + extrapolation.
        'bilinear': each of the 4 surrounding grid points extrapolated to the position,
        combined with bilinear weights in LINEAR power."""
        if mode == "nearest":
            a = self.anchor(xyz[:, :2])
            return self.gains(a, xyz - self.rx[a])
        idx, w = self.corners(xyz[:, :2])
        lin = np.zeros((len(xyz), 2, N_ANT))
        for c in range(4):
            g = self.gains(idx[:, c], xyz - self.rx[idx[:, c]])
            lin += w[:, c, None, None] * np.nan_to_num(10 ** (g.astype(np.float64) / 10), nan=0.0)
        with np.errstate(divide="ignore"):
            out = 10 * np.log10(lin)
        out[~np.isfinite(out)] = np.nan
        return out.astype(np.float32)

    def gains(self, idx, dr, chunk=4000):
        """idx [S] anchor users, dr [S,3] offsets -> gain_db [S,2,32] float32 (NaN = no path)."""
        out = np.full((len(idx), 2, N_ANT), np.nan, np.float32)
        n = np.arange(N_ANT)
        for s in range(0, len(idx), chunk):
            a, d = idx[s:s + chunk], dr[s:s + chunk]
            proj = np.einsum("ulc,uc->ul", self.aoa_u[a], d)                    # u_l . dr
            ph = np.radians(self.phase[a] + 360.0 * proj / LAM)                # dL = -proj
            tau = self.delay[a] - proj / C0
            c = self.amp[a] * np.exp(1j * ph)                                  # [U,L] complex128
            F = np.exp(-2j * np.pi * SUBCARRIERS[None, None, :] * BW * tau[:, :, None] / N_SC)
            for p in range(2):
                cp = np.where(self.fov[p][a], c, 0)
                A = np.exp(1j * np.pi * n[None, None, :] * self.u_local[p][a][:, :, None])
                H = np.matmul((A * cp[:, :, None]).transpose(0, 2, 1), F)      # [U,N,K]
                G = N_SC * (np.abs(np.matmul(W_H[None], H)) ** 2).mean(2)      # [U,B]
                with np.errstate(divide="ignore"):
                    g = 10 * np.log10(G)
                g[~np.isfinite(g)] = np.nan
                out[s:s + chunk, p] = g
        return out


# ----------------------------------------------------------------- mobility
def ou(n, sigma, tau_c, rng):
    """zero-mean Ornstein-Uhlenbeck sequence with stationary std sigma, time constant tau_c."""
    a = np.exp(-DT / tau_c)
    e = rng.normal(0, sigma * np.sqrt(1 - a * a), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sigma)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def make_trajectory(profile, band, ymin, ymax, rng):
    cfg = PROFILES[profile]
    n = int(round(cfg["duration_s"] / DT))
    v0 = rng.uniform(*cfg["v"])
    v = np.clip(v0 + ou(n, cfg["v_sigma"], 1.0, rng), *cfg["v"])
    direction = rng.choice([-1, 1])
    length = v.sum() * DT
    y0 = rng.uniform(ymin + 1, ymax - 1 - length) if direction > 0 else rng.uniform(ymin + 1 + length, ymax - 1)
    x_lo, x_hi = band["x"]
    if profile == "pedestrian":
        heading = np.radians(90 * direction) + np.radians(ou(n, 10.0, 2.0, rng))   # ~10 deg wander
        x = np.empty(n)
        x[0] = rng.uniform(x_lo + 0.5, x_hi - 0.5)
        dx = v * DT * np.cos(heading)
        for i in range(1, n):
            xi = x[i - 1] + dx[i - 1]
            if xi < x_lo or xi > x_hi:                                         # reflect at band edge
                dx[i:] *= -1
                xi = x[i - 1] + dx[i - 1]
            x[i] = xi
        y = y0 + np.concatenate([[0], np.cumsum(v[:-1] * DT * np.abs(np.sin(heading[:-1])))]) * direction
    else:
        x = np.full(n, rng.uniform(x_lo + 0.5, x_hi - 0.5))
        y = y0 + direction * np.concatenate([[0], np.cumsum(v[:-1] * DT)])
    return np.c_[x, y], v, int(direction), float(v0)


# ----------------------------------------------------------------- generation
def labels(g):
    flat = np.where(np.isnan(g), -np.inf, g).reshape(len(g), -1)
    o = np.argsort(-flat, 1)
    b, s2 = o[:, 0], o[:, 1]
    bg = flat[np.arange(len(g)), b]
    return (b // N_ANT).astype(np.int8), (b % N_ANT).astype(np.int8), bg.astype(np.float32), \
        (bg - flat[np.arange(len(g)), s2]).astype(np.float32)


def generate_split(rm, split, counts, rng, z_rx, mode):
    bands = [b for b in BANDS if b["split"] == split]
    ymin, ymax = (rm.ys[0], rm.ys[-1]) if STREET_AXIS == "y" else (rm.xs[0], rm.xs[-1])   # along-street range
    pos, spd, tid, step, prof_id, meta = [], [], [], [], [], []
    k = 0
    for pi, (profile, n_traj) in enumerate(counts.items()):
        for _ in range(n_traj):
            band = bands[rng.integers(len(bands))]
            xy, v, direction, v0 = make_trajectory(profile, band, ymin, ymax, rng)
            if STREET_AXIS == "x":                  # generated as (across, along) -> (x, y) = (along, across)
                xy = xy[:, ::-1]
            pos.append(xy)
            spd.append(v)
            tid.append(np.full(len(xy), k))
            step.append(np.arange(len(xy)))
            prof_id.append(np.full(len(xy), pi))
            meta.append({"traj_id": k, "profile": profile, "band_x": band["x"], "direction": direction,
                         "v_initial": v0, "n_steps": len(xy)})
            k += 1
    pos, spd = np.concatenate(pos), np.concatenate(spd)
    tid, step, prof_id = map(np.concatenate, (tid, step, prof_id))
    anc = rm.anchor(pos)
    xyz = np.c_[pos, np.full(len(pos), z_rx)]
    t0 = time.time()
    G = np.empty((len(pos), 2, N_ANT), np.float32)
    blk = 50000
    for s in range(0, len(pos), blk):
        G[s:s + blk] = rm.gains_at(xyz[s:s + blk], mode)
        print(f"    {split}: {min(s+blk, len(pos)):>9,}/{len(pos):,} steps "
              f"({(time.time()-t0)/60:4.1f} min)", flush=True)
    bp, bb, bg, mg = labels(G)
    near = np.hypot(pos[:, 0] - rm.tx[0], pos[:, 1] - rm.tx[1]) < NEAR_TX_M
    return {"traj_id": tid.astype(np.int32), "step": step.astype(np.int32), "profile_id": prof_id.astype(np.int8),
            "pos_xy": pos.astype(np.float32), "speed": spd.astype(np.float32), "anchor_idx": anc.astype(np.int32),
            "gain_db": G, "best_panel": bp, "best_beam": bb, "best_gain_db": bg, "margin_db": mg,
            "near_tx": near,
            "covered": ~np.all(np.isnan(G.reshape(len(G), -1)), 1)}, meta, xyz


def flat64(g):
    return np.where(np.isnan(g), -np.inf, g).reshape(len(g), -1)


def chatter_and_jumps(data, G):
    """label changes, back-and-forth flips (label returns to its previous value within
    3 steps = 15 ms), and the per-step change of the best-beam gain."""
    tid = data["traj_id"]
    f = flat64(G)
    lab, bg = f.argmax(1), f.max(1)
    n = len(lab)
    same = tid[1:] == tid[:-1]
    t = np.where((lab[1:] != lab[:-1]) & same)[0] + 1          # steps where the label changes
    ret = np.zeros(len(t), bool)
    for k in (1, 2, 3):
        ok = (t + k < n)
        tk = np.minimum(t + k, n - 1)
        ret |= ok & (tid[tk] == tid[t]) & (lab[tk] == lab[t - 1])
    jump = np.abs(np.diff(bg))[same]
    jump = jump[np.isfinite(jump)]
    return {"label_changes": int(len(t)), "back_and_forth_within_15ms": int(ret.sum()),
            "back_and_forth_pct_of_changes": float(ret.mean() * 100) if len(t) else 0.0,
            "per_step_best_gain_change_db_p50_p95_p99": np.percentile(jump, [50, 95, 99]).round(3).tolist()}


def leave_one_out(rm, rng, n=3000):
    """Predict grid point B from its two neighbours (B itself excluded) by bilinear-style
    0.5/0.5 power blending, vs one-sided extrapolation, vs B's stored ray-traced gains."""
    out = {}
    ix = np.searchsorted(rm.xs, np.round(rm.rx[:, 0], 3))
    iy = np.searchsorted(rm.ys, np.round(rm.rx[:, 1], 3))
    for name, (dx, dy) in {"y": (0, 1), "x": (1, 0)}.items():
        ok = np.where((ix - dx >= 0) & (ix + dx < len(rm.xs)) & (iy - dy >= 0) & (iy + dy < len(rm.ys)))[0]
        B = rng.choice(ok, min(n, len(ok)), replace=False)
        L = rm.grid[ix[B] - dx, iy[B] - dy]
        R = rm.grid[ix[B] + dx, iy[B] + dy]
        gl = rm.gains(L, rm.rx[B] - rm.rx[L])
        gr = rm.gains(R, rm.rx[B] - rm.rx[R])
        blend = 10 * np.log10(0.5 * np.nan_to_num(10 ** (gl.astype(float) / 10)) +
                              0.5 * np.nan_to_num(10 ** (gr.astype(float) / 10)) + 1e-300)
        truth = flat64(rm.gain_frozen[B])
        lt = truth.argmax(1)
        near = np.hypot(rm.rx[B, 0] - rm.tx[0], rm.rx[B, 1] - rm.tx[1]) < NEAR_TX_M
        res = {}
        for mname, g in [("one_sided", gl), ("blend_two", blend)]:
            f = flat64(g)
            okl = f.argmax(1) == lt
            err = np.abs(f.max(1) - truth.max(1))
            res[mname] = {"label_ok_pct": float(okl.mean() * 100),
                          "label_ok_near_tx_pct": float(okl[near].mean() * 100) if near.any() else None,
                          "best_gain_err_db_p50_p95": np.percentile(err[np.isfinite(err)], [50, 95]).round(3).tolist()}
        out[name] = res
    return out


def validate(rm, data, xyz, mode, n_v0=2000, rng=None):
    rep = {}
    # V0: zero offset reproduces the beam-gain dataset (beams within 40 dB of each user's best)
    idx = rng.choice(len(rm.rx), n_v0, replace=False)
    g0 = rm.gains(idx, np.zeros((len(idx), 3)))
    gf = rm.gain_frozen[idx]
    f0, ff = flat64(g0), flat64(gf)
    rel = (ff >= ff.max(1, keepdims=True) - 40) & np.isfinite(ff) & np.isfinite(f0)
    err = np.abs(f0[rel] - ff[rel])
    rep["V0_zero_offset"] = {"users": int(n_v0),
                             "same_coverage": bool(np.array_equal(np.isnan(g0), np.isnan(gf))),
                             "max_abs_err_db_within_40db_of_best": float(err.max()),
                             "label_agreement_pct": float((f0.argmax(1) == ff.argmax(1)).mean() * 100),
                             "fov_count_mismatch_all_users": rm.fov_count_mismatch}
    v = rep["V0_zero_offset"]
    v["PASS"] = (v["same_coverage"] and v["max_abs_err_db_within_40db_of_best"] < 0.01
                 and v["label_agreement_pct"] == 100.0 and sum(rm.fov_count_mismatch) == 0)
    # V1: continuity / artificial flips, chosen mode vs nearest-anchor on the same steps
    # evaluated PER PROFILE on whole trajectories (up to ~10k steps each), chosen mode vs
    # nearest-anchor recomputed on exactly the same steps
    for pi, name in enumerate(PROFILES):
        tids = np.unique(data["traj_id"][data["profile_id"] == pi])
        if not len(tids):
            continue
        steps_per = int(round(PROFILES[name]["duration_s"] / DT))
        keep = tids[: max(1, 10000 // steps_per)]
        sub = np.where(np.isin(data["traj_id"], keep))[0]
        sub_data = {"traj_id": data["traj_id"][sub]}
        r = {mode: chatter_and_jumps(sub_data, data["gain_db"][sub])}
        if mode != "nearest":
            r["nearest_same_steps"] = chatter_and_jumps(sub_data, rm.gains_at(xyz[sub], "nearest"))
        r["n_trajectories"], r["n_steps"] = int(len(keep)), int(len(sub))
        rep[f"V1_continuity_{name}"] = r
    rep["V2_near_tx_steps_pct"] = float(data["near_tx"].mean() * 100)
    rep["label_changes_per_s"] = {}
    tid = data["traj_id"]
    lab = data["best_panel"].astype(int) * N_ANT + data["best_beam"]
    ch = (lab[1:] != lab[:-1]) & (tid[1:] == tid[:-1])
    for pi, name in enumerate(PROFILES):
        m = data["profile_id"][1:] == pi
        if m.any():
            rep["label_changes_per_s"][name] = float(ch[m].mean() / DT)
    return rep


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="deepmimo_scenarios/o1_28")
    ap.add_argument("--tx-set", type=int, default=3)
    ap.add_argument("--rx-set", type=int, default=0)
    ap.add_argument("--data", default=None, help="default: data/processed/o1_28_tx{T}_rx{R}_beamgains_v1.npz")
    ap.add_argument("--test-only", action="store_true",
                    help="cross-base-station test set: only a test split, lanes across the full street width")
    ap.add_argument("--out-dir", default="data/processed/trajectories")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="10x fewer trajectories, tagged _quick")
    ap.add_argument("--mode", choices=["bilinear", "nearest"], default="bilinear")
    ap.add_argument("--street-axis", choices=["y", "x"], default="y",
                    help="direction of motion: y (main street, default) or x (cross street); lanes across the other axis")
    args = ap.parse_args()
    global STREET_AXIS
    STREET_AXIS = args.street_axis
    args.scene = f"t{args.tx_set:03d}_tx000_r{args.rx_set:03d}"
    args.data = args.data or f"data/processed/o1_28_tx{args.tx_set}_rx{args.rx_set}_beamgains_v1.npz"
    rng = np.random.default_rng(args.seed)
    splits = ["test"] if args.test_only else ["train", "val", "test"]
    counts = {s: {p: max(2, n // 10) if args.quick else n for p, n in COUNTS[s].items()} for s in splits}
    steps = sum(n * int(round(PROFILES[p]["duration_s"] / DT)) for c in counts.values() for p, n in c.items())
    print(f"Planned: {steps:,} steps total (~{steps * 64 * 4 / 1e6:.0f} MB of gains)")

    print(f"Loading ray map {args.scene} ({args.data}) ...")
    rm = RayMap(args.raw_dir, args.scene, args.data)
    if args.test_only:
        global BANDS
        across = rm.xs if STREET_AXIS == "y" else rm.ys     # key "x" = across-street coordinate of the band
        BANDS = [{"split": "test", "x": (float(across[0]), float(across[-1]))}]
        print(f"  test-only: one lane band across the full street width {BANDS[0]['x']}")
    z_rx = float(np.median(rm.rx[:, 2]))
    os.makedirs(args.out_dir, exist_ok=True)
    tag = (f"o1_28_tx{args.tx_set}_rx{args.rx_set}_traj_v1" + ("_testonly" if args.test_only else "")
           + ("" if args.mode == "bilinear" else "_nearest") + ("_quick" if args.quick else ""))
    print("\nLeave-one-out check of the blending (predict a grid point from its two neighbours):")
    loo = leave_one_out(rm, rng)
    for k, v in loo.items():
        print(f"  step along {k}: {json.dumps(v)}")
    summary = {"leave_one_out": loo}
    for split in splits:
        print(f"\n[{split}] generating {sum(counts[split].values())} trajectories ...")
        data, meta, xyz = generate_split(rm, split, counts[split], rng, z_rx, args.mode)
        rep = validate(rm, data, xyz, args.mode, rng=rng)
        for k, v in rep.items():
            print(f"  {k}: {json.dumps(v)}")
        path = os.path.join(args.out_dir, f"{tag}_{split}.npz")
        np.savez(path, **data)
        summary[split] = {"file": path, "sha256": sha256_file(path), "n_trajectories": len(meta),
                          "n_steps": int(len(data["traj_id"])), "validation": rep, "trajectories": meta}
        print(f"  saved {path} ({os.path.getsize(path)/1e6:.0f} MB)")

    meta_all = {
        "tag": tag, "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "seed": args.seed,
        "source_dataset": {"file": args.data, "sha256": sha256_file(args.data)},
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "street_axis": STREET_AXIS,
        "time_step_s": DT, "profiles": PROFILES, "bands": BANDS, "counts": counts,
        "near_tx_threshold_m": NEAR_TX_M, "rx_height_m": z_rx,
        "channel_model": ("4 surrounding grid points, each ray set extrapolated to the UE position by "
                          "per-path plane-wave phase/delay (convention e^{-j2piL/lambda}, AoA points "
                          "RX->source; validated), combined with bilinear weights in linear power"
                          if args.mode == "bilinear" else
                          "nearest grid point + per-path plane-wave phase/delay extrapolation"),
        "interpolation_mode": args.mode,
        "gain_definition": "G_b = 10log10(N_sc*mean_k|w_b^H h_k|^2) dB, 0 dBW isotropic TX reference",
        "limitations": ["no street crossing (pedestrians stay in their lane band)",
                        "isotropic elements; specular-only ray tracing",
                        "extrapolation accuracy reduced within 20 m of the BS (flag near_tx)"],
        "fields": {"traj_id": "trajectory id", "step": "step index within trajectory (5 ms)",
                   "profile_id": "0 pedestrian, 1 slow_vehicle, 2 fast_vehicle",
                   "pos_xy": "UE position (m)", "speed": "m/s", "anchor_idx": "nearest grid user index",
                   "gain_db": "[S,2,32] beam gains (south, north panel); NaN = no path",
                   "best_panel/best_beam/best_gain_db/margin_db": "oracle label and confidence",
                   "near_tx": "horizontal distance to BS < 20 m",
                   "covered": "at least one panel receives a path at this position"},
        "splits": summary,
    }
    with open(os.path.join(args.out_dir, f"{tag}.json"), "w") as f:
        json.dump(meta_all, f, indent=2, default=float)
    print(f"\nSaved metadata {os.path.join(args.out_dir, tag + '.json')}")


if __name__ == "__main__":
    main()
