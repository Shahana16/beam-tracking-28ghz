"""
Two-stage scheme designed for this study (Sections 4.3 and 6.4): Stage 1 decides which beams to
measure, Stage 2 decides when.

Simulator conventions as in ppt.py and cost_model_sim.py: 5 ms steps, decisions use information
up to t-1, measurements at t see the gains of step t, switches take effect D steps later, and the
first decision step and signal loss force a charged full sweep.

  Stage 1  fully connected network (256-256-128) that predicts the best beam at the measurement
           step from inputs a base station has: serving-link history, the last measured gain of
           every beam relative to the serving beam with its age, and the serving beam. At a
           measurement the K most probable beams and the serving beam are measured, and the
           strongest is used.
  Stage 2  double deep Q-network with actions {stay, measure candidates}. Its 15 inputs describe
           the serving link only (smoothed gain, trend, short-term projections, variability,
           time on beam, time since the last measurement and full sweep, estimated speed, last
           measured gap between best candidate and serving beam, spectral efficiency, profile).
  Reward   r(t) = -gamma(v) m(t) - 100 lambda beta(v) eta(t), eq. (15), with
           gamma(v) = 1.5 + 2 v_n, beta(v) = 0.45 - 0.25 v_n, v_n = min(v / 30, 1).
  Variants P: inputs a base station has (main variant); G: plus the user position;
           O: plus the true best beam of the previous step (side information, diagnostic only).

Leakage check: before training, the input pipeline is rerun with all gains from a cut step onwards
replaced by noise, and every input up to that step must be unchanged; --selftest plants a leak and
verifies that the check catches it.

Run (project root):
  python -u src/two_stage.py --selftest              # leakage check self-test
  python -u src/two_stage.py dev   [--variant P]     # development on TX3 training lanes
  python -u src/two_stage.py train [--variant P]     # all K x lambda x seeds
  python -u src/two_stage.py test                    # selection on validation, then test
Outputs: models/two_stage/<variant>/, results/two_stage_dev/, results/h7/report.json
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

import cost_model as CM
import link_budget as LB
from test_h4_h5 import B, PROFILES, Data, hier_grid, run, summary

N = 32
NB = 2 * N
TRAJ = "data/processed/trajectories"
TRAIN = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_train.npz"
VAL = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_val.npz"
TESTS = {"TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz",
         "TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz"}
DECISIVE = ("TX6", "TX12")
K_GRID = (2, 4, 8)
LAM_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
SEEDS = (0, 1, 2)
EPS, SAVE = 1.0, 20.0
HIST = 5
N_DYN = 15
FLOOR = -40.0                      # relative-gain floor for unknown / very weak beams (dB)
torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))


# ======================================================================== data
class TSData(Data):
    """test_h4_h5.Data plus speed and position (for the speed estimate and variant G)."""

    def __init__(self, path, lb):
        super().__init__(path, lb)
        T = np.load(path)
        self.speed = T["speed"].astype(np.float64) if "speed" in T else np.zeros(len(self.G))
        self.pos = T["pos_xy"].astype(np.float64) if "pos_xy" in T else np.zeros((len(self.G), 2))
        self.ends = np.r_[self.starts[1:], len(self.G)]
        self.path = path


def mlp_dim(variant):
    return N_DYN + 3 * NB + NB + (2 if variant == "G" else 0) + (NB if variant == "O" else 0)


# ======================================================================== environment
class Env:
    """E trajectories stepped in parallel. Policy callbacks decide; the env enforces the protocol."""

    def __init__(self, d, E, D, sigma, n_sym, n_step, lam, variant, rng, order, train, G=None, leak=False):
        self.d, self.E, self.D, self.sigma = d, E, D, sigma
        self.n_sym, self.n_step, self.lam, self.variant = n_sym, n_step, lam, variant
        self.rng, self.train, self.leak = rng, train, leak
        self.G = d.G if G is None else G
        self.gbest = self.G.max(1)
        self.order = list(order)
        self.queue = list(self.order)
        S = len(self.G)
        self.beam_out = np.zeros(S, np.int64)
        self.meas_out = np.zeros(S, np.int32)
        self.active = np.zeros(E, bool)
        self.s0 = np.zeros(E, np.int64)
        self.e0 = np.zeros(E, np.int64)
        self.n = np.zeros(E, np.int64)
        self.cur = np.zeros(E, np.int64)
        self.ref = np.zeros(E)
        self.mem = np.full((E, NB), -np.inf)
        self.age = np.full((E, NB), 1e4)
        self.hist = np.zeros((E, HIST))
        self.tob = np.zeros(E)
        self.since_meas = np.zeros(E)
        self.since_full = np.zeros(E)
        self.acq = np.zeros(E)
        self.last_gap = np.zeros(E)
        self.first = np.zeros(E, bool)
        self.has_pend = np.zeros(E, bool)
        self.pend_tgt = np.zeros(E, np.int64)
        self.pend_t = np.zeros(E, np.int64)
        self.pend_ref = np.zeros(E)
        for e in range(E):
            self._reset(e)

    def _next_traj(self):
        if self.train:
            return int(self.rng.integers(len(self.d.starts)))
        return self.queue.pop(0) if self.queue else None

    def _reset(self, e):
        k = self._next_traj()
        if k is None:
            self.active[e] = False
            return
        s0, e0 = int(self.d.starts[k]), int(self.d.ends[k])
        g0 = self.G[s0]
        cur = int(np.argmax(g0)) if np.isfinite(g0).any() else 0
        self.active[e] = True
        self.s0[e], self.e0[e], self.n[e], self.cur[e] = s0, e0, 0, cur
        self.ref[e] = g0[cur] if np.isfinite(g0[cur]) else FLOOR * 3
        self.mem[e] = -np.inf
        self.mem[e, cur] = g0[cur]
        self.age[e] = 1e4
        self.age[e, cur] = 0
        self.hist[e] = self.ref[e]
        self.tob[e] = self.since_meas[e] = 0
        self.since_full[e] = 1e4
        self.acq[e] = self.ref[e]
        self.last_gap[e] = 0
        self.first[e] = True
        self.has_pend[e] = False
        self.beam_out[s0] = cur
        self.meas_out[s0] = 0
        if e0 - s0 <= 1:
            self._reset(e)

    # ---------------------------------------------------------------- features (state before measuring at r)
    def dyn_features(self, idx, r, obs_f):
        h = self.hist[idx]
        s_avg = h.mean(1)
        s_drop = np.diff(h[:, -3:], axis=1).mean(1)
        ref = self.ref[idx]
        snr = LB.snr_db(obs_f, self.d.lb)
        se = np.log2(1 + 10 ** (np.clip(snr, -50, 80) / 10))
        spd = self.d.speed[r - 1]
        prof = self.d.prof[r]
        f = np.stack([
            (s_avg - ref) / 10, s_drop / 3, (obs_f - ref) / 10,
            (s_avg + 5 * s_drop - ref) / 10, (s_avg + 10 * s_drop - ref) / 10,
            h.std(1) / 3, (obs_f - self.acq[idx]) / 10,
            np.minimum(self.tob[idx] / 100, 5), np.minimum(self.since_meas[idx] / 100, 5),
            np.minimum(self.since_full[idx] / 512, 5), spd / 30, np.clip(self.last_gap[idx], -20, 40) / 10,
            se / 10], 1)
        oh = np.eye(3)[prof]
        out = np.concatenate([f, oh[:, :2]], 1)                    # 13 + 2 = 15 (third profile implied)
        if self.leak:                                              # planted leak (self-test only)
            out[:, 0] = self.G[r, self.cur[idx]] / 100
        return np.clip(out, -10, 10)

    def mlp_features(self, idx, r, obs_f, dyn):
        rel = np.where(np.isfinite(self.mem[idx]), self.mem[idx] - obs_f[:, None], np.nan)
        known = np.isfinite(rel)
        rel = np.where(known, np.clip(rel, FLOOR, 20), FLOOR) / 20
        age = np.log1p(np.minimum(self.age[idx], 1e4)) / 9
        parts = [dyn, rel, known.astype(float), age, np.eye(NB)[self.cur[idx]]]
        if self.variant == "G":
            parts.append(self.d.pos[r - 1] / 300)
        if self.variant == "O":
            parts.append(np.eye(NB)[np.argmax(self.G[r - 1], axis=1)])
        return np.concatenate(parts, 1)

    # ---------------------------------------------------------------- one step for all active envs
    def step(self, decide, candidates):
        """decide(idx, dyn) -> actions (0/1) for envs idx;  candidates(idx, mlpX) -> bool mask [len(idx), 64].
        Returns dict with per-env reward, decision flags, dyn features at decision points, done flags."""
        E = self.E
        act_mask = self.active.copy()
        idx_all = np.where(act_mask)[0]
        r = self.s0 + self.n + 1
        rew = np.zeros(E)
        dec_q = np.zeros(E, bool)
        dyn_at = {}
        actions = np.zeros(E, np.int64)
        if len(idx_all) == 0:
            return None
        ra = r[idx_all]
        # pending switch arrives
        arr = idx_all[self.has_pend[idx_all] & (ra >= self.pend_t[idx_all])]
        if len(arr):
            self.cur[arr] = self.pend_tgt[arr]
            self.ref[arr] = self.pend_ref[arr]
            self.acq[arr] = self.pend_ref[arr]
            self.tob[arr] = 0
            self.has_pend[arr] = False
        # free observation of the serving beam at r-1 (beam actually used at r-1)
        prev_beam = self.beam_out[ra - 1]
        obs = self.G[ra - 1, prev_beam].copy()
        if self.sigma > 0:
            fin = np.isfinite(obs)
            obs[fin] += self.rng.normal(0, self.sigma, fin.sum())
        lost = ~np.isfinite(obs)
        obs_f = np.where(lost, self.ref[idx_all] - 60, obs)
        self.hist[idx_all] = np.c_[self.hist[idx_all, 1:], obs_f]
        dec = ~self.has_pend[idx_all]
        forced = dec & (lost | self.first[idx_all])
        q_ok = dec & ~forced
        M = np.zeros((len(idx_all), NB), bool)
        M[forced] = True
        if q_ok.any():
            qi = idx_all[q_ok]
            dyn = self.dyn_features(qi, ra[q_ok], obs_f[q_ok])
            a = np.asarray(decide(qi, dyn), np.int64)
            actions[qi] = a
            dec_q[qi] = True
            for k, e in enumerate(qi):
                dyn_at[int(e)] = dyn[k]
            ms = a == 1
            if ms.any():
                mi = qi[ms]
                X = self.mlp_features(mi, ra[q_ok][ms], obs_f[q_ok][ms], dyn[ms])
                cm = np.asarray(candidates(mi, X), bool)
                cm[np.arange(len(mi)), self.cur[mi]] = True
                pos = np.where(q_ok)[0][ms]
                M[pos] = cm
        meas = M.sum(1)
        did = meas > 0
        if did.any():
            pi = np.where(did)[0]
            ei = idx_all[pi]
            rr = ra[pi]
            g = np.where(M[pi], self.G[rr], -np.inf)
            if self.sigma > 0:
                fin = np.isfinite(g)
                g[fin] += self.rng.normal(0, self.sigma, fin.sum())
            mm = M[pi]
            self.mem[ei] = np.where(mm, g, self.mem[ei])
            self.age[ei] = np.where(mm, 0, self.age[ei])
            tgt = np.argmax(g, 1)
            gt = g[np.arange(len(pi)), tgt]
            gc = g[np.arange(len(pi)), self.cur[ei]]
            okm = np.isfinite(gt)
            with np.errstate(invalid="ignore"):
                self.last_gap[ei] = np.where(okm & np.isfinite(gc), gt - gc, np.where(okm, 40.0, 0.0))
            sw = okm & (tgt != self.cur[ei]) & (gt > np.where(np.isfinite(gc), gc, -np.inf))
            self.since_meas[ei] = 0
            full = forced[pi]
            self.since_full[ei[full]] = 0
            self.first[ei] = False
            new_ref = self.G[rr, tgt]
            stay = ei[~sw]
            self.ref[stay] = self.G[ra[pi][~sw], self.cur[stay]]
            swi, swt, swr = ei[sw], tgt[sw], new_ref[sw]
            if self.D == 0:
                self.cur[swi], self.ref[swi], self.acq[swi], self.tob[swi] = swt, swr, swr, 0
            else:
                self.has_pend[swi] = True
                self.pend_tgt[swi], self.pend_t[swi], self.pend_ref[swi] = swt, ra[pi][sw] + self.D, swr
                self.ref[swi] = self.G[ra[pi][sw], self.cur[swi]]
        for a_ in (self.ref, self.acq, self.pend_ref):
            a_[~np.isfinite(a_)] = -200.0
        # outcome at r
        self.beam_out[ra] = self.cur[idx_all]
        self.meas_out[ra] = meas
        gsv = self.G[ra, self.cur[idx_all]]
        bad = (~np.isfinite(gsv)) | (self.gbest[ra] - gsv > 3.0)
        vn = np.minimum(self.d.speed[ra - 1] / 30, 1)
        gam, bet = 1.5 + 2 * vn, 0.45 - 0.25 * vn
        rew[idx_all] = -gam * bad - self.lam * bet * 100 * meas * self.n_sym / self.n_step
        self.tob[idx_all] += 1
        self.since_meas[idx_all] += 1
        self.since_full[idx_all] += 1
        self.age[idx_all] += 1
        self.n[idx_all] += 1
        done = np.zeros(E, bool)
        done[idx_all] = (ra + 1) >= self.e0[idx_all]
        return {"reward": rew, "dec_q": dec_q, "dyn": dyn_at, "actions": actions, "done": done,
                "active": act_mask}

    def finish(self, done):
        for e in np.where(done)[0]:
            self._reset(e)


# ======================================================================== leakage guard
def _behaviour_run(d, G, traj_ids, seed, leak=False, record=True, variant="P", record_dyn=True):
    """Behaviour policy (random measuring, serving +-1, 4 strongest remembered, 4 random beams).
    One RNG stream per trajectory, so a change in one trajectory never alters another's decisions."""
    env = Env(d, len(traj_ids), 1, 0.0, 1, 560, 1.0, variant, np.random.default_rng(seed), traj_ids, False,
              G=G, leak=leak)
    rngs = [np.random.default_rng([seed, int(k)]) for k in traj_ids]
    p_meas = np.array([r.choice([0.05, 0.1, 0.2, 0.5]) for r in rngs])
    feats = {}

    def decide(idx, dyn):
        return np.array([int(rngs[e].random() < p_meas[e]) for e in idx])

    def cands(idx, X):
        m = np.zeros((len(idx), NB), bool)
        for k, e in enumerate(idx):
            c = env.cur[e]
            p, b = divmod(c, N)
            m[k, p * N + np.clip([b - 1, b + 1], 0, N - 1)] = True
            mem = np.where(np.isfinite(env.mem[e]), env.mem[e], -np.inf)
            m[k, np.argsort(-mem, kind="stable")[:4]] = True
            m[k, rngs[e].choice(NB, 4, replace=False)] = True
            if record:
                feats[(int(env.s0[e] + env.n[e] + 1), "mlp")] = X[k].astype(np.float32)
        return m

    while True:
        out = env.step(decide, cands)
        if out is None:
            break
        if record and record_dyn:
            for e, v in out["dyn"].items():
                feats[(int(env.s0[e] + env.n[e]), "dyn")] = v.copy()
        env.finish(out["done"])
    return feats, env


def causality_check(d, n_traj=12, seed=7, leak=False, variant="P"):
    """Features recorded at a decision row c must not change when every gain from row c onward is replaced."""
    rng = np.random.default_rng(seed)
    tids = sorted(rng.choice(len(d.starts), min(n_traj, len(d.starts)), replace=False).tolist())
    base, _ = _behaviour_run(d, d.G, tids, seed, leak, variant=variant)
    rows_by_traj = {}
    for (row, kind) in base:
        if kind == "dyn":
            rows_by_traj.setdefault(int(np.searchsorted(d.starts, row, side="right") - 1), []).append(row)
    G2 = d.G.copy()
    cuts = {}
    for k in tids:
        rows = sorted(rows_by_traj.get(k, []))
        if not rows:
            continue
        c = int(rows[rng.integers(len(rows) // 2, len(rows))])
        cuts[k] = c
        e0 = int(d.ends[k])
        blk = G2[c:e0]
        G2[c:e0] = np.where(np.isfinite(blk), blk + rng.normal(0, 20, blk.shape), -100.0)
    alt, _ = _behaviour_run(d, G2, tids, seed, leak, variant=variant)
    bad = checked = 0
    for (row, kind), v in base.items():
        k = int(np.searchsorted(d.starts, row, side="right") - 1)
        c = cuts.get(k)
        if c is None or row > c:
            continue
        checked += 1
        w = alt.get((row, kind))
        if w is None or not np.allclose(v, w, equal_nan=True):
            bad += 1
    return {"features_checked": checked, "features_changed_by_future_gains": bad, "PASS": checked > 0 and bad == 0}


# ======================================================================== models
def mlp_net(d_in, hidden=256, p=0.3):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(p / 2), nn.Linear(hidden // 2, NB))


def q_net(d_in=N_DYN, hidden=256):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 2))


def collect_mlp_data(d, variant, seed, max_samples=400_000):
    """Behaviour-policy rollouts on TRAIN; samples at measurement decisions, label = best beam at that step."""
    feats, _ = _behaviour_run(d, d.G, list(range(len(d.starts))), seed, record=True, variant=variant,
                              record_dyn=False)
    keys = [k for k in feats if k[1] == "mlp"]
    rng = np.random.default_rng(seed)
    if len(keys) > max_samples:
        keys = [keys[i] for i in rng.choice(len(keys), max_samples, replace=False)]
    X = np.stack([feats[k] for k in keys]).astype(np.float32)
    rows = np.array([k[0] for k in keys])
    y = np.argmax(d.G[rows], 1)
    ok = np.isfinite(d.G[rows]).any(1)
    tid = d.tid[rows]
    return X[ok], y[ok], tid[ok]


def train_mlp(X, y, tid, seed, epochs=30, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ut = np.unique(tid)
    hold = set(rng.choice(ut, max(1, len(ut) // 10), replace=False).tolist())
    va = np.isin(tid, list(hold))
    Xt, yt, Xv, yv = map(torch.from_numpy, (X[~va], y[~va].astype(np.int64), X[va], y[va].astype(np.int64)))
    net = mlp_net(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss()
    best, best_state = -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            if len(b) < 2:
                continue
            opt.zero_grad()
            lossf(net(Xt[b]), yt[b]).backward()
            opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            lg = net(Xv)
        top = lg.topk(8, 1).indices
        acc = {k: float((top[:, :k] == yv[:, None]).any(1).float().mean()) * 100 for k in (1, 2, 4, 8)}
        if acc[4] > best:
            best, best_state = acc[4], {k: v.clone() for k, v in net.state_dict().items()}
        if (ep + 1) % 5 == 0:
            log(f"    MLP epoch {ep+1}/{epochs}: held-out top-1/2/4/8 = "
                + "/".join(f"{acc[k]:.1f}" for k in (1, 2, 4, 8)) + "%")
    net.load_state_dict(best_state)
    net.eval()
    return net, acc


def make_candidates(mlp, K):
    def cands(idx, X):
        with torch.no_grad():
            lg = mlp(torch.from_numpy(X.astype(np.float32)))
        top = lg.topk(K, 1).indices.numpy()
        m = np.zeros((len(idx), NB), bool)
        m[np.arange(len(idx))[:, None], top] = True
        return m
    return cands


def train_dqn(d, mlp, K, lam, variant, seed, cost, steps=1_000_000, E=64, gamma=0.995, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    D, sigma, n_sym, n_step = cost
    env = Env(d, E, D, sigma, n_sym, n_step, lam, variant, rng, [], True)
    q, qt = q_net(), q_net()
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=5e-4)
    cap = 200_000
    bs, bA, bR, bS2, bG, bD = (np.zeros((cap, N_DYN), np.float32), np.zeros(cap, np.int64), np.zeros(cap, np.float32),
                               np.zeros((cap, N_DYN), np.float32), np.zeros(cap, np.float32), np.zeros(cap, np.float32))
    ptr = size = 0
    open_s = [None] * E      # (state, action, R, discount)
    cands = make_candidates(mlp, K)
    eps = 1.0
    done_steps = 0

    def decide(idx, dyn):
        with torch.no_grad():
            a = q(torch.from_numpy(dyn.astype(np.float32))).argmax(1).numpy()
        rnd = rng.random(len(idx)) < eps
        a[rnd] = rng.integers(0, 2, rnd.sum())
        return a

    def push(s, a, R, disc, s2, dn):
        nonlocal ptr, size
        bs[ptr], bA[ptr], bR[ptr], bG[ptr], bD[ptr] = s, a, R, disc, dn
        bS2[ptr] = s2 if s2 is not None else 0
        ptr = (ptr + 1) % cap
        size = min(size + 1, cap)

    it = 0
    t0 = time.time()
    while done_steps < steps:
        eps = max(0.05, 1.0 - 0.95 * done_steps / (0.6 * steps))
        out = env.step(decide, cands)
        act = out["active"]
        done_steps += int(act.sum())
        for e in np.where(act)[0]:
            r_e, dn = float(out["reward"][e]), bool(out["done"][e])
            if out["dec_q"][e]:
                s_new, a_new = out["dyn"][int(e)], int(out["actions"][e])
                if open_s[e] is not None:
                    s, a, R, disc = open_s[e]
                    push(s, a, R, disc, s_new, 0.0)
                if dn:
                    push(s_new, a_new, r_e, gamma, None, 1.0)
                    open_s[e] = None
                else:
                    open_s[e] = (s_new, a_new, r_e, gamma)
            elif open_s[e] is not None:
                s, a, R, disc = open_s[e]
                R += disc * r_e
                disc *= gamma
                if dn:
                    push(s, a, R, disc, None, 1.0)
                    open_s[e] = None
                else:
                    open_s[e] = (s, a, R, disc)
        env.finish(out["done"])
        it += 1
        if size >= 5000 and it % 2 == 0:
            j = rng.integers(0, size, 256)
            S, A, Rw, S2, Gm, Dn = (torch.from_numpy(x[j]) for x in (bs, bA, bR, bS2, bG, bD))
            with torch.no_grad():
                a2 = q(S2).argmax(1, keepdim=True)
                tgt = Rw + Gm * qt(S2).gather(1, a2).squeeze(1) * (1 - Dn)
            qv = q(S).gather(1, A[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(qv, tgt)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for pt, p in zip(qt.parameters(), q.parameters()):
                    pt.mul_(0.99).add_(0.01 * p)
        if it % 2000 == 0:
            log(f"    DQN K={K} lam={lam:g} seed={seed}: {done_steps:,}/{steps:,} steps, eps {eps:.2f}, "
                f"buffer {size:,} [{(time.time()-t0)/60:.1f} min]")
    q.eval()
    return q


def evaluate(d, mlp, q, K, variant, cost, seed=0):
    D, sigma, n_sym, n_step = cost
    rng = np.random.default_rng(seed)
    order = list(range(len(d.starts)))
    env = Env(d, len(order), D, sigma, n_sym, n_step, 1.0, variant, rng, order, False)
    cands = make_candidates(mlp, K)

    def decide(idx, dyn):
        with torch.no_grad():
            return q(torch.from_numpy(dyn.astype(np.float32))).argmax(1).numpy()

    while True:
        out = env.step(decide, cands)
        if out is None:
            break
        env.finish(out["done"])
    return env.beam_out.copy(), env.meas_out.copy()


# ======================================================================== storage
def model_dir(variant):
    return os.path.join("models", "two_stage", variant)


def save_mlp(net, variant, seed, d_in, acc):
    os.makedirs(model_dir(variant), exist_ok=True)
    torch.save({"state": net.state_dict(), "d_in": d_in, "heldout_topk_acc": acc},
               os.path.join(model_dir(variant), f"mlp_s{seed}.pt"))


def load_mlp(variant, seed):
    ck = torch.load(os.path.join(model_dir(variant), f"mlp_s{seed}.pt"))
    net = mlp_net(ck["d_in"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net


def dqn_path(variant, K, lam, seed):
    return os.path.join(model_dir(variant), f"dqn_K{K}_lam{lam:g}_s{seed}.pt")


def load_dqn(variant, K, lam, seed):
    q = q_net()
    q.load_state_dict(torch.load(dqn_path(variant, K, lam, seed)))
    q.eval()
    return q


def label(K, lam):
    return f"two-stage-K{K}-lam{lam:g}"


# ======================================================================== modes
def cost_defaults():
    cm = CM.load()
    return (CM.value(cm, "switch_latency_steps"), CM.value(cm, "measurement_error_db"),
            CM.value(cm, "symbols_per_measured_beam"), CM.value(cm, "symbols_per_step")), CM.value(cm, "decision_step_s")


def guard(d, log=print):
    c = causality_check(d)
    log(f"Leakage guard: {c}")
    if not c["PASS"]:
        raise SystemExit("Leakage guard FAILED - a feature depends on current or future gains. Do not train.")
    return c


def mode_selftest(args):
    lb = LB.load()
    d = TSData(args.train, lb)
    ok = causality_check(d)
    leaked = causality_check(d, leak=True)
    print(f"clean features : {ok}")
    print(f"planted leak   : {leaked}")
    print("SELF-TEST " + ("PASSED (clean passes, planted leak caught)" if ok["PASS"] and not leaked["PASS"] else "FAILED"))


def mode_train(args, dev=False):
    assert "train" in os.path.basename(args.train), "two-stage training may only use TRAINING trajectories"
    lb = LB.load()
    cost, dt = cost_defaults()
    d = TSData(args.train, lb)
    guard(d)
    Ks, lams, seeds = (args.K or ([4] if dev else K_GRID)), (args.lam or ([1.0] if dev else LAM_GRID)), \
        (args.seeds or ([0] if dev else SEEDS))
    t0 = time.time()
    rep = {}
    for seed in seeds:
        mp = os.path.join(model_dir(args.variant), f"mlp_s{seed}.pt")
        if os.path.exists(mp) and not dev:
            print(f"(cached) {mp}")
            mlp = load_mlp(args.variant, seed)
        else:
            print(f"Stage 1, variant {args.variant}, seed {seed}: collecting behaviour samples on TRAIN ...", flush=True)
            X, y, tid = collect_mlp_data(d, args.variant, seed)
            print(f"  {len(y):,} samples, {X.shape[1]} inputs [{(time.time()-t0)/60:.1f} min]", flush=True)
            mlp, acc = train_mlp(X, y, tid, seed, epochs=args.mlp_epochs, log=lambda s: print(s, flush=True))
            save_mlp(mlp, args.variant, seed, X.shape[1], acc)
            rep[f"mlp_s{seed}"] = acc
        for K, lam in itertools.product(Ks, lams):
            path = dqn_path(args.variant, K, lam, seed)
            if os.path.exists(path) and not dev:
                print(f"(cached) {path}")
                continue
            q = train_dqn(d, mlp, K, lam, args.variant, seed, cost, steps=args.dqn_steps,
                          log=lambda s: print(s, flush=True))
            os.makedirs(model_dir(args.variant), exist_ok=True)
            torch.save(q.state_dict(), path)
            if dev:
                b, m = evaluate(d, mlp, q, K, args.variant, cost)
                s = summary(d, b, m, cost[2], cost[3], dt)[0]
                rep[label(K, lam)] = s
                print(f"  DEV (TRAIN data) {label(K, lam)}: " + "; ".join(
                    f"{p} bad {v['bad_pct']:.2f}% {v['meas_per_s']:.0f}/s" for p, v in s.items()), flush=True)
            print(f"  saved {path} [{(time.time()-t0)/60:.1f} min]", flush=True)
    if dev:
        os.makedirs("results/two_stage_dev", exist_ok=True)
        with open("results/two_stage_dev/report.json", "w") as f:
            json.dump({"label": "DEVELOPMENT on TX3 train only - not a hypothesis test", **rep}, f, indent=1, default=float)


def freeze_info(allow_dirty):
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "two_stage.py")
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", p], cwd=here) != 0
        tracked = subprocess.call(["git", "ls-files", "--error-unmatch", p], cwd=here,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except Exception:
        commit, dirty, tracked = None, True, False
    if (dirty or not tracked) and not allow_dirty:
        raise SystemExit("src/two_stage.py is not committed (or has uncommitted changes). Commit the frozen method first.")
    return {"two_stage_sha256": sha, "git_commit": commit, "dirty_or_untracked": bool(dirty or not tracked)}


def boot_rate_diff(d, m, ms_h, ms_p, dt, rng):
    nh, npp, st = d.per_traj(ms_h.astype(float), m), d.per_traj(ms_p.astype(float), m), d.per_traj(np.ones(len(m)), m) * dt
    keep = st > 0
    nh, npp, st = nh[keep], npp[keep], st[keep]
    idx = rng.integers(0, len(st), (B, len(st)))
    sh, sp, ss = nh[idx].sum(1), npp[idx].sum(1), st[idx].sum(1)
    return np.percentile((sh - sp) / ss, [2.5, 97.5]).tolist(), np.percentile(100 * (1 - sp / np.maximum(sh, 1e-12)), [2.5, 97.5]).tolist()


def mode_test(args):
    fr = freeze_info(args.allow_dirty)
    lb = LB.load()
    cost, dt = cost_defaults()
    D, sig, n_sym, n_step = cost
    t0 = time.time()
    rng = np.random.default_rng(2026)
    rep = {"preregistration": "the project log 13.14 H7", "freeze": fr, "eps_pct": EPS, "required_saving_pct": SAVE,
           "default_cost": {"D": D, "n_sym": n_sym, "sigma": sig}, "variants": {}}
    h45 = json.load(open(args.h45_report))["validation"]["Hstar"]
    h6 = json.load(open(args.h6_report)) if os.path.exists(args.h6_report) else None
    hlab = {l: (k, p) for l, k, p in hier_grid()}
    val = TSData(args.val, lb)
    tests = dict(s.split("=", 1) for s in args.tests) if args.tests else TESTS
    verdict = True
    for variant in args.variants:
        if not os.path.isdir(model_dir(variant)):
            print(f"(skip variant {variant}: no models)")
            continue
        print(f"\n##### variant {variant} ({'decisive' if variant == 'P' else 'reported only'})", flush=True)
        mlps = {s: load_mlp(variant, s) for s in SEEDS if os.path.exists(os.path.join(model_dir(variant), f"mlp_s{s}.pt"))}
        vs = {}
        for K, lam in itertools.product(K_GRID, LAM_GRID):
            for s in mlps:
                if not os.path.exists(dqn_path(variant, K, lam, s)):
                    continue
                b, m = evaluate(val, mlps[s], load_dqn(variant, K, lam, s), K, variant, cost)
                vs[(K, lam, s)] = summary(val, b, m, n_sym, n_step, dt)[0]
            print(f"  validation {label(K, lam)} done [{(time.time()-t0)/60:.1f} min]", flush=True)
        sel = {}
        for p in PROFILES:
            cand = []
            for K, lam in itertools.product(K_GRID, LAM_GRID):
                rs = [vs[(K, lam, s)][p] for s in mlps if (K, lam, s) in vs and p in vs[(K, lam, s)]]
                if rs and np.mean([r["bad_pct"] for r in rs]) <= EPS:
                    cand.append((np.mean([r["meas_per_s"] for r in rs]), K, lam))
            if not cand:
                sel[p] = None
                continue
            _, K, lam = min(cand)
            seeds_ok = [s for s in mlps if (K, lam, s) in vs]
            rates = sorted((vs[(K, lam, s)][p]["meas_per_s"], s) for s in seeds_ok)
            sel[p] = {"K": K, "lam": lam, "decisive_seed": rates[len(rates) // 2][1],
                      "val_mean": {k: float(np.mean([vs[(K, lam, s)][p][k] for s in seeds_ok])) for k in ("bad_pct", "meas_per_s")}}
        print(f"  selection: {sel}")
        vrep = {"selection": sel, "validation_all": {f"{label(K, lam)}-s{s}": v for (K, lam, s), v in vs.items()}, "tests": {}}
        for name, path in tests.items():
            if not os.path.exists(path):
                print(f"  (skip {name}: missing)")
                if name in DECISIVE and variant == "P":
                    verdict = False
                continue
            d = TSData(path, lb)
            res = {}
            cache = {}
            print(f"  === {name} ({'decisive' if (name in DECISIVE and variant == 'P') else 'reported only'})")
            for pi, p in enumerate(PROFILES):
                if sel.get(p) is None or h45.get(p) is None:
                    res[p] = {"evaluable": False}
                    print(f"    {p}: no two-stage setting meets 1% on validation -> FAIL (not evaluable)")
                    if name in DECISIVE and variant == "P":
                        verdict = False
                    continue
                K, lam, s0 = sel[p]["K"], sel[p]["lam"], sel[p]["decisive_seed"]
                if h45[p] not in cache:
                    cache[h45[p]] = run(d.G, d.starts, *hlab[h45[p]], D, sig)
                bh, mh = cache[h45[p]]
                per_seed = {}
                for s in mlps:
                    if not os.path.exists(dqn_path(variant, K, lam, s)):
                        continue
                    key = (K, lam, s)
                    if key not in cache:
                        cache[key] = evaluate(d, mlps[s], load_dqn(variant, K, lam, s), K, variant, cost)
                    bp, mp = cache[key]
                    per_seed[s] = {"n1": summary(d, bp, mp, 1, n_step, dt)[0][p],
                                   "se4": summary(d, bp, mp, 4, n_step, dt)[0][p]["se_pct_ideal"]}
                bp, mp = cache[(K, lam, s0)]
                m = (d.prof == pi) & d.covered
                sh1 = summary(d, bh, mh, 1, n_step, dt)[0][p]
                sp1 = per_seed[s0]["n1"]
                saving = 100 * (1 - sp1["meas_per_s"] / sh1["meas_per_s"])
                ci_diff, ci_rel = boot_rate_diff(d, m, mh, mp, dt, rng)
                c1, c2, c3 = sp1["bad_pct"] <= EPS, saving >= SAVE, ci_diff[0] > 0
                ok = c1 and c2 and c3
                if name in DECISIVE and variant == "P":
                    verdict &= ok
                ppt = (h6["tests"].get(name, {}).get(p, {}).get("PPT_metrics") if h6 else None)
                res[p] = {"evaluable": True, "setting": {"K": K, "lam": lam, "seed": s0}, "Hstar": h45[p],
                          "Hstar_metrics": sh1, "two_stage_metrics": sp1, "two_stage_se4": per_seed[s0]["se4"],
                          "saving_pct": saving, "saving_ci95_pct": ci_rel, "rate_diff_ci95_per_s": ci_diff,
                          "c1": c1, "c2": c2, "c3": c3, "pass": ok,
                          "all_seeds": {str(k): v for k, v in per_seed.items()}, "PPTstar_metrics_from_h6": ppt}
                print(f"    {p:<13} H*: {sh1['meas_per_s']:6.0f}/s bad {sh1['bad_pct']:.2f}% | two-stage: "
                      f"{sp1['meas_per_s']:6.0f}/s bad {sp1['bad_pct']:.2f}% | saving {saving:5.1f}% "
                      f"CI [{ci_rel[0]:.1f}, {ci_rel[1]:.1f}] -> {'PASS' if ok else 'FAIL'}"
                      + ("" if variant == "P" else "  (reported only)"), flush=True)
                for s, v in per_seed.items():
                    print(f"      seed {s}: {v['n1']['meas_per_s']:6.0f}/s bad {v['n1']['bad_pct']:.2f}%")
            vrep["tests"][name] = res
        rep["variants"][variant] = vrep
    rep["verdict_primary"] = "H7 holds (all six pairs, variant P)" if verdict else "H7 FAILS (see per-pair results)"
    print(f"\nVERDICT (pre-registered): {rep['verdict_primary']}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json [{(time.time()-t0)/60:.1f} min]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=("dev", "train", "test"), default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="P", choices=("P", "G", "O"))
    ap.add_argument("--variants", nargs="*", default=["P", "G", "O"])
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--tests", nargs="*", default=None, help="NAME=path overrides (test runs only)")
    ap.add_argument("--K", type=int, nargs="*", default=None)
    ap.add_argument("--lam", type=float, nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--dqn-steps", type=int, default=1_000_000)
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--h45-report", default="results/h4_h5/report.json")
    ap.add_argument("--h6-report", default="results/h6/report.json")
    ap.add_argument("--out", default="results/h7")
    ap.add_argument("--allow-dirty", action="store_true", help="test runs on non-project data only")
    args = ap.parse_args()
    if args.selftest:
        return mode_selftest(args)
    if args.mode == "dev":
        return mode_train(args, dev=True)
    if args.mode == "train":
        return mode_train(args)
    if args.mode == "test":
        return mode_test(args)
    ap.print_help()


if __name__ == "__main__":
    main()
