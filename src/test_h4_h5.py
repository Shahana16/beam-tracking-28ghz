"""
Tuned hierarchical sweep, neighbour tracking and the genie-timed reference (Sections 6.1, 6.2).

Schemes under the cost model: hierarchical sweep (full sweep every P1 steps, the top-K beams of the
last sweep and the serving beam every P2 steps), neighbour tracking (serving beam +/- k beams,
periodic or after a gain drop, full sweep only on signal loss, k = 1, 2, 3), genie-timed reference
and ideal reference.

Selection on TX3 validation data only: H* is the hierarchical setting with the lowest validation
measurement rate whose misalignment is at most 1 % (problem (13)), per mobility profile. Neighbour
settings are selected with the lowest validation misalignment among those that measure no more than
H*. Evaluation on TX6, TX12 and the TX3 test lanes at the default cost: misalignment, beams per
second, SE gap to the genie-timed reference, ratio of measurement rates; and the SE gap with H*
re-selected for each sensitivity setting. Paired bootstrap over trajectories (10,000 resamples).

Run (project root):  python src/test_h4_h5.py
Output: results/h4_h5/report.json
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB
from cost_model_sim import simulate

N = 32
PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
TRAJ = "data/processed/trajectories"
VAL = f"{TRAJ}/o1_28_tx3_rx0_traj_v1_val.npz"
TESTS = {"TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz",
         "TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
         "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz"}
EPS = 1.0
B = 10_000


# ---------------------------------------------------------------- policy grids
def hier_grid():
    return [(f"hier-P1{p1}-P2{p2}-K{k}", "hierarchical", {"P1": p1, "P2": p2, "K": k})
            for p1 in (8, 16, 32, 64, 128) for p2 in (1, 2, 4, 8, 16) if p2 < p1 for k in (1, 2, 3, 4, 6, 8)]


def neigh_grid():
    g = []
    for k in (1, 2, 3):
        for p in (1, 2, 4, 8, 16):
            g.append((f"nb-k{k}-periodic-P{p}", "nb", {"k": k, "trig": "periodic", "P": p}))
        for d in (1.0, 2.0, 3.0, 4.0, 6.0):
            g.append((f"nb-k{k}-reactive-d{d:g}", "nb", {"k": k, "trig": "reactive", "delta": d}))
    return g


def sim_neighbour(G, starts, prm, D, sigma, rng, noop_blocks=True):
    S = len(G)
    beam = np.empty(S, np.int64)
    meas = np.zeros(S, np.int32)
    allb = np.arange(2 * N)
    ends = np.r_[starts[1:], S]
    k = prm["k"]
    for s0, e0 in zip(starts, ends):
        cur = int(np.argmax(G[s0]))
        beam[s0] = cur
        ref = G[s0, cur]
        pending = None
        n = 0
        for t in range(s0 + 1, e0):
            n += 1
            if pending is not None and t >= pending[1]:
                cur, ref = pending[0], pending[2]
                pending = None
            if pending is None:
                obs = G[t - 1, cur]
                if sigma > 0 and np.isfinite(obs):
                    obs += rng.normal(0, sigma)
                M = None
                if not np.isfinite(obs):
                    M = allb
                elif (prm["trig"] == "periodic" and n % prm["P"] == 0) or \
                     (prm["trig"] == "reactive" and obs < ref - prm["delta"]):
                    p, b = divmod(cur, N)
                    M = p * N + np.unique(np.clip(np.arange(b - k, b + k + 1), 0, N - 1))
                if M is not None:
                    meas[t] = len(M)
                    g = G[t, M].copy()
                    if sigma > 0:
                        g = g + rng.normal(0, sigma, len(M))
                    g = np.where(np.isfinite(g), g, -np.inf)
                    tgt = int(M[np.argmax(g)]) if np.isfinite(g).any() else cur
                    if D == 0 or (tgt == cur and not noop_blocks):
                        cur, ref = tgt, G[t, tgt]
                    else:
                        pending = (tgt, t + D, G[t, tgt])
                        ref = G[t, cur]
            beam[t] = cur
    return beam, meas


def run(G, starts, kind, prm, D, sigma, noop_blocks=True):
    """noop_blocks=True: behaviour of the original benchmark run (see cost_model_sim.simulate)."""
    rng = np.random.default_rng(0)
    if kind == "nb":
        return sim_neighbour(G, starts, prm, D, sigma, rng, noop_blocks)
    return simulate(G, starts, kind, prm, D, sigma, rng, noop_blocks)


# ---------------------------------------------------------------- metrics
class Data:
    def __init__(self, path, lb):
        T = np.load(path)
        G = T["gain_db"].astype(np.float64).reshape(len(T["traj_id"]), -1)
        self.G = np.where(np.isnan(G), -np.inf, G)
        self.starts = np.where(T["step"] == 0)[0]
        self.prof = T["profile_id"]
        self.tid = T["traj_id"].astype(np.int64)
        self.ntraj = int(self.tid.max()) + 1
        self.covered = np.isfinite(self.G).any(1)
        self.gbest = self.G.max(1)
        self.lb = lb
        self.se_ideal = self._se(self.gbest, 0.0)

    def _se(self, g, eta):
        snr = LB.snr_db(np.where(np.isfinite(g), g, np.nan), self.lb)
        return (1 - eta) * np.log2(1 + 10 ** (np.clip(np.nan_to_num(snr, nan=-300), -50, 80) / 10))

    def steps(self, beam, meas, n_sym, n_step):
        g = self.G[np.arange(len(beam)), beam]
        bad = (~np.isfinite(g)) | (self.gbest - g > 3.0)
        se = self._se(g, meas * n_sym / n_step)
        return bad, se, meas

    def per_traj(self, x, m):
        return np.bincount(self.tid[m], weights=x[m].astype(float), minlength=self.ntraj)


def summary(d, beam, meas, n_sym, n_step, dt):
    bad, se, ms = d.steps(beam, meas, n_sym, n_step)
    out = {}
    for pi, p in enumerate(PROFILES):
        m = (d.prof == pi) & d.covered
        if m.any():
            out[p] = {"bad_pct": float(100 * bad[m].mean()), "meas_per_s": float(ms[m].sum() / (m.sum() * dt)),
                      "se_pct_ideal": float(100 * se[m].mean() / d.se_ideal[m].mean())}
    return out, (bad, se, ms)


def boot(num_a, num_b, den, rng):
    """95% CI of (sum a - sum b) / sum den  (if num_b is None: sum a / sum den)."""
    idx = rng.integers(0, len(den), (B, len(den)))
    a = num_a[idx].sum(1) - (num_b[idx].sum(1) if num_b is not None else 0)
    r = a / np.maximum(den[idx].sum(1), 1e-300)
    return np.percentile(r, [2.5, 97.5]).tolist()


# ---------------------------------------------------------------- selection on validation
def select(val_sum, eps):
    sel = {}
    for p in PROFILES:
        ok = [(r[p]["meas_per_s"], lab) for lab, r in val_sum.items() if p in r and r[p]["bad_pct"] <= eps]
        sel[p] = min(ok)[1] if ok else None
    ok = [(np.mean([r[p]["meas_per_s"] for p in PROFILES]), lab) for lab, r in val_sum.items()
          if all(p in r and r[p]["bad_pct"] <= eps for p in PROFILES)]
    sel["global"] = min(ok)[1] if ok else None
    return sel


def select_neighbour(nb_val, hstar_val_rate):
    sel = {}
    for k in (1, 2, 3):
        for trig in ("periodic", "reactive"):
            labs = [l for l in nb_val if l.startswith(f"nb-k{k}-{trig}")]
            for p in PROFILES:
                cap = hstar_val_rate.get(p)
                if cap is None:
                    continue
                within = [(nb_val[l][p]["bad_pct"], l) for l in labs if nb_val[l][p]["meas_per_s"] <= cap]
                sel[(k, trig, p)] = min(within)[1] if within else min((nb_val[l][p]["meas_per_s"], l) for l in labs)[1]
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/h4_h5")
    ap.add_argument("--val", default=VAL)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    lb, cm = LB.load(), CM.load()
    dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
    D0, n0, s0 = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
    Ds = cm["switch_latency_steps"]["sensitivity"]
    Ns = cm["symbols_per_measured_beam"]["sensitivity"]
    Ss = cm["measurement_error_db"]["sensitivity"]
    rng = np.random.default_rng(2026)
    val = Data(args.val, lb)
    tests = {n: Data(p, lb) for n, p in TESTS.items()}
    rep = {"preregistration": "the project log 13.5-13.11 + amendments", "eps_pct": EPS, "default": {"D": D0, "n_sym": n0, "sigma": s0}}

    # ---------- validation sweeps at default cost
    print(f"Validation sweep (default cost D={D0}, n_sym={n0}, sigma={s0}) ...")
    H = hier_grid()
    hv = {l: summary(val, *run(val.G, val.starts, k, p, D0, s0), n0, n_step, dt)[0] for l, k, p in H}
    hstar = select(hv, EPS)
    print(f"  H*(1%) speed-aware: { {p: hstar[p] for p in PROFILES} }; global: {hstar['global']}")
    NB = neigh_grid()
    nv = {l: summary(val, *run(val.G, val.starts, k, p, D0, s0), n0, n_step, dt)[0] for l, k, p in NB}
    cap = {p: hv[hstar[p]][p]["meas_per_s"] for p in PROFILES if hstar[p]}
    nsel = select_neighbour(nv, cap)
    rep["validation"] = {"Hstar": hstar, "Hstar_val": {p: hv[hstar[p]][p] for p in PROFILES if hstar[p]},
                         "neighbour_selected": {f"k{k}-{t}-{p}": l for (k, t, p), l in nsel.items()},
                         "neighbour_val": {f"k{k}-{t}-{p}": nv[l][p] for (k, t, p), l in nsel.items()}}
    print(f"  [{(time.time()-t0)/60:.1f} min]")

    # ---------- test evaluation at the default cost: neighbour tracking, SE gap and rate ratio
    lab_of = {l: (k, p) for l, k, p in H + NB}
    h4_ok, h5_ok = True, True
    rep["tests"] = {}
    for name, d in tests.items():
        print(f"\n=== {name} (default cost)")
        cache = {}

        def ev(label, kind=None, prm=None):
            if label not in cache:
                kk, pp = (kind, prm) if kind else lab_of[label]
                beam, meas = run(d.G, d.starts, kk, pp, D0, s0)
                cache[label] = summary(d, beam, meas, n0, n_step, dt)
            return cache[label]

        gen_sum, (gbad, gse, gms) = ev("genie", "genie_full", {})
        res = {"genie": gen_sum}
        for p_i, p in enumerate(PROFILES):
            lab = hstar.get(p)
            if lab is None:
                print(f"  {p}: no H*(1%) on validation -> H4/H5 not evaluable for this profile")
                continue
            hs, (hbad, hse, hms) = ev(lab)
            m = (d.prof == p_i) & d.covered
            # SE gap to the genie-timed reference
            gap = gen_sum[p]["se_pct_ideal"] - hs[p]["se_pct_ideal"]
            ci_gap = [100 * c for c in boot(d.per_traj(gse, m), d.per_traj(hse, m), d.per_traj(d.se_ideal, m), rng)]
            # measurement-rate ratio to the genie-timed reference
            ratio = hs[p]["meas_per_s"] / max(gen_sum[p]["meas_per_s"], 1e-9)
            ci_ratio = boot(d.per_traj(hms, m), None, d.per_traj(gms, m), rng)
            ok1, ok3 = gap <= 1.0, ratio >= 1.3
            # neighbour tracking against H*
            viol = []
            for k in (1, 2, 3):
                for trig in ("periodic", "reactive"):
                    nl = nsel.get((k, trig, p))
                    if nl is None:
                        continue
                    ns = ev(nl)[0][p]
                    dom = ns["bad_pct"] <= hs[p]["bad_pct"] and ns["meas_per_s"] <= hs[p]["meas_per_s"]
                    res.setdefault("neighbour", {})[f"k{k}-{trig}-{p}"] = {**ns, "setting": nl, "dominates_Hstar": dom}
                    if dom and k <= 2:
                        viol.append(nl)
            h4_ok &= not viol
            h5_ok &= ok1 and ok3
            res[p] = {"Hstar": lab, "Hstar_metrics": hs[p], "genie": gen_sum[p],
                      "H5_1_se_gap_pts": gap, "H5_1_ci95": ci_gap, "H5_1_holds": ok1,
                      "H5_3_meas_ratio": ratio, "H5_3_ci95": ci_ratio, "H5_3_holds": ok3,
                      "H4_violations_k_le_2": viol}
            print(f"  {p:<13} H*={lab}: bad {hs[p]['bad_pct']:.2f}%, {hs[p]['meas_per_s']:.0f} meas/s, SE {hs[p]['se_pct_ideal']:.2f}% | "
                  f"genie bad {gen_sum[p]['bad_pct']:.2f}%, {gen_sum[p]['meas_per_s']:.0f} meas/s")
            print(f"      H5(1) SE gap {gap:.2f} pts CI [{ci_gap[0]:.2f}, {ci_gap[1]:.2f}] -> {'holds' if ok1 else 'FAILS'};  "
                  f"H5(3) ratio {ratio:.2f} CI [{ci_ratio[0]:.2f}, {ci_ratio[1]:.2f}] -> {'holds' if ok3 else 'FAILS'};  "
                  f"H4 {'no dominating neighbour (k<=2)' if not viol else 'VIOLATED by ' + ', '.join(viol)}")
            for key, v in res.get("neighbour", {}).items():
                if key.endswith(p):
                    print(f"        {key:<28} bad {v['bad_pct']:6.2f}%  {v['meas_per_s']:7.0f} meas/s  ({v['setting']})")
        # global mode (secondary)
        if hstar["global"]:
            res["Hstar_global"] = {"setting": hstar["global"], "metrics": ev(hstar["global"])[0]}
        rep["tests"][name] = res
        print(f"  [{(time.time()-t0)/60:.1f} min]")

    # ---------- sensitivity settings: H* re-selected on validation for each (D, sigma)
    print("\nH5(2): sensitivity settings (H* re-selected on validation for each D, sigma)")
    sens = {}
    h52_ok = True
    for D, sg in itertools.product(Ds, Ss):
        hv2 = {l: summary(val, *run(val.G, val.starts, k, p, D, sg), n0, n_step, dt)[0] for l, k, p in H} \
            if (D, sg) != (D0, s0) else hv
        hs2 = select(hv2, EPS)
        for name, d in tests.items():
            gb, gm = run(d.G, d.starts, "genie_full", {}, D, sg)
            runs = {}
            for p_i, p in enumerate(PROFILES):
                lab = hs2.get(p)
                if lab is None:
                    sens[f"D{D}_sig{sg:g}_{name}_{p}"] = {"Hstar": None}
                    h52_ok = False
                    continue
                if lab not in runs:
                    runs[lab] = run(d.G, d.starts, *lab_of[lab], D, sg)
                for ns in Ns:
                    gsum = summary(d, gb, gm, ns, n_step, dt)[0]
                    hsum = summary(d, *runs[lab], ns, n_step, dt)[0]
                    gap = gsum[p]["se_pct_ideal"] - hsum[p]["se_pct_ideal"]
                    sens[f"D{D}_sym{ns}_sig{sg:g}_{name}_{p}"] = {"Hstar": lab, "se_gap_pts": gap, "holds": gap <= 2.0}
                    h52_ok &= gap <= 2.0
        worst = max((v["se_gap_pts"] for k_, v in sens.items() if k_.startswith(f"D{D}_") and f"_sig{sg:g}_" in k_
                     and v.get("se_gap_pts") is not None), default=float("nan"))
        print(f"  D={D}, sigma={sg:g}: worst SE gap over n_sym, placements, profiles = {worst:.2f} pts  "
              f"[{(time.time()-t0)/60:.1f} min]")
    rep["H5_2_sensitivity"] = sens

    rep["verdict_primary"] = {
        "H4": "holds at every placement and profile" if h4_ok else "FAILS",
        "H5": "holds" if (h5_ok and h52_ok) else
              f"FAILS (parts: (1)&(3) {'ok' if h5_ok else 'fail'}, (2) {'ok' if h52_ok else 'fail'})"}
    print(f"\nVERDICT (pre-registered): H4 {rep['verdict_primary']['H4']}; H5 {rep['verdict_primary']['H5']}")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(f"Saved {args.out}/report.json  [{(time.time()-t0)/60:.1f} min]")


if __name__ == "__main__":
    main()
