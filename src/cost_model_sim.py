"""
Simulator for beam tracking under the cost model (Section 3.4) and reference schemes.

Per 5 ms step: the serving-beam gain of the previous step is known without cost; a scheme may
measure a set of beams at step t (overhead = beams x symbols per beam / 560) and sees their gains
at step t, with optional Gaussian error; the strongest measured beam becomes the new serving beam
D steps later; no new measurement is made while a switch is pending; every trajectory starts on
the best beam (initial access, not charged).

Schemes: ideal (best beam, no cost), never switch, periodic full sweep, reactive full sweep,
reactive local sweep, hierarchical sweep and the genie-timed reference (full sweep exactly when the
best beam differs from the serving beam). Metrics per mobility profile: loss against the best
beam, misaligned steps (> 3 dB), beams measured per second, overhead, switches per second and
effective spectral efficiency (14). Link budget from config/link_budget.json.

Run (project root):
  python src/cost_model_sim.py                   # default configuration and sensitivity settings
  python src/cost_model_sim.py --no-sensitivity
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

import cost_model as CM
import link_budget as LB

PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
N_ANT = 32
THRESHOLDS = [-15, -10, -5, 0, 5, 10]
LOSS_CAP_DB = 60.0


def policies_main():
    out = [("ideal", "ideal", {}), ("never", "never", {})]
    for p in (4, 8, 16, 32):
        out.append((f"periodic-full-{p*5}ms", "periodic_full", {"P": p}))
    for d in (3.0, 6.0):
        out.append((f"reactive-full-{d:g}dB", "reactive_full", {"delta": d}))
        out.append((f"reactive-local-{d:g}dB", "reactive_local", {"delta": d}))
    out.append(("hierarchical-160/20ms-K4", "hierarchical", {"P1": 32, "P2": 4, "K": 4}))
    out.append(("hierarchical-320/20ms-K4", "hierarchical", {"P1": 64, "P2": 4, "K": 4}))
    out.append(("genie-full", "genie_full", {}))
    return out


def policies_sensitivity():
    return [("periodic-full-20ms", "periodic_full", {"P": 4}),
            ("periodic-full-80ms", "periodic_full", {"P": 16}),
            ("reactive-full-3dB", "reactive_full", {"delta": 3.0}),
            ("reactive-local-3dB", "reactive_local", {"delta": 3.0}),
            ("hierarchical-160/20ms-K4", "hierarchical", {"P1": 32, "P2": 4, "K": 4}),
            ("genie-full", "genie_full", {})]


def simulate(G, starts, kind, prm, D, sigma, rng, noop_blocks=True):
    """G [S,64] true gains (dB, -inf = none). Returns serving beam per step and #beams measured.
    noop_blocks=True reproduces the original benchmark run: a measurement that confirms the serving
    beam still occupies the switch pipeline for D steps (blocks measuring when D >= 2). False (corrected
    simulator): only an actual beam change is pending, as in ppt.py and test_h1_h2.h1_tracker."""
    S = len(G)
    best = G.argmax(1)
    if kind == "ideal":
        return best.copy(), np.zeros(S, np.int32)
    beam = np.empty(S, np.int64)
    meas = np.zeros(S, np.int32)
    all_beams = np.arange(2 * N_ANT)
    ends = np.r_[starts[1:], S]
    for s0, e0 in zip(starts, ends):
        cur = int(best[s0])
        beam[s0] = cur
        ref = G[s0, cur]
        pending = None
        last_full = None                                  # measured gains of the last full sweep
        k = 0                                             # steps since trajectory start
        for t in range(s0 + 1, e0):
            k += 1
            if pending is not None and t >= pending[1]:
                cur, ref = pending[0], pending[2]
                pending = None
            if kind != "never" and pending is None:
                obs = G[t - 1, cur]
                if sigma > 0 and np.isfinite(obs):
                    obs += rng.normal(0, sigma)
                lost = not np.isfinite(obs)
                M = None
                if kind == "periodic_full":
                    if k % prm["P"] == 0 or lost:
                        M = all_beams
                elif kind == "reactive_full":
                    if lost or obs < ref - prm["delta"]:
                        M = all_beams
                elif kind == "reactive_local":
                    if lost:
                        M = all_beams
                    elif obs < ref - prm["delta"]:
                        p, b = divmod(cur, N_ANT)
                        M = p * N_ANT + np.clip(np.array([b - 1, b, b + 1]), 0, N_ANT - 1)
                        M = np.unique(M)
                elif kind == "hierarchical":
                    if lost or last_full is None or k % prm["P1"] == 0:
                        M = all_beams
                    elif k % prm["P2"] == 0:
                        top = np.argsort(-last_full)[: prm["K"]]
                        M = np.unique(np.r_[top, cur])
                elif kind == "genie_full":
                    if best[t] != cur:
                        M = all_beams
                if M is not None:
                    meas[t] = len(M)
                    g = G[t, M].copy()
                    if sigma > 0:
                        g = g + rng.normal(0, sigma, len(M))
                    if len(M) == 2 * N_ANT:
                        last_full = g.copy()
                    tgt = int(M[np.argmax(g)])
                    new_ref = G[t, tgt]
                    if D == 0 or (tgt == cur and not noop_blocks):
                        cur, ref = tgt, new_ref
                    else:
                        pending = (tgt, t + D, new_ref)
                        ref = G[t, cur]                   # keep tracking the current beam meanwhile
            beam[t] = cur
    return beam, meas


def evaluate(G, beam, meas, prof, lb, n_sym, n_step, dt, se_ideal):
    rows = {}
    g_cur = G[np.arange(len(G)), beam]
    loss = np.where(np.isfinite(g_cur), G.max(1) - g_cur, LOSS_CAP_DB)
    snr = LB.snr_db(np.where(np.isfinite(g_cur), g_cur, np.nan), lb)
    eta = meas * n_sym / n_step
    se = (1 - eta) * np.log2(1 + 10 ** (np.clip(snr, -50, 80) / 10))
    for pi, name in enumerate(PROFILES):
        m = prof == pi
        if not m.any():
            continue
        r = {"loss_db_mean": float(loss[m].mean()), "loss_db_p95": float(np.percentile(loss[m], 95)),
             "steps_loss_gt3db_pct": float(np.mean(loss[m] > 3) * 100),
             "beams_measured_per_s": float(meas[m].sum() / (m.sum() * dt)),
             "overhead_pct": float(eta[m].mean() * 100),
             "switches_per_s": float(np.mean(np.r_[False, beam[1:] != beam[:-1]][m]) / dt),
             "se_eff_mean": float(se[m].mean()),
             "se_eff_vs_ideal_pct": float(se[m].mean() / se_ideal[m].mean() * 100)}
        for th in THRESHOLDS:
            r[f"pct_steps_snr_below_{th}dB"] = float(np.mean(snr[m] < th) * 100)
        rows[name] = r
    return rows


def run_set(G, starts, prof, pol_list, D, n_sym, sigma, lb, n_step, dt, seed=0):
    beam_i, meas_i = simulate(G, starts, "ideal", {}, 0, 0.0, None)
    g_i = G[np.arange(len(G)), beam_i]
    se_ideal = np.log2(1 + 10 ** (np.clip(LB.snr_db(g_i, lb), -50, 80) / 10))
    out = {}
    for label, kind, prm in pol_list:
        rng = np.random.default_rng(seed)
        beam, meas = simulate(G, starts, kind, prm, D, sigma, rng)
        # the ideal reference is cost-free by definition
        out[label] = evaluate(G, beam, meas if kind != "ideal" else np.zeros_like(meas),
                              prof, lb, n_sym, n_step, dt, se_ideal)
    return out


def print_table(res, title):
    print(f"\n{title}")
    for prof in PROFILES:
        print(f"\n  {prof}")
        print(f"    {'policy':<26} {'loss':>6} {'p95':>6} {'>3dB%':>6} {'meas/s':>8} {'OH%':>6} "
              f"{'sw/s':>5} {'SEeff':>6} {'%ideal':>7} {'<-10dB%':>8}")
        for label, r in res.items():
            r = r.get(prof)
            if r is None:
                continue
            print(f"    {label:<26} {r['loss_db_mean']:6.2f} {r['loss_db_p95']:6.2f} {r['steps_loss_gt3db_pct']:6.2f} "
                  f"{r['beams_measured_per_s']:8.1f} {r['overhead_pct']:6.2f} {r['switches_per_s']:5.1f} "
                  f"{r['se_eff_mean']:6.2f} {r['se_eff_vs_ideal_pct']:7.2f} {r['pct_steps_snr_below_-10dB']:8.3f}")


def plots(res, out_dir, tag):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, prof in zip(axes, PROFILES):
        for label, r in res.items():
            r = r.get(prof)
            if r is None or label in ("ideal",):
                continue
            x = max(r["beams_measured_per_s"], 0.5)
            ax.semilogx(x, r["loss_db_mean"], "o", ms=5)
            ax.annotate(label, (x, r["loss_db_mean"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_title(prof, fontsize=9)
        ax.set_yscale("symlog", linthresh=0.05)        # separates the many points near 0 dB
        ax.set_xlabel("Beams measured per second (log)")
        ax.set_ylabel("Mean beamforming loss (dB, symlog)")
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"tradeoff_loss_{tag}.png"), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, prof in zip(axes, PROFILES):
        for label, r in res.items():
            r = r.get(prof)
            if r is None or label in ("ideal",):
                continue
            x = max(r["beams_measured_per_s"], 0.5)
            ax.semilogx(x, r["se_eff_vs_ideal_pct"], "o", ms=5)
            ax.annotate(label, (x, r["se_eff_vs_ideal_pct"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_title(prof, fontsize=9)
        ax.set_xlabel("Beams measured per second (log)")
        ax.set_ylabel("Effective SE (% of ideal)")
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"tradeoff_se_{tag}.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="data/processed/trajectories/o1_28_tx3_rx0_traj_v1_test.npz")
    ap.add_argument("--lb-config", default=LB.CONFIG)
    ap.add_argument("--cm-config", default=CM.CONFIG)
    ap.add_argument("--out", default="results/cost_model_sim")
    ap.add_argument("--no-sensitivity", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lb, cm = LB.load(args.lb_config), CM.load(args.cm_config)
    print("Link budget:", LB.describe(lb))
    if CM.unverified(cm):
        print("  cost-model parameters with VERIFY notes:", ", ".join(CM.unverified(cm)))
    dt = CM.value(cm, "decision_step_s")
    n_step = CM.value(cm, "symbols_per_step")
    D0 = CM.value(cm, "switch_latency_steps")
    n0 = CM.value(cm, "symbols_per_measured_beam")
    s0 = CM.value(cm, "measurement_error_db")

    T = np.load(args.traj)
    G = np.where(np.isnan(T["gain_db"]), -np.inf, T["gain_db"].astype(np.float64)).reshape(len(T["traj_id"]), -1)
    tid, step, prof = T["traj_id"], T["step"], T["profile_id"]
    starts = np.where(step == 0)[0]
    print(f"\n{len(starts)} trajectories, {len(G):,} steps, {G.shape[1]} beams")

    report = {"link_budget": LB.describe(lb), "cost_model": cm, "trajectories": args.traj}
    t0 = time.time()
    main_res = run_set(G, starts, prof, policies_main(), D0, n0, s0, lb, n_step, dt)
    report["main"] = {"D_steps": D0, "symbols_per_beam": n0, "meas_error_db": s0, "results": main_res}
    print_table(main_res, f"MAIN: latency D={D0} step(s), {n0} symbol(s)/beam, error {s0} dB  "
                          f"({time.time()-t0:.0f} s)")
    plots(main_res, args.out, "main")

    if not args.no_sensitivity:
        sens = {}
        Ds = cm["switch_latency_steps"].get("sensitivity", [D0])
        Ns = cm["symbols_per_measured_beam"].get("sensitivity", [n0])
        Ss = cm["measurement_error_db"].get("sensitivity", [s0])
        print("\nSENSITIVITY (fast vehicles; loss dB / SE_eff % of ideal):")
        hdr = "    " + f"{'D':>2} {'sym':>4} {'err':>4} | " + " | ".join(f"{p[0][:22]:>22}" for p in policies_sensitivity())
        print(hdr)
        for D, ns, sg in itertools.product(Ds, Ns, Ss):
            r = run_set(G, starts, prof, policies_sensitivity(), D, ns, sg, lb, n_step, dt)
            sens[f"D{D}_sym{ns}_err{sg:g}"] = r
            cells = [f"{r[l]['fast_vehicle']['loss_db_mean']:5.2f}dB/{r[l]['fast_vehicle']['se_eff_vs_ideal_pct']:6.2f}%"
                     for l, _, _ in policies_sensitivity()]
            print("    " + f"{D:>2} {ns:>4} {sg:>4g} | " + " | ".join(f"{c:>22}" for c in cells), flush=True)
        report["sensitivity"] = sens

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nSaved {args.out}/report.json and trade-off plots ({(time.time()-t0)/60:.1f} min total)")


if __name__ == "__main__":
    main()
