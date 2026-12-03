"""
Best-beam changes and the loss of a neighbour tracker (Sections 5.2 and 5.3).

Best-beam changes between consecutive steps of a trajectory are local (same panel, index distance
1) or non-local (index distance >= 2, or a change of panel; 3 as sensitivity). Changes are excluded
when the geometric line-of-sight direction moved by at least one beam spacing (2/32 in u) during the
step, or when the panel facing it changed. A non-local change is a direct-wall switch when the
dominant class of the best beam changes between the direct-path group and a wall reflection.

Section 5.2: a reference tracker measures the serving beam and its two neighbours every step and
sweeps only on signal loss (latency and measurement error from the cost model). Its loss at each
step is attributed to a non-local or a local offset; steps without signal are excluded.
Section 5.3: share of direct-wall switches among the non-excluded non-local changes of vehicles.
Intervals: 95 % bootstrap over trajectories (10,000 resamples).

Run (project root, after attribute_paths.py):  python src/test_h1_h2.py
Output: results/h1_h2/report.json
"""
import argparse
import json
import os

import numpy as np

import cost_model as CM

N = 32
SPACING_U = 2.0 / N
PROFILES = ["pedestrian", "slow_vehicle", "fast_vehicle"]
TRAJ = "data/processed/trajectories"
ATTR = "data/processed/analysis"
DEFAULT_SETS = {
    "TX3": f"{TRAJ}/o1_28_tx3_rx0_traj_v1_test.npz",
    "TX6": f"{TRAJ}/o1_28_tx6_rx0_traj_v1_testonly_test.npz",
    "TX12": f"{TRAJ}/o1_28_tx12_rx0_traj_v1_testonly_test.npz",
}
B = 10_000


def boot_ratio(num, den, rng, b=B):
    """num, den: per-trajectory sums. Returns point estimate and 95% interval of sum(num)/sum(den)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() <= 0:
        return float("nan"), [float("nan"), float("nan")]
    idx = rng.integers(0, len(num), (b, len(num)))
    r = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300)
    return float(num.sum() / den.sum()), np.percentile(r, [2.5, 97.5]).tolist()


def events(best, covered, step, u_los, los_panel, thr):
    """Return per-step arrays for switch events at t (comparing t-1 -> t)."""
    prev = np.r_[-1, best[:-1]]
    ok = (step > 0) & covered & np.r_[False, covered[:-1]] & (best != prev) & (best >= 0) & (prev >= 0)
    p0, b0, p1, b1 = prev // N, prev % N, best // N, best % N
    cross = p0 != p1
    nonlocal_ = cross | (np.abs(b1 - b0) >= thr)
    # exclusion (a): LoS movement in u on the relevant panel
    lp_prev = np.r_[0, los_panel[:-1]]
    ref_panel = np.where(cross, lp_prev, p1)
    u_prev = np.r_[u_los[:1], u_los[:-1]]
    du = np.abs(u_los[np.arange(len(best)), ref_panel] - u_prev[np.arange(len(best)), ref_panel])
    excl_a = du >= SPACING_U
    excl_b = los_panel != lp_prev
    return ok, nonlocal_, excl_a, excl_b


def h1_tracker(G, starts, ends, D, sigma, rng):
    """k=1 every-step tracker. G [S,64] (-inf = no path). Returns serving beam per step."""
    S = len(G)
    serv = np.full(S, -1, np.int64)
    for s0, e0 in zip(starts, ends):
        if not np.isfinite(G[s0]).any():
            continue
        cur = int(np.argmax(G[s0]))
        serv[s0] = cur
        pending = None
        for t in range(s0 + 1, e0):
            if pending is not None and t >= pending[1]:
                cur = pending[0]
                pending = None
            if pending is None:
                if not np.isfinite(G[t - 1, cur]):
                    M = np.where(np.isfinite(G[t]))[0] if np.isfinite(G[t]).any() else np.arange(2 * N)
                else:
                    p, b = divmod(cur, N)
                    M = p * N + np.unique(np.clip([b - 1, b, b + 1], 0, N - 1))
                g = G[t, M].copy()
                if sigma > 0:
                    g = np.where(np.isfinite(g), g + rng.normal(0, sigma, len(g)), g)
                tgt = int(M[np.argmax(g)]) if np.isfinite(g).any() else cur   # nothing heard: keep beam
                if tgt != cur:
                    if D == 0:
                        cur = tgt
                    else:
                        pending = (tgt, t + D)
            serv[t] = cur
    return serv


def per_traj_sums(values, mask, traj_id, ntraj):
    return np.bincount(traj_id[mask], weights=values[mask], minlength=ntraj)


def analyse(name, traj_path, attr_path, D, sigma, rng):
    T = np.load(traj_path)
    A = np.load(attr_path)
    assert np.array_equal(T["traj_id"], A["traj_id"]) and np.array_equal(T["step"], A["step"]), "misaligned files"
    G = T["gain_db"].astype(np.float64).reshape(len(T["traj_id"]), -1)
    G = np.where(np.isnan(G), -np.inf, G)
    covered = A["covered"]
    best = A["best_beam64"].astype(np.int64)
    dom = A["dominant_class"].astype(np.int64)
    step, prof = T["step"], T["profile_id"]
    tid = T["traj_id"].astype(np.int64)
    ntraj = int(tid.max()) + 1
    starts = np.where(step == 0)[0]
    ends = np.r_[starts[1:], len(step)]
    out = {"trajectories": traj_path, "attribution": attr_path}

    # ---------------- share of direct-wall switches (Section 5.3) and change statistics
    for thr, tag in ((2, "primary_dIndex>=2"), (3, "sensitivity_dIndex>=3")):
        ok, nl, ea, eb = events(best, covered, step, A["u_los"], A["los_panel"].astype(np.int64), thr)
        prev_dom = np.r_[-1, dom[:-1]]
        lw = ((prev_dom == 0) & (dom == 1)) | ((prev_dom == 1) & (dom == 0))
        res = {}
        for grp, pids in (("vehicles", [1, 2]), ("slow_vehicle", [1]), ("fast_vehicle", [2]), ("pedestrian", [0])):
            m = ok & np.isin(prof, pids)
            keep = m & ~ea & ~eb
            nlk = keep & nl
            est, ci = boot_ratio(per_traj_sums(lw.astype(float), nlk, tid, ntraj),
                                 per_traj_sums(np.ones(len(step)), nlk, tid, ntraj), rng)
            res[grp] = {"switch_events": int(m.sum()), "excluded_a_los_moved": int((m & ea).sum()),
                        "excluded_b_los_panel_changed": int((m & eb & ~ea).sum()),
                        "nonlocal_share_of_kept_events_pct": float(100 * nlk.sum() / max(keep.sum(), 1)),
                        "nonlocal_kept_events": int(nlk.sum()),
                        "loswall_share_of_nonlocal_pct": 100 * est, "ci95_pct": [100 * c for c in ci]}
        out[f"H2_{tag}"] = res

    # ---------------- loss of the neighbour tracker (Section 5.2)
    h1 = {}
    for Dv, dtag in ((D, f"primary_D{D}"), (0, "variant_D0")) if D != 0 else ((0, "primary_D0"),):
        serv = h1_tracker(G, starts, ends, Dv, sigma, rng)
        rows = np.arange(len(serv))
        gserv = np.where(serv >= 0, G[rows, np.maximum(serv, 0)], -np.inf)
        gbest = G.max(1)
        has_sig = np.isfinite(gserv)
        loss = np.where(has_sig, gbest - gserv, 60.0)
        sp, sb = serv // N, serv % N
        bp, bb = best // N, best % N
        for thr, ttag in ((2, ">=2"), (3, ">=3")):
            nonloc = (sp != bp) | (np.abs(sb - bb) >= thr)
            geo = A["los_panel"].astype(np.int64) != sp
            for vtag, base in (("primary_no_signal_excluded", covered & has_sig & (serv >= 0)),
                               ("variant_i_no_signal_at_60dB", covered & (serv >= 0)),
                               ("variant_ii_also_geometric_panel_excluded", covered & has_sig & (serv >= 0) & ~geo)):
                for pi in (1, 2):
                    m = base & (prof == pi)
                    est, ci = boot_ratio(per_traj_sums(loss * nonloc, m, tid, ntraj),
                                         per_traj_sums(loss, m, tid, ntraj), rng)
                    h1.setdefault(dtag, {}).setdefault(f"dIndex{ttag}", {}).setdefault(vtag, {})[PROFILES[pi]] = {
                        "nonlocal_loss_share_pct": 100 * est, "ci95_pct": [100 * c for c in ci],
                        "steps": int(m.sum()), "no_signal_steps": int((covered & (serv >= 0) & ~has_sig & (prof == pi)).sum()),
                        "mean_loss_db": float(loss[m].mean()) if m.any() else float("nan")}
    out["H1"] = h1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None, help="NAME=trajectory.npz ... (default: TX3, TX6, TX12 tests)")
    ap.add_argument("--attr-dir", default=ATTR)
    ap.add_argument("--out", default="results/h1_h2")
    args = ap.parse_args()
    sets = dict(s.split("=", 1) for s in args.sets) if args.sets else DEFAULT_SETS
    cm = CM.load()
    D, sigma = CM.value(cm, "switch_latency_steps"), CM.value(cm, "measurement_error_db")
    rng = np.random.default_rng(2026)
    os.makedirs(args.out, exist_ok=True)
    report = {"preregistration": "the project log 13.2, 13.10, 13.11 + amendment 2026-10-04", "D": D, "sigma_db": sigma,
              "bootstrap_resamples": B, "sets": {}}
    verdict = {"H1": True, "H2": True}
    for name, tp in sets.items():
        ap_ = os.path.join(args.attr_dir, os.path.splitext(os.path.basename(tp))[0] + "_pathattr_v1.npz")
        print(f"\n=== {name}  ({tp})")
        r = analyse(name, tp, ap_, D, sigma, rng)
        report["sets"][name] = r
        h2 = r["H2_primary_dIndex>=2"]["vehicles"]
        print(f"  switch events (vehicles): {h2['switch_events']}, excluded (a) {h2['excluded_a_los_moved']}, "
              f"(b) {h2['excluded_b_los_panel_changed']}; non-local share of kept {h2['nonlocal_share_of_kept_events_pct']:.1f}%")
        ok2 = h2["loswall_share_of_nonlocal_pct"] >= 50
        verdict["H2"] &= ok2
        print(f"  H2  LoS<->wall share of non-local events: {h2['loswall_share_of_nonlocal_pct']:.1f}% "
              f"CI [{h2['ci95_pct'][0]:.1f}, {h2['ci95_pct'][1]:.1f}]  (n={h2['nonlocal_kept_events']})  "
              f"-> {'holds' if ok2 else 'FAILS'}")
        s3 = r["H2_sensitivity_dIndex>=3"]["vehicles"]
        print(f"      sensitivity |d|>=3: {s3['loswall_share_of_nonlocal_pct']:.1f}% CI [{s3['ci95_pct'][0]:.1f}, {s3['ci95_pct'][1]:.1f}]")
        prim = r["H1"][f"primary_D{D}"]["dIndex>=2"]["primary_no_signal_excluded"]
        for pn in ("slow_vehicle", "fast_vehicle"):
            v = prim[pn]
            ok1 = v["nonlocal_loss_share_pct"] >= 50
            verdict["H1"] &= ok1
            print(f"  H1  {pn:<13} non-local loss share: {v['nonlocal_loss_share_pct']:.1f}% "
                  f"CI [{v['ci95_pct'][0]:.1f}, {v['ci95_pct'][1]:.1f}]  (no-signal steps excluded: {v['no_signal_steps']}) "
                  f"-> {'holds' if ok1 else 'FAILS'}")
        for vt in ("variant_i_no_signal_at_60dB", "variant_ii_also_geometric_panel_excluded"):
            vv = r["H1"][f"primary_D{D}"]["dIndex>=2"][vt]
            print(f"      {vt}: slow {vv['slow_vehicle']['nonlocal_loss_share_pct']:.1f}%, "
                  f"fast {vv['fast_vehicle']['nonlocal_loss_share_pct']:.1f}%")
        s3 = r["H1"][f"primary_D{D}"]["dIndex>=3"]["primary_no_signal_excluded"]
        print(f"      sensitivity |d|>=3: slow {s3['slow_vehicle']['nonlocal_loss_share_pct']:.1f}%, "
              f"fast {s3['fast_vehicle']['nonlocal_loss_share_pct']:.1f}%")
    report["verdict_primary"] = {k: ("holds at every placement" if v else "FAILS") for k, v in verdict.items()}
    print(f"\nVERDICT (pre-registered primary rules): H1 {report['verdict_primary']['H1']}; "
          f"H2 {report['verdict_primary']['H2']}")
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"Saved {args.out}/report.json")


if __name__ == "__main__":
    main()
