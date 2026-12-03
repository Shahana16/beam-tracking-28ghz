"""
Path-pair tracking (PPT), the scheme of Section 4.2.

Inputs a base station has: the serving-beam gain history, the last measured gain of each measured
beam and the mobility profile. At each 5 ms step (decisions use information up to t-1; measurements
at t see the gains of step t):
  full sweep   if the serving beam had no signal, every P_f steps, or if the last candidate
               measurement found the candidates stale (best value more than the stale threshold
               below the reference)
  candidates   the serving beam, its two neighbours, the J strongest remembered beams that are
               non-local to the serving beam (index distance >= 2 or the other panel) and their
               neighbours within W_c beams; measured every P_c steps, or when the serving gain
               falls more than delta dB below its reference
  switch       to the strongest measured beam, applied after the latency D
The first decision step of a trajectory is a charged full sweep, as for the hierarchical sweep.
"""
import itertools

import numpy as np

N = 32
NB = 2 * N


def grid():
    keys = ("P_c", "delta", "J", "W", "P_f", "delta_f", "h")
    vals = ((1, 2, 4, 8, 16, 32), (0.5, 1.0, 2.0, 3.0), (1, 2), (0, 1), (32, 64, 128, 256, 512), (3.0, 6.0), (0.0,))
    return [dict(zip(keys, v)) for v in itertools.product(*vals)]


def label(p):
    return (f"ppt-Pc{p['P_c']}-d{p['delta']:g}-J{p['J']}-W{p.get('W', 0)}-Pf{p['P_f']}"
            f"-df{p['delta_f']:g}-h{p['h']:g}")


def candidates(cur, mem, J, W=0):
    p, b = divmod(cur, N)
    local = p * N + np.unique(np.clip([b - 1, b, b + 1], 0, N - 1))
    idx = np.arange(NB)
    nonlocal_ = ((idx // N) != p) | (np.abs((idx % N) - b) >= 2)
    m = np.where(nonlocal_ & np.isfinite(mem), mem, -np.inf)
    comp = []
    if np.isfinite(m).any():
        order = np.argsort(-m, kind="stable")
        comp = [int(i) for i in order[:J] if np.isfinite(m[i])]
    extra = []
    for c in comp:
        pc, bc = divmod(c, N)
        extra.extend((pc * N + np.clip(np.arange(bc - W, bc + W + 1), 0, N - 1)).tolist())
    return np.unique(np.r_[local, comp, extra]).astype(np.int64)


def simulate_ppt(G, starts, prm, D, sigma, rng, stats=None):
    """G [S,64] dB (-inf = no path). Returns serving beam and number of beams measured per step."""
    S = len(G)
    prof_of = stats.pop("_prof") if (stats is not None and "_prof" in stats) else None
    beam = np.empty(S, np.int64)
    meas = np.zeros(S, np.int32)
    ends = np.r_[starts[1:], S]
    allb = np.arange(NB)
    for s0, e0 in zip(starts, ends):
        cur = int(np.argmax(G[s0]))
        beam[s0] = cur
        ref = G[s0, cur]
        mem = np.full(NB, -np.inf)
        mem[cur] = G[s0, cur]
        age_full = 10 ** 9                  # first decision step does a (charged) full sweep, as hierarchical
        stale = False
        pending = None
        n = 0
        for t in range(s0 + 1, e0):
            n += 1
            age_full += 1
            if pending is not None and t >= pending[1]:
                cur, ref = pending[0], pending[2]
                pending = None
            if pending is None:
                obs = G[t - 1, cur]
                if sigma > 0 and np.isfinite(obs):
                    obs = obs + rng.normal(0, sigma)
                M, full = None, False
                if (not np.isfinite(obs)) or age_full >= prm["P_f"] or stale:
                    M, full = allb, True
                    if stats is not None:
                        why = "lost" if not np.isfinite(obs) else ("stale" if stale else "periodic")
                        stats.setdefault(int(prof_of[t]) if prof_of is not None else 0, {}).setdefault(why, 0)
                        stats[int(prof_of[t]) if prof_of is not None else 0][why] += 1
                elif obs < ref - prm["delta"] or n % prm["P_c"] == 0:
                    M = candidates(cur, mem, prm["J"], prm.get("W", 0))
                if M is not None:
                    meas[t] = len(M)
                    g = G[t, M].copy()
                    if sigma > 0:
                        g = np.where(np.isfinite(g), g + rng.normal(0, sigma, len(M)), g)
                    mem[M] = g
                    if full:
                        age_full = 0
                    stale = False
                    if np.isfinite(g).any():
                        i = int(np.argmax(g))
                        tgt = int(M[i])
                        gc = mem[cur] if cur in M else -np.inf
                        if tgt != cur and not (g[i] > gc + prm["h"]):
                            tgt = cur
                        if not full and g[i] < ref - prm["delta_f"]:
                            stale = True
                        new_ref = G[t, tgt]
                        if tgt == cur:
                            ref = new_ref
                        elif D == 0:
                            cur, ref = tgt, new_ref
                        else:
                            pending = (tgt, t + D, new_ref)
                            ref = G[t, cur]
                    else:
                        stale = True
            beam[t] = cur
    return beam, meas
