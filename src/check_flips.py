"""
Fast best-beam flips (Section 3.3): are quick back-and-forth changes of the best beam
near-ties between two beams, or real gain losses?
"""
import numpy as np

z = np.load("data/processed/trajectories/o1_28_tx3_rx0_traj_v1_test.npz")
G = z["gain_db"].reshape(len(z["traj_id"]), -1).astype(float)
G = np.where(np.isnan(G), -np.inf, G)
lab, tid, prof = G.argmax(1), z["traj_id"], z["profile_id"]
n = len(lab)
t = np.where((lab[1:] != lab[:-1]) & (tid[1:] == tid[:-1]))[0] + 1      # label changes
ret = np.zeros(len(t), bool)
for k in (1, 2, 3):                                                       # flips back within 15 ms
    tk = np.minimum(t + k, n - 1)
    ret |= (t + k < n) & (tid[tk] == tid[t]) & (lab[tk] == lab[t - 1])
loss = G[t, lab[t]] - G[t, lab[t - 1]]        # dB lost at step t by keeping the previous beam
for pi, name in enumerate(["pedestrian", "slow_vehicle", "fast_vehicle"]):
    m = prof[t] == pi
    print(f"\n{name}: {m.sum()} label changes, {ret[m].mean()*100:.1f}% flip back within 15 ms")
    for kind, sel in [("flip-back", m & ret), ("lasting", m & ~ret)]:
        if sel.any():
            l = loss[sel]
            print(f"  {kind:<9} n={sel.sum():5d}  loss of keeping old beam (dB) "
                  f"p50 {np.percentile(l,50):.3f}  p95 {np.percentile(l,95):.3f}  max {l.max():.3f}")