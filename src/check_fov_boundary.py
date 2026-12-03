"""
Field-of-view boundary check (Section 3.2): users whose number of paths inside a panel's
front half-space differs between the stored dataset and an inclusive +/-90 degree mask, and the
local azimuths responsible.
"""
import numpy as np
from geometry_check import load_scene

z = np.load("data/processed/o1_28_tx3_rx0_beamgains_v1.npz")
raw = load_scene("deepmimo_scenarios/o1_28", "t003_tx000_r000")
az, P = raw["aod_az"], raw["power"]
wrap = lambda a: (a + 180) % 360 - 180
for pi, (name, g) in enumerate([("south", -90), ("north", 90)]):
    local = wrap(np.nan_to_num(az) - g)
    mask = ~np.isnan(P) & (np.abs(local) <= 90)
    diff = mask.sum(1) != z["n_paths_panel"][:, pi]
    print(f"\n{name}: users with differing path count: {diff.sum():,} "
          f"({diff.mean()*100:.4f}%)")
    if diff.any():
        la = np.abs(local[diff][mask[diff]])
        print("  |local az| of masked paths for those users (deg), min/max:",
              round(float(la.min()), 6), round(float(la.max()), 6))
        print("  paths at |local az| >= 89.999 deg:", int((la >= 89.999).sum()))
        hit = diff & (z["best_panel"] == pi)
        print(f"  of these, users whose best label is on this panel: {hit.sum():,}")
        print("  stored n_paths for a few:", z["n_paths_panel"][diff, pi][:10],
              " mask counts:", mask.sum(1)[diff][:10])
        