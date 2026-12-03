"""
Prints the full path list and the beam gains of a few users, to show why a given beam is best.

  python src/inspect_users.py
  python src/inspect_users.py --xy 250 450 --xy 270 380   # specific positions
"""
import argparse

import numpy as np

from geometry_check import load_scene
from label_diagnostics import U_DFT, path_u
from label_stability import DEFAULT_RAW, gains


def show(D, i, txy):
    rx = D["rx_pos"][i]
    d = rx - D["tx_pos"].ravel()
    front = np.array([1 if d[1] >= 0 else -1])
    print("\n" + "=" * 92)
    print(f"user {i}: rx=({rx[0]:.2f}, {rx[1]:.2f})  dx={d[0]:.1f} m  dy={d[1]:.1f} m  "
          f"panel B facing {'north' if front[0] > 0 else 'south'}")
    print(f"  {'path':>4} {'P(dBW)':>8} {'rel(dB)':>8} {'az':>8} {'zen':>7} {'delay(ns)':>10} "
          f"{'inter':>6} {'u_A(y)':>8} {'u_B(x)':>8} {'beamA':>6} {'beamB':>6} {'B front?':>8}")
    P = D["power"][i]
    ok = ~np.isnan(P)
    p0 = np.nanmax(P)
    for l in np.where(ok)[0]:
        az, zen = D["aod_az"][i, l], D["aod_el"][i, l]
        uA, uB = path_u(az, zen, "y"), path_u(az, zen, "x")
        bA = int(np.argmin(np.abs(((U_DFT - uA + 1) % 2) - 1)))
        bB = int(np.argmin(np.abs(((U_DFT - uB + 1) % 2) - 1)))
        inf = np.sign(np.sin(np.radians(az))) == front[0]
        print(f"  {l:>4} {P[l]:8.2f} {P[l]-p0:8.2f} {az:8.2f} {zen:7.2f} "
              f"{D['delay'][i, l]*1e9:10.1f} {D['inter'][i, l]:6.0f} {uA:8.3f} {uB:8.3f} "
              f"{bA:6d} {bB:6d} {'yes' if inf else 'NO':>8}")
    for name, axis, fr in [("A", "y", None), ("B", "x", front)]:
        for band, ns in [("narrow", 1), ("wide100", 64)]:
            g = gains(D, np.array([i]), axis, fr, n_sub=ns)[0]
            g_db = 10 * np.log10(g / g.max())
            top = np.argsort(-g)[:4]
            print(f"  config {name} {band:<8} top beams: " +
                  ", ".join(f"{b} ({g_db[b]:+.1f} dB)" for b in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=DEFAULT_RAW)
    ap.add_argument("--scene", default="t003_tx000_r000")
    ap.add_argument("--xy", type=float, nargs=2, action="append")
    args = ap.parse_args()
    D = load_scene(args.raw_dir, args.scene)
    rx, txy = D["rx_pos"], D["tx_pos"].ravel()

    if args.xy:
        users = [int(np.argmin(np.hypot(rx[:, 0] - x, rx[:, 1] - y))) for x, y in args.xy]
    else:
        rng = np.random.default_rng(3)
        cand = np.where(rx[:, 1] < txy[1] - 50)[0]
        cand = rng.choice(cand, min(3000, len(cand)), replace=False)
        g = gains(D, cand, "x", -np.ones(len(cand), int), n_sub=64)
        best_u = U_DFT[g.argmax(1)]
        neg = cand[best_u < 0]
        pos = cand[best_u > 0]
        print(f"south-side sample: {len(neg)/len(cand)*100:.1f}% have a config-B best beam with u < 0")
        users = list(rng.choice(neg, min(3, len(neg)), replace=False)) + \
            list(rng.choice(pos, min(1, len(pos)), replace=False))
    for i in users:
        show(D, int(i), txy)


if __name__ == "__main__":
    main()