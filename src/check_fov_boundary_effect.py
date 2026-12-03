"""
Effect of the field-of-view boundary convention on the few south-panel users it affects
(Section 3.2).
"""
import numpy as np
from geometry_check import load_scene
from generate_beam_dataset_old import manual_panel_gains

z = np.load("data/processed/o1_28_tx3_rx0_beamgains_v1.npz")
raw = load_scene("deepmimo_scenarios/o1_28", "t003_tx000_r000")
wrap = lambda a: (a + 180) % 360 - 180
mask = ~np.isnan(raw["power"]) & (np.abs(wrap(np.nan_to_num(raw["aod_az"]) + 90)) <= 90)
u = np.where(mask.sum(1) != z["n_paths_panel"][:, 0])[0]
g_incl, _, _ = manual_panel_gains(raw["power"][u], raw["phase"][u], raw["aod_az"][u],
                                  raw["aod_el"][u], raw["delay"][u], -90)
g_store = z["gain_db"][u, 0]
for i, k in enumerate(u):
    print(f"user {k}: best beam stored {np.nanargmax(g_store[i])} vs inclusive "
          f"{np.nanargmax(g_incl[i])}, best gain stored {np.nanmax(g_store[i]):.3f} dB vs "
          f"inclusive {np.nanmax(g_incl[i]):.3f} dB, max |diff| over beams "
          f"{np.nanmax(np.abs(g_store[i] - g_incl[i])):.3f} dB")