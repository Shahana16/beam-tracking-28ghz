"""
Link budget (Section 3.2, eq. (5)): the only place where transmit power, noise figure and noise
bandwidth are defined.

  SNR_b [dB] = P_tx [dBm] + G_b [dB] - N [dBm],   N = -174 + 10 log10(B_noise) + NF

G_b is the stored beamformed gain relative to a 0 dBW isotropic transmitter; P_tx is the total
power fed to the serving panel. Values and their 3GPP sources are in config/link_budget.json.
Every other script uses snr_db() from here; no SNR values are stored.
"""
import json
import os

import numpy as np

CONFIG = "config/link_budget.json"
N_ANT = 32

DEFAULTS = {
    "p_tx_dbm": 35.0,
    "p_tx_source": "PLACEHOLDER - verify in docs/ (document, table, page)",
    "ue_noise_figure_db": 10.0,
    "ue_noise_figure_source": "PLACEHOLDER - verify in docs/ (document, table, page)",
    "noise_psd_dbm_per_hz": -174.0,
    "occupied_bandwidth_hz": 66 * 12 * 120e3,
    "occupied_bandwidth_note": "NR 100 MHz channel, 120 kHz SCS, 66 RB x 12 subcarriers = 95.04 MHz",
    "failure_threshold_db": -10.0,
    "failure_threshold_source": "PLACEHOLDER - derive from a named criterion (lowest-MCS SINR or TS 38.133 RLM Qout)",
}


def load(path=CONFIG):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(DEFAULTS, f, indent=2)
        print(f"  created {path} with PLACEHOLDER values - verify and edit before reporting results")
    with open(path) as f:
        lb = json.load(f)
    lb["noise_dbm"] = lb["noise_psd_dbm_per_hz"] + 10 * np.log10(lb["occupied_bandwidth_hz"]) + lb["ue_noise_figure_db"]
    lb["eirp_dbm"] = lb["p_tx_dbm"] + 10 * np.log10(N_ANT)
    lb["placeholders"] = [k for k, v in lb.items() if isinstance(v, str) and "PLACEHOLDER" in v]
    return lb


def snr_db(gain_db, lb):
    """Gain array (any shape, dB, NaN = no path) -> SNR in dB (NaN -> -inf)."""
    g = np.asarray(gain_db, dtype=np.float64)
    return np.where(np.isnan(g), -np.inf, lb["p_tx_dbm"] + g - lb["noise_dbm"])


def describe(lb):
    return (f"P_tx {lb['p_tx_dbm']:.1f} dBm (EIRP {lb['eirp_dbm']:.1f} dBm with the 32-element panel), "
            f"NF {lb['ue_noise_figure_db']:.1f} dB, B_noise {lb['occupied_bandwidth_hz']/1e6:.2f} MHz "
            f"-> noise {lb['noise_dbm']:.2f} dBm; failure threshold {lb['failure_threshold_db']:.1f} dB")
