"""
Parameters of the measurement and switching cost model (Section 3.4, Table 1).

The model is abstract and informed by 3GPP NR; it does not reproduce NR procedures. For every
parameter it stores the value, the 3GPP text it is based on ("calibration_source") and what the
abstraction leaves out ("abstracts"). Values are kept in config/cost_model.json.
"""
import json
import os

CONFIG = "config/cost_model.json"

DEFAULTS = {
    "decision_step_s": {
        "value": 0.005,
        "calibration_source": "design choice; equals the trajectory time step",
        "abstracts": "decisions only at 5 ms boundaries; NR can act per slot (0.125 ms at 120 kHz)"},
    "symbols_per_step": {
        "value": 560,
        "calibration_source": "TS 38.211 V19.5.0 Table 4.3.2-1: 14 symbols/slot (normal CP); "
                              "120 kHz SCS -> 0.125 ms slots -> 40 slots x 14 = 560 symbols per 5 ms",
        "abstracts": "overhead counted as a fraction of one link's OFDM symbols; NR allocates "
                     "reference-signal resource elements per slot and shares them across users"},
    "symbols_per_measured_beam": {
        "value": 1, "sensitivity": [1, 4],
        "calibration_source": "1: UE-specific CSI-RS for beam management, TS 38.214 V19.5.0 cl. 5.1.6.1.2 "
                              "(repetition 'off': transmit-beam sweep); shortest CSI-RS resource in "
                              "TS 38.211 Table 7.4.1.5.3-1 (VERIFY: 1 symbol). 4: SSB-like measurement, "
                              "SS/PBCH block length TS 38.211 cl. 7.4.3.1 (VERIFY: 4 symbols)",
        "abstracts": "one transmit beam per measured symbol; no frequency multiplexing of beams, "
                     "no UE receive-beam sweep (P-3), no CSI-RS periodicity constraints"},
    "full_sweep_beams": {
        "value": 64,
        "calibration_source": "codebook size: 2 panels x 32 DFT beams (design); comparable to the "
                              "FR2 maximum of 64 SS/PBCH blocks per burst, TS 38.213 cl. 4.1 Case D (VERIFY: 64)",
        "abstracts": "a full sweep measures every beam of both panels"},
    "switch_latency_steps": {
        "value": 1, "sensitivity": [0, 1, 2],
        "calibration_source": "1: MAC-CE based switch to a known TCI state, TS 38.133 V19.6.0 cl. 8.10.3 "
                              "(a few ms; VERIFY formula); 0: DCI-based switch (Rel-17 unified TCI), "
                              "TS 38.133 cl. 8.15.4, beamAppTime-r17 symbols (VERIFY values); 2: margin",
        "abstracts": "latency rounded to whole decision steps; target beam always 'known' "
                     "(TS 38.133 cl. 8.10.2) because it is measured just before the switch"},
    "measurement_error_db": {
        "value": 0.0, "sensitivity": [0.0, 1.0],
        "calibration_source": "assumption (no 3GPP value used); Gaussian error on measured gains",
        "abstracts": "no RSRP quantisation or reporting errors"},
    "serving_beam_observation": {
        "value": "free",
        "calibration_source": "assumption",
        "abstracts": "the serving beam's quality is known every step at no extra cost "
                     "(e.g. from data/DM-RS); only measurements of OTHER beams cost resources"},
}


def load(path=CONFIG):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(DEFAULTS, f, indent=2)
        print(f"  created {path} with default (NR-informed) values")
    with open(path) as f:
        cm = json.load(f)
    return cm


def value(cm, key):
    return cm[key]["value"]


def unverified(cm):
    return [k for k, v in cm.items() if isinstance(v, dict) and "VERIFY" in str(v.get("calibration_source", ""))]
