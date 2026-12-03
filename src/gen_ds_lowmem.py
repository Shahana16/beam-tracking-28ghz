"""
Runs generate_beam_dataset.py unchanged with less memory (used for TX6 / RX2, Section 6.6).

DeepMIMO is told not to load the interaction-position array (inter_pos, about 1.2 GB for 487,711
users), which the generator does not use; a small zero placeholder is inserted because DeepMIMO's
path trimming refers to it by name. A trial run gave identical output with and without this change.
Needed only on machines with less than about 7 GB of memory.

Usage (project root):  python src/gen_ds_lowmem.py <generate_beam_dataset.py arguments>
"""
import functools
import runpy
import sys

import deepmimo

KEEP = ["rx_pos", "tx_pos", "power", "phase", "delay", "aoa_az", "aoa_el", "aod_az", "aod_el", "inter"]
import numpy as np

_load = deepmimo.load


def load_lowmem(*a, **k):
    """Load without inter_pos, then insert a small zero placeholder (DeepMIMO's path trim indexes it
    by name). Its values never enter the gains; the trial comparison checks the output is identical."""
    ds = _load(*a, matrices=KEEP, **k)
    ds["inter_pos"] = np.zeros(np.asarray(ds["power"]).shape + (1, 3), np.float32)
    return ds


deepmimo.load = load_lowmem
sys.argv = ["generate_beam_dataset.py"] + sys.argv[1:]
runpy.run_path("src/generate_beam_dataset.py", run_name="__main__")
