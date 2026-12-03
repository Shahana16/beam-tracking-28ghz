"""
Helper for margin_test.py: PPT validation results for one part of the grid, so that the grid
can be run on several processor cores.
"""
import json, sys, time
import numpy as np
import cost_model as CM, link_budget as LB
from ppt import grid as ppt_grid, label as ppt_label
from test_h4_h5 import Data, hier_grid, run, summary
from test_h6 import VAL, run_ppt
i, n = int(sys.argv[1]), int(sys.argv[2])
lb, cm = LB.load(), CM.load()
dt, n_step = CM.value(cm, "decision_step_s"), CM.value(cm, "symbols_per_step")
D, n_sym, sig = (CM.value(cm, k) for k in ("switch_latency_steps", "symbols_per_measured_beam", "measurement_error_db"))
val = Data(VAL, lb); t0 = time.time(); out = {}
for j, prm in enumerate(ppt_grid()):
    if j % n != i: continue
    out[ppt_label(prm)] = summary(val, *run_ppt(val, prm, D, sig), n_sym, n_step, dt)[0]
    if len(out) % 40 == 0: print(f"shard {i}: {len(out)} [{(time.time()-t0)/60:.1f} min]", flush=True)
if i == 0:
    out_h = {l: summary(val, *run(val.G, val.starts, k, p, D, sig), n_sym, n_step, dt)[0] for l, k, p in hier_grid()}
    json.dump(out_h, open("results/margin_test/val_hier.json", "w"), default=float)
json.dump(out, open(f"results/margin_test/val_ppt_{i}.json", "w"), default=float)
print("done", i)
