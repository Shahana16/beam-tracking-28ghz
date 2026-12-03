"""
Combines trajectory files of several placements into one file, for training on two placements
(Section 6.4). Trajectory ids are offset so they stay unique, and a 'placement' array records the
source file of each step. The input files are not changed.

Run (project root):  python src/merge_trajectories.py OUT.npz IN1.npz IN2.npz [...]
The output name must contain the split (train or val).
"""
import sys

import numpy as np


def merge(out, inputs):
    data = [dict(np.load(p)) for p in inputs]
    lens = [len(d["traj_id"]) for d in data]
    res = {}
    for k in data[0]:
        if all(k in d and np.ndim(d[k]) > 0 and len(d[k]) == n for d, n in zip(data, lens)):
            if k == "traj_id":
                parts, off = [], 0
                for d in data:
                    parts.append(d[k].astype(np.int64) + off)
                    off = int(parts[-1].max()) + 1
                res[k] = np.concatenate(parts).astype(data[0][k].dtype if off < 2**31 else np.int64)
            else:
                res[k] = np.concatenate([d[k] for d in data])
        else:
            res[k] = data[0][k]
    res["placement"] = np.concatenate([np.full(n, i, np.int8) for i, n in enumerate(lens)])
    res["placement_files"] = np.array(inputs)
    assert np.all(np.diff(np.where(res["step"] == 0)[0]) > 0)
    np.savez_compressed(out, **res)
    print(f"{out}: {sum(lens):,} steps from {len(inputs)} files "
          f"({', '.join(f'{n:,}' for n in lens)}); trajectories {len(np.unique(res['traj_id'])):,}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    assert any(s in out for s in ("train", "val")), "output name must contain 'train' or 'val'"
    merge(out, sys.argv[2:])
