"""Build a fast 16m x 16m spatial cell lookup index for atec_3dgs_full.npz."""
import time
from pathlib import Path
import numpy as np

DATA = Path("/home/hpf/wang-sm/ATEC_NAV_WSM/research/matrix_dreamer_3dgs/data/atec_3dgs_full.npz")
IDX_OUT = Path("/home/hpf/wang-sm/ATEC_NAV_WSM/research/matrix_dreamer_3dgs/data/atec_3dgs_index.npz")

t0 = time.time()
d = np.load(DATA)
means = d["means"]
gx = np.floor((means[:, 0] + 500.0) / 16.0).astype(np.int64)
gy = np.floor((means[:, 1] + 500.0) / 16.0).astype(np.int64)
keys = gx * 10000 + gy
# Verify sorted
assert np.all(keys[:-1] <= keys[1:]), "means must be sorted by cell key"
uniq, starts, counts = np.unique(keys, return_index=True, return_counts=True)
ends = starts + counts

# Also compute far-cell mask (very distant sky/env splats outside [-400, 200]x[-200, 300])
np.savez(
    IDX_OUT,
    cell_keys=uniq.astype(np.int64),
    cell_starts=starts.astype(np.int64),
    cell_ends=ends.astype(np.int64),
    shared_shift_m=d["shared_shift_m"],
    total_splats=np.int64(len(means)),
)
print(f"Indexed {len(means):,} splats into {len(uniq)} 16m cells in {time.time()-t0:.2f}s -> {IDX_OUT} ({IDX_OUT.stat().st_size/1e3:.1f} KB)")
print(f"Max splats in one 16m cell: {counts.max():,}, median: {int(np.median(counts)):,}")
