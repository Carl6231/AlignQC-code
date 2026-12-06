"""Build new raw edge caches sequentially, before running step-26 policy comparisons.

This is a new run, not recovery of the original manuscript's cached results.
Only requested installed aligners run. Exceptions stop the run rather than
substituting identity coordinates. Input sections and prior results are read-only.
"""
import argparse
from functools import partial
from pathlib import Path
import time

import numpy as np
import pandas as pd

import common3d as c3


def main(argv=None):
    # Same transport solver, different rigid-fit constraint; not a second aligner.
    c3.ALIGNERS["fgw_o2"] = partial(c3.run_fgw, allow_reflection=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", type=Path, default=c3.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aligner", action="append", choices=tuple(c3.ALIGNERS), required=True)
    parser.add_argument("--min-section-bins", type=int, default=1500)
    args = parser.parse_args(argv)
    c3.ROOT = args.data_root.resolve()
    sec = c3.sections(args.dataset, min_bins=args.min_section_bins)
    if len(sec) < 2:
        parser.error("at least two contiguous sections are required")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite existing results: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "edges").mkdir()
    sec.assign(idx=np.arange(len(sec))).to_csv(out / "sections.csv", index=False)
    rows = []
    total = sum(len(sec) - k for k in range(1, min(4, len(sec)))) * len(set(args.aligner))
    for name in dict.fromkeys(args.aligner):
        for i in range(len(sec) - 1):
            A = c3.load(args.dataset, sec, i)
            for j in range(i + 1, min(i + 4, len(sec))):
                B = c3.load(args.dataset, sec, j)
                print(f"Starting {len(rows)+1}/{total} {name} {i}->{j}", flush=True)
                start = time.monotonic()
                R, t = c3.align_rigid(name, A, B)
                if not (np.allclose(R.T @ R, np.eye(2), atol=1e-6) and np.isfinite(t).all()):
                    raise ValueError(f"{name} {i}->{j}: invalid rigid transform")
                np.savez_compressed(out / "edges" / f"{name}__{i:03d}_{j:03d}.npz", R_raw=R, t_raw=t)
                rows.append(dict(aligner=name, i=i, j=j, k=j-i, status="success",
                                 runtime_s=time.monotonic()-start, reflected=bool(np.linalg.det(R)<0)))
                pd.DataFrame(rows).to_csv(out / "edges.csv", index=False)
                print(f"Completed in {rows[-1]['runtime_s']:.1f}s; reflected={rows[-1]['reflected']}", flush=True)
    print(f"Completed {len(rows)} new raw edges; no QC policy or anatomical accuracy evaluated.", flush=True)


if __name__ == "__main__":
    main()
