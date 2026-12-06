"""Compute a contiguous range of the raw edges of analysis/28_raw_edges.py, to run one series in several processes.

The edge list, loading, aligner call and saved arrays are those of step 28; only the subset differs. Ranges index
the step-28 order for ONE aligner (i ascending, then j = i+1 .. i+3). `--merge` joins finished parts into one
step-28-style directory and requires every edge exactly once per aligner; edges computed twice must agree.

    python analysis/tools/raw_edges_range.py --dataset D --data-root R --aligner fgw_o2 --start 200 --stop 250 --output PART
    python analysis/tools/raw_edges_range.py --dataset D --data-root R --merge PART1 PART2 ... --output MERGED
"""
import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common3d as c3


def main(argv=None):
    c3.ALIGNERS["fgw_o2"] = partial(c3.run_fgw, allow_reflection=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aligner", choices=tuple(c3.ALIGNERS))
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--merge", type=Path, nargs="+")
    parser.add_argument("--min-section-bins", type=int, default=1500)
    args = parser.parse_args(argv)
    c3.ROOT = args.data_root.resolve()
    sec = c3.sections(args.dataset, min_bins=args.min_section_bins)
    pairs = [(i, j) for i in range(len(sec) - 1) for j in range(i + 1, min(i + 4, len(sec)))]
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite existing results: {out}")
    (out / "edges").mkdir(parents=True)
    sec.assign(idx=np.arange(len(sec))).to_csv(out / "sections.csv", index=False)
    if args.merge:
        tables = []
        for part in args.merge:
            t = pd.read_csv(part / "edges.csv")
            t["part"] = str(part.name)
            if not pd.read_csv(part / "sections.csv").section.astype(str).tolist() == sec.section.astype(str).tolist():
                parser.error(f"{part}: different section catalogue")
            tables.append(t)
        table = pd.concat(tables, ignore_index=True)
        rows, checked = [], 0
        for (name, i, j), g in table.groupby(["aligner", "i", "j"], sort=False):
            arrays = [np.load(args.merge[0].parent / p / "edges" / f"{name}__{int(i):03d}_{int(j):03d}.npz") for p in g.part]
            for other in arrays[1:]:
                if not (np.allclose(other["R_raw"], arrays[0]["R_raw"], atol=1e-8) and np.allclose(other["t_raw"], arrays[0]["t_raw"], atol=1e-5)):
                    parser.error(f"{name} {i}->{j}: parts disagree")
                checked += 1
            np.savez_compressed(out / "edges" / f"{name}__{int(i):03d}_{int(j):03d}.npz", R_raw=arrays[0]["R_raw"], t_raw=arrays[0]["t_raw"])
            rows.append(g.iloc[0].drop("part").to_dict())
        merged = pd.DataFrame(rows).sort_values(["aligner", "i", "j"]).reset_index(drop=True)
        for name, g in merged.groupby("aligner"):
            if list(zip(g.i, g.j)) != pairs:
                parser.error(f"{name}: merged edges are not the complete step-28 edge list")
        merged.to_csv(out / "edges.csv", index=False)
        print(f"Merged {len(merged)} edges from {len(args.merge)} parts; {checked} duplicated edges agreed.", flush=True)
        return
    if args.aligner is None or args.start is None or args.stop is None or not 0 <= args.start < args.stop <= len(pairs):
        parser.error("--aligner, --start and --stop within the edge list are required")
    rows = []
    for i, j in pairs[args.start:args.stop]:
        A, B = c3.load(args.dataset, sec, i), c3.load(args.dataset, sec, j)
        start = time.monotonic()
        R, t = c3.align_rigid(args.aligner, A, B)
        if not (np.allclose(R.T @ R, np.eye(2), atol=1e-6) and np.isfinite(t).all()):
            raise ValueError(f"{args.aligner} {i}->{j}: invalid rigid transform")
        np.savez_compressed(out / "edges" / f"{args.aligner}__{i:03d}_{j:03d}.npz", R_raw=R, t_raw=t)
        rows.append(dict(aligner=args.aligner, i=i, j=j, k=j - i, status="success", runtime_s=time.monotonic() - start,
                         reflected=bool(np.linalg.det(R) < 0)))
        pd.DataFrame(rows).to_csv(out / "edges.csv", index=False)
        print(f"{args.aligner} {i}->{j}: {rows[-1]['runtime_s']:.1f}s; reflected={rows[-1]['reflected']}", flush=True)


if __name__ == "__main__":
    main()
