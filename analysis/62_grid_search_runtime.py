"""Step 62: running time, memory and decisions of the optional grid-based search (v0.7 development line).

Same inputs as step 56: the Slide-seq pair Puck_Num_40 / Puck_Num_41 at bead resolution after random subsampling to N
beads, the moving section at its registered rigid placement rotated by 180 degrees; the same pair in 100-um bins.
Each size runs in a fresh process. --grid-um 0 runs the exact v0.6 path (for a same-day reference); a positive value
passes search_grid_um / grid_um to audit / spot_confidence. The exact timings stored by step 56
(results/56_runtime_scaling_v0.6/runtime.csv, same machine) are joined for comparison.

The grid only replaces how A's smoothed expression is read during the search and for the block-matching offsets:
every score, verdict and per-spot confidence that is returned is recomputed exactly at the returned pose.

    python analysis/62_grid_search_runtime.py --data-root D:/lizhenhan/AlignQC --output results/62_grid_search_runtime
"""
import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
JOBS = ((0, 200, True), (10000, 200, False), (20000, 200, False), (50000, 200, False), (100000, 200, False))


def step56():
    spec = importlib.util.spec_from_file_location("step56", ROOT / "analysis" / "56_runtime_scaling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def one(root, n, n_genes, binned, grid):
    import anndata as ad
    import common3d as c3
    import poisest
    from poisest import audit, place_pose, shared_embedding, spot_confidence
    s56 = step56()
    rng = np.random.default_rng([n, n_genes])  # the subsample and gene subset of step 56
    panel = pd.read_csv(root / "results/15_Slideseq-Macosko/genes.csv").gene.astype(str).to_numpy()
    chosen = np.sort(rng.choice(panel, n_genes, replace=False)) if n_genes < len(panel) else panel
    if binned:
        A, B = (ad.read_h5ad(root / "data/Slideseq-Macosko/bins100" / f"{s}.h5ad")[:, chosen].copy() for s in s56.PAIR)
        na, nb, ra, rb = A.obsm["spatial"], B.obsm["spatial"], A.obsm["spatial_ref"], B.obsm["spatial_ref"]
    else:
        parts = []
        for s in s56.PAIR:
            X, xy, ref = s56.beads(root, s, chosen)
            pick = np.sort(rng.choice(X.shape[0], min(n, X.shape[0]), replace=False))
            parts.append((ad.AnnData(X[pick]), xy[pick], ref[pick]))
        (A, na, ra), (B, nb, rb) = parts
    truth = c3.compose(c3.inverse(c3.fit_rigid(na, ra, False)), c3.fit_rigid(nb, rb, False))
    target = c3.apply(truth, nb)
    xb = place_pose(target, (False, 180., 0., 0.))
    conf_kw = {} if grid <= 0 else dict(grid_um=grid)
    aud_kw = {} if grid <= 0 else dict(search_grid_um=grid)
    t0 = time.perf_counter()
    za, zb = shared_embedding(A, B, na, nb)
    t1 = time.perf_counter()
    r = spot_confidence(za, zb, na, xb, nb, **conf_kw)
    t2 = time.perf_counter()
    p = audit(za, zb, na, xb, nb, native_a=na, **aud_kw)
    t3 = time.perf_counter()
    after = p["best_pose_xb"] if p["automatic_correction"] else xb
    print(json.dumps(dict(resolution="100-um bins" if binned else "beads", n_requested=n, n_reference=int(len(na)), n_moving=int(len(nb)),
                          n_genes=int(n_genes), grid_um=float(grid), version=poisest.__version__, embedding_s=t1 - t0,
                          confidence_s=t2 - t1, audit_s=t3 - t2, total_s=t3 - t0, peak_memory_gb=s56.peak_memory_gb(),
                          verdict=p["verdict"], change=p["change"], chirality=p["chirality"], moved=bool(p["automatic_correction"]),
                          current_score=p["current_score"], selected_score=p["selected_score"], self_symmetry=p["self_symmetry"],
                          best_pose=list(map(float, p["best_pose"][1:])), mean_confidence=float(np.nanmean(r["confidence"])),
                          mean_local_rank=float(np.nanmean(r["local_rank"])),
                          median_error_after_um=float(np.median(np.linalg.norm(after - target, axis=1))))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grid-um", type=float, nargs="+", default=[25.0])
    parser.add_argument("--exact-up-to", type=int, default=20000, help="also run the exact path for sizes up to this many beads")
    parser.add_argument("--one", nargs=4, metavar=("N", "GENES", "BINNED", "GRID"))
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    if args.one:
        one(root, int(args.one[0]), int(args.one[1]), args.one[2] == "1", float(args.one[3]))
        return
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True, exist_ok=True)
    import os
    (out / "machine.txt").write_text(f"{platform.platform()}\n{platform.processor()}\nlogical CPUs {os.cpu_count()}\n"
                                     f"python {platform.python_version()}\n", encoding="utf-8")
    rows = []
    for n, g, binned in JOBS:
        for grid in ([0.0] if n <= args.exact_up_to else []) + list(args.grid_um):
            command = [sys.executable, str(Path(__file__).resolve()), "--data-root", str(root), "--one", str(n), str(g),
                       "1" if binned else "0", str(grid)]
            done = subprocess.run(command, capture_output=True, text=True)
            line = [l for l in done.stdout.splitlines() if l.startswith("{")]
            if done.returncode or not line:
                rows.append(dict(n_requested=n, n_genes=g, grid_um=grid, status="failed",
                                 message=done.stderr.strip().splitlines()[-1][:300] if done.stderr.strip() else ""))
            else:
                rows.append(dict(json.loads(line[-1]), status="completed", message=""))
            pd.DataFrame(rows).to_csv(out / "runtime.csv", index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(ROOT / "results/56_runtime_scaling_v0.6/runtime.csv")
    old = old[old.status.eq("completed")][["resolution", "n_requested", "n_genes", "confidence_s", "audit_s", "total_s", "peak_memory_gb",
                                           "verdict", "moved", "median_error_after_um"]]
    both = new[new.status.eq("completed")].merge(old, on=["resolution", "n_requested", "n_genes"], suffixes=("", "_step56_exact"))
    both["audit_speedup_vs_step56"] = both.audit_s_step56_exact / both.audit_s
    both["total_speedup_vs_step56"] = both.total_s_step56_exact / both.total_s
    both.to_csv(out / "comparison_with_step56.csv", index=False)
    print(both[["resolution", "n_requested", "grid_um", "confidence_s", "audit_s", "total_s", "total_s_step56_exact", "total_speedup_vs_step56",
                "peak_memory_gb", "verdict", "moved", "median_error_after_um", "median_error_after_um_step56_exact"]].round(2).to_string(index=False))
    print("STEP 62 DONE", flush=True)


if __name__ == "__main__":
    main()
