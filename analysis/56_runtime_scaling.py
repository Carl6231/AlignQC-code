"""Step 56: running time and memory of an AlignQC audit as a function of section size.

One adjacent pair of the Slide-seq brain (sections Puck_Num_40 and Puck_Num_41, about 100,000 registered beads
each, the 2,000-gene panel of step 51) is audited at bead resolution after random subsampling of both sections
to N beads, and with random subsets of the genes. The moving section starts at its registered rigid placement
rotated by 180 degrees, so the pose search has a gross error to find. Each size runs in a fresh process with
default settings; wall time is taken for the shared embedding, the per-spot confidence and the pose audit, and
peak memory is the peak working set of the process (including data loading). A size is stopped after
--limit-minutes and recorded as exceeding the limit; larger sizes are then not attempted for that gene number.
The same pair in the 100-um bins used throughout the study is included for comparison.
Timings depend on the machine (recorded in machine.txt) and on what else it is running; they are a guide.

    python analysis/56_runtime_scaling.py --data-root D:/lizhenhan/AlignQC --output results/56_runtime_scaling_v0.6
"""
import argparse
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
PAIR = ("Puck_Num_40", "Puck_Num_41")
SIZES = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
GENES = (2000, 200)


def peak_memory_gb():
    """Peak working set of this process (Windows API; resource.getrusage elsewhere)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                                     "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.PeakWorkingSetSize / 2 ** 30
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def beads(root, section, genes):
    import anndata as ad
    from scipy import sparse
    catalog = pd.read_csv(root / "results/15_Slideseq-Macosko/sections.csv").set_index("section")
    a = ad.read_h5ad(root / "data/slideseq_macosko/raw" / f"{section}.h5ad")
    o = a.obs
    raw = o[["Raw_Slideseq_X", "Raw_Slideseq_Y"]].to_numpy(float)
    ccf = o[["CCF_X", "CCF_Y", "CCF_Z"]].to_numpy(float)
    keep = (o["IsOutsideCCF"].astype(float).to_numpy() == 0) & np.isfinite(raw).all(1) & np.isfinite(ccf).all(1)
    index = pd.Index(a.var["features"].astype(str)).get_indexer(genes)
    assert (index >= 0).all()
    X = sparse.csr_matrix(a.X)[keep][:, index]
    return X, raw[keep] * catalog.loc[section, "native_um_per_unit"], ccf[keep][:, [2, 1]] * 25.


def one(root, n, n_genes, binned):
    import anndata as ad
    import common3d as c3
    from poisest import audit, place_pose, shared_embedding, spot_confidence
    rng = np.random.default_rng([n, n_genes])
    panel = pd.read_csv(root / "results/15_Slideseq-Macosko/genes.csv").gene.astype(str).to_numpy()
    chosen = np.sort(rng.choice(panel, n_genes, replace=False)) if n_genes < len(panel) else panel
    start = time.perf_counter()
    if binned:
        A, B = (ad.read_h5ad(root / "data/Slideseq-Macosko/bins100" / f"{s}.h5ad")[:, chosen].copy() for s in PAIR)
        na, nb, ra, rb = A.obsm["spatial"], B.obsm["spatial"], A.obsm["spatial_ref"], B.obsm["spatial_ref"]
    else:
        parts = []
        for s in PAIR:
            X, xy, ref = beads(root, s, chosen)
            pick = np.sort(rng.choice(X.shape[0], min(n, X.shape[0]), replace=False))
            parts.append((ad.AnnData(X[pick]), xy[pick], ref[pick]))
        (A, na, ra), (B, nb, rb) = parts
    load = time.perf_counter() - start
    truth = c3.compose(c3.inverse(c3.fit_rigid(na, ra, False)), c3.fit_rigid(nb, rb, False))
    xb = place_pose(c3.apply(truth, nb), (False, 180., 0., 0.))
    t0 = time.perf_counter()
    za, zb = shared_embedding(A, B, na, nb)
    t1 = time.perf_counter()
    spot_confidence(za, zb, na, xb, nb)
    t2 = time.perf_counter()
    p = audit(za, zb, na, xb, nb, native_a=na)
    t3 = time.perf_counter()
    after = p["best_pose_xb"] if p["automatic_correction"] else xb
    target = c3.apply(truth, nb)
    print(json.dumps(dict(resolution="100-um bins" if binned else "beads", n_requested=n, n_reference=int(len(na)), n_moving=int(len(nb)),
                          n_genes=int(n_genes), load_s=load, embedding_s=t1 - t0, confidence_s=t2 - t1, audit_s=t3 - t2,
                          total_s=t3 - t0, peak_memory_gb=peak_memory_gb(),
                          verdict=p["verdict"], moved=bool(p["automatic_correction"]),
                          median_error_after_um=float(np.median(np.linalg.norm(after - target, axis=1))))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit-minutes", type=float, default=30.)
    parser.add_argument("--one", nargs=3, metavar=("N", "GENES", "BINNED"))
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    if args.one:
        one(root, int(args.one[0]), int(args.one[1]), args.one[2] == "1")
        return
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    import os
    (out / "machine.txt").write_text(f"{platform.platform()}\n{platform.processor()}\nlogical CPUs {os.cpu_count()}\n"
                                     f"python {platform.python_version()}\n", encoding="utf-8")
    rows = []
    jobs = [(0, g, True) for g in GENES] + [(n, g, False) for g in GENES for n in SIZES]
    stopped = set()
    for n, g, binned in jobs:
        if g in stopped and not binned:
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--data-root", str(root), "--one", str(n), str(g), "1" if binned else "0"]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=args.limit_minutes * 60 + 600)
            line = [l for l in done.stdout.splitlines() if l.startswith("{")]
            if done.returncode or not line:
                rows.append(dict(resolution="beads", n_requested=n, n_genes=g, status="failed", message=done.stderr.strip().splitlines()[-1][:200] if done.stderr.strip() else ""))
                stopped.add(g)
            else:
                rows.append(dict(json.loads(line[-1]), status="completed", message=""))
                if rows[-1]["total_s"] > args.limit_minutes * 60:
                    stopped.add(g)
        except subprocess.TimeoutExpired:
            rows.append(dict(resolution="beads", n_requested=n, n_genes=g, status=f"exceeded {args.limit_minutes:.0f} min", message=""))
            stopped.add(g)
        pd.DataFrame(rows).to_csv(out / "runtime.csv", index=False)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    print("STEP 56 DONE", flush=True)


if __name__ == "__main__":
    main()
