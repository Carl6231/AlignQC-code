"""Development controls using one public expression matrix and known placements.

Duplicated sections and shuffled expression are controlled tests, not independent
serial-section validation. Coordinates are expressed in units with median sampled
nearest-neighbour spacing 100; errors must not be labelled micrometres.
"""
import argparse
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alignqc import __version__, audit, place_pose, shared_embedding


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spots", type=int, default=400)
    parser.add_argument("--genes", type=int, default=1000)
    parser.add_argument("--negative-seeds", type=int, default=5)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; controls never overwrite a previous result")
    if min(args.spots, args.genes, args.negative_seeds) < 1:
        parser.error("positive counts are required")
    backed = ad.read_h5ad(args.input, backed="r")
    try:
        if "spatial" not in backed.obsm or backed.n_obs < 3:
            parser.error("a section with spatial coordinates and at least three spots is required")
        idx = np.sort(np.random.default_rng(0).choice(backed.n_obs, min(args.spots, backed.n_obs), replace=False))
        A = backed[idx].to_memory()
    finally:
        backed.file.close()
    values = A.X.data if sparse.issparse(A.X) else np.asarray(A.X)
    if not np.isfinite(values).all() or np.any(values < 0) or not np.allclose(values, np.round(values)):
        parser.error("the input must contain nonnegative raw counts; normalization is performed here")
    counts = A.X.toarray() if sparse.issparse(A.X) else np.asarray(A.X)
    logged = np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4)
    keep = np.argsort(logged.var(0))[-min(args.genes, A.n_vars):]
    A = A[:, np.sort(keep)].copy()
    x = np.asarray(A.obsm["spatial"], dtype=float)
    spacing = float(np.median(cKDTree(x).query(x, k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        parser.error("finite distinct spatial coordinates are required")
    x = (x - x.mean(0)) * (100.0 / spacing)
    za, zb = shared_embedding(A, A.copy(), x, x)
    rows = []

    def evaluate(name, seed, ea, eb, xb, negative=False):
        p = audit(ea, eb, x, xb, x, native_a=x, self_symmetry=False, n_boot=200, seed=seed)
        adopted = p["best_pose_xb"] if p["automatic_correction"] else xb
        row = {"case": name, "seed": seed, "negative_control": negative, "n_spots": len(x),
               "n_genes": A.n_vars, "version": __version__, "source_file": str(args.input.resolve()),
               "sampled_spacing_in_source_units": spacing,
               "coordinate_units": "median_sampled_spacing_100_not_micrometres",
               "error_before": float(np.median(np.linalg.norm(xb - x, axis=1))),
               "error_suggested": float(np.median(np.linalg.norm(p["best_pose_xb"] - x, axis=1))),
               "error_after_automatic_policy": float(np.median(np.linalg.norm(adopted - x, axis=1))),
               **{k: p[k] for k in ("verdict", "change", "assessable", "reason", "chirality",
                                    "automatic_correction", "correction_source", "current_score",
                                    "selected_score", "current_overlap", "selected_overlap")}}
        rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"{name} seed={seed}: {p['verdict']} / {p['change']}; "
              f"error {row['error_before']:.1f} -> {row['error_after_automatic_policy']:.1f} units", flush=True)

    for name, pose in (("identity", (False, 0.0, 0.0, 0.0)),
                       ("rotation180", (False, 180.0, 0.0, 0.0)),
                       ("mirror", (True, 0.0, 0.0, 0.0)),
                       ("translation800", (False, 0.0, 800.0, 0.0))):
        evaluate(name, 0, za, zb, place_pose(x, pose))
    evaluate("no_overlap", 0, za, zb, x + 10 * np.ptp(x, axis=0) + 10000.0, negative=True)
    zero = np.zeros_like(za)
    evaluate("uninformative_mirrored", 0, zero, zero, place_pose(x, (True, 0.0, 0.0, 0.0)), negative=True)
    for seed in range(args.negative_seeds):
        B = A.copy()
        B.X = A.X[np.random.default_rng(seed + 100).permutation(A.n_obs)].copy()
        ea, eb = shared_embedding(A, B, x, x)
        evaluate("shuffled_expression", seed, ea, eb, x.copy(), negative=True)
    print("Completed development controls only; no independent-tissue validation is claimed.", flush=True)


if __name__ == "__main__":
    main()
