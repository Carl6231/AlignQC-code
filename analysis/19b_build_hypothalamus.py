"""Build a separate Moffitt animal-1 development series from the public HF copy.

Only the 135 combinatorial smFISH genes are used. Their values are counts divided
by cell volume, not counts. Per-cell total normalization cancels that volume
factor. The 21 sequential-FISH intensity features (including missing Fos) are
excluded. Coordinates are the MerfishData per-section-centered reference, not
independently verified anatomical ground truth. Sampling precedes all alignments.

Sources: https://doi.org/10.5061/dryad.8t8s248
https://github.com/ccb-hms/MerfishData/blob/devel/R/hypothalamus.R
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://huggingface.co/datasets/Shaow/mousehypothalamus_merfish_moffitt/resolve/main/Moffitt_hypothalamus_full.h5ad"
SEQUENTIAL_GENES = ("Adcyap1", "Cartpt", "Cck", "Crh", "Fos", "Gal", "Gnrh1", "Mbp", "Nnat", "Nts",
                    "Oxt", "Penk", "Scg2", "Sln", "Sst", "Tac1", "Tac2", "Th", "Trh", "Ucn3", "Vgf")
REFERENCE_KIND = "per_section_centered_coordinates"
EXPRESSION_SCALE = "135_smFISH_genes_per_cell_total_10000"


def build(source, output_root, max_cells=800):
    source, output_root = Path(source).resolve(), Path(output_root).resolve()
    if max_cells < 3:
        raise ValueError("max_cells must be at least 3")
    if output_root.exists() and any(output_root.iterdir()):
        raise ValueError(f"refusing to overwrite existing data: {output_root}")
    a = ad.read_h5ad(source)
    if (a.n_vars != 156 or not a.var_names.is_unique
            or tuple(a.var_names[-21:]) != SEQUENTIAL_GENES):
        raise ValueError("expected the documented 135 smFISH + 21 sequential-FISH gene layout")
    if set(a.obs["sample_id"].astype(str)) != {"1"}:
        raise ValueError("this builder expects Moffitt animal 1 only")
    X = sparse.csr_matrix(a.X[:, :135], dtype=np.float64)
    if not np.isfinite(X.data).all() or np.any(X.data < 0):
        raise ValueError("retained smFISH values must be finite and nonnegative; no imputation")
    totals = np.asarray(X.sum(1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("every retained cell must have measured smFISH expression")
    X = sparse.diags(10000.0 / totals).dot(X).tocsr()
    xyz = np.asarray(a.obsm["spatial3d"], dtype=float)
    if xyz.shape != (a.n_obs, 3) or not np.isfinite(xyz).all():
        raise ValueError("expected finite per-cell x/y/z coordinates")
    z = np.round(xyz[:, 2], 3)
    zs = np.unique(z)
    if len(zs) < 2:
        raise ValueError("at least two sections are required")
    selected = []
    for k, value in enumerate(zs):
        ids = np.flatnonzero(z == value)
        ids = np.sort(np.random.default_rng(k).choice(ids, min(max_cells, len(ids)), replace=False))
        if len(ids) < 3:
            raise ValueError("each section must contain at least three cells")
        selected.append(ids)
    nn = np.median([np.median(cKDTree(xyz[ids, :2]).query(xyz[ids, :2], k=2)[0][:, 1])
                    for ids in selected])
    if not np.isfinite(nn) or nn <= 0:
        raise ValueError("cannot define a positive sampled nearest-neighbour spacing")
    scale = 100.0 / nn
    out = output_root / "data" / "mHypothalamus" / "bins100"
    catalog = output_root / "results" / "15_mHypothalamus"
    out.mkdir(parents=True)
    catalog.mkdir(parents=True)
    rows = []
    for k, (value, ids) in enumerate(zip(zs, selected)):
        name = f"mHypothalamus.{k:02d}"
        b = ad.AnnData(X=X[ids].astype(np.float32), obs=a.obs.iloc[ids].copy(), var=a.var.iloc[:135].copy())
        b.obs_names = [f"{name}|{cell}" for cell in a.obs["cell_id"].iloc[ids]]
        b.obs["layer"] = b.obs["cell_class"].astype(str)
        b.obs["n_cells"] = 1
        b.obsm["spatial"] = xyz[ids, :2] * scale
        b.obsm["spatial_ref"] = b.obsm["spatial"].copy()
        b.uns.update(source_url=SOURCE_URL, expression_scale=EXPRESSION_SCALE,
                     reference_kind=REFERENCE_KIND, reference_is_ground_truth=False,
                     biological_replicate="Moffitt2018_animal_1", sampling_seed=k,
                     excluded_sequential_genes=list(SEQUENTIAL_GENES),
                     z_um=float(value) * 1000, scale=scale)
        b.write_h5ad(out / f"{name}.h5ad", compression="gzip")
        rows.append(dict(idx=k, section=name, z_um=float(value) * 1000, n_bins=len(ids),
                         n_source_cells=int(np.sum(z == value)), units_per_um=scale,
                         sampling_seed=k, reference_kind=REFERENCE_KIND,
                         reference_is_ground_truth=False, expression_scale=EXPRESSION_SCALE,
                         biological_replicate="Moffitt2018_animal_1"))
    result = pd.DataFrame(rows)
    result.to_csv(catalog / "sections.csv", index=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "data/mHypothalamus/raw/Moffitt_hypothalamus_full.h5ad")
    parser.add_argument("--output-root", type=Path, required=True, help="new, empty development data root")
    parser.add_argument("--max-cells", type=int, default=800, help="fixed random sample per section")
    args = parser.parse_args(argv)
    print(build(args.input, args.output_root, args.max_cells).to_string(index=False), flush=True)
    print("Reference deviations are not anatomical registration errors; one animal only.", flush=True)


if __name__ == "__main__":
    main()
