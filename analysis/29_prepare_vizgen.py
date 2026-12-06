"""Prepare the two Vizgen animals from the STalign authors' public count tables.

Source: https://doi.org/10.5281/zenodo.8384019 . Counts and native coordinates are
in the same rows, so no join on the archive's rounded numeric cell IDs is needed.
Fixed 100-um bins sum raw counts and require at least three cells, as in the
existing imaging-based analysis. No landmarks, cell types or reference positions
enter preparation. Published STalign coordinates are retained as an input method,
never as ground truth; the supervised affine coordinates are not imported.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "S2R2": ("STalign_S2R2.csv.gz", ("x", "y")),
    "S2R3": ("STalign_S2R3_to_S2R2.csv.gz", ("center_x", "center_y")),
}
METADATA = {"Unnamed: 0", "x", "y", "center_x", "center_y", "STalign_x", "STalign_y", "affine_x", "affine_y"}


def bin_table(table, sample, genes, xy_columns):
    X = table[genes].to_numpy(dtype=np.float64)
    xy = table[list(xy_columns)].to_numpy(dtype=np.float64)
    if (not np.isfinite(X).all() or np.any(X < 0) or not np.array_equal(X, np.rint(X))
            or not np.isfinite(xy).all()):
        raise ValueError("finite raw counts and native coordinates are required")
    key, inverse = np.unique(np.floor(xy / 100).astype(int), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    n = np.bincount(inverse)
    P = sparse.csr_matrix((np.ones(len(xy)), (inverse, np.arange(len(xy)))), shape=(len(key), len(xy)))
    a = ad.AnnData(sparse.csr_matrix(P @ sparse.csr_matrix(X)), var=pd.DataFrame(index=genes))
    a.obs_names = [f"{sample}|{i}|{j}" for i, j in key]
    a.obs["n_cells"] = n
    a.obsm["spatial"] = np.asarray(P @ xy) / n[:, None]
    if sample == "S2R3":
        published = table[["STalign_x", "STalign_y"]].to_numpy(dtype=float)
        if not np.isfinite(published).all():
            raise ValueError("published STalign positions must be finite")
        a.obsm["published_stalign"] = np.asarray(P @ published) / n[:, None]
    a = a[n >= 3].copy()
    if a.n_obs < 3 or np.any(np.asarray(a.X.sum(1)).ravel() <= 0):
        raise ValueError("insufficient populated bins or bins with no gene counts")
    a.uns.update(source_url="https://doi.org/10.5281/zenodo.8384019",
                 biological_replicate=sample[-2:], sample=sample, n_source_cells=len(table),
                 n_retained_cells=int(a.obs.n_cells.sum()), coordinate_units="micrometres",
                 bin_width_um=100, min_cells_per_bin=3, expression_scale="summed_raw_counts",
                 reference_is_ground_truth=False)
    return a


def prepare(raw, output):
    raw, output = Path(raw), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"refusing to overwrite prepared data: {output}")
    objects = {}
    for sample, (filename, xy_columns) in SOURCES.items():
        path = raw / filename
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        genes = [g for g in columns if g not in METADATA and not g.lower().startswith("blank")]
        if len(genes) != 483 or len(set(genes)) != len(genes):
            raise ValueError("expected 483 distinct measured genes after blank removal")
        use = [*xy_columns, *genes]
        if sample == "S2R3":
            use += ["STalign_x", "STalign_y"]
        table = pd.read_csv(path, usecols=use, dtype=np.float64)
        objects[sample] = bin_table(table, sample, genes, xy_columns)
        del table
        a = objects[sample]
        print(f"{sample}: {a.uns['n_source_cells']} source cells -> {a.n_obs} bins; "
              f"{a.uns['n_retained_cells']} retained cells; {a.n_vars} genes", flush=True)
    if not objects["S2R2"].var_names.equals(objects["S2R3"].var_names):
        raise ValueError("gene identities or order differ between the source tables")
    output.mkdir(parents=True, exist_ok=True)
    for sample, a in objects.items():
        a.write_h5ad(output / f"{sample}.h5ad", compression="gzip")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "data/STalign_Vizgen/raw")
    p.add_argument("--output", type=Path, default=ROOT / "data/STalign_Vizgen/bins100")
    args = p.parse_args(argv)
    prepare(args.raw, args.output)


if __name__ == "__main__":
    main()
