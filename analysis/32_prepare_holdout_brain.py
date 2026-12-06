"""Prepare a held-out Zhuang animal without changing method settings.

ABCA-2 and ABCA-4 were not used in the repository's development series. Native
coordinates are already rotated/aligned by the data provider; CCF coordinates
are a published registered-atlas reference, not independent manual ground truth.
Only cells present in both published metadata and CCF tables can be evaluated.
All resulting sections are retained, ordered by the provider's section position.
Read the raw matrix in small chunks; never replace existing prepared data.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"


def prepare(dataset, root):
    if dataset not in ("Zhuang-ABCA-2", "Zhuang-ABCA-4"):
        raise ValueError("this entry point is limited to the two held-out animals")
    root = Path(root)
    raw = root / "data" / dataset / "raw"
    bins = raw.parent / "bins100"
    out = root / "results" / f"15_{dataset}"
    for directory in (bins, out):
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"refusing to overwrite prepared data: {directory}")
    meta = pd.read_csv(raw / "cell_metadata.csv",
                       usecols=["cell_label", "brain_section_label", "donor_label", "x", "y", "z"],
                       dtype={"cell_label": str}).set_index("cell_label")
    ccf = pd.read_csv(raw / "ccf_coordinates.csv", usecols=["cell_label", "x", "y", "z"],
                      dtype={"cell_label": str}).set_index("cell_label")
    if not meta.index.is_unique or not ccf.index.is_unique or set(meta.donor_label) != {dataset}:
        raise ValueError("duplicate cell labels or unexpected biological replicate")
    plane = ("z", "y") if dataset.endswith("2") else ("x", "y")
    ref = ccf[list(plane)].copy()
    ref.columns = ["x_ref", "y_ref"]
    cells = meta.join(ref, how="inner")
    if cells.empty or not np.isfinite(cells[["x", "y", "z", "x_ref", "y_ref"]].to_numpy()).all():
        raise ValueError("no evaluable registered cells, or nonfinite coordinates")
    n_registered = len(cells)
    for column in ("x", "y", "z", "x_ref", "y_ref"):
        cells[column] *= 1000.0  # provider coordinates are in millimetres
    cells["bx"] = np.floor(cells.x / 100).astype(int)
    cells["by"] = np.floor(cells.y / 100).astype(int)
    cells["key"] = cells.brain_section_label + "|" + cells.bx.astype(str) + "|" + cells.by.astype(str)
    count = cells.key.value_counts()
    cells = cells[cells.key.map(count) >= 3].copy()
    keys = pd.Index(sorted(cells.key.unique()))
    if not len(keys):
        raise ValueError("no bins contain at least three evaluable cells")
    cells["bin_id"] = keys.get_indexer(cells.key)
    a = ad.read_h5ad(raw / "raw.h5ad", backed="r")
    try:
        if not a.obs_names.is_unique or not a.var_names.is_unique:
            raise ValueError("expression matrix identifiers must be unique")
        row_bin = cells.bin_id.reindex(a.obs_names).to_numpy()
        if np.isfinite(row_bin).sum() != len(cells):
            raise ValueError("registered-cell labels do not all match the expression matrix")
        sums = np.zeros((len(keys), a.n_vars), dtype=np.float64)
        for start in range(0, a.n_obs, 20000):
            stop = min(start+20000, a.n_obs)
            ids = row_bin[start:stop]
            keep = np.isfinite(ids)
            if not keep.any():
                continue
            X = a.X[start:stop][keep]
            values = X.data if sparse.issparse(X) else X
            if not np.isfinite(values).all() or np.any(values < 0) or not np.array_equal(values, np.rint(values)):
                raise ValueError("expected measured nonnegative raw counts")
            local, inverse = np.unique(ids[keep].astype(int), return_inverse=True)
            P = sparse.csr_matrix((np.ones(keep.sum()), (inverse, np.arange(keep.sum()))),
                                  shape=(len(local), keep.sum()))
            aggregate = P @ X
            sums[local] += aggregate.toarray() if sparse.issparse(aggregate) else aggregate
        genes, n_raw = a.var.copy(), a.n_obs
    finally:
        a.file.close()
    g = cells.groupby("bin_id")
    info = g.agg(section=("brain_section_label", "first"), n_cells=("key", "size"),
                 bx=("bx", "first"), by=("by", "first"), z_um=("z", "median"),
                 x_ref=("x_ref", "mean"), y_ref=("y_ref", "mean"))
    bins.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for section, idx in info.groupby("section").groups.items():
        b = info.loc[idx]
        result = ad.AnnData(sparse.csr_matrix(sums[idx].astype(np.float32)), var=genes.copy())
        result.obs_names = list(keys[idx])
        result.obs["n_cells"] = b.n_cells.to_numpy()
        result.obsm["spatial"] = (b[["bx", "by"]].to_numpy()+0.5)*100
        result.obsm["spatial_ref"] = b[["x_ref", "y_ref"]].to_numpy()
        result.uns.update(reference_kind="registered_Allen_CCF_coordinates", reference_is_ground_truth=False,
                          coordinate_units="micrometres", expression_scale="summed_raw_counts",
                          biological_replicate=dataset, z_um=float(b.z_um.median()),
                          source_counts_url=S3+f"expression_matrices/{dataset}/20230830/{dataset}-raw.h5ad",
                          source_metadata_url=S3+f"metadata/{dataset}/20241115/cell_metadata.csv",
                          source_reference_url=S3+f"metadata/{dataset}-CCF/20230830/ccf_coordinates.csv",
                          n_raw_cells=n_raw, n_metadata_cells=len(meta), n_registered_cells=n_registered)
        result.write_h5ad(bins / f"{section}.h5ad", compression="gzip")
        rows.append(dict(section=section, z_um=result.uns["z_um"], n_bins=result.n_obs,
                         n_cells=int(b.n_cells.sum()), units_per_um=1., biological_replicate=dataset,
                         reference_kind="registered_Allen_CCF_coordinates", reference_is_ground_truth=False,
                         expression_scale="summed_raw_counts"))
    catalog = pd.DataFrame(rows).sort_values("z_um").reset_index(drop=True)
    catalog.insert(0, "idx", np.arange(len(catalog)))
    catalog.to_csv(out / "sections.csv", index=False)
    print(f"{dataset}: {n_raw} raw cells; {len(meta)} metadata cells; {n_registered} registered; "
          f"{len(cells)} retained in {len(keys)} bins across {len(catalog)} sections", flush=True)
    print(catalog.to_string(index=False), flush=True)
    return catalog


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("Zhuang-ABCA-2", "Zhuang-ABCA-4"))
    p.add_argument("--data-root", type=Path, default=ROOT)
    args = p.parse_args(argv)
    prepare(args.dataset, args.data_root)


if __name__ == "__main__":
    main()
