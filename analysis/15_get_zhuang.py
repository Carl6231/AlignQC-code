"""Step 15: independent validation data - Zhuang lab whole-brain MERFISH (Zhang et al. 2023 Nature),
Allen Brain Cell Atlas release 20241115, every cell registered to the Allen CCFv3.

    python analysis/15_get_zhuang.py Zhuang-ABCA-3     (sagittal sections: not left-right symmetric)
    python analysis/15_get_zhuang.py Zhuang-ABCA-1     (coronal sections, a different animal and lab)

Reference for each cell = its registered CCF position in the section plane (sagittal: CCF x = anterior-posterior,
y = dorsal-ventral; coronal: CCF z = left-right, y = dorsal-ventral). Cells are binned into 100 um
squares on the section coordinates (raw counts summed; bins with >= 3 cells kept).
Outputs data/<dataset>/bins100/<section>.h5ad with obsm['spatial'] (section coordinates, um),
obsm['spatial_ref'] (registered CCF in-plane reference, um), uns['z_um'] (section position), and
results/15_<dataset>/sections.csv.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from get_validation_data import download_url as download

DATASET = sys.argv[1] if len(sys.argv) > 1 else "Zhuang-ABCA-3"
PLANE = {"Zhuang-ABCA-1": ("z", "y", "x"), "Zhuang-ABCA-2": ("z", "y", "x"),
         "Zhuang-ABCA-3": ("x", "y", "z"), "Zhuang-ABCA-4": ("x", "y", "z")}[DATASET]  # in-plane CCF axes, section axis
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / DATASET / "raw"
BINS = ROOT / "data" / DATASET / "bins100"
OUT = ROOT / "results" / f"15_{DATASET}"
for d in (RAW, BINS, OUT):
    d.mkdir(parents=True, exist_ok=True)
BIN_UM, MIN_CELLS = 100.0, 3
S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
FILES = {"raw.h5ad": f"expression_matrices/{DATASET}/20230830/{DATASET}-raw.h5ad",
         "cell_metadata.csv": f"metadata/{DATASET}/20241115/cell_metadata.csv",
         "ccf_coordinates.csv": f"metadata/{DATASET}-CCF/20230830/ccf_coordinates.csv"}

if shutil.disk_usage(ROOT).free / 1e9 < 30:
    sys.exit("STOP: less than 30 GB free")



manifest = []
for name, key in FILES.items():
    print("downloading", name, flush=True)
    download(S3 + key, RAW / name)
    h = hashlib.sha256()
    with open(RAW / name, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    manifest.append({"file": name, "url": S3 + key, "bytes": (RAW / name).stat().st_size, "sha256": h.hexdigest()})
pd.DataFrame(manifest).to_csv(ROOT / "data" / DATASET / "manifest.csv", index=False)

meta = pd.read_csv(RAW / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y", "z"],
                   dtype={"cell_label": str}).set_index("cell_label")
ccf = pd.read_csv(RAW / "ccf_coordinates.csv", usecols=["cell_label", "x", "y", "z"],
                  dtype={"cell_label": str}).set_index("cell_label")
ccf = ccf[[PLANE[0], PLANE[1], PLANE[2]]]
ccf.columns = ["x_ref", "y_ref", "z_ref"]
cells = meta.join(ccf, how="inner")
print(f"cells: metadata {len(meta)}, CCF {len(ccf)}, both {len(cells)}", flush=True)
for c in ("x", "y", "x_ref", "y_ref", "z_ref"):
    cells[c] = cells[c] * 1000.0  # mm -> um
cells["bx"] = np.floor(cells["x"] / BIN_UM).astype(int)
cells["by"] = np.floor(cells["y"] / BIN_UM).astype(int)
cells["bin_key"] = cells["brain_section_label"] + "|" + cells["bx"].astype(str) + "|" + cells["by"].astype(str)
counts = cells["bin_key"].value_counts()
cells = cells[cells["bin_key"].map(counts) >= MIN_CELLS]
bin_keys = pd.Index(sorted(cells["bin_key"].unique()))
cells["bin_id"] = bin_keys.get_indexer(cells["bin_key"])
print(f"bins of {BIN_UM:.0f} um with >= {MIN_CELLS} cells: {len(bin_keys)}", flush=True)

A = ad.read_h5ad(RAW / "raw.h5ad", backed="r")
genes = A.var.copy()
row_bin = pd.Series(cells["bin_id"]).reindex(A.obs_names).values
matched = np.isfinite(row_bin).sum()
print("expression matrix:", A.shape, f"; cells matched to bins: {matched} of {len(cells)}", flush=True)
if matched < 0.9 * len(cells):
    sys.exit(f"cell labels do not match: e.g. h5ad {list(A.obs_names[:3])} vs metadata {list(cells.index[:3])}")
sums = np.zeros((len(bin_keys), A.n_vars), dtype=np.float64)
step = 200_000
for start in range(0, A.n_obs, step):
    stop = min(start + step, A.n_obs)
    rb = row_bin[start:stop]
    use = ~np.isnan(rb)
    if use.any():
        X = A.X[start:stop]
        X = X.toarray() if sparse.issparse(X) else np.asarray(X)
        P = sparse.csr_matrix((np.ones(use.sum()), (rb[use].astype(int), np.nonzero(use)[0])),
                              shape=(len(bin_keys), stop - start))
        sums += P @ X
    print(f"  rows {stop}/{A.n_obs}", flush=True)
A.file.close()

g = cells.groupby("bin_id")
binfo = pd.DataFrame({"section": g["brain_section_label"].first(), "n_cells": g.size(),
                      "x": (g["bx"].first() + 0.5) * BIN_UM, "y": (g["by"].first() + 0.5) * BIN_UM,
                      "x_ref": g["x_ref"].mean(), "y_ref": g["y_ref"].mean(), "z_ref": g["z_ref"].median()})
rows = []
for sec, idx in binfo.groupby("section").groups.items():
    b = binfo.loc[idx]
    a = ad.AnnData(X=sparse.csr_matrix(sums[idx].astype(np.float32)), var=genes)
    a.obs_names = list(bin_keys[idx])
    a.obs["n_cells"] = b["n_cells"].values
    a.obsm["spatial"] = b[["x", "y"]].to_numpy()
    a.obsm["spatial_ref"] = b[["x_ref", "y_ref"]].to_numpy()
    a.uns["z_um"] = float(b["z_ref"].median())
    a.uns["microns_per_pixel"] = 1.0
    a.uns["section"] = sec
    a.write_h5ad(BINS / f"{sec}.h5ad", compression="gzip")
    nat, ref = a.obsm["spatial"], a.obsm["spatial_ref"]
    rows.append({"section": sec, "z_um": a.uns["z_um"], "n_bins": a.n_obs, "n_cells": int(b["n_cells"].sum()),
                 "native_vs_ccf_median_um": float(np.median(np.linalg.norm(nat - ref, axis=1)))})
summary = pd.DataFrame(rows).sort_values("z_um")
summary.to_csv(OUT / "sections.csv", index=False)
pd.set_option("display.width", 200)
print(summary.to_string(index=False), flush=True)
print("STEP 15 DONE", flush=True)
