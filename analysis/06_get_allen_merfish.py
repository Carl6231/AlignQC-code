"""Step 06: Allen whole-brain MERFISH (Yao et al. 2023 Nature; MERFISH-C57BL6J-638850).

Why: section-to-section positions come from registration to the Allen CCFv3 atlas
(midline rectification + 3D affine + per-section 2D affine and diffeomorphic mapping),
not from an expression-based aligner; deviations from this registered reference are measured in um.

Downloads (AWS open data, CC BY-NC 4.0) into data/AllenMERFISH/raw/:
  C57BL6J-638850-raw.h5ad (7.6 GB), cell_metadata.csv (0.7 GB), reconstructed_coordinates.csv (0.26 GB)
Then bins cells of every coronal section into 100 um squares on the native slide coordinates
(raw counts summed; bins with >= 3 cells kept) and writes data/AllenMERFISH/bins100/<section>.h5ad:
  X                 summed raw counts, 500 genes
  obsm['spatial']    bin centre on the native slide (um)
  obsm['spatial_ref'] mean reconstructed (CCF-registered) position of the bin's cells (um), not anatomical ground truth
  uns['z_um']        section position along the anterior-posterior axis
"""
import hashlib
import shutil
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from get_validation_data import download_url as download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "AllenMERFISH" / "raw"
BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
OUT = ROOT / "results" / "06_allen_data"
for d in (RAW, BINS, OUT):
    d.mkdir(parents=True, exist_ok=True)
BIN_UM, MIN_CELLS = 100.0, 3
S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
FILES = {
    "C57BL6J-638850-raw.h5ad": "expression_matrices/MERFISH-C57BL6J-638850/20230830/C57BL6J-638850-raw.h5ad",
    "cell_metadata.csv": "metadata/MERFISH-C57BL6J-638850/20241115/cell_metadata.csv",
    "reconstructed_coordinates.csv": "metadata/MERFISH-C57BL6J-638850-CCF/20231215/reconstructed_coordinates.csv",
}

free_gb = shutil.disk_usage(ROOT).free / 1e9
print(f"free disk on {ROOT.anchor}: {free_gb:.0f} GB", flush=True)
need_gb = sum(0 if (RAW / n).exists() else s for n, s in
              [("C57BL6J-638850-raw.h5ad", 7.7), ("cell_metadata.csv", 0.8), ("reconstructed_coordinates.csv", 0.3)])
if free_gb - need_gb < 20:
    sys.exit(f"STOP: only {free_gb:.0f} GB free, need {need_gb:.1f} GB plus a 20 GB margin")



manifest = []
for name, key in FILES.items():
    print("downloading", name, flush=True)
    download(S3 + key, RAW / name)
    h = hashlib.sha256()
    with open(RAW / name, "rb") as f:
        for chunk in iter(lambda: f.read(64 << 20), b""):
            h.update(chunk)
    manifest.append({"file": name, "url": S3 + key, "bytes": (RAW / name).stat().st_size, "sha256": h.hexdigest()})
pd.DataFrame(manifest).to_csv(ROOT / "data" / "AllenMERFISH" / "manifest.csv", index=False)

# ---------------------------------------------------------------- cell table
meta = pd.read_csv(RAW / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y", "z"],
                   dtype={"cell_label": str}).set_index("cell_label")
rec = pd.read_csv(RAW / "reconstructed_coordinates.csv", usecols=["cell_label", "x", "y", "z"],
                  dtype={"cell_label": str}).set_index("cell_label")
rec.columns = ["x_ref", "y_ref", "z_ref"]
cells = meta.join(rec, how="inner")
print(f"cells: metadata {len(meta)}, reconstructed {len(rec)}, both {len(cells)}", flush=True)
for c in ("x", "y", "x_ref", "y_ref"):
    cells[c] = cells[c] * 1000.0  # mm -> um
cells["bx"] = np.floor(cells["x"] / BIN_UM).astype(int)
cells["by"] = np.floor(cells["y"] / BIN_UM).astype(int)
cells["bin_key"] = (cells["brain_section_label"] + "|" + cells["bx"].astype(str) + "|" + cells["by"].astype(str))
counts = cells["bin_key"].value_counts()
cells = cells[cells["bin_key"].map(counts) >= MIN_CELLS]
bin_keys = pd.Index(sorted(cells["bin_key"].unique()))
cells["bin_id"] = bin_keys.get_indexer(cells["bin_key"])
print(f"bins of {BIN_UM:.0f} um with >= {MIN_CELLS} cells: {len(bin_keys)}", flush=True)

# ---------------------------------------------------------------- stream expression, sum per bin
A = ad.read_h5ad(RAW / "C57BL6J-638850-raw.h5ad", backed="r")
genes = A.var.copy()
row_bin = pd.Series(cells["bin_id"]).reindex(A.obs_names).values  # NaN for cells not used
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

# ---------------------------------------------------------------- one AnnData per section
g = cells.groupby("bin_id")
binfo = pd.DataFrame({"section": g["brain_section_label"].first(), "n_cells": g.size(),
                      "x": (g["bx"].first() + 0.5) * BIN_UM, "y": (g["by"].first() + 0.5) * BIN_UM,
                      "x_ref": g["x_ref"].mean(), "y_ref": g["y_ref"].mean(), "z_ref": g["z_ref"].first()})
rows = []
for sec, idx in binfo.groupby("section").groups.items():
    b = binfo.loc[idx]
    a = ad.AnnData(X=sparse.csr_matrix(sums[idx].astype(np.float32)), var=genes)
    a.obs_names = [k for k in bin_keys[idx]]
    a.obs["n_cells"] = b["n_cells"].values
    a.obsm["spatial"] = b[["x", "y"]].to_numpy()
    a.obsm["spatial_ref"] = b[["x_ref", "y_ref"]].to_numpy()
    a.uns["z_um"] = float(b["z_ref"].iloc[0]) * 1000.0
    a.uns["microns_per_pixel"] = 1.0
    a.uns["section"] = sec
    a.write_h5ad(BINS / f"{sec}.h5ad", compression="gzip")
    rows.append({"section": sec, "z_um": a.uns["z_um"], "n_bins": a.n_obs, "n_cells": int(b["n_cells"].sum()),
                 "median_counts_per_bin": float(np.median(np.asarray(a.X.sum(1)).ravel()))})
summary = pd.DataFrame(rows).sort_values("z_um")
summary.to_csv(OUT / "sections.csv", index=False)
pd.set_option("display.width", 200)
print(summary.to_string(index=False), flush=True)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
pick = summary.iloc[np.linspace(0, len(summary) - 1, 4).astype(int)]["section"]
for k, sec in enumerate(pick):
    a = ad.read_h5ad(BINS / f"{sec}.h5ad")
    tot = np.log1p(np.asarray(a.X.sum(1)).ravel())
    for row, key in enumerate(["spatial", "spatial_ref"]):
        axes[row, k].scatter(*a.obsm[key].T, c=tot, s=2, linewidths=0, cmap="viridis")
        axes[row, k].set_title(f"{sec} z={a.uns['z_um']:.0f} um\n{key}", fontsize=9)
        axes[row, k].set_aspect("equal")
        axes[row, k].invert_yaxis()
        axes[row, k].axis("off")
fig.tight_layout()
fig.savefig(OUT / "sections_preview.png", dpi=120)
print("STEP 06 DONE", flush=True)
