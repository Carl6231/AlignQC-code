"""Step 19c: 10x Xenium FFPE human breast cancer, replicates 1 and 2 = two serial sections of one block
(Janesick et al. 2023 Nat Commun; 10x public datasets, Xenium 1.0.1). Cells binned into 100 um squares
(raw counts summed, >= 3 cells), as for the Allen data. No ground-truth placement between the sections.
Outputs: data/XeniumBC/bins100/XeniumBC.rep{1,2}.h5ad, results/15_XeniumBC/sections.csv
"""
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import requests
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "XeniumBC" / "raw"
BINS = ROOT / "data" / "XeniumBC" / "bins100"
for d in (RAW, BINS, ROOT / "results" / "15_XeniumBC"):
    d.mkdir(parents=True, exist_ok=True)
URL = "https://cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep{r}/Xenium_FFPE_Human_Breast_Cancer_Rep{r}_{f}"
rows = []
for r in (1, 2):
    for f in ("cell_feature_matrix.h5", "cells.csv.gz"):
        p = RAW / f"rep{r}_{f}"
        if not p.exists():
            with requests.get(URL.format(r=r, f=f), stream=True, timeout=300) as q:
                q.raise_for_status()
                with open(p, "wb") as out:
                    for c in q.iter_content(8 << 20):
                        out.write(c)
    with h5py.File(RAW / f"rep{r}_cell_feature_matrix.h5", "r") as h:
        m = h["matrix"]
        X = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])).T.tocsr()
        barcodes = [b.decode() for b in m["barcodes"][:]]
        names = [b.decode() for b in m["features"]["name"][:]]
        ftype = [b.decode() for b in m["features"]["feature_type"][:]]
    keep = np.array([t == "Gene Expression" for t in ftype])
    X = X[:, keep]
    genes = np.array(names)[keep]
    cells = pd.read_csv(RAW / f"rep{r}_cells.csv.gz").set_index("cell_id")
    cells.index = cells.index.astype(str)
    xy = cells.loc[barcodes, ["x_centroid", "y_centroid"]].to_numpy()
    b = np.floor(xy / 100).astype(int)
    key, inv = np.unique(b, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    P = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(key), len(inv)))
    a = ad.AnnData(X=sparse.csr_matrix(P @ X).astype(np.float32), var=pd.DataFrame(index=genes))
    ok = n >= 3
    a = a[ok].copy()
    a.obs_names = [f"rep{r}|{i}|{j}" for i, j in key[ok]]
    a.obs["n_cells"] = n[ok]
    a.obsm["spatial"] = (key[ok] + 0.5) * 100.0
    a.obsm["spatial_ref"] = a.obsm["spatial"].copy()  # no truth; placeholder
    a.uns["z_um"] = float(r)
    name = f"XeniumBC.rep{r}"
    a.write_h5ad(BINS / f"{name}.h5ad", compression="gzip")
    rows.append({"section": name, "z_um": float(r), "n_bins": a.n_obs, "n_cells": int(n[ok].sum()), "n_genes": a.n_vars})
pd.DataFrame(rows).to_csv(ROOT / "results" / "15_XeniumBC" / "sections.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
