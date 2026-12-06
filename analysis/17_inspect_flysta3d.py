"""Step 17a: inspect one Flysta3D v2 Stereo-seq Drosophila embryo (published 3D reconstruction)."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Flysta3D" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
name = sys.argv[1] if len(sys.argv) > 1 else "06.41h_E8-10h_c_new_final_modified.h5ad"
f = RAW / name
if not f.exists():
    with requests.get("https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000398/" + name, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(f, "wb") as out:
            for chunk in r.iter_content(8 << 20):
                out.write(chunk)
a = ad.read_h5ad(f)
for k in ("spatial", "raw_spatial", "align_spatial"):
    x = np.asarray(a.obsm[k], dtype=float)
    print("obsm", k, x.shape, "min", x.min(0).round(1), "max", x.max(0).round(1))
sp = a.uns.get("spatial")
print("uns spatial:", list(sp)[:5] if isinstance(sp, dict) else sp)
print("area median", a.obs["area"].median())
rows = []
for s, g in a.obs.groupby("slices"):
    idx = a.obs_names.get_indexer(g.index)
    raw, al, spx = (np.asarray(a.obsm[k], float)[idx] for k in ("raw_spatial", "align_spatial", "spatial"))
    rows.append({"slice": s, "n": len(g), "z": np.unique(al[:, 2]).round(1)[:3].tolist(),
                 "raw_extent": (raw.max(0) - raw.min(0)).round(0).tolist(),
                 "align_extent": (al[:, :2].max(0) - al[:, :2].min(0)).round(0).tolist(),
                 "spatial_eq_raw": bool(np.allclose(spx[:, :2], raw[:, :2]))})
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string(index=False))
print("align_x equals align_spatial[:,0]:", np.allclose(a.obs["align_x"], np.asarray(a.obsm["align_spatial"], float)[:, 0]))
print("genes:", a.n_vars, "counts layer max", a.layers["counts_X"].max())
