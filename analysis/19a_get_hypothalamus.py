"""Step 19a: MERFISH mouse hypothalamic preoptic region (Moffitt et al. 2018 Science), animal 1,
12 sections 50 um apart (Bregma -0.29 to 0.26). Copy on Hugging Face
(Shaow/mousehypothalamus_merfish_moffitt, Moffitt_hypothalamus_full.h5ad).
Checks whether the sections already share one coordinate frame: label agreement of neighbouring
sections at the given coordinates vs after shifting/rotating one of them."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "mHypothalamus" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
f = RAW / "Moffitt_hypothalamus_full.h5ad"
if not f.exists():
    url = "https://huggingface.co/datasets/Shaow/mousehypothalamus_merfish_moffitt/resolve/main/Moffitt_hypothalamus_full.h5ad"
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(f, "wb") as out:
            for c in r.iter_content(8 << 20):
                out.write(c)
a = ad.read_h5ad(f)
print(a)
print(a.obs["cell_class"].value_counts().to_string())
xyz = np.asarray(a.obsm["spatial3d"], float)
zs = np.unique(xyz[:, 2])
print("sections (z):", zs)
lab = a.obs["cell_class"].astype(str).to_numpy()
for z0, z1 in zip(zs[:-1], zs[1:]):
    i0, i1 = xyz[:, 2] == z0, xyz[:, 2] == z1
    t = cKDTree(xyz[i0, :2])

    def agree(x):
        return np.mean(lab[i0][t.query(x)[1]] == lab[i1])
    x1 = xyz[i1, :2]
    c = x1.mean(0)
    rot = lambda d: (x1 - c) @ np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]]).T + c
    print(f"{z0:+.2f}->{z1:+.2f}: n {i0.sum()}/{i1.sum()}, extent {np.ptp(x1, 0).round(0)}, centroid shift "
          f"{np.linalg.norm(xyz[i0, :2].mean(0) - c):.0f} um; agree as given {agree(x1):.3f}, shifted 300 um "
          f"{agree(x1 + [300, 0]):.3f}, rotated 30 deg {agree(rot(np.pi / 6)):.3f}, 180 deg {agree(rot(np.pi)):.3f}")
print("layers:", list(a.layers), "X max", a.X.max())
