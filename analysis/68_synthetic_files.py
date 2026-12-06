"""Synthetic files in the format of GSE184369, for checking analysis/68_hold_rule_stage2.py only.
A left-right symmetric 'cord' on a template; every section is the template mapped onto a Visium array by its own
rotation, scale, slight anisotropy and (for some sections) a mirror, plus a mild warp of the released coordinates."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

table, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
w = pd.read_csv(table, header=None, names=["bc", "in_tissue", "row", "col", "pr", "pc"])
grid = np.column_stack([w.col * 50.0, w.row * 50.0 * np.sqrt(3)])
MID, CY, N_GENES = 254.0, 180.0, 2500
centres = [(1500, 1500), (4500, 1500), (1500, 4500), (4500, 4500)]
plan = [("SlideS_1_A1", ["M1", "M2", "M3"]), ("SlideS_2_B1\xa0", ["M1", "M2", "M3"]), ("SlideS_3_C1", ["M1", "M2", "M3"]), ("SlideS_4_D1", ["M1", "M2"])]
freq = rng.uniform(0.004, 0.02, (N_GENES, 2))
phase = rng.uniform(0, 2 * np.pi, (N_GENES, 2))
amp = rng.gamma(2.0, 0.6, N_GENES)
base = rng.gamma(0.5, 1.0, N_GENES) * 3

meta, counts = [], []
for area, mice in plan:
    for slot, mouse in enumerate(mice):
        theta, scale, mirror = rng.uniform(0, 2 * np.pi), rng.uniform(3.8, 4.5), rng.random() < 0.35
        L = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) @ np.diag([-1.0 if mirror else 1.0, 1.0]) @ np.diag([scale, scale * rng.uniform(0.9, 1.1)])
        centre = np.array(centres[slot], float)
        template = (grid - centre) @ np.linalg.inv(L).T + [MID, CY]          # slide -> template
        inside = ((template[:, 0] - MID) / 215) ** 2 + ((template[:, 1] - CY) / 150) ** 2 < 1
        t = template[inside]
        released = t + 4 * np.sin(t[:, ::-1] / 60.0) + rng.normal(0, 1.0, t.shape)   # mild warp, then integers
        u, v = np.abs(t[:, 0] - MID), t[:, 1] - CY
        rate = base[None] * np.exp(amp[None] * np.sin(u[:, None] * freq[None, :, 0] + phase[None, :, 0]) * np.cos(v[:, None] * freq[None, :, 1] + phase[None, :, 1]))
        rate *= 4000 / rate.sum(1, keepdims=True)
        counts.append(sparse.csr_matrix(rng.poisson(rate)))
        region = np.where((u < 30) & (np.abs(v) < 30), "10Sp", np.where(u ** 2 / 150 ** 2 + v ** 2 / 100 ** 2 < 1, "7Sp", "white"))
        for bc, (x, y), reg in zip(w.bc[inside], np.round(released).astype(int), region):
            meta.append(dict(id=f"{area}_{mouse}_T", label="SCI" if mouse == "M1" else "EESREHAB", replicate=mouse, lowres="grey" if reg != "white" else "white",
                             medres=reg, highres=reg, barcode=f"{area.replace(chr(160), '')}-{bc}", coord_y=y, coord_x=x, spot=area))
meta = pd.DataFrame(meta)
X = sparse.vstack(counts).tocsr()
order = rng.permutation(len(meta))                                              # the barcode file has its own order
with gzip.open(out / "GSE184369_meta.txt.gz", "wt", encoding="utf-8", newline="\n") as f:
    meta.to_csv(f, sep="\t", index=False)
with gzip.open(out / "GSE184369_barcodes.txt.gz", "wt", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(meta.barcode.to_numpy()[order]) + "\n")
with gzip.open(out / "GSE184369_features.txt.gz", "wt", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(["Dup"] * 2 + [f"Gene{j}" for j in range(2, N_GENES)]) + "\n")
with gzip.open(out / "GSE184369_courtine_lumbar-EES-rehab-spatial_UMI.mtx.gz", "wb") as f:
    mmwrite(f, X[order].T.tocoo(), field="integer")
print(len(meta), "spots,", meta.id.nunique(), "sections; spots per section", meta.groupby("id").size().min(), "-", meta.groupby("id").size().max())
