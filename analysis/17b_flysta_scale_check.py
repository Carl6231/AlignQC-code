"""Step 17b: check coordinate units and AlignQC length scale on Flysta3D cell-bin data (one embryo)."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poisest import pose_audit, shared_embedding  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
f = ROOT / "data" / "Flysta3D" / "raw" / (sys.argv[1] if len(sys.argv) > 1 else "16.88h_E14-16h_d_new_final_modified.h5ad")
a = ad.read_h5ad(f)
a.X = a.layers["counts_X"]
al = np.asarray(a.obsm["align_spatial"], float)
raw = np.asarray(a.obsm["raw_spatial"], float)
z = al[:, 2]
zs = np.unique(z)
print("uns spatial:", {k: a.uns["spatial"][k] for k in a.uns["spatial"]})
for zz in zs[:3]:
    i = np.flatnonzero(z == zz)
    print(f"z {zz}: n {len(i)}, nn raw {np.median(cKDTree(raw[i]).query(raw[i], k=2)[0][:, 1]):.2f}, "
          f"nn align {np.median(cKDTree(al[i, :2]).query(al[i, :2], k=2)[0][:, 1]):.2f}, "
          f"extent raw {np.ptp(raw[i], 0).round(0)}, align {np.ptp(al[i, :2], 0).round(0)}")
mid = len(zs) // 2
ia, ib = np.flatnonzero(z == zs[mid]), np.flatnonzero(z == zs[mid + 1])
A = ad.AnnData(X=a.X[ia].copy(), var=a.var[[]].copy())
B = ad.AnnData(X=a.X[ib].copy(), var=a.var[[]].copy())
A.obs_names, B.obs_names = a.obs_names[ia], a.obs_names[ib]
nn_al = np.median(cKDTree(al[ia, :2]).query(al[ia, :2], k=2)[0][:, 1])
nn_raw = np.median(cKDTree(raw[ia]).query(raw[ia], k=2)[0][:, 1])
for target in (100, 50, 30, 20):
    sa, sr = target / nn_al, target / nn_raw
    za, zb = shared_embedding(A, B, raw[ia] * sr, raw[ib] * sr)
    p = pose_audit(za, zb, al[ia, :2] * sa, al[ib, :2] * sa)
    print(f"spacing {target}: current {p['current_score']:.3f}, best unmirrored {p['best_unmirrored_score']:.3f} "
          f"{np.round(p['best_unmirrored_pose'][1:], 1)}, best mirrored {p['best_mirrored_score']:.3f}, "
          f"self symmetry {p['self_symmetry']:.3f}, verdict {p['verdict']} / {p['change']} / {p['chirality']}", flush=True)
