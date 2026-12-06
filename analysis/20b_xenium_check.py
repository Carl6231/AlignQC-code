"""Step 20b: Xenium case - where do AlignQC's suggested poses lead, and do independent proxies agree?
Proxies (not used by AlignQC): tissue overlap (fraction of B bins within 150 um of an A bin) and agreement
of k-means cell-state labels (k = 12, joint PCA of both sections) between each B bin and its nearest A bin."""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import place_pose, pose_audit, shared_embedding  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "20_xenium"
A = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep1.h5ad")
B = ad.read_h5ad(ROOT / "data" / "XeniumBC" / "bins100" / "XeniumBC.rep2.h5ad")
na, nb = A.obsm["spatial"], B.obsm["spatial"]
za, zb = shared_embedding(A, B, na, nb, smooth_um=0.0001)
lab = KMeans(12, n_init=10, random_state=0).fit_predict(np.vstack([za, zb]))
la, lb = lab[: len(za)], lab[len(za):]
za_s, zb_s = shared_embedding(A, B, na, nb)
tree = cKDTree(na)


def proxies(x):
    d, j = tree.query(x)
    return float(np.mean(d < 150)), float(np.mean(la[j] == lb))


rows, sugg = [], {}
for name in ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]:
    xb = np.load(OUT / f"{name}.npz")["xb"]
    p = pose_audit(za_s, zb_s, na, xb)
    pose = p["best_mirrored_pose"] if p["best_mirrored_score"] > p["best_unmirrored_score"] else p["best_unmirrored_pose"]
    xs = place_pose(xb, pose)
    sugg[name] = xs
    o0, l0 = proxies(xb)
    o1, l1 = proxies(xs)
    rows.append({"aligner": name, "change": p["change"], "overlap_as_aligned": o0, "overlap_suggested": o1,
                 "label_agree_as_aligned": l0, "label_agree_suggested": l1,
                 "score_as_aligned": p["current_score"], "score_suggested": max(p["best_mirrored_score"], p["best_unmirrored_score"])})
q = pd.DataFrame(rows)
names = list(sugg)
ag = pd.DataFrame([[np.median(np.linalg.norm(sugg[a] - sugg[b], axis=1)) for b in names] for a in names], index=names, columns=names)
pd.set_option("display.width", 200)
text = q.round(3).to_string(index=False) + "\n\nmedian distance between AlignQC-suggested placements (um):\n" + ag.round(0).to_string()
print(text)
(OUT / "check.txt").write_text(text + "\n", encoding="utf-8")
