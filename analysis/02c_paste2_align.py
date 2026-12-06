"""Step 02c: PASTE2 partial alignments (Liu, Zeira & Raphael 2023, Genome Res 33:1124).

Same 12 pairs and 3000 HVGs as step 02. PASTE2 settings: partial_pairwise_align with
s = 0.8 (overlap fraction, fixed for all pairs), alpha = 0.1, dissimilarity = 'kl'
(same expression cost as PASTE; the default 'glmpca' is slow and has open divergence issues),
exact line search; coordinates from PASTE2's own partial_stack_slices_pairwise.
PASTE2 runs its own conditional-gradient loop, so it is not affected by the PASTE 1.4.0
line-search problem.

Outputs in results/02c_paste2/: pairs.csv, pairs/<A>_<B>.npz, overlay_<A>_<B>.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from paste2 import PASTE2, projection
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
P02 = ROOT / "results" / "02_paste"
OUT = ROOT / "results" / "02c_paste2"
(OUT / "pairs").mkdir(parents=True, exist_ok=True)
S, ALPHA = 0.8, 0.1
LAYER_COLORS = {"Layer1": "#1f77b4", "Layer2": "#ff7f0e", "Layer3": "#2ca02c", "Layer4": "#d62728",
                "Layer5": "#9467bd", "Layer6": "#8c564b", "WM": "#7f7f7f"}

pairs = pd.read_csv(P02 / "pairs.csv", dtype={"A": str, "B": str})[["A", "B", "type"]]
hvg = (P02 / "hvg.txt").read_text().split()


def layer_accuracy(pi, la, lb):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    sub = pi[np.ix_(ok_a, ok_b)]
    return float((sub * (la[ok_a][:, None] == lb[ok_b][None, :])).sum() / sub.sum())


def nn_layer_accuracy(xa, xb, la, lb, max_um=np.inf):
    d, j = cKDTree(xa).query(xb)
    ok = pd.notna(lb) & pd.notna(la[j]) & (d <= max_um)
    return float(np.mean(lb[ok] == la[j][ok]))


rows = []
for _, pr in pairs.iterrows():
    a_id, b_id, kind = pr["A"], pr["B"], pr["type"]
    f = OUT / "pairs" / f"{a_id}_{b_id}.npz"
    A = ad.read_h5ad(H5AD / f"{a_id}.h5ad")[:, hvg].copy()
    B = ad.read_h5ad(H5AD / f"{b_id}.h5ad")[:, hvg].copy()
    A.obsm["spatial"] = A.obsm["spatial"] * A.uns["microns_per_pixel"]
    B.obsm["spatial"] = B.obsm["spatial"] * B.uns["microns_per_pixel"]
    la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
    if f.exists():
        z = np.load(f)
        pi = sparse.coo_matrix((z["pi_data"], (z["pi_row"], z["pi_col"])), shape=tuple(z["pi_shape"])).toarray()
        xa, xb, runtime, obj = z["xa"], z["xb"], float(z["runtime_s"]), float(z["objective"])
    else:
        t0 = time.time()
        pi, obj = PASTE2.partial_pairwise_align(A, B, s=S, alpha=ALPHA, dissimilarity="kl",
                                                return_obj=True, verbose=False)
        runtime = time.time() - t0
        new = projection.partial_stack_slices_pairwise([A, B], [pi])
        xa, xb = new[0].obsm["spatial"], new[1].obsm["spatial"]
        keep = pi > 1e-9
        r, c = np.nonzero(keep)
        np.savez_compressed(f, xa=xa, xb=xb, obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                            pi_data=pi[keep].astype(np.float32), pi_row=r.astype(np.int32), pi_col=c.astype(np.int32),
                            pi_shape=np.array(pi.shape), runtime_s=runtime, objective=float(obj), s=S, alpha=ALPHA)
    rows.append({"A": a_id, "B": b_id, "type": kind, "runtime_s": round(runtime, 1), "objective": float(obj),
                 "pi_layer_accuracy": round(layer_accuracy(pi, la, lb), 4),
                 "nn_layer_accuracy": round(nn_layer_accuracy(xa, xb, la, lb), 4),
                 "nn_layer_accuracy_overlap": round(nn_layer_accuracy(xa, xb, la, lb, max_um=150.0), 4)})
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (xy, lab, title) in zip(axes[:2], [(xa, la, a_id), (xb, lb, b_id)]):
        ax.scatter(xy[:, 0], xy[:, 1], s=4, linewidths=0,
                   c=pd.Series(lab).map(LAYER_COLORS).astype(object).fillna("#dddddd").values)
        ax.set_title(title)
    axes[2].scatter(xa[:, 0], xa[:, 1], s=4, c="#1f77b4", alpha=0.4, linewidths=0, label=a_id)
    axes[2].scatter(xb[:, 0], xb[:, 1], s=4, c="#d62728", alpha=0.4, linewidths=0, label=b_id)
    axes[2].legend(markerscale=4)
    axes[2].set_title(f"overlay ({kind})")
    for ax in axes:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / f"overlay_{a_id}_{b_id}.png", dpi=110)
    plt.close(fig)

print(pd.DataFrame(rows).to_string(index=False), flush=True)
if len(rows) != len(pairs):
    sys.exit("not all pairs finished")
print("STEP 02c DONE", flush=True)
