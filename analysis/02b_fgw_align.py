"""Step 02b: PASTE objective solved with POT's own fused Gromov-Wasserstein solver.

Why: paste-bio 1.4.0 ships its own line search (M=0, reg=1, raw distance matrices),
which with POT 0.9.x ignores the expression term when choosing step sizes and tracks a
wrong objective (negative values in results/02_paste/pairs.csv); several alignments
fail (e.g. 151670-151671 ends up rotated by ~180 deg).
Here the identical PASTE objective is used
    min_pi (1-alpha) <M, pi> + alpha * GW(D_A, D_B, pi),  alpha = 0.1,
    M = KL divergence of (counts + 0.01) on the 3000 shared HVGs, D = Euclidean distances (um)
but solved with ot.gromov.fused_gromov_wasserstein (POT 0.9.4), and slice B is mapped
onto A with a pi-weighted rigid transform restricted to proper rotations (no mirroring).

Outputs in results/02b_fgw/: pairs.csv, pairs/<A>_<B>.npz, overlay_<A>_<B>.png
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import ot
import pandas as pd
from paste.helper import extract_data_matrix, kl_divergence_backend, to_dense_array
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
P02 = ROOT / "results" / "02_paste"
OUT = ROOT / "results" / "02b_fgw"
(OUT / "pairs").mkdir(parents=True, exist_ok=True)
ALPHA = 0.1
LAYER_COLORS = {"Layer1": "#1f77b4", "Layer2": "#ff7f0e", "Layer3": "#2ca02c", "Layer4": "#d62728",
                "Layer5": "#9467bd", "Layer6": "#8c564b", "WM": "#7f7f7f"}

pairs = pd.read_csv(P02 / "pairs.csv", dtype={"A": str, "B": str})[["A", "B", "type"]]
hvg = (P02 / "hvg.txt").read_text().split()


def rigid_from_pi(xa, xb, pi):
    """pi-weighted Kabsch: rotation R (det=+1) and translation mapping B onto A's frame.
    Also reports whether the unconstrained solution (as in PASTE) would have been a mirror image."""
    wa, wb = pi.sum(1), pi.sum(0)
    ca, cb = wa @ xa / wa.sum(), wb @ xb / wb.sum()
    H = (xb - cb).T @ pi.T @ (xa - ca)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return xa - ca, (xb - cb) @ R.T, bool(d < 0), float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def layer_accuracy(pi, la, lb):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    sub = pi[np.ix_(ok_a, ok_b)]
    return float((sub * (la[ok_a][:, None] == lb[ok_b][None, :])).sum() / sub.sum())


def nn_layer_accuracy(xa, xb, la, lb):
    _, j = cKDTree(xa).query(xb)
    ok = pd.notna(lb) & pd.notna(la[j])
    return float(np.mean(lb[ok] == la[j][ok]))


rows = []
for _, pr in pairs.iterrows():
    a_id, b_id, kind = pr["A"], pr["B"], pr["type"]
    f = OUT / "pairs" / f"{a_id}_{b_id}.npz"
    A = ad.read_h5ad(H5AD / f"{a_id}.h5ad")[:, hvg]
    B = ad.read_h5ad(H5AD / f"{b_id}.h5ad")[:, hvg]
    na = A.obsm["spatial"] * A.uns["microns_per_pixel"]
    nb = B.obsm["spatial"] * B.uns["microns_per_pixel"]
    la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
    if f.exists():
        z = np.load(f)
        pi = sparse.coo_matrix((z["pi_data"], (z["pi_row"], z["pi_col"])), shape=tuple(z["pi_shape"])).toarray()
        xa, xb = z["xa"], z["xb"]
        runtime, obj, n_iter = float(z["runtime_s"]), float(z["objective"]), int(z["n_iter"])
        mirror, angle = bool(z["would_mirror"]), float(z["rotation_deg"])
    else:
        XA = to_dense_array(extract_data_matrix(A, None)).astype(np.float64)
        XB = to_dense_array(extract_data_matrix(B, None)).astype(np.float64)
        M = kl_divergence_backend(XA + 0.01, XB + 0.01)
        DA, DB = ot.dist(na, na, metric="euclidean"), ot.dist(nb, nb, metric="euclidean")
        p, q = np.full(A.n_obs, 1 / A.n_obs), np.full(B.n_obs, 1 / B.n_obs)
        t0 = time.time()
        pi, log = ot.gromov.fused_gromov_wasserstein(M, DA, DB, p, q, loss_fun="square_loss", alpha=ALPHA,
                                                     log=True, max_iter=1000, numItermaxEmd=10_000_000)
        runtime = time.time() - t0
        obj, n_iter = float(log["fgw_dist"]), len(log["loss"])
        xa, xb, mirror, angle = rigid_from_pi(na, nb, pi)
        keep = pi > 1e-9
        r, c = np.nonzero(keep)
        np.savez_compressed(f, xa=xa, xb=xb, obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                            pi_data=pi[keep].astype(np.float32), pi_row=r.astype(np.int32), pi_col=c.astype(np.int32),
                            pi_shape=np.array(pi.shape), runtime_s=runtime, objective=obj, n_iter=n_iter,
                            would_mirror=mirror, rotation_deg=angle, alpha=ALPHA)
    rows.append({"A": a_id, "B": b_id, "type": kind, "runtime_s": round(runtime, 1), "objective": obj,
                 "n_iter": n_iter, "rotation_deg": round(angle, 1), "would_mirror": mirror,
                 "pi_layer_accuracy": round(layer_accuracy(pi, la, lb), 4),
                 "nn_layer_accuracy": round(nn_layer_accuracy(xa, xb, la, lb), 4)})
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
print("STEP 02b DONE", flush=True)
