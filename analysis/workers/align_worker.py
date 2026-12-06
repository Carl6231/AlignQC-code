"""Aligner worker, run inside an aligner's own environment (see step 11):

    python scripts/workers/align_worker.py <moscot|stalign|slat> <dlpfc|allen>

moscot 0.5.2: AlignmentProblem with documented defaults (alpha 0.5, epsilon 1e-2, sequential
  policy, normalised spatial coordinates); linear term = joint 30 PCs of log-normalised counts;
  then align(reference=A, mode="affine").
STalign: LDDMM (affine + diffeomorphism) of rasterised cell/spot density images (dx 50 um, images
  scaled to max 1, sigmaM = variance of the target image as recommended in its docstring; other
  settings default), B (source) onto A (target); B's points are then mapped with the fitted transform.

SLAT 0.3.0 (scSLAT): graph-attention embeddings (feature='DPCA', KNN graph k = 10, check_order=False, defaults), cell matching
  by spatial_match; a proper rigid transform is then fitted to the matched pairs (B cell -> its matched A
  cell) by trimmed least squares (5 rounds, keeping the 60% best-fitting pairs).

Outputs, same layout as the earlier aligners:
  DLPFC  results/02d_moscot | 02e_stalign / pairs.csv, pairs/<A>_<B>.npz (xa, xb in um)
  Allen  results/07_allen_align/aligned/<method>/<A>__<B>.npz (xa = A truth, xb, xb_ref, error_um)
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
METHOD, DATASET = sys.argv[1], sys.argv[2]


def fit_rigid(src, dst, allow_reflection):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.eye(2)
    if not allow_reflection:
        D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def joint_pcs(XA, XB, n=30):
    X = sparse.vstack([sparse.csr_matrix(XA), sparse.csr_matrix(XB)]).tocsr().astype(np.float64)
    tot = np.asarray(X.sum(1)).ravel()
    tot[tot == 0] = 1
    X = (sparse.diags(1e4 / tot) @ X).toarray()
    np.log1p(X, out=X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    np.clip(X, -10, 10, out=X)
    U, S, _ = svds(X, k=n, random_state=0)
    return (U * S)[:, ::-1].astype(np.float32)


def run_moscot(XA, XB, xa, xb):
    from moscot.problems.space import AlignmentProblem
    Z = joint_pcs(XA, XB)
    na = XA.shape[0]
    a = ad.AnnData(X=Z.copy())
    a.obs["batch"] = pd.Categorical(["A"] * na + ["B"] * (len(Z) - na), categories=["A", "B"])
    a.obsm["spatial"] = np.vstack([xa, xb]).astype(np.float64)
    a.obsm["X_pca"] = Z
    ap = AlignmentProblem(adata=a).prepare(batch_key="batch", joint_attr="X_pca")
    ap = ap.solve()
    ap.align(reference="A", mode="affine", key_added="spatial_affine")
    out = np.asarray(a.obsm["spatial_affine"], dtype=np.float64)
    a_out, b_out = out[:na], out[na:]
    Ra, ta = fit_rigid(a_out, xa, allow_reflection=True)  # undo moscot's centring of A
    return b_out @ Ra.T + ta


def run_stalign(xa, ga, xb, gb, dx=50.0):
    import matplotlib
    matplotlib.use("Agg")
    from STalign import STalign

    def image(x, g):
        X, Y, M = STalign.rasterize(x[:, 0], x[:, 1], g=g, dx=dx, draw=0)[:3]
        M = np.asarray(M, dtype=np.float64)
        return np.asarray(X), np.asarray(Y), M / M.max()

    XA, YA, IA = image(xa, ga)
    XB, YB, IB = image(xb, gb)
    out = STalign.LDDMM([YB, XB], IB, [YA, XA], IA, sigmaM=float(np.var(IA)), device="cpu", draw=False)
    pts = STalign.transform_points_source_to_target(out["xv"], out["v"], out["A"], np.c_[xb[:, 1], xb[:, 0]])
    pts = pts.detach().cpu().numpy() if hasattr(pts, "detach") else np.asarray(pts)
    return np.c_[pts[:, 1], pts[:, 0]]


def run_slat(A, B, xa, xb):
    from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match
    a1 = ad.AnnData(X=sparse.csr_matrix(A.X), var=A.var[[]].copy())
    a2 = ad.AnnData(X=sparse.csr_matrix(B.X), var=B.var[[]].copy())
    a1.obs_names, a2.obs_names = [f"a{i}" for i in range(a1.n_obs)], [f"b{i}" for i in range(a2.n_obs)]
    a1.obsm["spatial"], a2.obsm["spatial"] = np.asarray(xa, float), np.asarray(xb, float)
    Cal_Spatial_Net(a1, k_cutoff=10, model="KNN")
    Cal_Spatial_Net(a2, k_cutoff=10, model="KNN")
    edges, features = load_anndatas([a1, a2], feature="DPCA", check_order=False)
    embd0, embd1, _ = run_SLAT(features, edges)
    best, index, distance = spatial_match([embd0, embd1], adatas=[a1, a2], reorder=False)
    best = np.asarray(best).ravel()
    src, dst = np.asarray(xb, float)[: len(best)], np.asarray(xa, float)[best]
    keep = np.ones(len(src), bool)
    for _ in range(5):
        R, t = fit_rigid(src[keep], dst[keep], allow_reflection=False)
        res = np.linalg.norm(src @ R.T + t - dst, axis=1)
        keep = res <= np.quantile(res, 0.6)
    return xb @ R.T + t


def handed(src, dst):
    U, _, Vt = np.linalg.svd((src - src.mean(0)).T @ (dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


print(f"{METHOD} on {DATASET}", flush=True)
rows = []
if DATASET == "pair":  # python align_worker.py <method> pair A.h5ad B.h5ad out.npz  (slide coordinates for both)
    A, B = ad.read_h5ad(sys.argv[3]), ad.read_h5ad(sys.argv[4])
    xa, xb_nat = A.obsm["spatial"], B.obsm["spatial"]
    t0 = time.time()
    if METHOD == "slat":
        xb = run_slat(A, B, xa, xb_nat)
    elif METHOD == "moscot":
        XA = sparse.csr_matrix(A.X)
        XB = sparse.csr_matrix(B.X)
        xb = run_moscot(XA, XB, xa, xb_nat)
    else:
        xb = run_stalign(xa, A.obs["n_cells"].to_numpy(float), xb_nat, B.obs["n_cells"].to_numpy(float))
    np.savez_compressed(sys.argv[5], xa=xa, xb=xb, runtime_s=time.time() - t0)
    rows.append({"runtime_s": time.time() - t0})
elif DATASET == "dlpfc":
    H5 = ROOT / "data" / "DLPFC" / "h5ad"
    OUT = ROOT / "results" / {"moscot": "02d_moscot", "stalign": "02e_stalign", "slat": "02f_slat"}[METHOD]
    (OUT / "pairs").mkdir(parents=True, exist_ok=True)
    hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
    pairs = pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype={"A": str, "B": str})
    for _, pr in pairs.iterrows():
        a_id, b_id = pr["A"], pr["B"]
        f = OUT / "pairs" / f"{a_id}_{b_id}.npz"
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        xa = A.obsm["spatial"] * A.uns["microns_per_pixel"]
        xb_nat = B.obsm["spatial"] * B.uns["microns_per_pixel"]
        if f.exists():
            z = np.load(f)
            xb, runtime = z["xb"], float(z["runtime_s"])
        else:
            t0 = time.time()
            try:
                if METHOD == "moscot":
                    xb = run_moscot(A.X, B.X, xa, xb_nat)
                elif METHOD == "slat":
                    xb = run_slat(A, B, xa, xb_nat)
                else:
                    xb = run_stalign(xa, np.ones(len(xa)), xb_nat, np.ones(len(xb_nat)))
            except Exception as e:
                print(f"{a_id}-{b_id} FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            runtime = time.time() - t0
            np.savez_compressed(f, xa=xa, xb=xb, obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                                runtime_s=runtime)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        _, j = cKDTree(xa).query(xb)
        ok = pd.notna(lb) & pd.notna(la[j])
        rows.append({"A": a_id, "B": b_id, "type": pr["type"], "runtime_s": round(runtime, 1),
                     "mirrored": handed(xb_nat, xb) < 0, "nn_layer_accuracy": round(float(np.mean(lb[ok] == la[j][ok])), 4)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)
else:
    BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
    P07 = ROOT / "results" / "07_allen_align"
    OUT = P07 / "aligned" / METHOD
    OUT.mkdir(parents=True, exist_ok=True)

    def coarse(a, key):
        nat = a.obsm["spatial"]
        k = pd.Series(list(zip(np.floor(nat[:, 0] / 200).astype(int), np.floor(nat[:, 1] / 200).astype(int))))
        codes, uniq = pd.factorize(k)
        P = sparse.csr_matrix((np.ones(a.n_obs), (codes, np.arange(a.n_obs))), shape=(len(uniq), a.n_obs))
        n = np.asarray(P.sum(1)).ravel()
        return sparse.csr_matrix(P @ a.X), np.asarray(P @ a.obsm[key]) / n[:, None], np.asarray(P @ nat) / n[:, None]

    for _, pr in pd.read_csv(P07 / "pair_list.csv").iterrows():
        a_id, b_id = pr["A"], pr["B"]
        f = OUT / f"{a_id}__{b_id}.npz"
        A = ad.read_h5ad(BINS / f"{a_id}.h5ad")
        B = ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        xa_ref, xb_ref, xb_nat = A.obsm["spatial_ref"], B.obsm["spatial_ref"], B.obsm["spatial"]
        if f.exists():
            z = np.load(f)
            err, runtime = z["error_um"], float(z["runtime_s"])
        else:
            t0 = time.time()
            try:
                if METHOD == "slat":
                    xb_est = run_slat(A, B, xa_ref, xb_nat)
                elif METHOD == "moscot":
                    XA, xa_c, _ = coarse(A, "spatial_ref")
                    XB, _, xb_c = coarse(B, "spatial")
                    b_out = run_moscot(XA, XB, xa_c, xb_c)
                    Rb, tb = fit_rigid(xb_c, b_out, allow_reflection=True)
                    xb_est = xb_nat @ Rb.T + tb
                else:
                    xb_est = run_stalign(xa_ref, A.obs["n_cells"].to_numpy(float), xb_nat, B.obs["n_cells"].to_numpy(float))
            except Exception as e:
                print(f"{a_id}-{b_id} FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            runtime = time.time() - t0
            err = np.linalg.norm(xb_est - xb_ref, axis=1)
            np.savez_compressed(f, xa=xa_ref, xb=xb_est, xb_ref=xb_ref, error_um=err, runtime_s=runtime,
                                obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                                reflected=handed(xb_nat, xb_est) != handed(xb_nat, xb_ref))
        rows.append({"A": a_id, "B": b_id, "aligner": METHOD, "runtime_s": round(runtime, 1),
                     "median_error_um": float(np.median(err)), "frac_error_gt200": float(np.mean(err > 200))})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(P07 / f"pairs_{METHOD}.csv", index=False)
print(f"WORKER {METHOD} {DATASET} DONE ({len(rows)} alignments)", flush=True)
