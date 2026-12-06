"""Worker for three further aligners (step 53), run inside each aligner's own environment:

    <env python> analysis/workers/align_worker_new.py <cast|staligner|spateo> <dlpfc|allen> --data-root D:/lizhenhan [--limit N]

Pairs, sections, genes and coordinate conventions are those of analysis/workers/align_worker.py (12 DLPFC pairs
with the shared gene list, 11 Allen MERFISH pairs with A in registered and B in slide coordinates).
Every aligner is used with the settings of its own tutorial; choices that a tutorial leaves to the user are
replaced by one fixed rule, stated here, and nothing was adjusted after looking at any result.

CAST 0.4 (CPU): CAST Mark embeddings of counts normalised to 1e4 (defaults: 400 epochs, 9 GCNII layers), then
  CAST Stack with its default parameters (pre-location over four rotations, both mirror states and five scales,
  affine gradient descent, one B-spline round). Coordinates are shifted to start at zero and `rescale=True`
  is used so that CAST's distance parameters apply at its expected scale. Output: CAST's final coordinates.
STAligner 1.0.0 (CPU): spatial network with radius 1.5 x the median nearest-neighbour distance, log-normalised
  expression, `train_STAligner` defaults (1,000 epochs, knn_neigh=100), then `ICP_align`. The tutorial picks a
  landmark domain by eye from a clustering; here all spots form the landmark domain, which makes the
  clustering irrelevant (the first runs still computed Leiden clusters and used all of them).
Spateo 1.1.1 (CPU): `morpho_align` defaults (mode 'SN-S', KL dissimilarity, 200 iterations) on log-normalised
  expression; the rigid result `align_spatial` is used.
Aligners that move the reference are mapped back to it by one rigid transform of the pair.
A failure is recorded in runs.csv with its message; it is never replaced by another placement.

Outputs: results/53_new_aligners/<method>/<dataset>/<A>__<B>.npz (xa, xb in um; Allen also xb_ref), runs.csv
"""
import argparse
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]


def fit_rigid(src, dst, allow_reflection):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.eye(2)
    if not allow_reflection:
        D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def normalised(X, log):
    X = sparse.csr_matrix(X, dtype=np.float64)
    X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
    X = X.toarray()
    return np.log1p(X).astype(np.float32) if log else X.astype(np.float32)


def run_cast(XA, XB, xa, xb, scratch):
    import torch
    from CAST import CAST_MARK, CAST_STACK
    torch.manual_seed(0)
    np.random.seed(0)
    scratch.mkdir(parents=True, exist_ok=True)
    shift_a, shift_b = xa.min(0), xb.min(0)
    coords = {"A": xa - shift_a, "B": xb - shift_b}
    embed = CAST_MARK(coords, {"A": normalised(XA, False), "B": normalised(XB, False)}, str(scratch), if_plot=False)
    final = CAST_STACK(coords, embed, str(scratch), ["B", "A"], rescale=True)
    out = final["B"]
    out = out.detach().cpu().numpy() if hasattr(out, "detach") else np.asarray(out)
    return out.astype(np.float64) + shift_a


def run_staligner(XA, XB, xa, xb, genes):
    import STAligner
    import torch
    parts = []
    for name, X, xy in (("A", XA, xa), ("B", XB, xb)):
        a = ad.AnnData(sparse.csr_matrix(normalised(X, True)), var=pd.DataFrame(index=genes))
        a.obs_names = [f"{name}{i}" for i in range(a.n_obs)]
        a.obsm["spatial"] = np.asarray(xy, float)
        step = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
        STAligner.Cal_Spatial_Net(a, rad_cutoff=1.5 * step, verbose=False)
        parts.append(a)
    both = ad.concat(parts, label="slice_name", keys=["A", "B"])
    both.obs["batch_name"] = both.obs["slice_name"].astype("category")
    n = [p.n_obs for p in parts]
    adjacency = []
    for p in parts:
        net = p.uns["Spatial_Net"]
        index = pd.Series(np.arange(p.n_obs), index=p.obs_names)
        g = sparse.coo_matrix((np.ones(len(net)), (index[net["Cell1"]].to_numpy(), index[net["Cell2"]].to_numpy())), shape=(p.n_obs,) * 2)
        adjacency.append((g + sparse.eye(p.n_obs)).tocsr())
    both.uns["edgeList"] = np.nonzero(sparse.block_diag(adjacency).toarray())
    both = STAligner.train_STAligner(both, verbose=False, knn_neigh=100, device=torch.device("cpu"))
    # ICP_align only filters spots by membership of the landmark domains; with every domain used, the
    # clustering has no effect on the result, so one constant label is assigned (no clustering step).
    both.obs["louvain"] = pd.Categorical(["0"] * both.n_obs)
    domains = ["0"]
    A, B = both[both.obs.batch_name == "A"].copy(), both[both.obs.batch_name == "B"].copy()
    out = STAligner.ICP_align(both, B, A, "B", "A", domains)
    out = np.asarray(out.obsm["spatial"] if hasattr(out, "obsm") else out, float)
    if out.shape != (n[1], 2):
        out = out[:, :2]
    assert out.shape == (n[1], 2)
    return out


def run_spateo(XA, XB, xa, xb, genes):
    import spateo as st
    models = []
    for name, X, xy in (("A", XA, xa), ("B", XB, xb)):
        a = ad.AnnData(sparse.csr_matrix(normalised(X, True)), var=pd.DataFrame(index=genes))
        a.obs_names = [f"{name}{i}" for i in range(a.n_obs)]
        a.obsm["spatial"] = np.asarray(xy, float)
        models.append(a)
    aligned = st.align.morpho_align(models=models, spatial_key="spatial", key_added="align_spatial", device="cpu", verbose=False)[0]
    a_out, b_out = (np.asarray(m.obsm["align_spatial"], float) for m in aligned)
    R, t = fit_rigid(a_out, xa, allow_reflection=True)  # put the pair back into A's frame
    return b_out @ R.T + t


def handed(src, dst):
    U, _, Vt = np.linalg.svd((src - src.mean(0)).T @ (dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


def pairs_of(dataset, root):
    if dataset == "dlpfc":
        hvg = (root / "results/02_paste/hvg.txt").read_text().split()
        for r in pd.read_csv(root / "results/02b_fgw/pairs.csv", dtype={"A": str, "B": str}).itertuples():
            A = ad.read_h5ad(root / "data/DLPFC/h5ad" / f"{r.A}.h5ad")[:, hvg].copy()
            B = ad.read_h5ad(root / "data/DLPFC/h5ad" / f"{r.B}.h5ad")[:, hvg].copy()
            yield r.A, r.B, A, B, A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"], None, hvg
    else:
        for r in pd.read_csv(root / "results/07_allen_align/pair_list.csv").itertuples():
            A = ad.read_h5ad(root / "data/AllenMERFISH/bins100" / f"{r.A}.h5ad")
            B = ad.read_h5ad(root / "data/AllenMERFISH/bins100" / f"{r.B}.h5ad")
            keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
            if "gene_symbol" in A.var:
                keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
            A, B = A[:, keep].copy(), B[:, keep].copy()
            yield r.A, r.B, A, B, A.obsm["spatial_ref"], B.obsm["spatial"], B.obsm["spatial_ref"], list(A.var_names)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=("cast", "staligner", "spateo"))
    parser.add_argument("dataset", choices=("dlpfc", "allen"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("D:/lizhenhan/_sync/aligner_scratch"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    out = REPO / "results/53_new_aligners" / args.method / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.csv"
    rows = pd.read_csv(log, dtype={"A": str, "B": str}).to_dict("records") if log.exists() else []
    done = {(r["A"], r["B"]) for r in rows}
    for k, (a_id, b_id, A, B, xa, xb_native, xb_ref, genes) in enumerate(pairs_of(args.dataset, args.data_root.resolve())):
        if args.limit is not None and k >= args.limit:
            break
        if (a_id, b_id) in done:
            continue
        xa, xb_native = np.asarray(xa, float), np.asarray(xb_native, float)
        start = time.time()
        row = dict(method=args.method, dataset=args.dataset, A=a_id, B=b_id, n_a=A.n_obs, n_b=B.n_obs, n_genes=A.n_vars)
        try:
            if args.method == "cast":
                xb = run_cast(A.X, B.X, xa, xb_native, args.scratch / args.method / f"{a_id}__{b_id}")
            elif args.method == "staligner":
                xb = run_staligner(A.X, B.X, xa, xb_native, genes)
            else:
                xb = run_spateo(A.X, B.X, xa, xb_native, genes)
            if xb.shape != xb_native.shape or not np.isfinite(xb).all():
                raise ValueError("invalid aligned coordinates")
            extra = {} if xb_ref is None else dict(xb_ref=np.asarray(xb_ref, float))
            np.savez_compressed(out / f"{a_id}__{b_id}.npz", xa=xa, xb=xb, runtime_s=time.time() - start, **extra)
            row.update(status="success", message="", mirrored=bool(handed(xb_native, xb) < 0))
            if xb_ref is not None:
                row["median_error_um"] = float(np.median(np.linalg.norm(xb - xb_ref, axis=1)))
        except Exception as error:
            row.update(status="failed", message=f"{type(error).__name__}: {error}"[:300])
            traceback.print_exc()
        row["runtime_s"] = round(time.time() - start, 1)
        rows.append(row)
        pd.DataFrame(rows).to_csv(log, index=False)
        print({k: v for k, v in row.items() if k not in ("method", "dataset")}, flush=True)
    print(f"WORKER {args.method} {args.dataset} DONE ({len(rows)} pairs)", flush=True)


if __name__ == "__main__":
    main()
