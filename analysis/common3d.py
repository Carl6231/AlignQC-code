"""Shared helpers for serial-section 3D reconstruction experiments (steps 14 and 16)."""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
MIN_BINS = 1500


def sections(dataset, min_bins=MIN_BINS):
    """Contiguous run of sections with >= MIN_BINS bins, sorted along the cutting axis."""
    allen = dataset == "AllenMERFISH"
    f = ROOT / "results" / ("06_allen_data" if allen else f"15_{dataset}") / "sections.csv"
    allsec = pd.read_csv(f).sort_values("z_um").reset_index(drop=True)
    big = np.flatnonzero(allsec["n_bins"].to_numpy() >= min_bins)
    if not len(big):
        raise ValueError(f"no sections meet the {min_bins}-bin minimum")
    stop = next((k for k in range(big[0], len(allsec)) if allsec["n_bins"][k] < min_bins), len(allsec))
    return allsec.iloc[big[0]:stop].reset_index(drop=True)


def load(dataset, sec, i):
    """Load slide coordinates and a dataset-specific reference (not necessarily ground truth).

    Non-Allen series receive deterministic random proper poses before alignment.
    """
    a = ad.read_h5ad(ROOT / "data" / dataset / "bins100" / f"{sec.section[i]}.h5ad")
    if dataset != "AllenMERFISH":
        rng = np.random.default_rng(i)
        t = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        x = a.obsm["spatial"]
        a.obsm["spatial"] = apply((R, x.mean(0) + rng.uniform(-2000, 2000, 2)), x - x.mean(0))
    keep = ~np.asarray(a.var_names.str.contains("blank", case=False))
    if "gene_symbol" in a.var:
        keep &= ~a.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
    return a[:, keep].copy()


def coarse(a, prefix):
    nat = a.obsm["spatial"]
    k = pd.Series(list(zip(np.floor(nat[:, 0] / 200).astype(int), np.floor(nat[:, 1] / 200).astype(int))))
    codes, uniq = pd.factorize(k)
    P = sparse.csr_matrix((np.ones(a.n_obs), (codes, np.arange(a.n_obs))), shape=(len(uniq), a.n_obs))
    n = np.asarray(P.sum(1)).ravel()
    c = ad.AnnData(X=sparse.csr_matrix(P @ a.X), var=a.var[[]].copy())
    c.obsm["spatial"] = np.asarray(P @ nat) / n[:, None]
    c.obs_names = [f"{prefix}{i}" for i in range(c.n_obs)]
    return c


def fit_rigid(src, dst, allow_reflection):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd(np.einsum("ni,nj->ij", src - cs, dst - cd))
    D = np.eye(2)
    if not allow_reflection:
        D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def apply(T, x):
    return np.einsum("...i,ji->...j", x, T[0]) + T[1]


def compose(outer, inner):
    """outer o inner."""
    return outer[0] @ inner[0], inner[1] @ outer[0].T + outer[1]


def inverse(T):
    R, t = T
    return R.T, -t @ R


def handed(src, dst):
    U, _, Vt = np.linalg.svd(np.einsum("ni,nj->ij", src - src.mean(0), dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


def kabsch_from_pi(xa, xb, pi, allow_reflection=False):
    wa, wb = pi.sum(1), pi.sum(0)
    ca, cb = np.einsum("n,ni->i", wa, xa) / wa.sum(), np.einsum("n,ni->i", wb, xb) / wb.sum()
    # Direct contraction avoids the reproduced Accelerate matmul status warning.
    cross = np.einsum("bi,ab,aj->ij", xb - cb, pi, xa - ca)
    U, _, Vt = np.linalg.svd(cross)
    d = 1.0 if allow_reflection else np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return R, ca - cb @ R.T


def run_paste(A, B):
    import paste as pst

    pi = pst.pairwise_align(A, B, alpha=0.1, dissimilarity="kl", verbose=False)
    new = pst.stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


def run_fgw(A, B, allow_reflection=False):
    import ot
    from paste.helper import kl_divergence_backend

    XA, XB = A.X.toarray().astype(np.float64), B.X.toarray().astype(np.float64)
    M = kl_divergence_backend(XA + 0.01, XB + 0.01)
    xa, xb = A.obsm["spatial"], B.obsm["spatial"]
    p, q = np.full(A.n_obs, 1 / A.n_obs), np.full(B.n_obs, 1 / B.n_obs)
    pi = ot.gromov.fused_gromov_wasserstein(M, ot.dist(xa, xa, metric="euclidean"), ot.dist(xb, xb, metric="euclidean"),
                                            p, q, loss_fun="square_loss", alpha=0.1, max_iter=1000,
                                            numItermaxEmd=10_000_000)
    R, t = kabsch_from_pi(xa, xb, pi, allow_reflection=allow_reflection)
    return xa, apply((R, t), xb)


def run_paste2(A, B):
    from paste2 import PASTE2, projection

    pi = PASTE2.partial_pairwise_align(A, B, s=0.8, alpha=0.1, dissimilarity="kl", verbose=False)
    new = projection.partial_stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


ALIGNERS = {"paste_1.4.0": run_paste, "fgw_correct": run_fgw, "paste2": run_paste2}
LABEL = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE objective (correct solver)", "paste2": "PASTE2"}


def align_rigid(name, A, B):
    """Run on 200-coordinate-unit bins and return B-to-A rigid map; propagate failures."""
    Ac, Bc = coarse(A, "a"), coarse(B, "b")
    a_out, b_out = ALIGNERS[name](Ac.copy(), Bc.copy())
    for x, n in ((a_out, Ac.n_obs), (b_out, Bc.n_obs)):
        if np.shape(x) != (n, 2) or not np.isfinite(x).all():
            raise ValueError(f"{name}: invalid aligned coordinates")
    Ra = fit_rigid(a_out, Ac.obsm["spatial"], allow_reflection=True)
    Rb = fit_rigid(Bc.obsm["spatial"], b_out, allow_reflection=True)
    return compose(Ra, Rb)
