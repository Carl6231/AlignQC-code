"""Step 07: real aligners on Allen MERFISH section pairs, scored against the CCF-registered truth.

Pairs: consecutive coronal sections (200 um apart) where both have >= 1500 bins; every 4th pair.
Inputs to every aligner: slice A at its true (reconstructed) position, slice B at its native slide
position. Alignment runs on 200 um bins (2x2 merged 100 um bins) for speed; the fitted rigid
transform is then applied to B's 100 um bins and compared with B's true position.

Aligners: PASTE 1.4.0 as installed (pairwise_align + stack_slices_pairwise), the PASTE objective
solved with POT's FGW (alpha 0.1, KL, proper rotation), PASTE2 (s=0.8, alpha 0.1, KL).
Also reported: the best possible rigid fit of B's native bins to its true positions
(residual = non-rigid part of the atlas registration; no rigid aligner can do better).

Outputs: results/07_allen_align/pairs.csv, aligned/<aligner>/<A>__<B>.npz (xa, xb, error_um)
"""
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import ot
import pandas as pd
import paste as pst
from paste.helper import kl_divergence_backend
from paste2 import PASTE2, projection
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
OUT = ROOT / "results" / "07_allen_align"
MIN_BINS, EVERY = 1500, 4

sections = pd.read_csv(ROOT / "results" / "06_allen_data" / "sections.csv").sort_values("z_um").reset_index(drop=True)
cand = [(sections.loc[i, "section"], sections.loc[i + 1, "section"]) for i in range(len(sections) - 1)
        if sections.loc[i, "n_bins"] >= MIN_BINS and sections.loc[i + 1, "n_bins"] >= MIN_BINS
        and abs(sections.loc[i + 1, "z_um"] - sections.loc[i, "z_um"] - 200) < 1]
PAIRS = cand[::EVERY]
print(f"{len(cand)} consecutive pairs qualify; using {len(PAIRS)}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(PAIRS, columns=["A", "B"]).to_csv(OUT / "pair_list.csv", index=False)


def coarse(a, key):
    """Merge 100 um bins into 200 um bins on native coordinates."""
    nat = a.obsm["spatial"]
    k = pd.Series(list(zip(np.floor(nat[:, 0] / 200).astype(int), np.floor(nat[:, 1] / 200).astype(int))))
    codes, uniq = pd.factorize(k)
    P = sparse.csr_matrix((np.ones(a.n_obs), (codes, np.arange(a.n_obs))), shape=(len(uniq), a.n_obs))
    n = np.asarray(P.sum(1)).ravel()
    c = ad.AnnData(X=sparse.csr_matrix(P @ a.X), var=a.var[[]].copy())
    c.obsm["spatial"] = np.asarray(P @ a.obsm[key]) / n[:, None]
    return c


def fit_rigid(src, dst, allow_reflection):
    """Least-squares x -> x @ R.T + t mapping src onto dst (paired points)."""
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.eye(2)
    if not allow_reflection:
        D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def kabsch_from_pi(xa, xb, pi):
    wa, wb = pi.sum(1), pi.sum(0)
    ca, cb = wa @ xa / wa.sum(), wb @ xb / wb.sum()
    U, _, Vt = np.linalg.svd((xb - cb).T @ pi.T @ (xa - ca))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    return R, ca - cb @ R.T


def run_paste(A, B):
    pi = pst.pairwise_align(A, B, alpha=0.1, dissimilarity="kl", verbose=False)
    new = pst.stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


def run_fgw(A, B):
    XA, XB = A.X.toarray().astype(np.float64), B.X.toarray().astype(np.float64)
    M = kl_divergence_backend(XA + 0.01, XB + 0.01)
    xa, xb = A.obsm["spatial"], B.obsm["spatial"]
    p, q = np.full(A.n_obs, 1 / A.n_obs), np.full(B.n_obs, 1 / B.n_obs)
    pi = ot.gromov.fused_gromov_wasserstein(M, ot.dist(xa, xa, metric="euclidean"), ot.dist(xb, xb, metric="euclidean"),
                                            p, q, loss_fun="square_loss", alpha=0.1, max_iter=1000,
                                            numItermaxEmd=10_000_000)
    R, t = kabsch_from_pi(xa, xb, pi)
    return xa, xb @ R.T + t


def run_paste2(A, B):
    pi = PASTE2.partial_pairwise_align(A, B, s=0.8, alpha=0.1, dissimilarity="kl", verbose=False)
    new = projection.partial_stack_slices_pairwise([A, B], [pi])
    return new[0].obsm["spatial"], new[1].obsm["spatial"]


ALIGNERS = {"paste_1.4.0": run_paste, "fgw_correct": run_fgw, "paste2": run_paste2}
rows = []
for a_id, b_id in PAIRS:
    A = ad.read_h5ad(BINS / f"{a_id}.h5ad")
    B = ad.read_h5ad(BINS / f"{b_id}.h5ad")
    xa_ref, xb_ref, xb_nat = A.obsm["spatial_ref"], B.obsm["spatial_ref"], B.obsm["spatial"]
    Ac, Bc = coarse(A, "spatial_ref"), coarse(B, "spatial")
    Ac.obs_names = [f"a{i}" for i in range(Ac.n_obs)]
    Bc.obs_names = [f"b{i}" for i in range(Bc.n_obs)]
    R0, t0 = fit_rigid(xb_nat, xb_ref, allow_reflection=False)  # best rigid pose given the truth
    floor = np.linalg.norm(xb_nat @ R0.T + t0 - xb_ref, axis=1)
    rows.append({"A": a_id, "B": b_id, "aligner": "best_rigid", "n_A": A.n_obs, "n_B": B.n_obs, "runtime_s": 0,
                 "median_error_um": np.median(floor), "frac_error_gt100": np.mean(floor > 100),
                 "frac_error_gt200": np.mean(floor > 200)})
    for name, fn in ALIGNERS.items():
        f = OUT / "aligned" / name / f"{a_id}__{b_id}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            z = np.load(f)
            err, runtime = z["error_um"], float(z["runtime_s"])
        else:
            t1 = time.time()
            try:
                a_out, b_out = fn(Ac.copy(), Bc.copy())
            except Exception as e:  # report and continue with the other aligners
                print(f"{a_id}-{b_id} {name} FAILED: {e}", flush=True)
                continue
            runtime = time.time() - t1
            Ra, ta = fit_rigid(a_out, Ac.obsm["spatial"], allow_reflection=True)  # undo aligner's re-centring of A
            Rb, tb = fit_rigid(Bc.obsm["spatial"], b_out, allow_reflection=True)  # B native -> aligner frame
            xb_est = (xb_nat @ Rb.T + tb) @ Ra.T + ta
            err = np.linalg.norm(xb_est - xb_ref, axis=1)
            np.savez_compressed(f, xa=xa_ref, xb=xb_est, xb_ref=xb_ref, error_um=err, runtime_s=runtime,
                                obs_a=np.array(A.obs_names), obs_b=np.array(B.obs_names),
                                reflected=bool(np.linalg.det(Rb) < 0))
        rows.append({"A": a_id, "B": b_id, "aligner": name, "n_A": A.n_obs, "n_B": B.n_obs,
                     "runtime_s": round(runtime, 1), "median_error_um": np.median(err),
                     "frac_error_gt100": np.mean(err > 100), "frac_error_gt200": np.mean(err > 200)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(OUT / "pairs.csv", index=False)

df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.groupby("aligner")[["median_error_um", "frac_error_gt100", "frac_error_gt200", "runtime_s"]]
      .describe().round(2).T.to_string(), flush=True)
print("STEP 07 DONE", flush=True)
