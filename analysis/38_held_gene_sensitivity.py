"""Fixed-rule gene-split sensitivity on the previously examined Vizgen pair.

Three predetermined random partitions (seeds 0, 1, 2), both directions, six
retained inputs. Fit embeddings and select expression-only poses on one half of
the genes, then measure expression support on the disjoint half. Assess the same
13 existing manual landmarks only after all decisions have been written. This
is follow-up sensitivity on one known pair, not a new external cohort. No rule
or threshold is selected from these outcomes; the mounting prior is disabled.
"""
from pathlib import Path
import sys
import time
import anndata as ad
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from poisest import __version__, audit, place_pose, shared_embedding
from poisest.core import _pose_scorer, _profiles, _sim, _unit

OUT = ROOT/"results/38_held_gene_sensitivity"
SOURCE = ROOT/"results/30_vizgen_external_v0.6_fixed"
CASES = ["fgw_so2", "fgw_o2", "published_stalign_identity", "published_stalign_rotation180",
         "published_stalign_mirror", "published_stalign_translation800"]


def rigid(x, y):
    U, _, Vt = np.linalg.svd(np.einsum("ni,nj->ij", x-x.mean(0), y-y.mean(0)))
    R = Vt.T@U.T
    return R, y.mean(0)-x.mean(0)@R.T


def apply(x, R, t):
    return np.einsum("ni,ji->nj", x, R)+t


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError(f"Refusing to overwrite completed or partial sensitivity results: {OUT}")
    A, B = [ad.read_h5ad(ROOT/f"data/STalign_Vizgen/bins100/{s}.h5ad") for s in ("S2R2", "S2R3")]
    assert A.var_names.equals(B.var_names) and A.n_vars == 483
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    inputs = {}
    for case in CASES:
        with np.load(SOURCE/f"placements/{case}.npz") as z:
            assert np.array_equal(z["native_a"], na) and np.array_equal(z["native_b"], nb)
            inputs[case] = z["aligned_before"].copy()
    OUT.mkdir(parents=True)
    rows, stored = [], {}
    for seed in (0, 1, 2):
        order = np.random.default_rng(seed).permutation(A.n_vars)
        halves = [order[::2], order[1::2]]
        assert not set(halves[0]) & set(halves[1]) and sum(map(len, halves)) == 483
        embeddings = [shared_embedding(A[:, g], B[:, g], na, nb) for g in halves]
        for half in (0, 1):
            za, zb = embeddings[half]
            va, vb = embeddings[1-half]
            val_score = _pose_scorer(va, vb, na, 100., 250., 300, np.random.default_rng(0))
            tree, ub = cKDTree(na), _unit(vb)
            for case, xb in inputs.items():
                start = time.monotonic()
                p = audit(za, zb, na, xb, nb, native_a=na, mounting_prior=False, self_symmetry=False)
                after = p["best_pose_xb"] if p["automatic_correction"] else xb
                R, t = rigid(xb, after)
                assert np.allclose(apply(xb, R, t), after, atol=1e-7)
                key = (seed, half, case);stored[key] = (R, t)
                def cosine(x):
                    return float(np.nan_to_num(_sim(ub, _profiles(va, tree, x, 100., 250.)), nan=0.).mean())
                rows.append(dict(split_seed=seed, training_half=half, case=case, version=__version__,
                    n_training_genes=len(halves[half]), n_held_genes=len(halves[1-half]),
                    automatic=p["automatic_correction"], change=p["change"], assessable=p["assessable"],
                    reason=p["reason"], chirality=p["chirality"], training_score_before=p["current_score"],
                    training_score_after=p["selected_score"] if p["automatic_correction"] else p["current_score"],
                    held_percentile_before=val_score(xb), held_percentile_after=val_score(after),
                    held_cosine_before=cosine(xb), held_cosine_after=cosine(after), runtime_s=time.monotonic()-start,
                    R00=R[0,0], R01=R[0,1], R10=R[1,0], R11=R[1,1], tx=t[0], ty=t[1]))
                pd.DataFrame(rows).to_csv(OUT/"decisions.csv", index=False)
                print(f"split {seed}/{half} {case}: {p['change']}, automatic={p['automatic_correction']}", flush=True)
    assert len(rows)==36
    raw = ROOT/"data/STalign_Vizgen/raw"
    pa, pb = [np.asarray(np.load(raw/f"Merfish_S2_R{r}_points.npy", allow_pickle=True).item()["all"], float) for r in (2,3)]
    assert pa.shape == pb.shape == (13,2)
    cells = pd.read_csv(raw/"STalign_S2R3_to_S2R2.csv.gz", usecols=["center_x", "center_y", "STalign_x", "STalign_y"])
    published_points = LinearNDInterpolator(cells[["center_x","center_y"]], cells[["STalign_x","STalign_y"]])(pb)
    points, summaries = [], []
    original = pd.read_csv(SOURCE/"summary.csv").set_index("case")
    for row in rows:
        case = row["case"]
        if case.startswith("fgw_"):
            R0,t0 = rigid(nb, inputs[case]);before = apply(pb,R0,t0)
        else:
            R0,t0 = rigid(inputs["published_stalign_identity"], inputs[case]);before = apply(published_points,R0,t0)
        R,t=stored[(row["split_seed"],row["training_half"],case)]
        after=apply(before,R,t)
        e0=np.linalg.norm(before-pa,axis=1);e1=np.linalg.norm(after-pa,axis=1)
        assert np.isclose(np.median(e0),original.loc[case,"median_tre_before_um"],atol=1e-5)
        summaries.append({**row,"median_tre_before_um":float(np.median(e0)),"median_tre_after_um":float(np.median(e1))})
        for k in range(13):
            points.append(dict(split_seed=row["split_seed"],training_half=row["training_half"],case=case,point=k,
                               tre_before_um=e0[k],tre_after_um=e1[k]))
    pd.DataFrame(summaries).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(points).to_csv(OUT/"landmark_errors.csv",index=False)
    print(pd.DataFrame(summaries).groupby('case').agg(moves=('automatic','sum'),minimum_tre=('median_tre_after_um','min'),
          maximum_tre=('median_tre_after_um','max')).to_string(),flush=True)


if __name__ == "__main__":
    x=np.array([[0.,0.],[1.,0.],[0.,1.]])
    y=place_pose(x,(True,31.,150.,-70.));R,t=rigid(x,y)
    assert np.allclose(apply(x,R,t),y)
    main()
