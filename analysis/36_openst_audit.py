"""Step 36: audit a second published 3D reconstruction - Open-ST metastatic lymph node (Schott et al. 2024,
Cell; GEO GSE251926; 19 serial sections, ~1.1 million segmented cells, human).

The file holds every cell's slide coordinates (obsm['spatial']) and the published 3D reconstruction
(obsm['spatial_3d_aligned'] = x, y, z). Cells are aggregated into 100 um bins on each section's own slide
(counts summed; a bin's published position = mean of its cells' published positions; bins with >= 3 cells).
For every pair of consecutive sections AlignQC (v0.5 audit, with the mounting prior) scores the published
placement of B on A, label-free. Quasi-truth, used only for evaluation: agreement of the majority cell-type
annotation between each B bin and its nearest A bin ('unknown' excluded), published vs corrected, and a
control of 200 random pose changes of the same size for every gross correction.
Outputs: results/36_openst/{bins/, sections.csv, pairs.csv, control.csv, summary.txt}
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from poisest import __version__ as VERSION, audit, place_pose, shared_embedding, spot_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "data" / "OpenST" / "lymph_node_3d.h5ad"
OUT = ROOT / "results" / "36_openst"
BINS = OUT / "bins"
BINS.mkdir(parents=True, exist_ok=True)
BIN_UM, N_GENES = 100.0, 2000


def build_bins():
    a = ad.read_h5ad(F)
    X = a.layers["raw"] if "raw" in a.layers else a.X
    X = sparse.csr_matrix(X)
    sec = a.obs["n_section"].to_numpy()
    nat = np.asarray(a.obsm["spatial"], float)
    al = np.asarray(a.obsm["spatial_3d_aligned"], float)
    lab = a.obs["annotation"].astype(str).to_numpy()
    rows, per = [], {}
    for s in np.unique(sec):
        i = np.flatnonzero(sec == s)
        nn = np.median(cKDTree(nat[i]).query(nat[i], k=2)[0][:, 1])
        # published frame vs slide frame: similarity fit (scale) and residual
        T = c3.fit_rigid(nat[i], al[i, :2], allow_reflection=True)
        A0 = nat[i] - nat[i].mean(0)
        scale = np.sqrt(((al[i, :2] - al[i, :2].mean(0)) ** 2).sum() / (A0 ** 2).sum())
        rows.append({"section": int(s), "z": float(np.median(al[i, 2])), "n_cells": len(i), "cell_nn_native": nn,
                     "pub_scale": scale, "pub_reflected": bool(np.linalg.det(T[0]) < 0)})
        per[s] = i
    S = pd.DataFrame(rows).sort_values("z").reset_index(drop=True)
    built = []
    for s, i in per.items():
        key = pd.Series(list(zip(np.floor(nat[i, 0] / BIN_UM).astype(int), np.floor(nat[i, 1] / BIN_UM).astype(int))))
        codes, uniq = pd.factorize(key)
        P = sparse.csr_matrix((np.ones(len(i)), (codes, np.arange(len(i)))), shape=(len(uniq), len(i)))
        n = np.asarray(P.sum(1)).ravel()
        keep = n >= 3
        lab_b = pd.DataFrame({"b": codes, "l": lab[i]})
        lab_b = lab_b[lab_b.l != "unknown"].groupby("b").l.agg(lambda v: v.value_counts().index[0])
        built.append((s, (P @ X[i])[keep], (P @ nat[i])[keep] / n[keep, None], (P @ al[i, :2])[keep] / n[keep, None],
                      np.array([lab_b.get(k, "unknown") for k in np.flatnonzero(keep)]), n[keep]))
    # genes: detected in >= 5% of bins, top N_GENES by variance of log-normalised expression
    allX = sparse.vstack([b[1] for b in built]).tocsr()
    det = np.asarray((allX > 0).mean(0)).ravel()
    lib = np.asarray(allX.sum(1)).ravel()
    Ln = sparse.diags(1e4 / np.maximum(lib, 1)) @ allX
    Ln.data = np.log1p(Ln.data)
    mu = np.asarray(Ln.mean(0)).ravel()
    var = np.asarray(Ln.multiply(Ln).mean(0)).ravel() - mu ** 2
    var[det < 0.05] = -1
    g = np.argsort(-var)[:N_GENES]
    for s, Xb, nb, pb, lb, nc in built:
        b = ad.AnnData(X=sparse.csr_matrix(Xb[:, g]).astype(np.float32), var=pd.DataFrame(index=np.asarray(a.var_names)[g]))
        b.obs["label"], b.obs["n_cells"] = lb, nc
        b.obsm["spatial"], b.obsm["published"] = nb, pb
        b.write_h5ad(BINS / f"section_{int(s):02d}.h5ad")
    S["n_bins"] = [ad.read_h5ad(BINS / f"section_{int(s):02d}.h5ad").n_obs for s in S.section]
    S.to_csv(OUT / "sections.csv", index=False)
    print(S.round(3).to_string(index=False), flush=True)


def agree(xa, la, xb, lb):
    m = lb != "unknown"
    ok_a = la != "unknown"
    _, j = cKDTree(xa[ok_a]).query(xb[m])
    return float(np.mean(la[ok_a][j] == lb[m]))


if __name__ == "__main__":
    if not (OUT / "sections.csv").exists():
        build_bins()
    S = pd.read_csv(OUT / "sections.csv")
    k = 1.0 / S.pub_scale.median()  # published units -> um
    rows, ctrl = [], []
    rng = np.random.default_rng(0)
    for sa, sb in zip(S.section[:-1], S.section[1:]):
        A = ad.read_h5ad(BINS / f"section_{sa:02d}.h5ad")
        B = ad.read_h5ad(BINS / f"section_{sb:02d}.h5ad")
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        xa, xb = A.obsm["published"] * k, B.obsm["published"] * k
        la, lb = A.obs["label"].to_numpy(), B.obs["label"].to_numpy()
        za, zb = shared_embedding(A, B, na, nb)
        r = spot_confidence(za, zb, xa, xb, nb)
        p = audit(za, zb, xa, xb, nb)
        row = {"A": sa, "B": sb, "n_A": A.n_obs, "n_B": B.n_obs,
               "pair_score": (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2,
               "current_score": p["current_score"], "verdict": p["verdict"], "change": p["change"],
               "chirality": p["chirality"], "chirality_gap": p["chirality_gap"], "self_symmetry": p["self_symmetry"],
               "improvement": p["improvement"], "mounting_prior": p["mounting_prior_applied"],
               "reflected_input": p["reflected_input"], "best_pose": str(tuple(round(float(v), 1) for v in p["best_pose"][1:])),
               "pose_mirror": bool(p["best_pose"][0]),
               "agree_published": agree(xa, la, xb, lb), "agree_corrected": agree(xa, la, p["best_pose_xb"], lb)}
        rows.append(row)
        print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
        if p["change"] in ("gross", "gross_uncertain"):
            mirror, deg, dx, dy = p["best_pose"]
            shift = np.hypot(dx, dy)
            null = []
            for _ in range(200):
                t = rng.uniform(0, 2 * np.pi)
                null.append(agree(xa, la, place_pose(xb, (mirror, deg * rng.choice([-1, 1]), shift * np.cos(t),
                                                          shift * np.sin(t))), lb))
            null = np.array(null)
            ctrl.append({"A": sa, "B": sb, "change": p["change"], "published": row["agree_published"],
                         "alignqc": row["agree_corrected"], "random_mean": null.mean(),
                         "random_p": float(np.mean(null >= row["agree_corrected"]))})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "pairs.csv", index=False)
    Cc = pd.DataFrame(ctrl)
    Cc.to_csv(OUT / "control.csv", index=False)
    pd.set_option("display.width", 250)
    L = [f"AlignQC {VERSION} audit of the published Open-ST lymph-node 3D reconstruction: {len(S)} sections, "
         f"{len(R)} consecutive pairs; published units -> um factor {k:.3f}",
         f"pair score median {R.pair_score.median():.3f} (min {R.pair_score.min():.3f}); verdicts {R.verdict.value_counts().to_dict()}; "
         f"changes {R.change.value_counts().to_dict()}; chirality {R.chirality.value_counts().to_dict()}",
         f"cell-type agreement with the neighbouring section, published: median {R.agree_published.median():.3f}",
         "\n" + R.drop(columns=["n_A", "n_B"]).round(3).to_string(index=False)]
    if len(Cc):
        L.append("\ncontrol (gross / gross_uncertain proposals vs 200 random same-size moves):\n" + Cc.round(3).to_string(index=False))
    text = "\n".join(L)
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print("STEP 36 DONE", flush=True)
