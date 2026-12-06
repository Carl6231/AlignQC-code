"""Step 21c: do AlignQC's corrections change what the published Flysta3D atlas shows?

For every embryo with a gross correction in step 17 (v0.4), the corrections are applied to the published
3D reconstruction (align_spatial), in z order, label-free:
  - pose_audit of B on A (current positions) gives B's corrected pose;
  - model choice without labels: if the next section C still fits the corrected B at least as well as the
    published B (AlignQC pose score, tolerance 0.02), only B was misplaced and only B moves;
    otherwise the published stack has a break and B moves together with all later sections.
Biological read-outs, published vs corrected (tissue labels and genes are used only here):
  1. organ continuity: in-plane jump of each tissue's centroid between consecutive sections at the
     corrected sections (median over tissues with >= 50 cells in both sections)
  2. tissue agreement between consecutive sections (nearest cell)
  3. gene continuity: per gene, correlation of smoothed expression between each cell and its nearest
     cell in the adjacent section, over the affected section pairs (genes in >= 5% of cells)
Outputs: results/21c_flysta_bio/{embryos.csv, pairs.csv, genes_<embryo>.csv, summary.txt, fig_<embryo>.png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import pose_audit, shared_embedding  # noqa: E402
from alignqc.core import _pose_scorer  # noqa: E402
import common3d as c3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Flysta3D" / "raw"
OUT = ROOT / "results" / "21c_flysta_bio"
OUT.mkdir(parents=True, exist_ok=True)
pairs17 = pd.read_csv(ROOT / "results" / "17_flysta3d_v0.4" / "pairs.csv")
gross = pairs17[pairs17.change == "gross"]


def agree(xa, la, xb, lb):
    _, j = cKDTree(xa).query(xb)
    return float(np.mean(la[j] == lb))


def centroid_jump(xa, la, xb, lb, scale):
    d = []
    for t in np.intersect1d(la, lb):
        ma, mb = la == t, lb == t
        if ma.sum() >= 50 and mb.sum() >= 50:
            d.append(np.linalg.norm(xa[ma].mean(0) - xb[mb].mean(0)) / scale)
    return float(np.median(d)) if d else np.nan


emb_rows, pair_rows = [], []
for emb, gg in gross.groupby("embryo"):
    a = ad.read_h5ad(RAW / f"{emb}_final_modified.h5ad")
    a.X = a.layers["counts_X"]
    al = np.asarray(a.obsm["align_spatial"], float)
    raw = np.asarray(a.obsm["raw_spatial"], float)
    z = al[:, 2]
    zs = np.unique(z)
    nn = np.median([np.median(cKDTree(raw[z == v]).query(raw[z == v], k=2)[0][:, 1]) for v in zs
                    if (z == v).sum() > 10])
    s = 100.0 / nn
    lab = a.obs["Annotation_2_tissue"].astype(str).to_numpy()
    pub = al[:, :2] * s
    cor = pub.copy()
    idx = {v: np.flatnonzero(z == v) for v in zs}

    def sub(i):
        B = ad.AnnData(X=a.X[i].copy(), var=a.var[[]].copy())
        B.obs_names = a.obs_names[i]
        return B

    affected = set()
    for r in gg.sort_values("z_B").itertuples():
        ia, ib = idx[r.z_A], idx[r.z_B]
        emA, emB = shared_embedding(sub(ia), sub(ib), raw[ia] * s, raw[ib] * s)
        p = pose_audit(emA, emB, cor[ia], cor[ib])
        model = "none"
        if p["change"] == "gross":
            newB = p["best_pose_xb"]
            T = c3.fit_rigid(cor[ib], newB, allow_reflection=True)
            later = zs[zs > r.z_B]
            model = "section"
            if len(later):
                ic = idx[later[0]]
                eB, eC = shared_embedding(sub(ib), sub(ic), raw[ib] * s, raw[ic] * s)
                sc_ = _pose_scorer(eB, eC, cor[ib], 100.0, 250.0, 300, np.random.default_rng(0))
                sc_new = _pose_scorer(eB, eC, newB, 100.0, 250.0, 300, np.random.default_rng(0))
                old_fit, new_fit = sc_(cor[ic]), sc_new(cor[ic])
                if new_fit < old_fit - 0.02:
                    model = "break"
                affected.add((r.z_B, later[0]))
            else:
                old_fit = new_fit = np.nan
            if model == "section":
                cor[ib] = newB
            else:
                for v in zs[zs >= r.z_B]:
                    cor[idx[v]] = c3.apply(T, cor[idx[v]])
            affected.add((r.z_A, r.z_B))
        pair_rows.append({"embryo": emb, "z_A": r.z_A, "z_B": r.z_B, "change": p["change"], "model": model,
                          "next_fit_published": old_fit if model != "none" else np.nan,
                          "next_fit_corrected": new_fit if model != "none" else np.nan})
        print(pair_rows[-1], flush=True)

    # ---- read-outs
    def pairs_metrics(P, which):
        ag, cj = [], []
        for za_, zb_ in which:
            ia, ib = idx[za_], idx[zb_]
            ag.append(agree(P[ia], lab[ia], P[ib], lab[ib]))
            cj.append(centroid_jump(P[ia], lab[ia], P[ib], lab[ib], s))
        return np.mean(ag), np.nanmedian(cj)

    allpairs = list(zip(zs[:-1], zs[1:]))
    aff = sorted(affected)
    ag_aff0, cj_aff0 = pairs_metrics(pub, aff)
    ag_aff1, cj_aff1 = pairs_metrics(cor, aff)
    ag_all0, cj_all0 = pairs_metrics(pub, allpairs)
    ag_all1, cj_all1 = pairs_metrics(cor, allpairs)

    X = a.copy()
    sc.pp.normalize_total(X, target_sum=1e4)
    sc.pp.log1p(X)
    E = X.X.toarray() if sparse.issparse(X.X) else np.asarray(X.X)
    keep = (E > 0).mean(0) >= 0.05
    E = E[:, keep]
    genes = X.var_names[keep]
    Es = np.empty_like(E)
    for v in zs:  # in-plane smoothing (slide coordinates, 150 units)
        i = idx[v]
        pr = cKDTree(raw[i] * s).query_pairs(150.0, output_type="ndarray")
        W = sparse.coo_matrix((np.ones(2 * len(pr)), (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])),
                              shape=(len(i), len(i))).tocsr() + sparse.eye(len(i))
        Es[i] = (W @ E[i]) / np.asarray(W.sum(1))

    def gene_cont(P):
        xs, ys = [], []
        for za_, zb_ in aff:
            ia, ib = idx[za_], idx[zb_]
            _, j = cKDTree(P[ia]).query(P[ib])
            xs.append(Es[ib])
            ys.append(Es[ia][j])
        x, y = np.vstack(xs), np.vstack(ys)
        x, y = x - x.mean(0), y - y.mean(0)
        return (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0) + 1e-12)

    r0, r1 = gene_cont(pub), gene_cont(cor)
    gtab = pd.DataFrame({"gene": genes, "r_published": r0, "r_corrected": r1, "delta": r1 - r0}).sort_values("delta", ascending=False)
    gtab.to_csv(OUT / f"genes_{emb}.csv", index=False)
    emb_rows.append({"embryo": emb, "n_sections": len(zs), "n_corrections": int((gg.shape[0])),
                     "affected_pairs": len(aff),
                     "tissue_agree_affected_pub": ag_aff0, "tissue_agree_affected_cor": ag_aff1,
                     "centroid_jump_affected_pub": cj_aff0, "centroid_jump_affected_cor": cj_aff1,
                     "centroid_jump_typical_pub": cj_all0, "tissue_agree_all_pub": ag_all0, "tissue_agree_all_cor": ag_all1,
                     "n_genes": len(genes), "genes_improved": int((r1 > r0).sum()),
                     "median_gene_r_pub": float(np.median(r0)), "median_gene_r_cor": float(np.median(r1)),
                     "top_gained_genes": ", ".join(gtab.gene.head(8))})
    print(emb_rows[-1], flush=True)

    # ---- figure: side view (x vs z) of the three largest tissues, published vs corrected
    tis = pd.Series(lab).value_counts().index[:4]
    fig, axes = plt.subplots(2, len(tis), figsize=(3.2 * len(tis), 5.2), sharex=True, sharey=True)
    for c, t in enumerate(tis):
        m = lab == t
        for rr, (P, nm) in enumerate(((pub, "published"), (cor, "AlignQC-corrected"))):
            ax = axes[rr, c]
            ax.scatter(P[:, 0] / s, z, s=0.3, c="lightgrey", linewidths=0)
            ax.scatter(P[m, 0] / s, z[m], s=0.6, c="tab:red", linewidths=0)
            for za_, zb_ in aff:
                ax.axhline(zb_, color="tab:blue", lw=0.4, ls=":")
            ax.set_title(f"{t}\n{nm}", fontsize=8)
            ax.tick_params(labelsize=6)
    axes[0, 0].set_ylabel("section z", fontsize=7)
    axes[1, 0].set_ylabel("section z", fontsize=7)
    fig.suptitle(emb, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_{emb}.png", dpi=150)
    plt.close(fig)

E_ = pd.DataFrame(emb_rows)
P_ = pd.DataFrame(pair_rows)
E_.to_csv(OUT / "embryos.csv", index=False)
P_.to_csv(OUT / "pairs.csv", index=False)
pd.set_option("display.width", 250)
text = ("Step 21c: biological read-outs of AlignQC's corrections to the published Flysta3D reconstructions\n"
        + P_.round(3).to_string(index=False) + "\n\n" + E_.drop(columns="top_gained_genes").round(3).to_string(index=False)
        + "\n\ngenes gaining most cross-section continuity:\n"
        + "\n".join(f"{r.embryo}: {r.top_gained_genes}" for r in E_.itertuples())
        + f"\n\noverall: centroid jump at affected pairs {E_.centroid_jump_affected_pub.median():.1f} -> "
          f"{E_.centroid_jump_affected_cor.median():.1f} (typical pair {E_.centroid_jump_typical_pub.median():.1f}); "
          f"genes improved {E_.genes_improved.sum()}/{E_.n_genes.sum()}")
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
print("STEP 21C DONE", flush=True)
