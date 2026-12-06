"""Recompute the nine previously selected Flysta3D embryos with fixed v0.6 rules.

The original twelve candidates define the same evaluation neighbourhoods in both
branches, including withheld moves. This selected-case follow-up is not an atlas-
wide failure-rate estimate. A fixed half-gene split is a sensitivity analysis,
not a new cohort: the earlier selection had used all genes. No labels guide moves.
"""
import argparse
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common3d as c3
from alignqc import __version__, pose_audit, shared_embedding
from alignqc.core import _pose_scorer


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x-x.mean(0), y-y.mean(0)
    return (x*y).sum(0)/np.sqrt(np.square(x).sum(0)*np.square(y).sum(0)+1e-12)


def tissue_metrics(positions, labels, indices, pairs, scale):
    rows = []
    for za, zb in pairs:
        ia, ib = indices[za], indices[zb]
        _, j = cKDTree(positions[ia]).query(positions[ib])
        jumps = []
        for tissue in np.intersect1d(labels[ia], labels[ib]):
            ma, mb = labels[ia] == tissue, labels[ib] == tissue
            if ma.sum() >= 50 and mb.sum() >= 50:
                jumps.append(np.linalg.norm(positions[ia][ma].mean(0)-positions[ib][mb].mean(0))/scale)
        rows.append(dict(z_A=za,z_B=zb,tissue_agreement=float(np.mean(labels[ia][j]==labels[ib])),
                         centroid_jump=float(np.median(jumps)) if jumps else np.nan))
    return pd.DataFrame(rows)


def run_embryo(embryo, selected, root, out):
    from get_validation_data import download_url

    path = root / "data/Flysta3D/raw" / f"{embryo}_final_modified.h5ad"
    download_url("https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000398/"+path.name, path, workers=2)
    with h5py.File(path) as file:
        shape = file["layers/counts_X"].attrs.get("shape")
        print(embryo,"counts shape",shape,"file bytes",path.stat().st_size,flush=True)
        if shape is None or int(np.prod(shape))*8 > 4*2**30:
            raise ValueError("inspect this unexpectedly large count matrix before loading")
    # Read only the original counts and required metadata, not dense atlas layers.
    with h5py.File(path) as file:
        counts = sparse.csr_matrix(ad.io.read_elem(file["layers/counts_X"]), dtype=float)
        a = ad.AnnData(X=counts,obs=ad.io.read_elem(file["obs"]),var=ad.io.read_elem(file["var"]))
        raw = np.asarray(file["obsm/raw_spatial"],float)
        aligned = np.asarray(file["obsm/align_spatial"],float)
    assert raw.shape == (a.n_obs,2) and aligned.shape == (a.n_obs,3)
    assert np.isfinite(raw).all() and np.isfinite(aligned).all() and counts.min() >= 0
    labels = a.obs["Annotation_2_tissue"].astype(str).to_numpy()
    z, zs = aligned[:,2], np.unique(aligned[:,2])
    indices = {v:np.flatnonzero(z==v) for v in zs}
    nn = np.median([np.median(cKDTree(raw[i]).query(raw[i],k=2)[0][:,1]) for i in indices.values() if len(i)>10])
    assert np.isfinite(nn) and nn > 0
    scale = 100./nn
    published = aligned[:,:2]*scale
    allpairs = list(zip(zs[:-1],zs[1:]))
    fixed_pairs = set()
    for row in selected.itertuples():
        assert (row.z_A,row.z_B) in allpairs
        fixed_pairs.add((row.z_A,row.z_B))
        later = zs[zs>row.z_B]
        if len(later):
            fixed_pairs.add((row.z_B,later[0]))
    evaluation_pairs = sorted(fixed_pairs)
    gene_order = np.random.default_rng(0).permutation(a.n_vars)
    train_half = np.sort(gene_order[:a.n_vars//2])
    test_half = np.sort(gene_order[a.n_vars//2:])
    totals = np.asarray(counts.sum(1)).ravel()
    assert np.all(totals>0)
    normalized = sparse.diags(1e4/totals)@counts
    normalized.data = np.log1p(normalized.data)
    detected = np.asarray((counts>0).mean(0)).ravel()>=.05
    genes = a.var_names.to_numpy()
    rows, moves, metrics, gene_rows, tissue_rows = [], [], [], [], []
    for branch, training, evaluation in (("all_genes",np.arange(a.n_vars),np.flatnonzero(detected)),
                                        ("held_genes",train_half,np.intersect1d(test_half,np.flatnonzero(detected)))):
        corrected = published.copy()
        def sub(i):
            return ad.AnnData(X=counts[i][:,training],var=pd.DataFrame(index=a.var_names[training]),
                              obs=pd.DataFrame(index=a.obs_names[i]))
        branch_moves = []
        for row in selected.sort_values("z_B").itertuples():
            ia, ib = indices[row.z_A],indices[row.z_B]
            ea, eb = shared_embedding(sub(ia),sub(ib),raw[ia]*scale,raw[ib]*scale)
            result = pose_audit(ea,eb,corrected[ia],corrected[ib])
            model, old_fit, new_fit = "none",np.nan,np.nan
            if result["automatic_correction"]:
                new_b = result["best_pose_xb"]
                transform = c3.fit_rigid(corrected[ib],new_b,True)
                model = "section"
                later = zs[zs>row.z_B]
                if len(later):
                    ic = indices[later[0]]
                    eb, ec = shared_embedding(sub(ib),sub(ic),raw[ib]*scale,raw[ic]*scale)
                    old_fit = _pose_scorer(eb,ec,corrected[ib],100.,250.,300,np.random.default_rng(0))(corrected[ic])
                    new_fit = _pose_scorer(eb,ec,new_b,100.,250.,300,np.random.default_rng(0))(corrected[ic])
                    if new_fit < old_fit-.02:
                        model = "break"
                if model == "section":
                    corrected[ib] = new_b
                else:
                    for value in zs[zs>=row.z_B]:
                        corrected[indices[value]] = c3.apply(transform,corrected[indices[value]])
            decision = dict(embryo=embryo,branch=branch,z_A=row.z_A,z_B=row.z_B,version=__version__,
                            change=result["change"],assessable=result["assessable"],reason=result["reason"],
                            accepted=result["automatic_correction"],model=model,gain=result["improvement"],
                            next_fit_before=old_fit,next_fit_after=new_fit)
            branch_moves.append(decision)
            print(decision,flush=True)
        moves.extend(branch_moves)
        before = tissue_metrics(published,labels,indices,allpairs,scale)
        after = tissue_metrics(corrected,labels,indices,allpairs,scale)
        both = before.merge(after,on=["z_A","z_B"],suffixes=("_published","_corrected"),validate="one_to_one")
        both["evaluation_pair"] = [(a_,b_) in fixed_pairs for a_,b_ in zip(both.z_A,both.z_B)]
        both["embryo"],both["branch"] = embryo,branch
        metrics.extend(both.to_dict("records"))
        expression = normalized[:,evaluation].toarray()
        smoothed = np.empty_like(expression)
        for i in indices.values():
            pairs = cKDTree(raw[i]*scale).query_pairs(150.,output_type="ndarray")
            w = sparse.coo_matrix((np.ones(2*len(pairs)),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),
                                  shape=(len(i),len(i))).tocsr()+sparse.eye(len(i))
            smoothed[i] = (w@expression[i])/np.asarray(w.sum(1))
        target = np.concatenate([indices[b] for _,b in evaluation_pairs])
        correlations = []
        for coordinates in (published,corrected):
            source = np.concatenate([indices[za][cKDTree(coordinates[indices[za]]).query(coordinates[indices[zb]])[1]]
                                     for za,zb in evaluation_pairs])
            correlations.append(correlation(smoothed[target],smoothed[source]))
            for tissue in pd.Series(labels[target]).value_counts().index:
                mask = labels[target]==tissue
                if mask.sum() < 100:
                    continue
                values = correlation(smoothed[target[mask]],smoothed[source[mask]])
                for gi,value in zip(evaluation,values):
                    tissue_rows.append(dict(embryo=embryo,branch=branch,tissue=tissue,gene=genes[gi],
                                            placement="published" if coordinates is published else "corrected",
                                            n_target_cells=int(mask.sum()),correlation=value))
        r0,r1 = correlations
        for gi,v0,v1 in zip(evaluation,r0,r1):
            gene_rows.append(dict(embryo=embryo,branch=branch,gene=genes[gi],r_published=v0,r_corrected=v1,delta=v1-v0))
        selected_metrics = both[both.evaluation_pair]
        rows.append(dict(embryo=embryo,branch=branch,version=__version__,n_sections=len(zs),n_cells=a.n_obs,
                         original_candidates=len(selected),accepted=sum(m["accepted"] for m in branch_moves),
                         evaluation_pairs=len(evaluation_pairs),n_genes=len(evaluation),
                         tissue_agree_affected_pub=selected_metrics.tissue_agreement_published.mean(),
                         tissue_agree_affected_cor=selected_metrics.tissue_agreement_corrected.mean(),
                         tissue_agree_all_pub=both.tissue_agreement_published.mean(),tissue_agree_all_cor=both.tissue_agreement_corrected.mean(),
                         centroid_jump_affected_pub=selected_metrics.centroid_jump_published.median(),
                         centroid_jump_affected_cor=selected_metrics.centroid_jump_corrected.median(),
                         median_gene_r_pub=np.median(r0),median_gene_r_cor=np.median(r1),genes_improved=int((r1>r0).sum())))
        print(rows[-1],flush=True)
        np.savez_compressed(out/f"{embryo}__{branch}.npz",published=published/scale,corrected=corrected/scale,
                            z=z,tissue=labels.astype(str))
    for name,table in (("embryos",rows),("decisions",moves),("pairs",metrics),("genes",gene_rows),("tissue_genes",tissue_rows)):
        pd.DataFrame(table).to_csv(out/f"{embryo}__{name}.csv",index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args(argv)
    source = pd.read_csv(ROOT/"results/v0.5_legacy/17_flysta3d_v0.4/pairs.csv")
    selected = source[source.change.eq("gross")]
    assert len(selected)==12 and selected.embryo.nunique()==9
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    for embryo,group in selected.groupby("embryo"):
        completed = out/f"{embryo}__embryos.csv"
        if completed.exists():
            old = pd.read_csv(completed)
            assert old.version.eq(__version__).all() and set(old.branch)=={"all_genes","held_genes"}
            assert all((out/f"{embryo}__{name}.csv").exists() for name in ("decisions","pairs","genes","tissue_genes"))
            continue
        run_embryo(embryo,group,args.data_root.resolve(),out)
    for name in ("embryos","decisions","pairs","genes","tissue_genes"):
        pd.concat([pd.read_csv(out/f"{emb}__{name}.csv") for emb in sorted(selected.embryo.unique())],ignore_index=True).to_csv(out/f"{name}.csv",index=False)
    print("Completed all nine selected embryos and both fixed gene branches.",flush=True)


if __name__=="__main__":
    main()
