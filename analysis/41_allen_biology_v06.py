"""Recompute atlas assignments and region markers from the matched v0.6 graphs.

Expression, atlas labels, sections, anchor and graph edges are held fixed. Atlas
labels are evaluation references and never enter the pose audit. All eight graph
policies are retained; the historical graph comparison is not reproduced by
renaming an archived result. This is one animal, with bins as descriptive units.
"""
import argparse
import importlib
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common3d as c3
from poisest import __version__


def majority_labels(cells, level):
    counts = cells.groupby(["bin_key", level], sort=False, observed=True).size().reset_index(name="n")
    # Stable ordering matches the original first-observed tie convention.
    return counts.sort_values("n", ascending=False, kind="stable").drop_duplicates("bin_key").set_index("bin_key")[level]


def assign(reference, labels, positions, radius=150.):
    distance, index = cKDTree(reference).query(positions, distance_upper_bound=radius)
    result = np.full(len(positions), "outside", dtype=object)
    present = np.isfinite(distance)
    result[present] = labels[index[present]]
    return result


def markers(expression, labels, regions, top=10):
    """The same region-versus-rest t ranking as step 21b, without p-values."""
    total, squared = expression.sum(0), np.square(expression).sum(0)
    n = len(expression)
    result = {}
    for region in regions:
        selected = labels == region
        k = int(selected.sum())
        if k < 30 or n-k < 30:
            result[region] = []
            continue
        a = expression[selected]
        s1, s2 = a.sum(0), np.square(a).sum(0)
        m1, m0 = s1/k, (total-s1)/(n-k)
        v1, v0 = s2/k-m1**2, (squared-s2)/(n-k)-m0**2
        score = (m1-m0)/np.sqrt(np.maximum(v1, 0)/k+np.maximum(v0, 0)/(n-k)+1e-12)
        result[region] = np.argsort(-score)[:top].tolist()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    root, graph, out = args.data_root.resolve(), args.graph.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error("use a new output directory; existing results are never overwritten")
    c3.ROOT = root
    sections = c3.sections("AllenMERFISH")
    edges = pd.read_csv(graph / "edges.csv")
    prior = pd.read_csv(graph / "sections.csv")
    assert len(sections) == 50 and sections.n_bins.sum() == 181807
    assert edges.version.eq(__version__).all() and not edges.duplicated(["aligner", "i", "j"]).any()
    for _, group in prior.groupby(["aligner", "policy"]):
        assert group.sort_values("idx").section.tolist() == sections.section.tolist()
    raw = root / "data/AllenMERFISH/raw"
    terms = pd.read_csv(raw / "parcellation_to_parcellation_term_membership_acronym.csv").set_index("parcellation_index")
    meta = pd.read_csv(raw / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y"],dtype={"cell_label":str})
    meta = meta[meta.brain_section_label.isin(sections.section)].set_index("cell_label")
    ref = pd.read_csv(raw / "reconstructed_coordinates.csv", usecols=["cell_label", "parcellation_index"],dtype={"cell_label":str}).set_index("cell_label")
    cells = meta.join(ref, how="inner")
    cells["bin_key"] = (cells.brain_section_label+"|"+np.floor(cells.x*1000/100).astype(int).astype(str)
                        +"|"+np.floor(cells.y*1000/100).astype(int).astype(str))
    labels = {}
    for level in ("division", "structure"):
        cells[level] = cells.parcellation_index.map(terms[level]).fillna("unassigned").astype(str)
        labels[level] = majority_labels(cells, level)
    del cells, meta, ref
    data = [c3.load("AllenMERFISH", sections, i) for i in range(len(sections))]
    names = np.concatenate([a.obs_names.to_numpy() for a in data])
    assert len(set(names)) == len(names)
    truth = {}
    for level in labels:
        aligned = labels[level].reindex(names)
        assert not aligned.isna().any(), "every expression bin requires a matching atlas label"
        truth[level] = aligned.to_numpy()
    offsets = np.cumsum([0]+[a.n_obs for a in data])
    x = ad.concat(data, join="inner", merge="same")
    assert x.shape == (181807, 500) and x.obs_names.tolist() == names.tolist()
    symbols = x.var.gene_symbol.astype(str).to_numpy()
    counts = sparse.csr_matrix(x.X, dtype=np.float64)
    totals = np.asarray(counts.sum(1)).ravel()
    assert np.all(totals > 0)
    normalized = sparse.diags(1e4/totals) @ counts
    normalized.data = np.log1p(normalized.data)
    expression = normalized.toarray()
    del x, counts, normalized
    regions = {lv:[r for r,n in pd.Series(lab).value_counts().items() if n >= 300 and r != "unassigned"]
               for lv,lab in truth.items()}
    reference_markers = {lv:markers(expression, truth[lv], regions[lv]) for lv in truth}
    native = [a.obsm["spatial"] for a in data]
    reference = [a.obsm["spatial_ref"] for a in data]
    n, anchor = len(data), len(data)//2
    anchor_pose = c3.fit_rigid(native[anchor], reference[anchor], False)
    g26 = importlib.import_module("26_graph_ablation")
    recon = {("reference", "registered"): reference,
             ("reference", "rigid_floor"):[c3.apply(c3.fit_rigid(a,b,False),a) for a,b in zip(native,reference)]}
    for aligner, group in edges.groupby("aligner"):
        ts = {}
        for row in group.itertuples():
            with np.load(graph / "edges" / f"{aligner}__{row.i:03d}_{row.j:03d}.npz") as z:
                ts[(row.i,row.j)] = {v:(z[f"R_{v}"],z[f"t_{v}"]) for v in
                                     ("raw","geometry","mounting","expression","combined","alternative")}
        poses, _ = g26.reconstruct(n, anchor, anchor_pose, group.to_dict("records"), ts)
        for policy, transforms in poses.items():
            recon[(aligner,policy)] = [c3.apply(transforms[i], a) for i,a in enumerate(native)]
    out.mkdir(parents=True,exist_ok=True)
    rows, region_rows, marker_rows, section_rows = [], [], [], []
    for (aligner, policy), positions in recon.items():
        errors = [float(np.median(np.linalg.norm(a-b,axis=1))) for a,b in zip(positions,reference)]
        if aligner != "reference":
            expected = prior[prior.aligner.eq(aligner)&prior.policy.eq(policy)].sort_values("idx").reference_deviation_um
            np.testing.assert_allclose(errors, expected, atol=1e-4, rtol=1e-6)
        row = dict(aligner=aligner, policy=policy, version=__version__, n_sections=n,
                   n_bins=len(names), biological_replicates=1, median_section_deviation_um=np.median(errors))
        for lv in truth:
            predicted = np.concatenate([assign(reference[i],truth[lv][offsets[i]:offsets[i+1]],positions[i]) for i in range(n)])
            found = markers(expression, predicted, regions[lv])
            recalls = []
            for region in regions[lv]:
                hits = len(set(found[region]) & set(reference_markers[lv][region]))
                recalls.append(hits/10)
                region_rows.append(dict(aligner=aligner,policy=policy,level=lv,region=region,
                                        reference_bins=int((truth[lv]==region).sum()),assigned_bins=int((predicted==region).sum()),
                                        marker_hits=hits,marker_recall=hits/10))
                for rank,gi in enumerate(found[region],1):
                    marker_rows.append(dict(aligner=aligner,policy=policy,level=lv,region=region,rank=rank,
                                            gene=symbols[gi],in_reference_top10=gi in reference_markers[lv][region]))
            row.update({f"{lv}_accuracy":float(np.mean(predicted==truth[lv])),
                        f"{lv}_outside":float(np.mean(predicted=="outside")),
                        f"{lv}_marker_recall":float(np.mean(recalls)),f"{lv}_n_regions":len(regions[lv])})
            for i in range(n):
                s = slice(offsets[i],offsets[i+1])
                section_rows.append(dict(aligner=aligner,policy=policy,level=lv,section=sections.section[i],
                                         n_bins=offsets[i+1]-offsets[i],accuracy=float(np.mean(predicted[s]==truth[lv][s])),
                                         reference_deviation_um=errors[i],is_anchor=i==anchor))
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        print(row, flush=True)
    pd.DataFrame(region_rows).to_csv(out / "regions.csv",index=False)
    pd.DataFrame(marker_rows).to_csv(out / "markers.csv",index=False)
    pd.DataFrame(section_rows).to_csv(out / "sections.csv",index=False)
    print("Completed fixed-expression biology: one animal; atlas recovery, not novel-marker discovery.", flush=True)


if __name__ == "__main__":
    main()
