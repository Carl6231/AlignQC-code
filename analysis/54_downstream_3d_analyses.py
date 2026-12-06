"""Step 54: do common three-dimensional analyses change with the placement of the sections?

Expression, atlas labels, sections and the graph solver are held fixed; only the in-plane placement of each
section differs between three stacks taken unchanged from step 26 (through analysis/46_slice_stacks.py):
  aligner     pose graph of the raw proper-fit FGW edges ('raw_uniform')
  corrected   the same graph after AlignQC expression-only corrections ('expression_uniform')
  registered  the published CCF-registered positions (reference; not manual ground truth)
Datasets: AllenMERFISH (50 sections; series used in development) and Slideseq-Macosko (101 sections; independent
animal, laboratory and technology, step 51). One animal each; sections and bins are descriptive units.

Every analysis uses the same vertical neighbours: for consecutive sections, each bin of the upper section is
joined to the nearest bin of the lower one if it lies within 150 um in the stack (the radius of step 41).
  A  neighbourhood across sections: fraction of vertical neighbours that lie in different atlas divisions, and
     fraction that join two fine atlas structures which are never neighbours (< 5 joins) in the registered stack.
  B  through-plane expression change: per gene, mean squared difference between vertical neighbours divided by
     twice the gene variance (Geary's C along the cutting axis; 0 = continuous, 1 = unrelated). Reported as the
     median over genes, the rank correlation with the registered stack, and the overlap of the 50 genes that
     change most along the axis.
  C  three-dimensional domains: 30 principal components are averaged over each bin, its in-plane neighbours
     (150 um) and its vertical neighbours, then clustered with k-means (k = number of atlas divisions holding
     >= 1% of bins, five seeds); adjusted Rand index against atlas divisions. A two-dimensional version without
     vertical neighbours is the placement-independent baseline.
  D  prediction of a withheld section: expression of each interior section predicted as the mean of its vertical
     neighbours above and below; median per-gene Pearson correlation. AlignQC selects poses by expression
     agreement between sections, so D is partly circular and is reported for completeness only; A and C are
     scored against atlas labels that AlignQC never sees, and B against the registered stack.

    python analysis/54_downstream_3d_analyses.py --data-root D:/lizhenhan --output results/54_downstream_3d_v0.6
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from alignqc import __version__

spec = importlib.util.spec_from_file_location("s46", ROOT / "analysis/46_slice_stacks.py")
s46 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s46)

RADIUS_MM, STACKS = .15, {"aligner": "raw_uniform", "corrected": "expression_uniform", "registered": "registered"}
MISSING = {"unassigned", "NA", "nan", "outside", ""}


def labels_for(dataset, sections, sizes, data_root):
    if dataset == "AllenMERFISH":
        z = np.load(ROOT / "results/48_graphical_abstract_assets/allen_sections.npz")
        assert z["sections"].tolist() == sections
        coarse, fine = [z[f"division_{i:02d}"] for i in range(len(sections))], [z[f"structure_{i:02d}"] for i in range(len(sections))]
    else:
        t = pd.read_csv(ROOT / "results/15_Slideseq-Macosko/bin_labels.csv.gz", keep_default_na=False)
        groups = {name: g for name, g in t.groupby("section", sort=False)}
        coarse, fine = [groups[s].TopStruct.to_numpy(str) for s in sections], [groups[s].DeepCCF.to_numpy(str) for s in sections]
    assert [len(x) for x in coarse] == sizes
    return coarse, fine


def expression(dataset, sections, data_root, *, source_root=None, dtype=np.float32):
    root = source_root if source_root is not None else (data_root if dataset == "AllenMERFISH" else ROOT)
    out, names = [], None
    for s in sections:
        a = ad.read_h5ad(root / "data" / dataset / "bins100" / f"{s}.h5ad")
        keep = ~np.asarray(a.var_names.str.contains("blank", case=False))
        if "gene_symbol" in a.var:
            keep &= ~a.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        a = a[:, keep]
        X = sparse.csr_matrix(a.X, dtype=np.float64)
        X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
        out.append(np.log1p(X.toarray()).astype(dtype, copy=False))
        genes = (a.var["gene_symbol"].astype(str) if "gene_symbol" in a.var else a.var_names.to_series()).tolist()
        assert names is None or names == genes
        names = genes
    return out, names


def vertical(lower, upper):
    """For each bin of the upper section: index of its neighbour in the lower section, or -1."""
    distance, index = cKDTree(lower).query(upper, distance_upper_bound=RADIUS_MM)
    return np.where(np.isfinite(distance), index, -1)


def pearson_columns(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    denominator = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return np.divide((a * b).sum(0), denominator, out=np.full(a.shape[1], np.nan), where=denominator > 0)


def analyse(dataset, data_root, out):
    d = s46.brain_data(dataset, data_root)
    sections, n = d["sections"], len(d["sections"])
    sizes = [len(x) for x in d["variants"]["registered"]]
    coarse, fine = labels_for(dataset, sections, sizes, data_root)
    X, genes = expression(dataset, sections, data_root)
    assert [len(x) for x in X] == sizes
    every = np.concatenate(X)
    variance = every.var(0)
    pcs = PCA(30, svd_solver="randomized", random_state=0).fit_transform(every - every.mean(0)).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    Z = [pcs[offsets[i]:offsets[i + 1]] for i in range(n)]
    all_coarse = np.concatenate(coarse)
    valid_all = ~np.isin(all_coarse, list(MISSING))
    share = pd.Series(all_coarse[valid_all]).value_counts(normalize=True)
    k = int((share >= .01).sum())
    native = d["variants"]["raw_uniform"]
    inplane = []
    for i in range(n):  # in-plane neighbours from the slide geometry (rigidly placed), the same for every stack
        pairs = cKDTree(native[i]).query_pairs(RADIUS_MM, output_type="ndarray")
        w = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(sizes[i],) * 2)
        inplane.append((w + w.T + sparse.identity(sizes[i])).tocsr())
    section_rows, summary_rows, gene_table, contacts = [], [], pd.DataFrame(index=pd.Index(genes, name="gene")), {}
    smooth2d = np.concatenate([np.asarray(inplane[i] @ Z[i]) / np.asarray(inplane[i].sum(1)) for i in range(n)])
    baseline = [adjusted_rand_score(all_coarse[valid_all], KMeans(k, n_init=3, random_state=seed).fit_predict(smooth2d)[valid_all])
                for seed in range(5)]
    for stack, key in STACKS.items():
        xy = d["variants"][key]
        links = [vertical(xy[i], xy[i + 1]) for i in range(n - 1)]
        squared, joined, pair_counts = np.zeros(len(genes)), 0, {}
        for i, link in enumerate(links):
            has = link >= 0
            a_c, b_c, a_f, b_f = coarse[i][link[has]], coarse[i + 1][has], fine[i][link[has]], fine[i + 1][has]
            ok = ~np.isin(a_c, list(MISSING)) & ~np.isin(b_c, list(MISSING))
            diff = ((X[i + 1][has] - X[i][link[has]]) ** 2)
            squared += diff.sum(0)
            joined += int(has.sum())
            first = a_f[ok] <= b_f[ok]
            fine_pairs = pd.Series(list(zip(np.where(first, a_f[ok], b_f[ok]), np.where(first, b_f[ok], a_f[ok])))).value_counts()
            for pair, count in fine_pairs.items():
                pair_counts[pair] = pair_counts.get(pair, 0) + int(count)
            section_rows.append(dict(dataset=dataset, stack=stack, pair=i, section_lower=sections[i], section_upper=sections[i + 1],
                                     joined_fraction=float(has.mean()), n_joined=int(has.sum()), n_labelled=int(ok.sum()),
                                     cross_division_fraction=float((a_c[ok] != b_c[ok]).mean()) if ok.any() else np.nan,
                                     geary_axis_median=float(np.median(diff.mean(0) / (2 * variance))) if has.any() else np.nan,
                                     fine_pairs=fine_pairs))
        geary = squared / joined / (2 * variance)
        gene_table[f"geary_axis_{stack}"] = geary
        contacts[stack] = pair_counts
        # C: three-dimensional domains
        total, weight = [np.asarray(inplane[i] @ Z[i]) for i in range(n)], [np.asarray(inplane[i].sum(1)).ravel().copy() for i in range(n)]
        for i, link in enumerate(links):
            has = link >= 0
            total[i + 1][has] += Z[i][link[has]]
            weight[i + 1][has] += 1
            np.add.at(total[i], link[has], Z[i + 1][has])
            np.add.at(weight[i], link[has], 1)
        smooth = np.concatenate([t / w[:, None] for t, w in zip(total, weight)])
        ari, nmi = [], []
        for seed in range(5):
            cluster = KMeans(k, n_init=3, random_state=seed).fit_predict(smooth)
            ari.append(adjusted_rand_score(all_coarse[valid_all], cluster[valid_all]))
            nmi.append(normalized_mutual_info_score(all_coarse[valid_all], cluster[valid_all]))
        # D: withheld-section prediction
        prediction = []
        for i in range(1, n - 1):
            below, above = links[i - 1], vertical(xy[i + 1], xy[i])
            count = (below >= 0).astype(float) + (above >= 0)
            use = count > 0
            guess = np.zeros_like(X[i])
            guess[below >= 0] += X[i - 1][below[below >= 0]]
            guess[above >= 0] += X[i + 1][above[above >= 0]]
            r = pearson_columns(guess[use] / count[use, None], X[i][use]) if use.sum() > 10 else np.array([np.nan])
            prediction.append(dict(dataset=dataset, stack=stack, idx=i, section=sections[i], predicted_fraction=float(use.mean()),
                                   prediction_r_median=float(np.nanmedian(r))))
        pd.DataFrame(prediction).to_csv(out / f"{dataset}__prediction__{stack}.csv", index=False)
        summary_rows.append(dict(dataset=dataset, stack=stack, version=__version__, n_sections=n, n_bins=int(sum(sizes)), n_genes=len(genes),
                                 k_domains=k, joined_fraction=joined / sum(sizes[1:]),
                                 geary_axis_median=float(np.median(geary)), domain_ari_mean=float(np.mean(ari)), domain_ari_min=float(np.min(ari)),
                                 domain_ari_max=float(np.max(ari)), domain_nmi_mean=float(np.mean(nmi)),
                                 domain_ari_2d_baseline=float(np.mean(baseline)),
                                 prediction_r_median=float(np.nanmedian([p["prediction_r_median"] for p in prediction])),
                                 n_sections_not_predictable=int(np.isnan([p["prediction_r_median"] for p in prediction]).sum()),
                                 predicted_fraction=float(np.mean([p["predicted_fraction"] for p in prediction]))))
        print(f"{dataset} {stack}: done", flush=True)
    reference = {pair for pair, count in contacts["registered"].items() if count >= 5}
    S = pd.DataFrame(section_rows)
    S["never_neighbour_fraction"] = [float(p[[q not in reference for q in p.index]].sum() / p.sum()) if len(p) else np.nan for p in S.fine_pairs]
    S = S.drop(columns="fine_pairs")
    T = pd.DataFrame(summary_rows)
    top = set(gene_table.geary_axis_registered.nlargest(50).index)
    for row in T.itertuples():
        g = S[S["stack"] == row.stack]
        counts = pd.Series(contacts[row.stack], dtype=float)
        T.loc[row.Index, "cross_division_fraction"] = float((g.cross_division_fraction * g.n_labelled).sum() / g.n_labelled.sum())
        T.loc[row.Index, "never_neighbour_fraction"] = float(counts[[q not in reference for q in counts.index]].sum() / counts.sum())
        T.loc[row.Index, "n_structure_pairs_joined"] = int((counts >= 5).sum())
        T.loc[row.Index, "n_structure_pairs_never_in_registered"] = int(sum(c >= 5 and q not in reference for q, c in counts.items()))
        column = gene_table[f"geary_axis_{row.stack}"]
        T.loc[row.Index, "gene_rank_correlation_with_registered"] = float(spearmanr(column, gene_table.geary_axis_registered).statistic)
        T.loc[row.Index, "top50_axis_genes_shared_with_registered"] = len(top & set(column.nlargest(50).index))
    S.to_csv(out / f"{dataset}__section_pairs.csv", index=False)
    gene_table.to_csv(out / f"{dataset}__genes.csv")
    pd.DataFrame([dict(stack=s, structure_a=a, structure_b=b, joins=c) for s, t in contacts.items() for (a, b), c in t.items()]
                 ).to_csv(out / f"{dataset}__structure_contacts.csv", index=False)
    return T


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="root holding data/AllenMERFISH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", action="append", choices=("AllenMERFISH", "Slideseq-Macosko"))
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    T = pd.concat([analyse(name, args.data_root.resolve(), out) for name in (args.dataset or ["AllenMERFISH", "Slideseq-Macosko"])], ignore_index=True)
    T.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    text = (f"AlignQC {__version__}: common 3D analyses under three stacks (one animal per dataset; descriptive).\n\n"
            + T.drop(columns=["version"]).round(3).T.to_string())
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
