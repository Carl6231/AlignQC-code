"""Repeat the Figure 5 readouts for the 30 coordinate origins used in step 67.

Reuse the proper-FGW raw and expression-corrected edges and their shared anchor.
Apply the same shifts to both policies. Recompute the readouts on the full bins
with the expression and labels from steps 41 and 54. Each series is one brain.

python analysis/figure5_origin_sensitivity.py --data-root /path/to/AlignQC \
    --dataset AllenMERFISH --output results/figure5_origin_sensitivity
"""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

stack = import_module("54_downstream_3d_analyses")
biology = import_module("41_allen_biology_v06")
from poisest.graph import chain, solve_graph

c3 = stack.s46.c3
DATASETS = ("AllenMERFISH", "Slideseq-Macosko")
POLICIES = {"raw_uniform": "raw", "expression_uniform": "expression"}
ENDPOINTS = {
    "division_accuracy": 1,
    "structure_accuracy": 1,
    "pal_marker_hits": 1,
    "never_neighbour_fraction": -1,
    "top50_axis_genes_shared_with_registered": 1,
}


def graph_inputs(dataset, root):
    suffix = "AllenMERFISH_v0.6_fgw" if dataset == DATASETS[0] else f"{dataset}_v0.6"
    graph = stack.ROOT / "results" / f"26_ablation_{suffix}"
    prior = pd.read_csv(graph / "sections.csv").query("aligner == 'fgw_correct'")
    prior = prior.sort_values("idx")
    raw = prior[prior.policy.eq("raw_uniform")]
    sections = raw.section.tolist()
    assert raw.idx.tolist() == list(range(len(sections))) and raw.section.is_unique
    assert np.all(np.diff(raw.z_um) > 0)
    anchor = int(raw.loc[raw.is_anchor, "idx"].item())
    native, reference = zip(*(stack.s46.read_xy(root, dataset, name, i) for i, name in enumerate(sections)))
    edges = {policy: [] for policy in POLICIES}
    rows = pd.read_csv(graph / "edges.csv").query("aligner == 'fgw_correct'")
    assert not rows.duplicated(["i", "j"]).any()
    for row in rows.itertuples():
        with np.load(graph / "edges" / f"fgw_correct__{row.i:03d}_{row.j:03d}.npz") as data:
            for policy, variant in POLICIES.items():
                edges[policy].append((row.i, row.j, data[f"R_{variant}"], data[f"t_{variant}"], 1.0))
    return sections, native, reference, anchor, edges, prior


def positioned_graphs(native, anchor, anchor_pose, edges, shifts):
    rotation, translation = anchor_pose
    pose = rotation, translation - shifts[anchor] @ rotation.T
    n = len(native)
    for policy, entries in edges.items():
        moved = [(i, j, rot, t + shifts[i] - shifts[j] @ rot.T, w) for i, j, rot, t, w in entries]
        if policy == "raw_uniform":
            adjacent = {(i, j): (rot, t) for i, j, rot, t, _ in moved if j == i + 1}
            init = chain(n, anchor, pose, adjacent)
        fitted = solve_graph(n, anchor, pose, moved, init)
        yield policy, [c3.apply(fitted[i], xy + shifts[i]) for i, xy in enumerate(native)]


def axis_and_contacts(positions, expression, coarse, labelled, fine, n_fine, variance):
    squared = np.zeros(len(variance))
    contacts = np.zeros(n_fine**2, dtype=np.int64)
    n_joined, n_cross_division = 0, 0
    for i in range(len(positions) - 1):
        link = stack.vertical(positions[i], positions[i + 1])
        upper = np.flatnonzero(link >= 0)
        lower = link[upper]
        squared += ((expression[i + 1][upper] - expression[i][lower]) ** 2).sum(0)
        n_joined += len(upper)
        valid = labelled[i][lower] & labelled[i + 1][upper]
        lower, upper = lower[valid], upper[valid]
        n_cross_division += np.count_nonzero(coarse[i][lower] != coarse[i + 1][upper])
        a, b = fine[i][lower], fine[i + 1][upper]
        pairs = np.minimum(a, b) * n_fine + np.maximum(a, b)
        contacts += np.bincount(pairs, minlength=len(contacts))
    if n_joined == 0 or contacts.sum() == 0:
        raise ValueError("no labelled cross-section joins")
    return squared / n_joined / (2 * variance), contacts, n_joined, n_cross_division


def assemble(dataset, data_root):
    sections, native, reference, anchor, edges, prior = graph_inputs(dataset, data_root)
    sizes = [len(x) for x in native]
    coarse, fine_names = stack.labels_for(dataset, sections, sizes, data_root)
    labelled = [~np.isin(labels, list(stack.MISSING)) for labels in coarse]
    fine_catalogue = np.unique(np.concatenate(fine_names))
    fine = [np.searchsorted(fine_catalogue, names) for names in fine_names]
    allen = dataset == DATASETS[0]
    expression, genes = stack.expression(
        dataset, sections, data_root, source_root=data_root, dtype=np.float64 if allen else np.float32
    )
    assert [len(x) for x in expression] == sizes and len(set(genes)) == len(genes)
    if allen:
        full_expression = np.concatenate(expression)
        truth = {"division": np.concatenate(coarse), "structure": np.concatenate(fine_names)}
        reference_markers = set(biology.markers(full_expression, truth["division"], ["PAL"])["PAL"])
        expression = [x.astype(np.float32) for x in expression]
    # Use the published float32 variance reduction with only a small group of genes in memory.
    variance = np.concatenate([
        np.concatenate([x[:, i:i + 128] for x in expression]).var(0) for i in range(0, len(genes), 128)
    ])
    assert np.all(variance > 0)

    def downstream(positions):
        return axis_and_contacts(
            [xy / 1000 for xy in positions], expression, coarse, labelled, fine, len(fine_catalogue), variance
        )

    registered_axis, registered_contacts, _, _ = downstream(reference)
    rare = registered_contacts < 5
    reference_top = set(np.argsort(-registered_axis, kind="stable")[:50])
    source54 = stack.ROOT / "results/54_downstream_3d_v0.6"
    checks = pd.read_csv(source54 / "summary.csv").query("dataset == @dataset").set_index("stack")
    prior_axis = pd.read_csv(source54 / f"{dataset}__genes.csv")
    assert prior_axis.gene.tolist() == genes
    np.testing.assert_allclose(registered_axis, prior_axis.geary_axis_registered, rtol=2e-5, atol=1e-7)
    if allen:
        source41 = stack.ROOT / "results/41_allen_biology_v06"
        checks41 = pd.read_csv(source41 / "metrics.csv").query("aligner == 'fgw_correct'").set_index("policy")
        checks_pal = pd.read_csv(source41 / "regions.csv").query(
            "aligner == 'fgw_correct' and level == 'division' and region == 'PAL'"
        ).set_index("policy")

    anchor_pose = c3.fit_rigid(native[anchor], reference[anchor], False)
    rng = np.random.default_rng(66)
    frames = [("v0.6", -1, np.zeros((len(native), 2)))]
    frames += [("v0.6", i, rng.uniform(-3000.0, 3000.0, (len(native), 2))) for i in range(30)]
    frames.append(("centred", -1, -np.array([xy.mean(0) for xy in native])))
    rows = []
    for solver, draw, shifts in frames:
        for policy, positions in positioned_graphs(native, anchor, anchor_pose, edges, shifts):
            dev = np.array([np.median(np.linalg.norm(x - y, axis=1)) for x, y in zip(positions, reference)])
            axis, contacts, n_joined, n_cross = downstream(positions)
            n_labelled = int(contacts.sum())
            top = set(np.argsort(-axis, kind="stable")[:50])
            row = dict(
                dataset=dataset, solver=solver, draw=draw, edge_policy=policy, n_sections=len(native),
                n_bins=sum(sizes), n_genes=len(genes), above_500=int((dev > 500).sum()),
                mean_deviation_um=dev.mean(), median_deviation_um=np.median(dev),
                n_joined=n_joined, n_labelled=n_labelled, joined_fraction=n_joined / sum(sizes[1:]),
                cross_division_fraction=n_cross / n_labelled,
                never_neighbour_fraction=contacts[rare].sum() / n_labelled,
                gene_rank_correlation_with_registered=spearmanr(axis, registered_axis).statistic,
                top50_axis_genes_shared_with_registered=len(top & reference_top),
            )
            if allen:
                for level, names in (("division", coarse), ("structure", fine_names)):
                    predicted = np.concatenate([
                        biology.assign(ref, labels, xy) for ref, labels, xy in zip(reference, names, positions)
                    ])
                    row[f"{level}_accuracy"] = float((predicted == truth[level]).mean())
                    if level == "division":
                        markers = biology.markers(full_expression, predicted, ["PAL"])["PAL"]
                        row["pal_marker_hits"] = len(reference_markers.intersection(markers))
            if solver == "v0.6" and draw == -1:
                np.testing.assert_allclose(dev, prior[prior.policy.eq(policy)].reference_deviation_um,
                                           rtol=1e-6, atol=1e-4)
                variant = "aligner" if policy == "raw_uniform" else "corrected"
                for metric in ("joined_fraction", "cross_division_fraction", "never_neighbour_fraction",
                               "top50_axis_genes_shared_with_registered"):
                    np.testing.assert_allclose(row[metric], checks.loc[variant, metric], rtol=0, atol=1e-12)
                np.testing.assert_allclose(axis, prior_axis[f"geary_axis_{variant}"], rtol=2e-5, atol=1e-7)
                if allen:
                    for metric in ("division_accuracy", "structure_accuracy"):
                        np.testing.assert_allclose(row[metric], checks41.loc[policy, metric], rtol=0, atol=1e-12)
                    assert row["pal_marker_hits"] == checks_pal.loc[policy, "marker_hits"]
            rows.append(row)
        if draw == -1 or (draw + 1) % 10 == 0:
            print(f"{dataset}: {solver}, {'original or centred frame' if draw < 0 else f'{draw + 1}/30 draws'}",
                  flush=True)
    return pd.DataFrame(rows)


def contrasts(rows):
    records = []
    for dataset, subset in rows.groupby("dataset", sort=False):
        a = subset.set_index(["solver", "draw", "edge_policy"]).unstack("edge_policy")
        for metric, sign in ENDPOINTS.items():
            if metric not in a or a[metric].isna().all().all():
                continue
            delta = a[metric].expression_uniform - a[metric].raw_uniform
            original = delta.loc[("v0.6", -1)]
            shifted = delta.loc["v0.6"].drop(index=-1)
            assert len(shifted) == 30
            records.append(dict(
                dataset=dataset, metric=metric, original_delta=original, shifted_min=shifted.min(),
                shifted_median=shifted.median(), shifted_max=shifted.max(),
                improved=int((sign * shifted > 0).sum()), tied=int((shifted == 0).sum()), n_draws=len(shifted),
                centred_delta=delta.loc[("centred", -1)],
            ))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    datasets = args.dataset or DATASETS
    for dataset in datasets:
        if not (args.data_root / "data" / dataset / "bins100").is_dir():
            parser.error(f"missing prepared 100-µm bins: {dataset} under {args.data_root}")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = pd.concat([assemble(dataset, args.data_root) for dataset in datasets], ignore_index=True)
    summary = contrasts(rows)
    rows.to_csv(args.output / "draws.csv", index=False)
    summary.to_csv(args.output / "contrasts.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
