"""Test partial-overlap candidates using held-out gene gradients on common support."""

import argparse
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from partial_overlap import RESULTS, benchmark_inputs, controlled_cases, overlap_centered_starts, c3, core

RADIUS = 250.0
MIN_BLOCKS = 6
MIN_EDGES_PER_BLOCK = 3
N_DRAWS = 1000
BARSEQ_ANIMALS = ("D076_1L", "D078_1L", "D079_3L")
KEYS = ["dataset", "pair", "case"]


def split_names(names):
    genes = np.random.default_rng(20261206).permutation(sorted(map(str, names)))
    boundary = len(genes) // 3
    return sorted(genes[boundary:]), sorted(genes[:boundary])


def subset(A, B, names):
    a, b = A[:, names], B[:, names]
    a_counts, b_counts = sparse.csr_matrix(a.X), sparse.csr_matrix(b.X)
    expressed = ((np.asarray((a_counts > 0).mean(0)).ravel() >= 0.05)
                 & (np.asarray((b_counts > 0).mean(0)).ravel() >= 0.05))
    keep = np.flatnonzero(expressed)
    if len(keep) > 2000:
        counts = sparse.vstack((a_counts[:, keep], b_counts[:, keep])).tocsr()
        scale = 1e4 / np.maximum(np.asarray(counts.sum(1)).ravel(), 1)
        counts = (sparse.diags(scale) @ counts).tocsr()
        counts.data = np.log1p(counts.data)
        variance = np.asarray(counts.multiply(counts).mean(0)).ravel() - np.asarray(counts.mean(0)).ravel() ** 2
        keep = keep[np.sort(np.argsort(-variance, kind="stable")[:2000])]
    return a[:, keep], b[:, keep]


def gradient_gain(za, zb, xa, xb, candidate, native):
    """Mean paired change per block on the same moving-section neighbourhood edges."""
    tree = cKDTree(xa)
    common = (tree.query(xb)[0] <= RADIUS) & (tree.query(candidate)[0] <= RADIUS)
    count = int(common.sum())
    points = native[common]
    edges = cKDTree(points).query_pairs(RADIUS, output_type="ndarray")
    if not len(edges):
        return count, 0, 0, np.nan, np.nan
    a = core._profiles(za, tree, xb[common], sigma=100.0, radius=RADIUS)
    b = core._profiles(za, tree, candidate[common], sigma=100.0, radius=RADIUS)
    moving = zb[common]
    i, j = edges.T
    gradients = [x[j] - x[i] for x in (moving, a, b)]
    norms = [np.linalg.norm(x, axis=1) for x in gradients]

    # Keep an edge in one block so the same edge never crosses two resampling units.
    cells = np.floor((points - native.min(0)) / 500.0).astype(int)
    valid = (cells[i] == cells[j]).all(1)
    valid &= np.logical_and.reduce([np.isfinite(v) & (v > 1e-9) for v in norms])
    if not valid.any():
        return count, 0, 0, np.nan, np.nan
    moving_unit, input_unit, candidate_unit = [x[valid] / d[valid, None] for x, d in zip(gradients, norms)]
    delta = np.einsum("ni,ni->n", moving_unit, candidate_unit - input_unit)
    _, assigned, sizes = np.unique(cells[i[valid]], axis=0, return_inverse=True, return_counts=True)
    selected = sizes >= MIN_EDGES_PER_BLOCK
    per_block = (np.bincount(assigned.ravel(), weights=delta) / sizes)[selected]
    below = np.nan
    mean = float(np.mean(per_block)) if len(per_block) else np.nan
    if len(per_block) >= MIN_BLOCKS:
        indices = np.random.default_rng(0).integers(len(per_block), size=(N_DRAWS, len(per_block)))
        below = float(np.quantile(per_block[indices].mean(1), 0.05))
    return count, int(sizes[selected].sum()), len(per_block), mean, below


def audit(A, B, xa, xb, native, *, partial):
    za, zb = core.shared_embedding(A, B, xa, native)
    ctx = patch.object(core, "translation_starts", overlap_centered_starts) if partial else nullcontext()
    with ctx:
        return core.audit(za, zb, xa, xb, native, native_a=xa, mounting_prior=False,
                          fft_search=partial, protect_ambiguous_reflection=partial, self_symmetry=False)


def barseq_inputs(root, animals):
    for animal in animals:
        dataset = f"BARseq-{animal}"
        metadata = pd.read_csv(root / "results" / f"15_{dataset}" / "sections.csv").sort_values("z_um")
        qualifies = metadata.n_bins.ge(1400).to_numpy()
        good = np.flatnonzero(qualifies)
        if not len(good):
            raise ValueError(f"{dataset} has no eligible sections")
        stop = next((i for i in range(good[0], len(qualifies)) if not qualifies[i]), len(qualifies))
        sections = metadata.iloc[good[0]:stop].section.tolist()
        if len(sections) < 4:
            raise ValueError(f"{dataset} has too few consecutive sections to sample")
        folder = root / "data" / dataset / "bins100"

        @lru_cache(maxsize=4)
        def read(name):
            return ad.read_h5ad(folder / f"{name}.h5ad")

        for index, left in enumerate(np.linspace(0, len(sections) - 2, 3, dtype=int), start=1):
            section_a, section_b = sections[left:left + 2]
            A, B = read(section_a), read(section_b)
            xa, nb = A.obsm["spatial"], B.obsm["spatial"]
            ga = c3.fit_rigid(xa, A.obsm["spatial_ref"], True)
            gb = c3.fit_rigid(nb, B.obsm["spatial_ref"], True)
            target = c3.apply(c3.compose(c3.inverse(ga), gb), nb)
            yield dataset, f"{section_a}<-{section_b}", index, A, B, xa, nb, target


def records(args):
    if args.cohort == "local":
        files = [RESULTS / name for name in ("partial-overlap-landmark.csv", "partial-overlap-brain.csv")]
        source = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
        old = source[source.method.eq("v06")].set_index(KEYS, verify_integrity=True)
        for cohort in ("landmark", "brain"):
            for dataset, pair, i, A, B, xa, nb, aligned, _ in benchmark_inputs(cohort, select_landmark_genes=False):
                yield (dataset, pair, i, A, B, xa, nb, aligned), cohort == "brain", old
    else:
        for example in barseq_inputs(args.barseq_root, args.animals):
            yield example, True, None


def run(args):
    rows = []
    for example, two_crops, old in records(args):
        dataset, pair, index, A, B, xa, native, aligned = example
        find_names, review_names = split_names(A.var_names.intersection(B.var_names))
        for case, ref, moving, ref_xy, nb, target, xb in controlled_cases(A, B, xa, native, aligned, index, two_crops):
            t0 = perf_counter()
            before = float(np.median(np.linalg.norm(xb - target, axis=1)))
            if old is None:
                base = audit(ref, moving, ref_xy, xb, nb, partial=False)
                baseline_auto = bool(base["automatic_correction"])
                baseline_after = float(np.median(np.linalg.norm(base["best_pose_xb"] - target, axis=1))) if baseline_auto else before
            else:
                original = old.loc[(dataset, pair, case)]
                if not np.isclose(before, original.before_um, rtol=0, atol=1e-6):
                    raise ValueError(f"geometry differs from the prior benchmark for {dataset}/{pair}/{case}")
                baseline_auto, baseline_after = bool(original.auto), float(original.after_um)

            train_a, train_b = subset(ref, moving, find_names)
            review_a, review_b = subset(ref, moving, review_names)
            if len(train_a.var_names.intersection(review_a.var_names)):
                raise ValueError("the search and verification gene sets overlap")

            proposed = xb
            status = "insufficient_search_genes"
            apply = False
            score = np.nan
            support, gradient_edges, blocks = 0, 0, 0
            mean, lower = np.nan, np.nan
            if train_a.n_vars >= 8:
                found = audit(train_a, train_b, ref_xy, xb, nb, partial=True)
                proposed = found["best_pose_xb"]
                apply = bool(found["automatic_correction"])
                status = "search_did_not_accept"
                score = found["selected_score"]
                if apply:
                    if review_a.n_vars < 8:
                        status = "insufficient_review_genes"
                    else:
                        za, zb = core.shared_embedding(review_a, review_b, ref_xy, nb)
                        support, gradient_edges, blocks, mean, lower = gradient_gain(za, zb, ref_xy, xb, proposed, nb)
                        if blocks < MIN_BLOCKS:
                            status = "insufficient_common_support"
                        else:
                            status = "gradient_supports_move" if lower > 0.0 else "gradient_did_not_support_move"
            candidate = float(np.median(np.linalg.norm(proposed - target, axis=1)))
            approved = apply and status == "gradient_supports_move"
            rows.append(dict(dataset=dataset, pair=pair, case=case, n_ref=len(ref), n_moving=len(moving),
                             search_genes=train_a.n_vars, review_genes=review_a.n_vars, before_um=before,
                             frozen_after_um=baseline_after, frozen_auto=baseline_auto, candidate_um=candidate,
                             candidate_score=score, split_search_after_um=candidate if apply else before, split_search_auto=apply,
                             score_082_after_um=candidate if apply and score >= 0.82 else before,
                             review_after_um=candidate if approved else before, review_auto=approved, review_status=status,
                             common_support_spots=support, informative_edges=gradient_edges, spatial_blocks=blocks,
                             mean_gradient_gain=mean, block_bootstrap_q05=lower, seconds=perf_counter() - t0))
        print(dataset, pair, "done", flush=True)
    return pd.DataFrame(rows)


def summarize(result):
    methods = ["frozen_after_um", "split_search_after_um", "score_082_after_um", "review_after_um"]
    for group, data in result.groupby(["dataset", "case"]):
        print(*group, len(data), " | ", {m: int(data[m].gt(500).sum()) for m in methods},
              " | ", data.review_status.value_counts().to_dict())
    print("Review status among proposed automatic moves:",
          result.loc[result.split_search_auto, "review_status"].value_counts().to_dict())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=("local", "barseq"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--barseq-root", type=Path)
    p.add_argument("--animals", nargs="+", choices=BARSEQ_ANIMALS, default=BARSEQ_ANIMALS)
    args = p.parse_args()
    if args.cohort == "barseq" and args.barseq_root is None:
        p.error("--barseq-root is required")
    if args.output.exists():
        raise FileExistsError(args.output)
    data = run(args)
    with args.output.open("x") as stream:
        data.to_csv(stream, index=False)
    summarize(data)


if __name__ == "__main__":
    main()
