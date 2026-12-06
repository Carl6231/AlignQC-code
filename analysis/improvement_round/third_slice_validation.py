"""Test independent third-section evidence on partial-overlap pose candidates."""

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from partial_overlap import BRAIN, DATA, REPO, RESULTS, c3, controlled_cases, core, overlap_centered_starts
from heldout_gene_validation import MIN_BLOCKS, RADIUS, audit, gradient_gain, split_names, subset

STACKS = {
    "Zhuang-ABCA-2": (BRAIN, "26_ablation_Zhuang-ABCA-2_v0.6"),
    "Zhuang-ABCA-4": (BRAIN, "26_ablation_Zhuang-ABCA-4_v0.6_decisions"),
    "AllenMERFISH": (DATA, "26_ablation_AllenMERFISH_v0.6_fgw"),
}
KEYS = ["dataset", "pair", "case"]
METHODS = (
    "frozen", "split_search", "score_082", "heldout_gradient", "side_score", "side_pose_agreement",
)


@lru_cache(maxsize=6)
def read_section(root, dataset, name):
    a = ad.read_h5ad(root / "data" / dataset / "bins100" / f"{name}.h5ad")
    valid = ~np.asarray(a.var_names.str.contains("blank", case=False))
    if "gene_symbol" in a.var:
        valid &= ~a.var["gene_symbol"].astype(str).str.contains("blank", case=False).to_numpy()
    return a[:, valid].copy()


def cache_frame(dataset, index, coordinates):
    if dataset == "AllenMERFISH":
        return np.eye(2), np.zeros(2)
    rng = np.random.default_rng(index)
    angle = rng.uniform(0, 2 * np.pi)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = coordinates.mean(0)
    moved_center = center + rng.uniform(-2000, 2000, size=2)
    return rotation, moved_center - c3.apply((rotation, np.zeros(2)), center)


def displacement(after, target):
    return float(np.median(np.linalg.norm(after - target, axis=1)))


def stack_inputs(dataset):
    root, name = STACKS[dataset]
    cache = REPO / "results" / name
    table = pd.read_csv(cache / "sections.csv")
    table = table[table.aligner.eq("fgw_correct") & table.policy.eq("raw_uniform")].sort_values("idx")
    names = table.section.tolist()
    if table.idx.tolist() != list(range(len(names))):
        raise ValueError(f"unexpected section ordering in {dataset}")
    raw = pd.read_csv(cache / "edges.csv")
    raw = raw[raw.aligner.eq("fgw_correct")].set_index(["i", "j"], verify_integrity=True)

    def section(index):
        return read_section(root, dataset, names[index])

    indices = np.linspace(0, len(names) - 2, min(6, len(names) - 1), dtype=int)
    for index, a_index in enumerate(indices, start=1):
        b_index = a_index + 1
        c_index = b_index + 1 if b_index + 1 < len(names) else a_index - 1
        A, B, C = (section(idx) for idx in (a_index, b_index, c_index))
        xa, nb, nc = (np.asarray(s.obsm["spatial"]) for s in (A, B, C))

        low, high = sorted((a_index, c_index))
        if raw.loc[(low, high), ["section_a", "section_b"]].tolist() != [names[low], names[high]]:
            raise ValueError(f"edge names differ from the section catalogue: {dataset}/{low}/{high}")
        with np.load(cache / "edges" / f"fgw_correct__{low:03d}_{high:03d}.npz") as archive:
            edge = archive["R_raw"], archive["t_raw"]
        low_slice, high_slice = (A, C) if low == a_index else (C, A)
        lower_xy, higher_xy = (s.obsm["spatial"] for s in (low_slice, high_slice))
        low_frame = cache_frame(dataset, low, lower_xy)
        high_frame = cache_frame(dataset, high, higher_xy)
        high_to_low = c3.compose(c3.inverse(low_frame), c3.compose(edge, high_frame))
        if not np.isclose(np.linalg.det(high_to_low[0]), 1.0, atol=1e-6, rtol=0):
            raise ValueError("expected a proper FGW anchor transform")
        c_to_a = high_to_low if low == a_index else c3.inverse(high_to_low)
        side_xy = c3.apply(c_to_a, nc)

        # The CCF coordinates are used for evaluating the cached edge and constructing controls only.
        low_ref = c3.fit_rigid(lower_xy, low_slice.obsm["spatial_ref"], False)
        observed_error = displacement(c3.apply(c3.compose(low_ref, high_to_low), higher_xy),
                                      high_slice.obsm["spatial_ref"])
        np.testing.assert_allclose(observed_error, raw.loc[low, high].deviation_raw_um, atol=0.01, rtol=1e-6)
        ga = c3.fit_rigid(xa, A.obsm["spatial_ref"], False)
        gb = c3.fit_rigid(nb, B.obsm["spatial_ref"], False)
        target = c3.apply(c3.compose(c3.inverse(ga), gb), nb)
        yield index, (names[a_index], names[b_index], names[c_index]), A, B, C, xa, nb, side_xy, target, observed_error


def check_side(C, B, side_xy, xb, native_b, candidate, review_names):
    names = sorted(set(review_names).intersection(C.var_names, B.var_names))
    side, moving = subset(C, B, names)
    if side.n_vars < 8:
        return dict(side_genes=side.n_vars, side_score_ok=False, side_agrees=False)
    za, zb = core.shared_embedding(side, moving, side_xy, native_b)
    scorer = core._pose_scorer(za, zb, side_xy, 100.0, RADIUS, 300, np.random.default_rng(0))
    previous, proposed = scorer(xb), scorer(candidate)
    coverage = float(np.mean(cKDTree(side_xy).query(candidate)[0] <= RADIUS))

    with patch.object(core, "translation_starts", overlap_centered_starts):
        own = core.audit(za, zb, side_xy, xb, native_b, native_a=side_xy, mounting_prior=False,
                         fft_search=True, protect_ambiguous_reflection=True, self_symmetry=False)
    difference = displacement(own["best_pose_xb"], candidate)
    return dict(side_genes=side.n_vars, side_input_score=previous, side_candidate_score=proposed,
                side_overlap=coverage, side_score_ok=coverage >= 0.5 and proposed > 0.5 and proposed - previous >= 0.1,
                side_auto=own["automatic_correction"], side_pose_distance_um=difference,
                side_agrees=own["automatic_correction"] and difference <= RADIUS)


def run(datasets):
    earlier = pd.read_csv(RESULTS / "heldout-gene-local.csv").set_index(KEYS, verify_integrity=True)
    rows = []
    for dataset in datasets:
        for index, (a_name, b_name, c_name), A, B, C, xa, native, side_xy, target, anchor_error in stack_inputs(dataset):
            pair = f"{a_name}<-{b_name}"
            shared = A.var_names.intersection(B.var_names)
            find, review = split_names(shared)
            for case, ref, moving, ref_xy, nb, wanted, xb in controlled_cases(A, B, xa, native, target, index, True):
                started = perf_counter()
                before = displacement(xb, wanted)
                if (dataset, pair, case) in earlier.index:
                    old = earlier.loc[(dataset, pair, case)]
                    np.testing.assert_allclose(before, old.before_um, rtol=0, atol=1e-7)
                    frozen_error = old.frozen_after_um
                else:
                    old = None
                    base = audit(ref, moving, ref_xy, xb, nb, partial=False)
                    frozen_error = displacement(base["best_pose_xb"], wanted) if base["automatic_correction"] else before
                search_a, search_b = subset(ref, moving, find)
                found = audit(search_a, search_b, ref_xy, xb, nb, partial=True)
                candidate = found["best_pose_xb"]
                error = displacement(candidate, wanted)
                willing = bool(found["automatic_correction"])
                search_after = error if willing else before
                if old is not None:
                    np.testing.assert_allclose(search_after, old.split_search_after_um, rtol=0, atol=1e-6)

                gradient_ok = False
                side = dict(side_score_ok=False, side_agrees=False)
                if willing:
                    if old is not None:
                        gradient_ok = bool(old.review_auto)
                    else:
                        v_a, v_b = subset(ref, moving, review)
                        if v_a.n_vars >= 8:
                            za, zb = core.shared_embedding(v_a, v_b, ref_xy, nb)
                            _, _, blocks, _, lower = gradient_gain(za, zb, ref_xy, xb, candidate, nb)
                            gradient_ok = blocks >= MIN_BLOCKS and lower > 0.0
                    side = check_side(C, moving, side_xy, xb, nb, candidate, review)

                rows.append(dict(dataset=dataset, pair=pair, third_section=c_name, case=case,
                                 before_um=before, side_cached_edge_deviation_um=anchor_error,
                                 candidate_score=found["selected_score"], split_search_auto=willing,
                                 frozen_after_um=frozen_error, split_search_after_um=search_after,
                                 score_082_after_um=error if willing and found["selected_score"] >= 0.82 else before,
                                 heldout_gradient_after_um=error if gradient_ok else before,
                                 side_score_after_um=error if side["side_score_ok"] else before,
                                 side_pose_agreement_after_um=error if side["side_agrees"] else before,
                                 seconds=perf_counter()-started, **side))
            print(dataset, pair, "side", c_name, "cached edge error", round(anchor_error, 1), flush=True)
    return pd.DataFrame(rows)


def summary(d):
    rows = []
    for name, f in d.groupby("dataset", sort=False):
        bad = f.before_um.gt(500)
        for method in METHODS:
            severe = f[method + "_after_um"].gt(500)
            rows.append(dict(dataset=name, method=method, shifted=int(bad.sum()), controls=int((~bad).sum()),
                             repaired=int((bad & ~severe).sum()), newly_severe=int((~bad & severe).sum())))
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(STACKS), default=list(STACKS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args.datasets)
    with args.output.open("x") as stream:
        result.to_csv(stream, index=False)
    summary(result)


if __name__ == "__main__":
    main()
