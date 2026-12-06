"""Replay three third-section decisions using a reference pose for C as a diagnostic."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from heldout_gene_validation import RADIUS, audit, split_names, subset
from third_slice_validation import RESULTS, c3, controlled_cases, core, displacement, stack_inputs


CASES = {
    "Zhuang-ABCA-4": ("Zhuang-ABCA-4.002<-Zhuang-ABCA-4.003", {"partial_aligned", "two_crops_aligned"}),
    "AllenMERFISH": ("C57BL6J-638850.05<-C57BL6J-638850.06", {"partial_shift"}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = pd.read_csv(RESULTS / "third-slice-validation.csv").set_index(["dataset", "pair", "case"])
    rows = []
    for dataset, (pair, cases) in CASES.items():
        for i, (a_id, b_id, c_id), a, b, c, xa, native_b, raw_c, target_b, _ in stack_inputs(dataset):
            if f"{a_id}<-{b_id}" != pair:
                continue
            search_names, review_names = split_names(a.var_names.intersection(b.var_names))
            a_ref = c3.fit_rigid(xa, a.obsm["spatial_ref"], False)
            nc = c.obsm["spatial"]
            c_ref = c3.fit_rigid(nc, c.obsm["spatial_ref"], False)
            ref_c = c3.apply(c3.compose(c3.inverse(a_ref), c_ref), nc)
            for case, ref, moving, ref_xy, nb, target, xb in controlled_cases(a, b, xa, native_b, target_b, i, True):
                if case not in cases:
                    continue
                found = audit(*subset(ref, moving, search_names), ref_xy, xb, nb, partial=True)
                assert found["automatic_correction"]
                candidate = found["best_pose_xb"]
                error_um = displacement(candidate, target)
                old = original.loc[(dataset, pair, case)]
                np.testing.assert_allclose(error_um, old.split_search_after_um, rtol=0, atol=1e-6)
                shared = sorted(set(review_names).intersection(c.var_names, moving.var_names))
                review = subset(c, moving, shared)
                for source, xy in (("raw_FGW", raw_c), ("atlas_diagnostic", ref_c)):
                    za, zb = core.shared_embedding(*review, xy, nb)
                    score = core._pose_scorer(za, zb, xy, 100.0, RADIUS, 300, np.random.default_rng(0))
                    before, after = score(xb), score(candidate)
                    coverage = float(np.mean(cKDTree(xy).query(candidate)[0] <= RADIUS))
                    passes = coverage >= 0.5 and after > 0.5 and after - before >= 0.1
                    if source == "raw_FGW":
                        np.testing.assert_allclose([before, after, coverage],
                                                   [old.side_input_score, old.side_candidate_score, old.side_overlap],
                                                   rtol=0, atol=1e-10)
                        assert passes == old.side_score_ok
                    rows.append(dict(dataset=dataset, pair=pair, case=case, third_section=c_id, anchor=source,
                                     candidate_error_um=error_um, before_score=before, candidate_score=after,
                                     gain=after - before, coverage=coverage, passes=passes))
            break
    assert len(rows) == 6
    with args.output.open("x") as output:
        pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
