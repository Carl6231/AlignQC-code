import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "analysis/44_dlpfc_coverage.py"
spec = importlib.util.spec_from_file_location("dlpfc_coverage", PATH)
coverage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coverage)


class DLPFCCoverageTests(unittest.TestCase):
    def test_both_subjects_of_a_test_pair_are_excluded(self):
        table = pd.DataFrame(dict(dataset=["DLPFC"]*4+["Allen pairs"],
            subject_a=["a", "b", "c", "c", "mouse"], subject_b=["c", "c", "c", "c", "mouse"],
            pair_type=["cross_donor", "cross_donor", "adjacent_10um", "distant_300um", None]))
        selected = coverage.calibration_rows(table, {"a", "b"}, "subject_disjoint_dlpfc", "cross_donor")
        self.assertEqual(selected.index.tolist(), [2, 3])
        empty = coverage.calibration_rows(table, {"a", "b"}, "subject_disjoint_dlpfc_pair_type", "cross_donor")
        self.assertTrue(empty.empty)
        self.assertTrue(np.isinf(coverage.conformal_threshold([], .1)))

    def test_tied_label_optima_and_tolerance_are_not_geometric_coverage(self):
        candidates = pd.DataFrame(dict(cand=[0, 1, 2, -1], score=[.9, .8, .7, np.nan],
            loss=[.31, .30, .30, .1], is_current=[True, False, False, True]))
        strict = coverage.evaluate_set(candidates, 0)
        self.assertFalse(strict["covered"])
        self.assertTrue(strict["within_label_tolerance"])
        tied = coverage.evaluate_set(candidates, .1)
        self.assertTrue(tied["covered"])
        self.assertEqual(tied["set_size"], 2)
        full = coverage.evaluate_set(candidates, np.inf)
        self.assertTrue(full["retains_all"])
        self.assertTrue(full["ambiguous"])
        self.assertFalse(full["singleton_noncurrent"])
        self.assertEqual(full["n_candidates"], 3)


if __name__ == "__main__":
    unittest.main()
