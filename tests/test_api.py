import ast
import importlib
from pathlib import Path
import unittest
import warnings

import numpy as np

from alignqc import check_pair, check_series, place_pose


class HighLevelDecisionTests(unittest.TestCase):
    def setUp(self):
        x = np.array([(i * 100., j * 100.) for i in range(7) for j in range(6)])
        self.x = np.delete(x, [0, 1, 6], axis=0)
        self.counts = np.eye(len(self.x)) * 100
        self.kw = dict(unit_spacing=100, angles=(0, 90, 180, 270), steps=(), n_boot=32,
                       self_symmetry=False, sigma=30, radius=65, n_null=60)

    def check(self, xb, counts=None, **kw):
        counts = self.counts if counts is None else counts
        return check_pair(counts, counts, self.x, xb, native_a=self.x, native_b=self.x,
                          **(self.kw | kw))

    def test_no_better_pose_is_not_a_certificate(self):
        r = self.check(self.x)
        self.assertEqual(r.verdict, "no better pose found")
        self.assertTrue(r.assessable)
        self.assertEqual(r.reason, "")
        self.assertFalse(r.automatic_correction)
        self.assertFalse(r.apply_correction)
        self.assertEqual(r.correction_source, "none")
        self.assertIn("not proof", r.summary())
        np.testing.assert_array_equal(r.corrected_xb, self.x)

    def test_gross_expression_correction_is_exposed(self):
        bad = place_pose(self.x, (False, 180., 0., 0.))
        r = self.check(bad)
        self.assertEqual((r.verdict, r.change), ("better pose found", "gross"))
        self.assertTrue(r.automatic_correction)
        self.assertEqual(r.apply_correction, r.automatic_correction)
        self.assertEqual(r.correction_source, "expression")
        self.assertFalse(r.mounting_prior_applied)
        np.testing.assert_allclose(r.corrected_xb, self.x, atol=1e-8)
        np.testing.assert_array_equal(r.suggested_xb, r.corrected_xb)

    def test_uncertain_candidate_keeps_input_and_original_units(self):
        bad = place_pose(self.x, (False, 180., 0., 0.)) * 2
        r = check_pair(self.counts, self.counts, self.x * 2, bad,
                       native_a=self.x * 2, native_b=self.x * 2,
                       **(self.kw | dict(unit_spacing=200, gross_margin=1.1)))
        self.assertEqual(r.change, "gross_uncertain")
        self.assertFalse(r.automatic_correction)
        self.assertEqual(r.correction_source, "none")
        np.testing.assert_array_equal(r.corrected_xb, bad)
        np.testing.assert_allclose(r.suggested_xb, self.x * 2, atol=1e-8)
        self.assertIn("for inspection", r.summary())

    def test_fine_candidate_is_not_automatically_applied(self):
        bad = self.x + [100., 0.]
        r = self.check(bad, steps=((0., 100.),))
        self.assertEqual(r.change, "fine")
        self.assertFalse(r.automatic_correction)
        np.testing.assert_array_equal(r.corrected_xb, bad)
        np.testing.assert_allclose(r.suggested_xb, self.x, atol=1e-8)

    def test_no_overlap_reports_missing_score_without_runtime_warnings(self):
        bad = self.x + 10000
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            r = self.check(bad)
            summary = r.summary()
        self.assertEqual(r.verdict, "not assessable")
        self.assertFalse(r.assessable)
        self.assertEqual(r.reason, "insufficient_overlap")
        self.assertFalse(r.automatic_correction)
        self.assertTrue(np.isnan(r.pair_score))
        self.assertIn("not available", summary)
        self.assertNotIn("nan%", summary)
        np.testing.assert_array_equal(r.corrected_xb, bad)

    def test_other_abstention_reasons_reach_the_report(self):
        line = self.x.copy()
        line[:, 1] = 0
        cases = [(self.x, np.ones_like(self.counts), {}, "uninformative_expression"),
                 (line, self.counts, {}, "degenerate_geometry"),
                 (self.x, self.counts, {"min_pose_score": 1.}, "insufficient_expression_support")]
        for xb, counts, kw, reason in cases:
            with self.subTest(reason=reason):
                r = self.check(xb, counts, **kw)
                self.assertEqual((r.verdict, r.reason), ("not assessable", reason))
                self.assertFalse(r.assessable)
                self.assertFalse(r.automatic_correction)
                np.testing.assert_array_equal(r.corrected_xb, xb)

    def test_pose_sets_preserve_unassessable_inputs(self):
        for xb, counts in [(self.x, np.ones_like(self.counts)),
                           (self.x + 10000, self.counts)]:
            r = self.check(xb, counts, pose_sets=True)
            self.assertFalse(r.assessable)
            self.assertEqual(r.pose_set_decision, "not_assessable")
            self.assertEqual(r.pose_set, [])
            self.assertFalse(r.automatic_correction)
            np.testing.assert_array_equal(r.corrected_xb, xb)

    def test_unknown_mounting_orientation_does_not_enable_a_prior(self):
        x = np.array([(i * 100., j * 100.) for i in range(-3, 4) for j in range(6)])
        counts = np.c_[x[:, 0] ** 2 + 1, (x[:, 1] + 100) ** 2, np.ones(len(x)) * 1e5]
        bad = place_pose(x, (True, 0., 0., 0.))
        args = dict(native_a=x, native_b=x, **self.kw)
        default = check_pair(counts, counts, x, bad, **args)
        prior = check_pair(counts, counts, x, bad, mounting_prior=True, **args)
        self.assertEqual(default.chirality, "unverifiable")
        self.assertFalse(default.mounting_prior_applied)
        self.assertFalse(default.automatic_correction)
        np.testing.assert_array_equal(default.corrected_xb, bad)
        self.assertEqual(prior.verdict, "mounting prior correction")
        self.assertEqual(prior.correction_source, "mounting_prior")
        self.assertTrue(prior.mounting_prior_applied)
        self.assertTrue(prior.automatic_correction)
        np.testing.assert_allclose(prior.corrected_xb, x, atol=1e-8)

    def test_series_preserves_decisions_and_does_not_move_inputs(self):
        positions = [self.x.copy(), self.x.copy(), self.x + 10000]
        originals = [x.copy() for x in positions]
        table, reports = check_series([self.counts] * 3, positions, native_a=self.x,
                                       native_b=self.x, **self.kw)
        self.assertEqual(list(table.verdict), ["no better pose found", "not assessable"])
        self.assertEqual(list(table.reason), ["", "insufficient_overlap"])
        for i, r in enumerate(reports):
            for key in ("verdict", "change", "assessable", "reason", "automatic_correction",
                        "apply_correction", "correction_source", "mounting_prior_applied"):
                self.assertEqual(table.iloc[i][key], getattr(r, key))
        for original, after in zip(originals, positions):
            np.testing.assert_array_equal(original, after)

    def test_empty_series_retains_columns_and_mismatched_lengths_raise(self):
        for sections, positions in (([], []), ([self.counts], [self.x])):
            table, reports = check_series(sections, positions)
            self.assertEqual(reports, [])
            self.assertTrue(table.empty)
            self.assertTrue({"reason", "automatic_correction", "mounting_prior_applied"} <= set(table.columns))
        with self.assertRaisesRegex(ValueError, "one coordinate array per section"):
            check_series([self.counts], [])

    def test_invalid_spacing_and_unknown_options_are_not_silently_ignored(self):
        for value in (0, -1, np.nan, np.inf):
            with self.subTest(unit_spacing=value), self.assertRaises(ValueError):
                self.check(self.x, unit_spacing=value)
        with self.assertRaisesRegex(TypeError, "gross_magin"):
            self.check(self.x, gross_magin=0.2)

    def test_analysis_imports_resolve_after_package_split(self):
        analysis = Path(__file__).resolve().parents[1] / "analysis"
        for path in analysis.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                        node.module == "alignqc" or node.module.startswith("alignqc.")):
                    module = importlib.import_module(node.module)
                    for name in node.names:
                        if name.name != "*":
                            with self.subTest(path=path.name, name=name.name):
                                self.assertTrue(hasattr(module, name.name))


if __name__ == "__main__":
    unittest.main()
