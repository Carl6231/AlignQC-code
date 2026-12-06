import unittest

import numpy as np

from alignqc import audit, place_pose, pose_audit, shared_embedding


class AuditDecisionTests(unittest.TestCase):
    def setUp(self):
        x = np.array([(i * 100.0, j * 100.0) for i in range(5) for j in range(4)])
        self.x = np.delete(x, [0, 1, 4], axis=0)
        self.z = np.eye(len(self.x))
        self.kw = dict(angles=(0, 90, 180, 270), steps=(), sigma=30.0, radius=65.0,
                       n_null=30, n_boot=32, self_symmetry=False)

    def test_unchanged_does_not_mean_verified(self):
        p = pose_audit(self.z, self.z, self.x, self.x, **self.kw)
        self.assertEqual(p["verdict"], "no better pose found")
        self.assertEqual(p["change"], "none")
        self.assertTrue(p["assessable"])
        self.assertFalse(p["automatic_correction"])
        self.assertEqual(p["improvement"], 0)
        np.testing.assert_array_equal(p["best_pose_xb"], self.x)

    def test_planted_half_turn_is_corrected(self):
        xb = place_pose(self.x, (False, 180.0, 0.0, 0.0))
        p = pose_audit(self.z, self.z, self.x, xb, **self.kw)
        self.assertEqual(p["change"], "gross")
        self.assertTrue(p["automatic_correction"])
        np.testing.assert_allclose(p["best_pose_xb"], self.x, atol=1e-8)
        self.assertAlmostEqual(p["improvement"], p["selected_score"] - p["current_score"])

    def test_no_overlap_abstains_instead_of_verifying(self):
        xb = self.x + 10000.0
        p = pose_audit(self.z, self.z, self.x, xb, **self.kw)
        self.assertEqual(p["verdict"], "not assessable")
        self.assertEqual(p["reason"], "insufficient_overlap")
        self.assertEqual(p["change"], "none")
        self.assertEqual(p["current_overlap"], 0)
        np.testing.assert_array_equal(p["best_pose_xb"], xb)

    def test_disjoint_expression_programs_do_not_get_an_automatic_move(self):
        z = np.eye(2 * len(self.x))
        kw = {**self.kw, "angles": (0,)}
        with np.errstate(all="raise"):
            p = pose_audit(z[:len(self.x)], z[len(self.x):], self.x, self.x, **kw)
        self.assertEqual(p["reason"], "insufficient_expression_support")
        self.assertEqual(p["change"], "none")
        self.assertEqual(p["chirality"], "unverifiable")

    def test_constant_expression_cannot_trigger_mounting_prior(self):
        z = np.ones((len(self.x), 3))
        xb = place_pose(self.x, (True, 0.0, 0.0, 0.0))
        p = audit(z, z, self.x, xb, self.x, native_a=self.x, **self.kw)
        self.assertEqual(p["reason"], "uninformative_expression")
        self.assertFalse(p["mounting_prior_applied"])
        self.assertFalse(p["automatic_correction"])
        np.testing.assert_array_equal(p["best_pose_xb"], xb)

    def test_mounting_prior_uses_relative_handedness(self):
        x = np.array([(i * 100.0, j * 100.0) for i in range(-2, 3) for j in range(4)])
        z = np.c_[x[:, 0] ** 2 / 40000, x[:, 1] / 300, np.ones(len(x))]
        mirrored = place_pose(x, (True, 0.0, 0.0, 0.0))
        p = audit(z, z, x, mirrored, x, native_a=x, **self.kw)
        self.assertEqual(p["chirality"], "unverifiable")
        self.assertTrue(p["mounting_prior_applied"])
        np.testing.assert_allclose(p["best_pose_xb"], x, atol=1e-8)
        self.assertEqual(p["correction_source"], "mounting_prior")
        self.assertAlmostEqual(p["improvement"], p["selected_score"] - p["current_score"])
        # Reflecting the common frame changes neither the relative orientation nor the decision.
        q = audit(z, z, mirrored, mirrored, x, native_a=x, **self.kw)
        self.assertFalse(q["reflected_input"])
        self.assertFalse(q["mounting_prior_applied"])

    def test_invalid_coordinates_raise_and_line_geometry_abstains(self):
        bad = self.x.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pose_audit(self.z, self.z, self.x, bad, **self.kw)
        line = self.x.copy()
        line[:, 1] = 0
        p = pose_audit(self.z, self.z, self.x, line, **self.kw)
        self.assertEqual(p["reason"], "degenerate_geometry")

    def test_small_and_constant_count_matrices_are_safe_and_read_only(self):
        import anndata as ad

        counts = np.tile(np.array([1.0, 2.0, 3.0]), (len(self.x), 1))
        A = ad.AnnData(counts.copy())
        with np.errstate(all="raise"):
            za, zb = shared_embedding(A, A.copy(), self.x, self.x)
        np.testing.assert_array_equal(za, 0)
        np.testing.assert_array_equal(zb, 0)
        np.testing.assert_array_equal(A.X, counts)
        B = A.copy()
        B.var_names = ["different1", "different2", "different3"]
        with self.assertRaisesRegex(ValueError, "no shared genes"):
            shared_embedding(A, B, self.x, self.x)


if __name__ == "__main__":
    unittest.main()
