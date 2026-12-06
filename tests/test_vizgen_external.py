import importlib.util
import contextlib
import io
from pathlib import Path
import sys
import unittest
import warnings
import tempfile

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prepare = module("prepare_vizgen", "29_prepare_vizgen.py")
external = module("vizgen_external", "30_vizgen_external.py")
native = module("stalign_native", "31_stalign_native.py")
holdout = module("prepare_holdout", "32_prepare_holdout_brain.py")
decisions = module("holdout_decisions", "33_holdout_decisions.py")


class ExternalEvaluationTests(unittest.TestCase):
    def test_decision_summary_separates_improvement_from_unresolved_error(self):
        d = pd.DataFrame(dict(dataset=["Zhuang-ABCA-4"]*3, aligner=["fixture"]*3, i=[0, 0, 1], j=[1, 2, 2],
                              reference_kind=["registered_Allen_CCF_coordinates"]*3,
                              chirality=["as aligned", "mirrored fits better", "unverifiable"],
                              reflected_raw_against_reference=[False, True, True], assessable=[True]*3,
                              deviation_raw_um=[1200., 200., 100.], deviation_expression_um=[600., 300., 100.],
                              deviation_mounting_um=[1200., 200., 20.], deviation_combined_um=[600., 300., 20.],
                              expression_change=["gross", "gross", "none"], mounting_prior_applied=[False, False, True],
                              automatic_correction=[True]*3, reflected_expression_against_reference=[False, False, True],
                              reflected_mounting_against_reference=[False, True, False],
                              reflected_combined_against_reference=[False]*3))
        s = decisions.summarize(d).set_index("policy")
        self.assertEqual(s.loc["expression", "n_improved_gt50um"], 1)
        self.assertEqual(s.loc["expression", "n_automatic_residual_gt500um"], 1)
        self.assertEqual(s.loc["expression", "n_worsened_gt50um"], 1)
        self.assertEqual(s.loc["combined", "n_automatic"], 3)
        self.assertEqual(s.loc["combined", "n_improved_gt50um"], 2)
        self.assertEqual(s.loc["combined", "n_chirality_called"], 2)
        self.assertEqual(s.loc["combined", "n_chirality_wrong"], 0)
        d.expression_change = "none"
        d.mounting_prior_applied = False
        d.automatic_correction = False
        empty = decisions.summarize(d)
        self.assertTrue(empty.worsened_fraction_among_automatic.isna().all())
        self.assertTrue(empty.unresolved_fraction_among_automatic.isna().all())

    def test_holdout_builder_keeps_all_sections_and_atlas_reference_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = "Zhuang-ABCA-4"
            raw = root / "data" / dataset / "raw"
            raw.mkdir(parents=True)
            records = []
            for section in range(3):
                for bx, by in [(0, 0), (1, 0), (0, 1)]:
                    for j in range(3):
                        records.append(dict(cell_label=f"c{len(records)}", brain_section_label=f"s{section}",
                                            donor_label=dataset, x=bx/10+.01+j*.005, y=by/10+.01+j*.005,
                                            z=float(section+1)))
            meta = pd.DataFrame(records)
            meta.to_csv(raw / "cell_metadata.csv", index=False)
            ref = meta[["cell_label", "x", "y", "z"]].copy()
            ref.x += .1;ref.y += .2
            ref.to_csv(raw / "ccf_coordinates.csv", index=False)
            a = ad.AnnData(np.tile([1., 2.], (len(meta), 1)),
                           obs=pd.DataFrame(index=meta.cell_label), var=pd.DataFrame(index=["g1", "g2"]))
            a.write_h5ad(raw / "raw.h5ad")
            with contextlib.redirect_stdout(io.StringIO()):
                catalog = holdout.prepare(dataset, root)
            self.assertEqual(catalog.section.tolist(), ["s0", "s1", "s2"])
            np.testing.assert_allclose(catalog.z_um, [1000, 2000, 3000])
            self.assertEqual(catalog.n_bins.tolist(), [3, 3, 3])
            b = ad.read_h5ad(raw.parent / "bins100/s0.h5ad")
            np.testing.assert_allclose(b.X.toarray(), [[3., 6.]]*3)
            np.testing.assert_allclose(b.obsm["spatial_ref"][0], [115, 215])
            self.assertFalse(b.uns["reference_is_ground_truth"])
            self.assertEqual(b.uns["biological_replicate"], dataset)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                holdout.prepare(dataset, root)

    def test_native_posterior_sampling_uses_xy_queries_on_yx_grid(self):
        values = native.sample_posterior(np.array([0., 20.]), np.array([0., 10.]),
                                         np.array([[0., 0.1], [0.4, 0.5]]), np.array([[5., 10.], [-1., 5.]]))
        self.assertAlmostEqual(values[0], 0.25)
        self.assertTrue(np.isnan(values[1]))

    def test_missing_local_neighbourhood_is_reported_without_empty_mean_warnings(self):
        x = np.array([(i*100., j*100.) for i in range(4) for j in range(4)])
        z = np.random.default_rng(0).normal(size=(len(x), 4))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            conf = external.spot_confidence(z, z, x, x+100000, x)
        self.assertTrue(np.isnan(conf["confidence"]).all())
        self.assertTrue(np.isnan(conf["local_rank"]).all())
        self.assertTrue(np.isnan(conf["local_z"]).all())

    def test_binning_preserves_counts_and_pairs_positions_without_using_affine(self):
        xy = np.array([[10, 10], [20, 10], [30, 10], [110, 110], [120, 110], [130, 110],
                       [210, 10], [220, 10], [230, 10], [900, 900]], float)
        table = pd.DataFrame(dict(center_x=xy[:, 0], center_y=xy[:, 1],
                                  STalign_x=xy[:, 0]+50, STalign_y=xy[:, 1]-70,
                                  affine_x=np.nan, affine_y=np.nan, g1=np.arange(10), g2=np.ones(10)))
        a = prepare.bin_table(table, "S2R3", ["g1", "g2"], ("center_x", "center_y"))
        self.assertEqual(a.n_obs, 3)
        np.testing.assert_array_equal(a.X.toarray().sum(0), [36, 9])
        np.testing.assert_array_equal(a.obs.n_cells, [3, 3, 3])
        np.testing.assert_allclose(a.obsm["published_stalign"]-a.obsm["spatial"], [[50, -70]]*3)
        self.assertNotIn("spatial_ref", a.obsm)
        self.assertNotIn("affine", a.obsm)
        self.assertFalse(a.uns["reference_is_ground_truth"])

    def test_exported_pose_uses_tissue_centre_for_distinct_landmark_set(self):
        x = np.array([[0, 0], [700, 20], [250, 400], [140, 180]], float)
        landmarks = np.array([[80, 200], [160, 90]], float)
        pose = (True, 73., 100., -250.)
        R, t = external.pose_transform(x, pose)
        np.testing.assert_allclose(external.c3.apply((R, t), x), external.place_pose(x, pose), atol=1e-10)
        c = x.mean(0)
        mirrored = landmarks.copy();mirrored[:, 0] = 2*c[0]-mirrored[:, 0]
        angle = np.deg2rad(73)
        rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        expected = (mirrored-c)@rot.T+c+[100,-250]
        np.testing.assert_allclose(external.c3.apply((R, t), landmarks), expected, atol=1e-10)

    def test_unobserved_scores_remain_missing(self):
        self.assertTrue(np.isnan(external.finite_mean([np.nan, np.inf])))
        self.assertEqual(external.finite_mean([1., np.nan, 3.]), 2.)


if __name__ == "__main__":
    unittest.main()
