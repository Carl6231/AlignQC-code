import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from poisest import _handed, place_pose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import common3d as c3

spec = importlib.util.spec_from_file_location("build_hypothalamus", ROOT / "analysis/19b_build_hypothalamus.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class DevelopmentInputTests(unittest.TestCase):
    def test_large_coordinate_maps_use_finite_rotation_and_reflection_arithmetic(self):
        x = np.random.default_rng(11).uniform(100, 10000, (4964, 2))
        centre = x.mean(0)
        angle = np.deg2rad(73.)
        z = x-centre
        z[:, 0] *= -1
        expected = np.c_[z[:, 0]*np.cos(angle)-z[:, 1]*np.sin(angle),
                          z[:, 0]*np.sin(angle)+z[:, 1]*np.cos(angle)] + centre + [100, -250]
        with np.errstate(all="raise"):
            transformed = place_pose(x, (True, 73., 100., -250.))
            self.assertEqual(_handed(x, transformed), -1)
            T = c3.fit_rigid(x, transformed, True)
            np.testing.assert_allclose(c3.apply(T, x), expected, atol=1e-8)
            np.testing.assert_allclose(c3.apply(T, x[0]), expected[0], atol=1e-8)
        np.testing.assert_allclose(transformed, expected, atol=1e-8)

    def fixture(self):
        rng = np.random.default_rng(3)
        X = rng.uniform(0.1, 20, (24, 156))
        X[:, 139] = np.nan  # Fos missing in every cell; exclude its entire modality.
        a = ad.AnnData(sparse.csr_matrix(X), var=pd.DataFrame(
            index=[f"g{i}" for i in range(135)] + list(builder.SEQUENTIAL_GENES)))
        a.obs["sample_id"] = "1"
        a.obs["cell_id"] = [f"c{i}" for i in range(24)]
        a.obs["cell_class"] = "unused_annotation"
        a.obsm["spatial3d"] = np.c_[rng.uniform(-500, 500, (24, 2)), np.repeat([0.01, 0.06], 12)]
        return a

    def test_preserves_source_and_uses_only_comparable_measured_genes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = self.fixture()
            source = root / "source.h5ad"
            a.write_h5ad(source)
            before = source.read_bytes()
            sec = builder.build(source, root / "prepared", max_cells=8)
            self.assertEqual(sec.n_bins.tolist(), [8, 8])
            self.assertEqual(sec.n_source_cells.tolist(), [12, 12])
            for row in sec.itertuples():
                b = ad.read_h5ad(root / "prepared/data/mHypothalamus/bins100" / f"{row.section}.h5ad")
                self.assertEqual(b.n_vars, 135)
                self.assertNotIn("Fos", b.var_names)
                self.assertFalse(b.uns["reference_is_ground_truth"])
                np.testing.assert_allclose(np.asarray(b.X.sum(1)).ravel(), 10000, rtol=1e-6)
                ids = [int(cell[1:]) for cell in b.obs.cell_id]
                expected = a.X[ids, :135].toarray()
                expected = expected / expected.sum(1, keepdims=True) * 10000
                np.testing.assert_allclose(b.X.toarray(), expected, rtol=1e-6)
                np.testing.assert_allclose(b.obsm["spatial_ref"] / row.units_per_um,
                                           a.obsm["spatial3d"][ids, :2])
            self.assertEqual(source.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                builder.build(source, root / "prepared", max_cells=8)

    def test_missing_values_in_retained_modality_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a = self.fixture()
            a.X.data[0] = np.nan
            source = Path(d) / "bad.h5ad"
            a.write_h5ad(source)
            with self.assertRaisesRegex(ValueError, "no imputation"):
                builder.build(source, Path(d) / "prepared")
            self.assertFalse((Path(d) / "prepared").exists())

    def test_failed_alignment_is_not_replaced_by_identity(self):
        a = self.fixture()[:, :135].copy()
        a.obsm["spatial"] = a.obsm["spatial3d"][:, :2]
        with patch.dict(c3.ALIGNERS, {"failing": lambda A, B: (_ for _ in ()).throw(RuntimeError("solver failed"))}):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                c3.align_rigid("failing", a, a)

    def test_transport_fit_recovers_known_rigid_pose_without_float_warnings(self):
        rng = np.random.default_rng(6)
        xb = rng.normal(size=(537, 2)) * 1800
        theta = 0.7
        expected = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        xa = xb @ expected.T + [400, -750]
        pi = np.diag(rng.uniform(0.1, 1, len(xa)))
        pi /= pi.sum()
        with np.errstate(all="raise"):
            R, t = c3.kabsch_from_pi(xa, xb, pi)
        np.testing.assert_allclose(R, expected, atol=1e-12)
        np.testing.assert_allclose(t, [400, -750], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
