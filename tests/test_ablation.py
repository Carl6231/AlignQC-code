import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
spec = importlib.util.spec_from_file_location("graph_ablation", ROOT / "analysis" / "26_graph_ablation.py")
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


class AblationWorkflowTests(unittest.TestCase):
    def test_geometry_prior_uses_no_expression_candidate(self):
        x = np.array([[-400, -100], [600, -100], [500, 100], [-300, 200]], float)
        raw = (np.diag([-1., 1.]), np.array([90., 20.]))
        result = dict(current_score=0.5, expression_change="none", mounting_prior_applied=False,
                      automatic_correction=False, change="none")
        transforms, scores = ablation.edge_variants(raw, x, result)
        self.assertGreater(np.linalg.det(transforms["geometry"][0]), 0)
        np.testing.assert_allclose(transforms["raw"][0], raw[0])
        self.assertTrue(np.isnan(scores["geometry"]))

    def test_cached_edges_complete_all_policies_without_mutating_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bins = root / "data" / "AllenMERFISH" / "bins100"
            catalog = root / "results" / "06_allen_data"
            source = root / "old_graph"
            for d in (bins, catalog, source / "edges"):
                d.mkdir(parents=True)
            x = np.array([(i * 100.0, j * 100.0) for i in range(4) for j in range(4)])
            X = np.c_[10 + x[:, 0] / 10, 5 + x[:, 1] / 8,
                      8 + (x[:, 0] - x[:, 1]) ** 2 / 1000, np.ones(len(x)) * 10]
            records = []
            for i in range(3):
                a = ad.AnnData(sparse.csr_matrix(X), var=pd.DataFrame(index=["g1", "g2", "g3", "g4"]))
                a.obs_names = [f"s{i}_{j}" for j in range(len(x))]
                a.obsm["spatial"] = x.copy()
                a.obsm["spatial_ref"] = x.copy()
                a.write_h5ad(bins / f"s{i}.h5ad")
                records.append({"idx": i, "section": f"s{i}", "z_um": i * 200.0, "n_bins": len(x)})
            pd.DataFrame(records).to_csv(catalog / "sections.csv", index=False)
            pd.DataFrame(records).to_csv(source / "sections.csv", index=False)
            edges = []
            for i, j in ((0, 1), (1, 2), (0, 2)):
                R, t = np.eye(2), np.zeros(2)
                if (i, j) == (0, 1):
                    R, t = np.diag([-1.0, 1.0]), np.array([300.0, 0.0])
                np.savez(source / "edges" / f"fixture__{i:03d}_{j:03d}.npz", R_raw=R, t_raw=t)
                edges.append({"aligner": "fixture", "i": i, "j": j})
            pd.DataFrame(edges).to_csv(source / "edges.csv", index=False)
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            original_root = ablation.c3.ROOT
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    ablation.main(["--dataset", "AllenMERFISH", "--data-root", str(root),
                                   "--source-graph", str(source), "--output", str(root / "new_results"),
                                   "--min-section-bins", "0", "--n-boot", "32"])
            finally:
                ablation.c3.ROOT = original_root
            result = pd.read_csv(root / "new_results" / "sections.csv")
            self.assertEqual(set(result.policy), {"chain_raw", *ablation.POLICIES})
            self.assertEqual(len(result), 3 * (len(ablation.POLICIES) + 1))
            self.assertTrue(np.isfinite(result.reference_deviation_um).all())
            self.assertEqual(len(pd.read_csv(root / "new_results" / "graph_diagnostics.csv")), len(ablation.POLICIES))
            audited = pd.read_csv(root / "new_results" / "edges.csv")
            self.assertEqual(len(audited), 3)
            self.assertTrue(audited.reflected_input.any())
            self.assertTrue(audited.reflected_raw_against_reference.any())
            self.assertTrue(audited.reference_relative_handedness.eq(1).all())
            self.assertEqual(int(result.is_anchor.sum()), len(ablation.POLICIES)+1)
            for p, content in before.items():
                self.assertEqual(p.read_bytes(), content, str(p))


if __name__ == "__main__":
    unittest.main()
