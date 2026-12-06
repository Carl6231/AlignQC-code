import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from evaluation_io import read_cache, settings, write_csv


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluation = load("evaluate_all", "13_evaluate_all.py")
calibration = load("calibration", "18_calibration.py")


def fixture(root):
    x = np.array([(i * 100., j * 100.) for i in range(6) for j in range(5)])
    x = np.delete(x, [0, 1, 5], axis=0)
    X = np.c_[10 + x[:, 0] / 10, 5 + x[:, 1] / 8,
              8 + (x[:, 0] - x[:, 1]) ** 2 / 1000, np.ones(len(x)) * 10]
    genes = ["g1", "g2", "g3", "g4"]
    for dataset, folder in (("DLPFC", "h5ad"), ("AllenMERFISH", "bins100"),
                            ("Zhuang-ABCA-1", "bins100"), ("Zhuang-ABCA-3", "bins100")):
        bins = root / "data" / dataset / folder
        bins.mkdir(parents=True)
        for sid in ("001", "002"):
            a = ad.AnnData(sparse.csr_matrix(X), var=pd.DataFrame(index=genes))
            a.obsm["spatial"] = x.copy()
            a.obsm["spatial_ref"] = x + [0, 10]
            a.uns["microns_per_pixel"] = 1.
            a.obs["layer"] = np.where(x[:, 0] < 300, "L1", "L2")
            a.write_h5ad(bins / f"{sid}.h5ad")
    for al in evaluation.DLPFC_SETS:
        folder = root / "results" / al / "pairs"
        folder.mkdir(parents=True)
        np.savez(folder / "001_002.npz", xa=x, xb=x)
    (root / "results/02_paste/hvg.txt").write_text("\n".join(genes))
    pd.DataFrame([dict(A="001", B="002", type="synthetic_pair")]).to_csv(root / "results/02b_fgw/pairs.csv", index=False)
    oracle = root / "results/05_oracle"
    oracle.mkdir()
    pd.DataFrame([dict(A="001", B="002", Q_oracle=1.)]).to_csv(oracle / "oracle.csv", index=False)
    for al in evaluation.ALLEN_SETS:
        folder = root / "results/07_allen_align/aligned" / al
        folder.mkdir(parents=True)
        np.savez(folder / "001__002.npz", xa=x, xb=x, xb_ref=x + [0, 10])
    pd.DataFrame([dict(A="001", B="002")]).to_csv(root / "results/07_allen_align/pair_list.csv", index=False)
    for ds, version in calibration.GRAPH_DIR.items():
        catalog = root / "results" / ("06_allen_data" if ds == "AllenMERFISH" else f"15_{ds}")
        catalog.mkdir()
        sec = pd.DataFrame([dict(idx=i, section=sid, z_um=i * 200., n_bins=len(x))
                            for i, sid in enumerate(("001", "002"))])
        # Section names need a nonnumeric prefix because the legacy graph catalogue reads them as strings.
        bins = root / "data" / ds / "bins100"
        for sid in ("001", "002"):
            (bins / f"{sid}.h5ad").replace(bins / f"s{sid}.h5ad")
        sec["section"] = ["s001", "s002"]
        sec.to_csv(catalog / "sections.csv", index=False)
        graph = root / "results" / f"16_graph_{ds}_{version}"
        (graph / "edges").mkdir(parents=True)
        sec.to_csv(graph / "sections.csv", index=False)
        rows = []
        for al in calibration.c3.ALIGNERS:
            rows.append(dict(aligner=al, i=0, j=1))
            np.savez(graph / "edges" / f"{al}__000_001.npz", R_raw=np.eye(2), t_raw=np.zeros(2))
        pd.DataFrame(rows).to_csv(graph / "edges.csv", index=False)
    # Allen pair IDs and files must match the shared binned sections used by the graph.
    pd.DataFrame([dict(A="s001", B="s002")]).to_csv(root / "results/07_allen_align/pair_list.csv", index=False)
    for al in evaluation.ALLEN_SETS:
        folder = root / "results/07_allen_align/aligned" / al
        (folder / "001__002.npz").replace(folder / "s001__s002.npz")


class EvaluationRerunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        fixture(self.root)
        saved = (calibration.ROOT, calibration.OUT, calibration.MOUNTING_PRIOR, calibration.MIN_SECTION_BINS)
        old_c3_root = calibration.c3.ROOT
        self.addCleanup(setattr, calibration.c3, "ROOT", old_c3_root)
        self.addCleanup(calibration.configure, *saved)

    def run_silently(self, fn, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(argv)

    def args(self, output):
        return ["--data-root", str(self.root), "--output", str(output)]

    def test_six_aligner_evaluation_runs_and_resumes_without_touching_inputs(self):
        out = self.root / "eval"
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.run_silently(evaluation.main, self.args(out))
        dl, al = pd.read_csv(out / "dlpfc.csv", dtype={"A": str}), pd.read_csv(out / "allen.csv")
        self.assertEqual((len(dl), len(al)), (6, 6))
        self.assertEqual(set(dl.A), {"001"})
        self.assertTrue((out / "fig_main.png").is_file())
        self.assertTrue(dl.reference_kind.eq("manual_cortical_layer_labels").all())
        self.assertTrue(al.reference_kind.eq("registered_Allen_CCF_coordinates").all())
        with patch.object(evaluation, "label_free", side_effect=AssertionError("should reuse validated cache")):
            self.run_silently(evaluation.main, self.args(out))
        for p, content in before.items():
            self.assertEqual(p.read_bytes(), content, str(p))

    def test_missing_aligner_stops_before_any_output(self):
        (self.root / "results/02f_slat/pairs/001_002.npz").unlink()
        for fn, suffix in ((evaluation.main, "eval"), (calibration.main, "cal")):
            out = self.root / suffix
            with self.subTest(script=suffix), self.assertRaises(FileNotFoundError):
                self.run_silently(fn, self.args(out) + (["--min-section-bins", "0"] if suffix == "cal" else []))
            self.assertFalse(out.exists())

    def test_invalid_oracle_stops_before_output(self):
        path = self.root / "results/05_oracle/oracle.csv"
        d = pd.read_csv(path)
        d["Q_oracle"] = 0.
        d.to_csv(path, index=False)
        out = self.root / "eval"
        with self.assertRaisesRegex(ValueError, "Q_oracle"):
            evaluation.main(self.args(out))
        self.assertFalse(out.exists())

    def test_calibration_separates_automatic_results_and_reuses_only_its_tasks(self):
        out = self.root / "cal"
        args = self.args(out) + ["--min-section-bins", "0"]
        self.run_silently(calibration.main, args)
        d = pd.read_csv(out / "audits.csv")
        self.assertEqual(len(d), 21)
        self.assertFalse(d.mounting_prior_enabled.any())
        self.assertNotIn("mHypothalamus", set(d.dataset))
        kept = d.loc[~d.automatic_correction]
        np.testing.assert_array_equal(kept.reference_after_automatic, kept.reference_before)
        with patch.object(calibration, "audit", side_effect=AssertionError("should reuse validated cache")):
            self.run_silently(calibration.main, args)
        original = (out / "audits.csv").read_bytes()
        (out / "parts/unrelated.csv").write_text("unrelated\n1\n")
        with self.assertRaisesRegex(ValueError, "another task set"):
            calibration.main(args)
        self.assertEqual((out / "audits.csv").read_bytes(), original)

    def test_spawned_workers_receive_the_explicit_data_root_and_policy(self):
        out = self.root / "spawn"
        graph_version = "v0.6.0.dev0_raw"
        for ds, old in calibration.GRAPH_DIR.items():
            (self.root / "results" / f"16_graph_{ds}_{old}").rename(
                self.root / "results" / f"16_graph_{ds}_{graph_version}")
        result = subprocess.run([sys.executable, str(ROOT / "analysis/18_calibration.py"), "2",
                                 *self.args(out), "--min-section-bins", "0", "--mounting-prior",
                                 "--graph-version", graph_version],
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        d = pd.read_csv(out / "audits.csv")
        self.assertEqual(len(d), 21)
        self.assertTrue(d.source_root.eq(str(self.root.resolve())).all())
        self.assertTrue(d.mounting_prior_enabled.all())
        self.assertTrue(d.source_graph_version.eq(graph_version).all())
        with self.assertRaisesRegex(ValueError, "policy differ"):
            calibration.main(self.args(out) + ["--min-section-bins", "0", "--graph-version", graph_version])

    def test_missing_graph_edge_is_not_a_complete_series(self):
        source = self.root / "results/16_graph_AllenMERFISH_v0.3.1/edges.csv"
        pd.read_csv(source).iloc[:2].to_csv(source, index=False)
        out = self.root / "cal"
        with self.assertRaisesRegex(ValueError, "all three aligners"):
            calibration.main(self.args(out) + ["--min-section-bins", "0"])
        self.assertFalse(out.exists())

    def test_missing_labels_remain_unevaluable(self):
        x = np.array([[0., 0.], [100., 100.]])
        missing = np.array([None, None])
        labels = np.array(["L1", "L2"])
        for module in (evaluation, calibration):
            self.assertTrue(np.isnan(module.q_layers(x, missing, x, labels)))
            self.assertTrue(np.isnan(module.q_layers(x, labels, x, missing)))
        self.assertTrue(np.isnan(evaluation.nn_acc(x, missing, x, labels)))

    def test_cache_rejects_legacy_rows_and_duplicate_ids(self):
        path = self.root / "cache.csv"
        row = dict(A="001", B="002", assessable=True, automatic_correction=False, **settings(self.root))
        pd.DataFrame([row, row]).to_csv(path, index=False)
        args = (path, ("A", "B"), {("001", "002")}, ("assessable",), settings(self.root))
        with self.assertRaisesRegex(ValueError, "cache rows"):
            read_cache(*args)
        pd.DataFrame([dict(A="001", B="002", assessable=True)]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "legacy cache"):
            read_cache(*args)
        write_csv(pd.DataFrame([row]), path)
        self.assertEqual(len(read_cache(*args)), 1)
        self.assertFalse(path.with_name("cache.csv.tmp").exists())

    def test_summary_excludes_centered_layouts_and_counts_abstentions(self):
        rows = [dict(dataset="Allen pairs", reference_kind="registered_Allen_CCF_coordinates", assessable=False,
                     reason="insufficient_overlap", chirality="unverifiable", mirrored=False,
                     automatic_correction=False, correction_source="none", change="none",
                     reference_before=1000., reference_after_candidate=1000., reference_after_automatic=1000.,
                     reference_higher_is_better=False),
                dict(dataset="mHypothalamus", reference_kind="per_section_centered_coordinates", assessable=True,
                     reason="", chirality="as aligned", mirrored=False, automatic_correction=True,
                     correction_source="expression", change="gross", reference_before=1000.,
                     reference_after_candidate=0., reference_after_automatic=0., reference_higher_is_better=False)]
        text = calibration.summarize(pd.DataFrame(rows))
        self.assertIn("descriptive-only layouts: 1", text)
        self.assertIn("Assessable: 0/1", text)
        self.assertIn("Handedness calls: 0", text)
        self.assertIn("insufficient_overlap", text)
        self.assertNotIn("improved=1", text)


if __name__ == "__main__":
    unittest.main()
