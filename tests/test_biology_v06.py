import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


allen = load("41_allen_biology_v06")
with patch.dict(sys.modules,{"requests":None,"get_validation_data":None}):
    fly = load("42_flysta_biology_v06")


class BiologyTests(unittest.TestCase):
    def test_majority_ties_and_outside_atlas_are_explicit(self):
        cells = pd.DataFrame({"bin_key":["a","a","b","b","b"], "region":["PAL","STR","PAL","STR","STR"]})
        self.assertEqual(allen.majority_labels(cells,"region").to_dict(),{"a":"PAL","b":"STR"})
        result = allen.assign(np.array([[0,0],[500,0]]),np.array(["PAL","STR"]),np.array([[20,0],[490,0],[1000,0]]))
        self.assertEqual(result.tolist(),["PAL","STR","outside"])

    def test_wrong_region_assignments_change_markers_without_changing_expression(self):
        expression = np.r_[np.tile([10.,0.,2.],(40,1)),np.tile([0.,10.,2.],(40,1))]
        original = expression.copy()
        labels = np.array(["PAL"]*40+["STR"]*40)
        self.assertEqual(allen.markers(expression,labels,["PAL"],top=1)["PAL"],[0])
        self.assertEqual(allen.markers(expression,labels[::-1],["PAL"],top=1)["PAL"],[1])
        np.testing.assert_array_equal(expression,original)

    def test_continuity_and_label_agreement_use_fixed_evaluation_cells(self):
        x = np.array([[0.,0.],[1.,0.],[2.,0.]])
        np.testing.assert_allclose(fly.correlation(x,x),[1,0],atol=1e-10)
        np.testing.assert_allclose(fly.correlation(x,-x),[-1,0],atol=1e-10)
        indices = {0.:np.array([0,1]),1.:np.array([2,3])}
        positions = np.array([[0.,0.],[100.,0.],[0.,0.],[100.,0.]])
        labels = np.array(["gut","brain","gut","brain"])
        good = fly.tissue_metrics(positions,labels,indices,[(0.,1.)],1.)
        positions[2:] = positions[2:][::-1]
        bad = fly.tissue_metrics(positions,labels,indices,[(0.,1.)],1.)
        self.assertEqual(good.tissue_agreement.iloc[0],1.)
        self.assertEqual(bad.tissue_agreement.iloc[0],0.)


if __name__ == "__main__":
    unittest.main()
