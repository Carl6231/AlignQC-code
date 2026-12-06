import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1]/"analysis/43_cluster_dependence.py"
spec = importlib.util.spec_from_file_location("cluster_dependence",PATH)
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)


class ClusterDependenceTests(unittest.TestCase):
    def test_cross_donor_rows_connect_both_donors_and_are_deleted_with_either(self):
        d=pd.DataFrame(dict(dataset=["DLPFC","DLPFC","Allen pairs","AllenMERFISH"],
                            A=["a","a","x","0"],B=["a","b","y","1"]))
        result=cluster.assign_subjects(d,{"a":"one","b":"two"})
        self.assertEqual(result.block.nunique(),2)
        self.assertEqual(result.within_subject.tolist(),[True,False,True,True])
        self.assertEqual(len(cluster.delete_subject(result,"DLPFC-one")),2)
        self.assertEqual(len(cluster.delete_subject(result,"DLPFC-two")),3)

    def test_exact_bootstrap_composition_probabilities_and_discrete_quantiles(self):
        draws=list(cluster.cluster_draws(2))
        self.assertEqual([tuple(c) for c,p in draws],[(0,2),(1,1),(2,0)])
        np.testing.assert_allclose([p for c,p in draws],[.25,.5,.25])
        self.assertAlmostEqual(sum(p for c,p in cluster.cluster_draws(6)),1.)
        self.assertEqual(len(list(cluster.cluster_draws(6))),462)
        self.assertEqual(cluster.weighted_quantile([0,1,2],[.25,.5,.25],.025),0)
        self.assertEqual(cluster.weighted_quantile([0,1,2],[.25,.5,.25],.975),2)

    def test_weighted_interventions_match_explicit_cluster_replication(self):
        d=pd.DataFrame(dict(dataset=["x"]*4,aligner=["m"]*4,A=["0","1","2","3"],B=["a"]*4,
                            gain=[.4,.3,.2,.1],change=["none","gross","gross","none"],
                            truth_higher_is_better=[False]*4,truth_before=[1000.,1000.,100.,100.],
                            truth_after=[1000.,100.,200.,100.],naive_truth=[2000.,100.,0.,200.],
                            fail_thr=[500.]*4,failed_before=[True,True,False,False]))
        for score in cluster.SCORES:d[score]=[.1,.2,.8,.9]
        weights=np.array([2,2,1,1])
        result=cluster.statistics(d,weights)
        expanded=d.iloc[np.repeat(np.arange(len(d)),weights)].reset_index(drop=True)
        expected=cluster.statistics(expanded)
        self.assertEqual(result["accepted_each"],3)
        self.assertEqual(result["worsened_alignqc"],1)
        self.assertEqual(result["worsened_cosine"],2)
        for key in expected:self.assertAlmostEqual(result[key],expected[key],msg=key)
        d["change"]="none"
        empty=cluster.statistics(d)
        self.assertEqual(empty["harm_rate_alignqc"],0)
        self.assertTrue(np.isnan(empty["conditional_harm_alignqc"]))


if __name__=="__main__":
    unittest.main()
