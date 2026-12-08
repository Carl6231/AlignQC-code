import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from poisest import pose_audit

spec = importlib.util.spec_from_file_location("conformal_holdout", ROOT / "analysis/40_conformal_holdout.py")
holdout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(holdout)


class ConformalHoldoutTests(unittest.TestCase):
    def test_symmetry_matches_the_original_audit_rng_and_search(self):
        rng = np.random.default_rng(21)
        xa, xb = rng.normal(size=(34,2))*300, rng.normal(size=(29,2))*300
        za, zb = rng.normal(size=(34,5)), rng.normal(size=(29,5))
        expected = pose_audit(za, zb, xa, xb, n_boot=1)["self_symmetry"]
        self.assertAlmostEqual(holdout.self_symmetry(zb, xa, xb), expected, places=12)

    def test_crc_and_pose_set_are_distinct_frozen_rules(self):
        frozen = dict(crc_margin=.0872497704315886, shipped_crc_margin=.0872,
                      symmetry_bins={k:{"q":q} for k,q in [("<0.8",0.),("0.8-0.9",.0053),(">=0.9",.024)]},
                      policies=list(holdout.POLICIES))
        c = [dict(cand=0, score=.9, is_current=False), dict(cand=1, score=.89, is_current=False),
             dict(cand=2, score=.8, is_current=True)]
        decision = {r["policy"]:r for r in holdout.choose(c,.95,frozen)}
        self.assertTrue(decision["crc_full_precision"]["accepted"])
        self.assertFalse(decision["symmetry_pose_set"]["accepted"])
        self.assertFalse(decision["crc_and_singleton"]["accepted"])
        self.assertEqual(decision["symmetry_pose_set"]["set_size"],2)
        near = [dict(cand=0, score=.88722, is_current=False),dict(cand=1,score=.8,is_current=True)]
        decision = {r["policy"]:r for r in holdout.choose(near,.75,frozen)}
        self.assertFalse(decision["crc_full_precision"]["accepted"])
        self.assertTrue(decision["crc_shipped_precision"]["accepted"])

    def test_risk_denominators_and_zero_acceptance_remain_distinct(self):
        d = pd.DataFrame(dict(aligner=["fgw_correct"]*4, policy=["crc"]*4,
                              accepted=[True,True,False,False], deviation_before_um=[1000.]*4,
                              deviation_after_um=[100.,1200.,1000.,1000.]))
        s = holdout.summarize(d).iloc[0]
        self.assertEqual((s.moves,s.improved,s.worsened),(2,1,1))
        self.assertEqual(s.harm_per_output,.25)
        self.assertEqual(s.harm_per_accepted,.5)
        d["accepted"]=False;d["deviation_after_um"]=d.deviation_before_um
        s = holdout.summarize(d).iloc[0]
        self.assertEqual(s.harm_per_output,0.)
        self.assertTrue(np.isnan(s.harm_per_accepted))


if __name__ == "__main__":
    unittest.main()
