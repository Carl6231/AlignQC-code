"""Independent checks of step 60 (verification only; no rule, threshold or result is changed).

1. Recount the main table from placements.csv with separate code.
2. Which placements did each policy move, and do AlignQC and similarity (same number of moves) pick the same ones?
3. Floor of the reference: deviation of the best possible rigid placement of each consecutive pair (the registration
   to the atlas is non-rigid, so even a perfect rigid placement is not at zero).
4. Where the extra repairs of the similarity threshold come from, by size of the error before.

python analysis/tools/check_step60.py --data-root D:/lizhenhan/AlignQC
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    c3.ROOT = args.data_root.resolve()
    out = ROOT / "results/60_barseq_locked_test_v0.6"
    P = pd.read_csv(out / "placements.csv")
    thr = float(pd.read_csv(ROOT / "results/34_baselines/naive/naive.csv", usecols=["naive_tuned_threshold"]).naive_tuned_threshold.iloc[0])
    P["gain"] = P.naive_best - P.naive_current
    lines = []
    for k in (1, 2):
        S = P[P.k == k]
        a_moved = S.expression_change == "gross"
        a_after = S.candidate.where(a_moved, S.before)
        s_moved = S.gain > thr
        s_after = S.naive_after.where(s_moved, S.before)
        for name, moved, after in (("AlignQC", a_moved, a_after), ("similarity threshold", s_moved, s_after)):
            lines.append(f"k={k} {name}: moved {int(moved.sum())}, improved {int((moved & (after < S.before - 50)).sum())}, worsened {int((moved & (after > S.before + 50)).sum())}, "
                         f"repaired {int(((S.before > 500) & (after <= 500)).sum())}, harmed {int(((S.before <= 500) & (after > 500)).sum())}, left {int((after > 500).sum())}")
        lines.append(f"k={k}: AlignQC moves also moved by the similarity threshold: {int((a_moved & s_moved).sum())} of {int(a_moved.sum())}; "
                     f"moved by similarity only: {int((s_moved & ~a_moved).sum())}, of which AlignQC called the change fine: {int((s_moved & ~a_moved & (S.expression_change == 'fine')).sum())}, "
                     f"uncertain: {int((s_moved & ~a_moved & (S.expression_change == 'gross_uncertain')).sum())}, none: {int((s_moved & ~a_moved & (S.expression_change == 'none')).sum())}")
        only = S[s_moved & ~a_moved]
        lines.append(f"k={k}: similarity-only moves, error before (um): {only.before.describe().round(0).to_dict()}")
        lines.append(f"k={k}: similarity-only moves, change in deviation (um): {(only.naive_after - only.before).describe().round(0).to_dict()}")
        for lo, hi in ((500, 750), (750, 1000), (1000, np.inf)):
            b = (S.before > lo) & (S.before <= hi)
            lines.append(f"k={k}: errors of {lo}-{hi} um before: {int(b.sum())}; no longer above 500 um after AlignQC {int((b & (a_after <= 500)).sum())}, after similarity threshold {int((b & (s_after <= 500)).sum())}")
    floor = []
    for brain in P.brain.unique():
        dataset = f"BARseq-{brain}"
        sec = c3.sections(dataset, min_bins=1400)
        for i in range(len(sec) - 1):
            A, B = c3.load(dataset, sec, i), c3.load(dataset, sec, i + 1)
            GA = c3.fit_rigid(A.obsm["spatial"], A.obsm["spatial_ref"], True)
            GB = c3.fit_rigid(B.obsm["spatial"], B.obsm["spatial_ref"], True)
            own = float(np.median(np.linalg.norm(c3.apply(GB, B.obsm["spatial"]) - B.obsm["spatial_ref"], axis=1)))
            a_own = float(np.median(np.linalg.norm(c3.apply(GA, A.obsm["spatial"]) - A.obsm["spatial_ref"], axis=1)))
            floor.append(dict(brain=brain, i=i, j=i + 1, floor_moving_um=own, floor_reference_um=a_own))
    F = pd.DataFrame(floor)
    F.to_csv(out / "check_rigid_floor.csv", index=False)
    lines.append(f"rigid floor of the moving section (best rigid map of a section to its own registered positions), consecutive pairs: {F.floor_moving_um.describe().round(0).to_dict()}")
    lines.append(f"sections whose own rigid floor exceeds 300 um: {int((F.floor_moving_um > 300).sum())} of {len(F)}; exceeds 500 um: {int((F.floor_moving_um > 500).sum())}")
    M = P[P.k == 1].merge(F, on=["brain", "i", "j"])
    left = M[(M.candidate.where(M.expression_change == "gross", M.before)) > 500]
    lines.append(f"k=1: gross errors left by AlignQC: {len(left)}; their moving-section rigid floor (um): {left.floor_moving_um.describe().round(0).to_dict()}; "
                 f"their error before (um): {left.before.describe().round(0).to_dict()}")
    lines.append(f"k=1: of these, floor of moving or reference section above 250 um: {int(((left.floor_moving_um > 250) | (left.floor_reference_um > 250)).sum())}")
    text = "\n".join(lines)
    print(text)
    (out / "check_step60.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
