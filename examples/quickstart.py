"""AlignQC quick start on synthetic sections (runs in a few seconds, no downloads).

    python examples/quickstart.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import alignqc
from alignqc.plotting import plot_pair
from alignqc.synthetic import make_pair, rigid

# 1. two adjacent sections with known truth (counts + slide coordinates)
p = make_pair(seed=0)
A, B = p["counts_a"], p["counts_b"]

# 2. three "aligner outputs" for B in A's frame: correct, flipped 180 degrees, mirrored
outputs = {"correct": p["truth_b"],
           "rotated 180°": rigid(p["truth_b"], 180, (0, 0)),
           "mirrored": rigid(p["truth_b"], 0, (0, 0), mirror=True)}

fig, axes = plt.subplots(2, 3, figsize=(9, 6))
fig.suptitle("Top: expression support at the aligned positions (blue = high, red = low).  "
             "Bottom: after AlignQC", fontsize=8)
for k, (name, xb) in enumerate(outputs.items()):
    # 3. one call per aligned pair; A and B could equally be AnnData objects with .obsm["spatial"]
    report = alignqc.check_pair(A, B, p["native_a"], xb, native_a=p["native_a"], native_b=p["native_b"])
    print(f"--- {name}\n{report}\n")
    plot_pair(report, p["native_a"], xb, ax=axes[0, k], title=f"{name}: score {report.pair_score:.2f}")
    # 4. use the correction only when AlignQC says so
    fixed = report.corrected_xb if report.automatic_correction else xb
    err = np.median(np.linalg.norm(fixed - p["truth_b"], axis=1))
    after = alignqc.check_pair(A, B, p["native_a"], fixed, native_a=p["native_a"], native_b=p["native_b"])
    plot_pair(after, p["native_a"], fixed, ax=axes[1, k],
              title=("corrected" if report.automatic_correction else "kept")
              + f": score {after.pair_score:.2f}, error {err:.0f} µm")
fig.tight_layout()
fig.savefig("quickstart.png", dpi=150)
print("wrote quickstart.png")
