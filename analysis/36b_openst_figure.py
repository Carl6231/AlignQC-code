"""Step 36b: Supplementary Fig. 6 - audit of the published Open-ST lymph-node reconstruction."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "36_openst"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK2, GRID, AXIS, NEUTRAL = "#52514e", "#e1e0d9", "#c3c2b7", "#c3c2b7"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
                     "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "axes.titlelocation": "left"})
R = pd.read_csv(OUT / "pairs.csv")
lab = [f"{a}→{b}" for a, b in zip(R.A, R.B)]
x = np.arange(len(R))
col = {"none": C[0], "fine": C[3], "gross_uncertain": C[1], "gross": "#d03b3b"}
name = {"none": "verified", "fine": "fine shift suggested", "gross_uncertain": "large change, weak evidence (not applied)"}
fig, (a1, a2) = plt.subplots(2, 1, figsize=(120 * MM, 95 * MM), sharex=True, gridspec_kw={"hspace": 0.25})
for ch, g in R.groupby("change"):
    a1.scatter(x[g.index], g.pair_score, color=col[ch], s=22, label=name.get(ch, ch), zorder=3)
a1.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
a1.text(len(R) - 0.5, 0.52, "chance", fontsize=5.5, color=INK2, ha="right")
a1.set_ylim(0.4, 1.0)
a1.set_ylabel("AlignQC pair score")
a1.set_title("a  Published Open-ST lymph-node reconstruction: 18 consecutive section pairs", fontsize=7)
a1.legend(loc="lower left", ncol=3)
a1.grid(axis="y", color=GRID, lw=0.5)
a2.plot(x, R.agree_published, color=NEUTRAL, marker="o", ms=3, lw=0.8, label="published")
m = R.change != "none"
for i in np.flatnonzero(m):
    a2.annotate("", xy=(i, R.agree_corrected[i]), xytext=(i, R.agree_published[i]),
                arrowprops=dict(arrowstyle="->", color=col[R.change[i]], lw=1.2))
    a2.text(i + 0.25, R.agree_corrected[i], f"{R.agree_published[i]:.2f}→{R.agree_corrected[i]:.2f}", fontsize=5.5,
            color=col[R.change[i]], va="center")
a2.set_ylim(0.35, 0.65)
a2.set_ylabel("Cell-type agreement with\nneighbouring section")
a2.set_xticks(x, lab, rotation=90)
a2.set_xlabel("Section pair (section numbers of the original study)")
a2.set_title("b  Independent check: cell-type labels (never seen by AlignQC); arrows, AlignQC's proposals", fontsize=7)
a2.grid(axis="y", color=GRID, lw=0.5)
for e in ("pdf", "png"):
    fig.savefig(OUT / f"figS6_openst.{e}", dpi=300, bbox_inches="tight")
print("wrote figS6_openst")
