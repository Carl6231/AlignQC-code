"""Step 04: does the label-free pair score predict real alignment quality?

Pair score = mean of (global confidence, local rank) over spots.

24 real alignments: 12 from paste-bio 1.4.0 as installed today (several silent failures)
and 12 from the same objective solved correctly (step 02b). Ground truth quality =
fraction of B spots whose nearest A spot has the same manual layer (nn_layer_accuracy).
Outputs: results/04_natural_failures_<version>/{pairs_combined.csv, global_alternatives.csv, *.png}
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION  # noqa: E402

BENCH = ROOT / "results" / f"03_benchmark_{VERSION}"
OUT = ROOT / "results" / f"04_natural_failures_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
SETS = {"02_paste": "PASTE 1.4.0 (as installed)", "02b_fgw": "PASTE objective, correct solver",
        "02c_paste2": "PASTE2 (s=0.8)"}
SETS = {k: v for k, v in SETS.items()
        if (BENCH / k / "pair_scores.csv").exists()}

frames = []
for key, label in SETS.items():
    truth = pd.read_csv(ROOT / "results" / key / "pairs.csv", dtype={"A": str, "B": str})
    score = pd.read_csv(BENCH / key / "pair_scores.csv", dtype={"A": str, "B": str})
    score = score[score["condition"] == "reference"]
    m = truth.merge(score, on=["A", "B", "type"])
    m["aligner"] = label
    m["pair_score"] = (m["mean_conf"] + m["mean_local_rank"]) / 2
    frames.append(m[["aligner", "A", "B", "type", "nn_layer_accuracy", "pi_layer_accuracy", "pair_score",
                     "mean_conf", "mean_local_rank", "mean_gain", "median_offset_x", "median_offset_y"]])
df = pd.concat(frames, ignore_index=True)
df.to_csv(OUT / "pairs_combined.csv", index=False)
pd.set_option("display.width", 200)
print(df.sort_values("pair_score").round(3).to_string(index=False))

ORACLE = ROOT / "results" / "05_oracle" / "quality_by_aligner.csv"
if ORACLE.exists():
    oq = pd.read_csv(ORACLE, dtype={"A": str, "B": str})
    oq["aligner"] = oq["set"].map(SETS)
    df = df.merge(oq[["aligner", "A", "B", "Q", "Q_oracle", "relative_quality"]], on=["aligner", "A", "B"], how="left")
    df.to_csv(OUT / "pairs_combined.csv", index=False)
truths = ["nn_layer_accuracy"] + (["relative_quality"] if "relative_quality" in df else [])

lines = []
within = df[df["type"] != "cross_donor"]
for name, sub in [(f"all {len(df)}", df), (f"within-donor {len(within)}", within)]:
    for truth in truths:
        for col in ("pair_score", "mean_conf", "mean_local_rank", "mean_gain"):
            r = spearmanr(sub[col], sub[truth])
            lines.append(f"{name}: Spearman({col}, {truth}) = {r.statistic:.3f}, p = {r.pvalue:.2g}")
if "relative_quality" in df:
    from sklearn.metrics import roc_auc_score
    failed = df["relative_quality"] < 0.7
    lines.append(f"failed alignments (relative quality < 0.7): {int(failed.sum())} of {len(df)}; "
                 f"AUROC(low pair_score -> failed) = {roc_auc_score(failed, -df['pair_score']):.3f}")
print("\n".join(lines))
(OUT / "correlations.txt").write_text("\n".join(lines) + "\n")

# ---- global alternatives: would the whole slice fit better rotated / mirrored / shifted?
GLOBAL = ["mirror", "rot5", "rot15", "rot45", "rot90", "rot180", "shift200", "shift500"]
alt_rows = []
for key, label in SETS.items():
    sc_ = pd.read_csv(BENCH / key / "pair_scores.csv", dtype={"A": str, "B": str})
    for (a, b), g in sc_.groupby(["A", "B"]):
        g = g.set_index("condition")
        g = (g["mean_conf"] + g["mean_local_rank"]) / 2
        best = g.reindex(GLOBAL).idxmax()
        alt_rows.append({"aligner": label, "A": a, "B": b, "ref_conf": g["reference"], "best_alternative": best,
                         "alt_conf": g[best], "gap": g[best] - g["reference"]})
alt = pd.DataFrame(alt_rows).merge(df[["aligner", "A", "B", "type", "nn_layer_accuracy"]], on=["aligner", "A", "B"])
alt.to_csv(OUT / "global_alternatives.csv", index=False)
print("\nBest global alternative per alignment (gap > 0: an alternative pose fits better):")
print(alt.sort_values("gap", ascending=False).round(3).to_string(index=False))
r = spearmanr(alt["gap"], alt["nn_layer_accuracy"])
print(f"Spearman(gap, nn_layer_accuracy) = {r.statistic:.3f}, p = {r.pvalue:.2g}")

fig, axes = plt.subplots(1, len(truths), figsize=(6 * len(truths), 5), squeeze=False)
markers = {"adjacent_10um": "o", "distant_300um": "s", "cross_donor": "^"}
colors = dict(zip(SETS.values(), ["#d62728", "#1f77b4", "#2ca02c"]))
for ax, truth in zip(axes[0], truths):
    for (al, ty), g in df.groupby(["aligner", "type"]):
        ax.scatter(g["pair_score"], g[truth], c=colors[al], marker=markers[ty], s=50,
                   label=f"{al}, {ty}", edgecolors="white", linewidths=0.5)
    ax.set_xlabel(f"AlignQC {VERSION} pair score (label-free)")
    ax.set_ylabel({"nn_layer_accuracy": "nearest-spot layer agreement",
                   "relative_quality": "quality relative to best achievable rigid pose"}[truth])
    r = spearmanr(df["pair_score"], df[truth])
    ax.set_title(f"Spearman = {r.statistic:.3f}, p = {r.pvalue:.1g}, n = {len(df)}", fontsize=9)
axes[0, 0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig_pair_score_vs_accuracy.png", dpi=150)
print("STEP 04 DONE")
