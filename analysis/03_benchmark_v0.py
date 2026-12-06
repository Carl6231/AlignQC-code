"""Step 03: does AlignQC find alignment errors? (version taken from alignqc.__version__)

For every PASTE pair from step 02 we take the reference alignment and create errors
with known ground truth by moving slice B's aligned coordinates:
  mirror, rotations (5/15/45/90/180 deg), translations (200/500 um),
  local tears (a patch with ~15% of spots shifted by 300 um; 3 random patches).
Two error definitions per spot: geometric (moved > 100 um, one Visium spot spacing) and\nlayer (the manual layer of the A spot underneath changed). Labels are used only for evaluation.

Checks
  1. spot level: AUROC of (1 - confidence) for misplaced vs correct spots
  2. pair level: mean confidence should fall as rotation grows
  3. pair level: 10 um pairs > 300 um pairs (> cross-donor pairs)
  4. independent check on the unperturbed alignments: low confidence should mark
     B spots whose nearest A spot has a different manual layer label
     (reported separately for layer-interior and layer-boundary spots)
Outputs: results/03_benchmark_v0/*.csv and *.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION, shared_embedding, spot_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
SRC = sys.argv[1] if len(sys.argv) > 1 else "02_paste"  # which set of reference alignments to score
P02 = ROOT / "results" / SRC
OUT = ROOT / "results" / f"03_benchmark_{VERSION}" / SRC
OUT.mkdir(parents=True, exist_ok=True)
MISPLACED_UM = 100.0
EXAMPLE = ("151673", "151674")

pairs = pd.read_csv(P02 / "pairs.csv", dtype={"A": str, "B": str})
print("alignment set:", SRC, flush=True)
hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()


def rotate(x, deg, c):
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (x - c) @ R.T + c


def conditions(xb, native_b, rng):
    c = xb.mean(0)
    out = {"reference": xb.copy()}
    m = xb.copy()
    m[:, 0] = 2 * c[0] - m[:, 0]
    out["mirror"] = m
    for deg in (5, 15, 45, 90, 180):
        out[f"rot{deg}"] = rotate(xb, deg, c)
    for d in (200, 500):
        a = rng.uniform(0, 2 * np.pi)
        out[f"shift{d}"] = xb + d * np.array([np.cos(a), np.sin(a)])
    for k in range(3):
        centre = native_b[rng.integers(len(native_b))]
        dist = np.linalg.norm(native_b - centre, axis=1)
        patch = dist <= np.quantile(dist, 0.15)
        a = rng.uniform(0, 2 * np.pi)
        t = xb.copy()
        t[patch] += 300 * np.array([np.cos(a), np.sin(a)])
        out[f"tear{k}"] = t
    return out


def rank_mean(*scores):
    """Average of per-score percentile ranks (NaN stays NaN)."""
    out = []
    for s in scores:
        r = pd.Series(s).rank(pct=True).values
        out.append(r)
    return np.mean(out, axis=0)


def auroc(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


spot_rows, pair_rows, label_rows = [], [], []
example = {}
for _, pr in pairs.iterrows():
    a_id, b_id, kind = pr["A"], pr["B"], pr["type"]
    z = np.load(P02 / "pairs" / f"{a_id}_{b_id}.npz", allow_pickle=True)
    A = ad.read_h5ad(H5AD / f"{a_id}.h5ad")[:, hvg]
    B = ad.read_h5ad(H5AD / f"{b_id}.h5ad")[:, hvg]
    assert list(A.obs_names) == list(z["obs_a"]) and list(B.obs_names) == list(z["obs_b"])
    native_a = A.obsm["spatial"] * A.uns["microns_per_pixel"]
    native_b = B.obsm["spatial"] * B.uns["microns_per_pixel"]
    xa, xb = z["xa"], z["xb"]
    za, zb = shared_embedding(A.copy(), B.copy(), native_a, native_b)
    rng = np.random.default_rng(int(b_id))
    la = np.asarray(A.obs["layer"], dtype=object)
    lb = np.asarray(B.obs["layer"], dtype=object)
    tree_a = cKDTree(xa)
    _, j_ref = tree_a.query(xb)
    for name, xp in conditions(xb, native_b, rng).items():
        r = spot_confidence(za, zb, xa, xp, native_b)
        has = r["has_overlap"]
        scores = {"conf_sm": 1 - r["confidence_sm"], "local_rank": 1 - r["local_rank"], "local_z": -r["local_z"],
                  "shift_gain": r["shift_gain"], "combined": rank_mean(1 - r["confidence_sm"], 1 - r["local_rank"])}
        pair_rows.append({"A": a_id, "B": b_id, "type": kind, "condition": name,
                          "mean_conf": np.nanmean(r["confidence"]), "mean_conf_sm": np.nanmean(r["confidence_sm"]),
                          "mean_gain": np.nanmean(r["shift_gain"]), "mean_local_rank": np.nanmean(r["local_rank"]),
                          "median_offset_x": np.nanmedian(r["best_offset"][:, 0]),
                          "median_offset_y": np.nanmedian(r["best_offset"][:, 1]), "frac_overlap": has.mean()})
        if name != "reference":
            # geometric error: moved > 100 um.  layer error: the A layer underneath changed.
            _, j_new = tree_a.query(xp)
            known = pd.notna(la[j_new]) & pd.notna(la[j_ref])
            labels = {"geometric": (np.linalg.norm(xp - xb, axis=1) > MISPLACED_UM, has),
                      "layer": (la[j_new] != la[j_ref], has & known)}
            for lab_name, (y, valid) in labels.items():
                row = {"A": a_id, "B": b_id, "type": kind, "condition": name, "label": lab_name,
                       "n_error": int((y & valid).sum()), "n_ok": int((~y & valid).sum()),
                       "frac_off_tissue": float((~has).mean())}
                row.update({f"auroc_{k}": auroc(y[valid], v[valid]) for k, v in scores.items()})
                spot_rows.append(row)
        else:
            ok = pd.notna(lb) & pd.notna(la[j_ref]) & has
            mismatch = lb != la[j_ref]
            nb = cKDTree(native_b).query_ball_point(native_b, r=150.0)
            interior = np.array([len(set(lb[n][pd.notna(lb[n])])) == 1 for n in nb])
            for region, msk in [("all", ok), ("interior", ok & interior), ("boundary", ok & ~interior)]:
                row = {"A": a_id, "B": b_id, "type": kind, "region": region,
                       "n": int(msk.sum()), "frac_mismatch": float(mismatch[msk].mean())}
                row.update({f"auroc_{k}": auroc(mismatch[msk], v[msk]) for k, v in scores.items()})
                label_rows.append(row)
        if (a_id, b_id) == EXAMPLE and name in ("reference", "tear0", "rot45", "mirror"):
            example[name] = (xp, r["confidence_sm"], 1 - r["local_rank"], np.linalg.norm(xp - xb, axis=1) > MISPLACED_UM)
            example["xa"] = xa
    print(f"{a_id}-{b_id} done", flush=True)

spot = pd.DataFrame(spot_rows)
pairdf = pd.DataFrame(pair_rows)
lab = pd.DataFrame(label_rows)
spot.to_csv(OUT / "spot_auroc.csv", index=False)
pairdf.to_csv(OUT / "pair_scores.csv", index=False)
lab.to_csv(OUT / "real_label_check.csv", index=False)

# ------------------------------------------------------------------ summaries
pd.set_option("display.width", 200)
order = ["mirror", "rot5", "rot15", "rot45", "rot90", "rot180", "shift200", "shift500", "tear0", "tear1", "tear2"]
score_cols = ["auroc_conf_sm", "auroc_local_rank", "auroc_local_z", "auroc_shift_gain", "auroc_combined"]
within = spot[spot["type"] != "cross_donor"]
for lab_name in ("geometric", "layer"):
    summ = within[within["label"] == lab_name].groupby("condition")[score_cols].mean().reindex(order)
    print(f"\nSpot-level AUROC, {lab_name} errors (mean of 9 within-donor pairs):\n", summ.round(3).to_string(), flush=True)
ref = pairdf[pairdf["condition"] == "reference"]
print("\nReference alignment, pair-level scores by pair type:\n",
      ref.groupby("type")[["mean_conf", "mean_local_rank", "mean_gain"]].agg(["mean", "min", "max"]).round(3).to_string(),
      flush=True)
print("\nReal layer-label check on unperturbed PASTE alignments:\n",
      lab.groupby(["type", "region"])[["n", "frac_mismatch"] + score_cols].mean().round(3).to_string(), flush=True)

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for ax, lab_name in zip(axes, ("geometric", "layer")):
    d = within[within["label"] == lab_name]
    for k, (col, colr) in enumerate(zip(["auroc_conf_sm", "auroc_local_rank", "auroc_combined"],
                                        ["#1f77b4", "#ff7f0e", "#2ca02c"])):
        vals = [d.loc[d["condition"] == c, col].dropna().values for c in order]
        bp = ax.boxplot(vals, positions=np.arange(len(order)) * 4 + k, widths=0.8, patch_artist=True)
        for b in bp["boxes"]:
            b.set_facecolor(colr)
    ax.set_xticks(np.arange(len(order)) * 4 + 1)
    ax.set_xticklabels(order, rotation=45)
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_ylim(0, 1)
    ax.set_title(f"{lab_name} errors")
axes[0].set_ylabel("AUROC")
axes[1].legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in ["#1f77b4", "#ff7f0e", "#2ca02c"]],
               ["global confidence", "local rank", "combined"], loc="lower right")
fig.suptitle(f"AlignQC {VERSION} ({SRC}): detection of simulated misalignment, 9 DLPFC pairs")
fig.tight_layout()
fig.savefig(OUT / "fig_auroc.png", dpi=130)

fig, ax = plt.subplots(figsize=(6, 4))
angles = [0, 5, 15, 45, 90, 180]
for (a_id, b_id), g in pairdf[pairdf["type"] != "cross_donor"].groupby(["A", "B"]):
    g = g.set_index("condition")
    ax.plot(angles, [g.loc["reference" if d == 0 else f"rot{d}", "mean_conf"] for d in angles], marker="o", lw=1,
            label=f"{a_id}-{b_id}")
ax.set_xscale("symlog", linthresh=5)
ax.set_xticks(angles)
ax.set_xticklabels(angles)
ax.set_xlabel("rotation applied to slice B (deg)")
ax.set_ylabel("mean spot confidence")
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig_rotation.png", dpi=130)

if "reference" in example:
    names = [n for n in ("reference", "tear0", "rot45", "mirror") if n in example]
    fig, axes = plt.subplots(3, len(names), figsize=(4 * len(names), 12))
    for k, n in enumerate(names):
        xp, conf, gain, mis = example[n]
        for row, (val, title, kw) in enumerate([(conf, "confidence", dict(cmap="viridis", vmin=0, vmax=1)),
                                                (gain, "1 - local rank", dict(cmap="magma", vmin=0, vmax=1))]):
            axes[row, k].scatter(example["xa"][:, 0], example["xa"][:, 1], s=3, c="#cccccc", linewidths=0)
            axes[row, k].scatter(xp[:, 0], xp[:, 1], s=3, c=val, linewidths=0, **kw)
            axes[row, k].set_title(f"{n}: {title}")
        axes[2, k].scatter(xp[:, 0], xp[:, 1], s=3, c=np.where(mis, "#d62728", "#1f77b4"), linewidths=0)
        axes[2, k].set_title(f"{n}: moved > 100 um (red)")
    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_example_151673_151674.png", dpi=120)
print("STEP 03 DONE", flush=True)
