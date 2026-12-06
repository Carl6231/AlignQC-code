"""Step 08: AlignQC on Allen MERFISH, where every bin's true position is known (CCF registration).

A. Simulated errors on the true alignment (same perturbations as DLPFC step 03):
   spot-level AUROC for bins moved > 100 um, and Spearman(score, displacement).
B. Real aligners from step 07 (PASTE 1.4.0, correct FGW, PASTE2): each bin's true error in um
   is known. Spot level: AUROC for error > 100 / > 200 um, Spearman(score, error).
   Pair level: pair score vs median error and vs fraction of bins off by > 200 um.
   Auto-correction: among global alternative poses (mirror, rotations, shifts) of each aligner
   output, pick the one with the highest pair score and check whether the true error drops.
Outputs: results/08_allen_benchmark_<version>/
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION, shared_embedding, spot_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
P07 = ROOT / "results" / "07_allen_align"
OUT = ROOT / "results" / f"08_allen_benchmark_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
pairs = pd.read_csv(P07 / "pair_list.csv")
ALIGNERS = ["paste_1.4.0", "fgw_correct", "paste2"]
ORDER = ["mirror", "rot5", "rot15", "rot45", "rot90", "rot180", "shift200", "shift500", "tear0", "tear1", "tear2"]
GLOBAL = ["mirror", "rot5", "rot15", "rot45", "rot90", "rot180", "shift200", "shift500"]


def rotate(x, deg, c):
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return (x - c) @ R.T + c


def conditions(xb, native_b, rng, with_tears=True):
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
    if with_tears:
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
    return np.mean([pd.Series(s).rank(pct=True).values for s in scores], axis=0)


def auroc(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def spear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return spearmanr(x[ok], y[ok]).statistic if ok.sum() > 10 else np.nan


def score_all(za, zb, xa, xb, native_b):
    r = spot_confidence(za, zb, xa, xb, native_b)
    s = {"conf_sm": 1 - r["confidence_sm"], "local_rank": 1 - r["local_rank"],
         "combined": rank_mean(1 - r["confidence_sm"], 1 - r["local_rank"])}
    pair = (np.nanmean(r["confidence"]) + np.nanmean(r["local_rank"])) / 2
    return r, s, pair


sim_rows, real_rows, pair_rows, fix_rows = [], [], [], []
for _, pr in pairs.iterrows():
    a_id, b_id = pr["A"], pr["B"]
    A = ad.read_h5ad(BINS / f"{a_id}.h5ad")
    B = ad.read_h5ad(BINS / f"{b_id}.h5ad")
    native_a, native_b = A.obsm["spatial"], B.obsm["spatial"]
    xa, xb_true = A.obsm["spatial_ref"], B.obsm["spatial_ref"]
    za, zb = shared_embedding(A.copy(), B.copy(), native_a, native_b)
    rng = np.random.default_rng(int(str(b_id).rsplit(".", 1)[-1]))

    # ---------------- A. simulated errors on the true alignment
    for name, xp in conditions(xb_true, native_b, rng).items():
        r, s, pair = score_all(za, zb, xa, xp, native_b)
        disp = np.linalg.norm(xp - xb_true, axis=1)
        has = r["has_overlap"]
        pair_rows.append({"A": a_id, "B": b_id, "source": "truth", "condition": name, "pair_score": pair,
                          "median_error_um": np.median(disp), "frac_error_gt200": np.mean(disp > 200)})
        if name == "reference":
            continue
        row = {"A": a_id, "B": b_id, "condition": name, "frac_moved": np.mean(disp > 100)}
        for k, v in s.items():
            row[f"auroc_{k}"] = auroc((disp > 100)[has], v[has])
            row[f"spearman_{k}"] = spear(v[has], disp[has])
        sim_rows.append(row)

    # ---------------- B. real aligners
    for al in ALIGNERS:
        f = P07 / "aligned" / al / f"{a_id}__{b_id}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        xb_est, err = z["xb"], z["error_um"]
        r, s, pair = score_all(za, zb, xa, xb_est, native_b)
        has = r["has_overlap"]
        row = {"A": a_id, "B": b_id, "aligner": al, "median_error_um": np.median(err),
               "frac_error_gt100": np.mean(err > 100), "frac_error_gt200": np.mean(err > 200), "pair_score": pair}
        for k, v in s.items():
            row[f"auroc100_{k}"] = auroc((err > 100)[has], v[has])
            row[f"auroc200_{k}"] = auroc((err > 200)[has], v[has])
            row[f"spearman_{k}"] = spear(v[has], err[has])
        real_rows.append(row)
        # auto-correction: best-scoring global alternative pose
        best_name, best_pair, best_err = "as_aligned", pair, np.median(err)
        for name, xp in conditions(xb_est, native_b, rng, with_tears=False).items():
            if name == "reference":
                continue
            _, _, p2 = score_all(za, zb, xa, xp, native_b)
            if p2 > best_pair + 0.02:
                best_name, best_pair = name, p2
                best_err = np.median(np.linalg.norm(xp - xb_true, axis=1))
        fix_rows.append({"A": a_id, "B": b_id, "aligner": al, "median_error_before": np.median(err),
                         "suggested": best_name, "median_error_after": best_err})
    print(f"{a_id} -> {b_id} done", flush=True)
    pd.DataFrame(real_rows).to_csv(OUT / "real_aligners.csv", index=False)

sim, real, pairdf, fix = map(pd.DataFrame, (sim_rows, real_rows, pair_rows, fix_rows))
sim.to_csv(OUT / "simulated.csv", index=False)
real.to_csv(OUT / "real_aligners.csv", index=False)
pairdf.to_csv(OUT / "pair_scores_simulated.csv", index=False)
fix.to_csv(OUT / "auto_correction.csv", index=False)

pd.set_option("display.width", 220)
cols = [c for c in sim.columns if c.startswith(("auroc", "spearman"))]
print(f"\nA. Simulated errors on the true alignment ({len(pairs)} pairs, mean):\n",
      sim.groupby("condition")[["frac_moved"] + cols].mean().reindex(ORDER).round(3).to_string())
print("\nB. Real aligners, per alignment:\n", real.round(3).to_string(index=False))
print("\nB. Real aligners, mean per aligner:\n", real.groupby("aligner").mean(numeric_only=True).round(3).to_string())
for truth in ("median_error_um", "frac_error_gt200"):
    r = spearmanr(real["pair_score"], real[truth])
    print(f"pair level, {len(real)} real alignments: Spearman(pair_score, {truth}) = {r.statistic:.3f}, p = {r.pvalue:.2g}")
print("\nAuto-correction (switch pose only if the pair score rises by > 0.02):\n", fix.round(1).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for al, g in real.groupby("aligner"):
    axes[0].scatter(g["pair_score"], g["median_error_um"], label=al, s=40)
axes[0].set_yscale("log")
axes[0].set_xlabel(f"AlignQC {VERSION} pair score (label-free)")
axes[0].set_ylabel("true median error of the alignment (um, CCF truth)")
axes[0].legend()
r = spearmanr(real["pair_score"], real["median_error_um"])
axes[0].set_title(f"Allen MERFISH, {len(real)} real alignments: Spearman = {r.statistic:.2f}", fontsize=9)
d = sim.groupby("condition")[["auroc_conf_sm", "auroc_local_rank", "auroc_combined"]].mean().reindex(ORDER)
d.plot.bar(ax=axes[1], ylim=(0, 1), rot=45)
axes[1].axhline(0.5, color="grey", ls="--", lw=1)
axes[1].set_ylabel("spot-level AUROC (moved > 100 um)")
axes[1].set_title("simulated errors on the true alignment", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig_allen_summary.png", dpi=140)
print("STEP 08 DONE", flush=True)
