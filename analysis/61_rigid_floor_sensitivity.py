"""Step 61: how much do the development numbers depend on outputs that already sit at the rigid floor of their
atlas-registered reference?

Descriptive sensitivity analysis added after the results were frozen (tag v0.6-frozen-20261111); no rule is changed and
no frozen result is rewritten. The atlas references of the Allen and Zhuang collections are non-rigid registrations to
the Allen CCF, so even the best possible rigid placement of a section leaves a residual (its rigid floor). An output
whose error exceeds the 500-um failure threshold but lies within 100 um of that floor cannot be improved by any rigid
move; counting it as a failure that the tool "missed" mixes a property of the reference with a property of the tool.

Inputs
  results/47_v06_development_comparison/expression/frame.csv   1,317 development outputs (in this repository)
  <data-root>/data/<collection>/bins100/*.h5ad                  native and registered coordinates of the development
  <data-root>/results/06_allen_data, 07_allen_align, 15_*       sections (outside the repository; read only)
Outputs
  rigid_floors_development.csv   rigid floor of every moving section (median residual of the best rigid fit, um)
  summary.txt                    counts of near-floor failures; detection AUROC and correction outcomes with the
                                 original labels and with the near-floor failures set aside

    python analysis/61_rigid_floor_sensitivity.py --data-root D:/lizhenhan --output results/61_rigid_floor_sensitivity
"""
import argparse
import builtins
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
FRAME = REPO / "results/47_v06_development_comparison/expression/frame.csv"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--data-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
ROOT, OUT = args.data_root.resolve(), args.output.resolve()
if OUT.exists() and any(OUT.iterdir()):
    parser.error(f"refusing to overwrite: {OUT}")
OUT.mkdir(parents=True, exist_ok=True)
LOG = (OUT / "summary.txt").open("w", encoding="utf-8")


def print(*a, **k):
    builtins.print(*a, **k, flush=True)
    builtins.print(*a, **k, file=LOG, flush=True)



def fit_rigid(src, dst, w=None):
    w = np.ones(len(src)) if w is None else w
    cs, cd = np.average(src, 0, w), np.average(dst, 0, w)
    U, _, Vt = np.linalg.svd(np.einsum("n,ni,nj->ij", w, src - cs, dst - cd))
    D = np.eye(2)
    D[1, 1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cd - cs @ R.T


def floor_um(x, ref):
    R, t = fit_rigid(x, ref)
    res = np.linalg.norm(x @ R.T + t - ref, axis=1)
    best = np.median(res)
    for _ in range(30):
        R, t = fit_rigid(x, ref, 1.0 / np.maximum(res, 1.0))
        res = np.linalg.norm(x @ R.T + t - ref, axis=1)
        best = min(best, np.median(res))
    return best


d = pd.read_csv(FRAME, dtype={"A": str, "B": str})
print("rows", len(d), "| min_section_bins by dataset:", d.groupby("dataset").min_section_bins.unique().to_dict())
floors = {}
for ds in ("AllenMERFISH", "Zhuang-ABCA-3", "Zhuang-ABCA-1"):
    mb = int(d[d.dataset.eq(ds)].min_section_bins.iloc[0])
    f = ROOT / "results" / ("06_allen_data" if ds == "AllenMERFISH" else f"15_{ds}") / "sections.csv"
    allsec = pd.read_csv(f).sort_values("z_um").reset_index(drop=True)
    big = np.flatnonzero(allsec["n_bins"].to_numpy() >= mb)
    stop = next((k for k in range(big[0], len(allsec)) if allsec["n_bins"][k] < mb), len(allsec))
    sec = allsec.iloc[big[0]:stop].reset_index(drop=True)
    u = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0
    for i in range(len(sec)):
        a = ad.read_h5ad(ROOT / "data" / ds / "bins100" / f"{sec.section[i]}.h5ad", backed="r")
        floors[(ds, str(i))] = floor_um(np.asarray(a.obsm["spatial"], float), np.asarray(a.obsm["spatial_ref"], float)) / u
    v = np.array([floors[(ds, str(i))] for i in range(len(sec))])
    print(f"{ds}: {len(sec)} sections (min bins {mb}, units/um {u}); rigid floor um min/q1/median/q3/max: " + " / ".join(f"{x:.0f}" for x in np.quantile(v, [0, .25, .5, .75, 1])))
pairs = d[d.dataset.eq("Allen pairs")][["A", "B"]].drop_duplicates()
for r in pairs.itertuples():
    z = np.load(ROOT / "results/07_allen_align/aligned/paste_1.4.0" / f"{r.A}__{r.B}.npz")
    b = ad.read_h5ad(ROOT / "data/AllenMERFISH/bins100" / f"{r.B}.h5ad", backed="r")
    floors[("Allen pairs", r.B)] = floor_um(np.asarray(b.obsm["spatial"], float), np.asarray(z["xb_ref"], float))
v = np.array([floors[("Allen pairs", b)] for b in pairs.B])
print(f"Allen pairs: {len(pairs)} pairs; rigid floor um min/median/max: {v.min():.0f} / {np.median(v):.0f} / {v.max():.0f}")
pd.DataFrame([dict(dataset=k[0], section=k[1], rigid_floor_um=x) for k, x in floors.items()]).to_csv(OUT / "rigid_floors_development.csv", index=False)

d["floor"] = [floors.get((r.dataset, r.B), np.nan) for r in d.itertuples()]
d["excess"] = d.truth_before - d.floor
um = d.dataset.ne("DLPFC")
auto = d.automatic_correction.astype(bool)
after = np.where(auto, d.reference_after_automatic, d.truth_before)
d["after"] = after
d["failed"] = d.failed_before.astype(bool)
d["failed_after"] = np.where(d.truth_higher_is_better, after < d.fail_thr, after > d.fail_thr)
print("\nfailures before any correction, and how many of them already sit at the rigid floor of their section:")
for coll, s in d.groupby("collection"):
    f = s[s.failed]
    if coll == "DLPFC":
        print(f"  {coll:<14} outputs {len(s):4d}, failures {len(f):3d} (layer reference, no floor)")
        continue
    print(f"  {coll:<14} outputs {len(s):4d}, failures {len(f):3d}: within 50 um of the floor {int((f.excess <= 50).sum()):3d}, within 100 um {int((f.excess <= 100).sum()):3d}, "
          f"floor itself above 500 um {int((f.floor > 500).sum()):3d} | acceptable outputs: error above floor median {s[~s.failed].excess.median():.0f} um")
near = um & d.failed & (d.excess <= 100)
print(f"total failures {int(d.failed.sum())}; of these within 100 um of the floor: {int(near.sum())}; within 50 um: {int((um & d.failed & (d.excess <= 50)).sum())}")
print("  what the frozen rule did with those near-floor 'failures':", d[near].apply(lambda r: "moved" if r.automatic_correction else (r.expression_change if r.verdict == "better pose found" else r.verdict), axis=1).value_counts().to_dict())
print("  cosine best pose 'repairs' of those near-floor failures:", int((d[near].naive_truth <= 500).sum()), "of", int(near.sum()), "| median change of error", f"{(d[near].naive_truth - d[near].truth_before).median():.0f} um")

print("\ndetection of failures by score (AUROC), original labels and with near-floor failures set aside:")
variants = {"original": (d, d.failed), "near-floor failures removed": (d[~near], d[~near].failed), "near-floor failures counted as acceptable": (d, d.failed & ~near)}
for name, (s, y) in variants.items():
    row = []
    for score in ("alignqc", "expr_sim", "gene_corr", "consensus"):
        row.append(f"{score} {roc_auc_score(y, -s[score]):.3f}")
    print(f"  all data, {name:<42} n {len(s)}, failures {int(y.sum())}: " + " | ".join(row))
for coll in ("Allen", "Zhuang-ABCA-1", "Zhuang-ABCA-3"):
    for name, (s, y) in variants.items():
        m = s.collection.eq(coll)
        if y[m].nunique() == 2:
            print(f"  {coll:<14} {name:<42} n {int(m.sum())}, failures {int(y[m].sum())}: " + " | ".join(f"{score} {roc_auc_score(y[m], -s[m][score]):.3f}" for score in ("alignqc", "expr_sim", "consensus")))

print("\ncorrection outcomes on the development set, original and without the near-floor failures:")


def outcome(s, moved, after_v):
    hi = s.truth_higher_is_better.astype(bool)
    tol = np.where(hi, 0.02, 50.0)
    delta = np.where(hi, after_v - s.truth_before, s.truth_before - after_v)
    fa = np.where(hi, after_v < s.fail_thr, after_v > s.fail_thr)
    return dict(moved=int(moved.sum()), improved=int((moved & (delta > tol)).sum()), worsened=int((moved & (delta < -tol)).sum()),
                repaired=int((moved & s.failed & ~fa).sum()), harmed=int((moved & ~s.failed & fa).sum()), failures_before=int(s.failed.sum()), failures_left=int(fa.sum()))


for name, s in (("original", d), ("near-floor failures removed", d[~near])):
    s = s.copy()
    a_moved = s.automatic_correction.astype(bool)
    print(f"  {name}: AlignQC expression-only {outcome(s, a_moved, np.where(a_moved, s.reference_after_automatic, s.truth_before))}")
    any_gain = s.gain > 1e-9
    print(f"  {name}: cosine any gain          {outcome(s, any_gain, np.where(any_gain, s.naive_truth, s.truth_before))}")
    order = s[any_gain].sort_values(["gain", "dataset", "aligner", "A", "B"], ascending=[False, True, True, True, True]).index[:int(a_moved.sum())]
    top = s.index.isin(order)
    print(f"  {name}: cosine, same no. of moves {outcome(s, top, np.where(top, s.naive_truth, s.truth_before))}")
print("\nDONE")
