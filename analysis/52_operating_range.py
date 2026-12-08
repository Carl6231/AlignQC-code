"""Step 52: how much data does AlignQC need? Planted gross errors on progressively poorer data.

Real section pairs are degraded in three ways and the unchanged v0.6 defaults are run on each version:
  genes  a random subset of the gene panel (a random subset is a pessimistic stand-in for a designed panel);
  spots  a random subset of the spots of both sections;
  depth  binomial thinning of every count of both sections.
Genes x spots are crossed in full; depth is varied at full genes and spots. Three random repeats per condition.

Data (all used elsewhere in the repository, nothing new is tuned):
  heart_visium  6 pairs, Visium, about 2,200 spots, manual landmarks (step 50 inputs);
  mob_st1k      66 pairs, ST1K, about 270 spots, manual landmarks (step 50 inputs);
  allen_merfish 10 adjacent pairs (sections 2-3, 7-8, ..., 47-48) of the Allen MERFISH series, 100-um bins,
                500 genes, registered CCF positions as reference (not manual ground truth).
For the sequencing sets the step-49 gene rule (detected in >= 5% of spots of both sections, top 2,000 by
variance) is applied AFTER degradation, as a user would; a random subset is then drawn when fewer are requested.

Each version starts from the reference placement (landmark-based or CCF-based proper rigid fit) and receives
the four step-49 inputs: identity (correct), 180 degrees, mirror, +800 um. Outcomes, expression-only policy
unless stated (definitions fixed here before running):
  repaired     a planted error was moved automatically and the remaining median error is <= 500 um
  suggested    not moved, but a fine or uncertain change was reported
  abstained    reported as not assessable
  missed       'no better pose found' although the planted error is still there
  wrong_move   moved automatically, remaining median error > 500 um
  harmed       a correct input was moved automatically and its median error is then > 500 um
This is a simulation with planted errors on three tissues; it describes where the fixed rules stop working on
these data and is not a guarantee for other tissues.

    python analysis/52_operating_range.py --landmark-root D:/lizhenhan/AlignQC --allen-root D:/lizhenhan --output results/52_operating_range_v0.6
"""
import argparse
import importlib.util
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest import __version__, audit, place_pose, shared_embedding

spec = importlib.util.spec_from_file_location("step49", ROOT / "analysis/49_external_landmarks.py")
s49 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s49)

GROSS_UM, SEEDS = 500.0, (0, 1, 2)
LEVELS = {
    "heart_visium": dict(genes=(2000, 1000, 500, 200, 100, 50, 20, 10), spots=(1, .5, .25, .1, .05), depth=(1, .3, .1, .03, .01)),
    "mob_st1k": dict(genes=(2000, 1000, 500, 200, 100, 50, 20, 10), spots=(1, .5, .25), depth=(1, .3, .1, .03, .01)),
    "allen_merfish": dict(genes=(500, 200, 100, 50, 20, 10), spots=(1, .5, .25, .1, .05, .02), depth=(1, .1, .01, .001)),
}
HEART = ("V10F24-105_A1", "V10F24-105_B1", "V10F24-105_C1", "V10F24-105_D1")
MOB = tuple(f"Rep{k}_MOB" for k in range(1, 13))


def tasks():
    out = [("heart_visium", a, b) for a, b in itertools.combinations(HEART, 2)]
    out += [("mob_st1k", a, b) for a, b in itertools.combinations(MOB, 2)]
    out += [("allen_merfish", i, i + 1) for i in range(2, 50, 5)]
    return out


def load_pair(dataset, a, b, roots):
    """Counts, native coordinates (um), and the points that define and score the reference placement."""
    if dataset == "allen_merfish":
        c3.ROOT = roots["allen"]
        sec = c3.sections("AllenMERFISH")
        A, B = c3.load("AllenMERFISH", sec, a), c3.load("AllenMERFISH", sec, b)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        GA, GB = c3.fit_rigid(na, A.obsm["spatial_ref"], False), c3.fit_rigid(nb, B.obsm["spatial_ref"], False)
        truth = c3.compose(c3.inverse(GA), GB)                 # B native -> A native through the registered reference
        target = c3.apply(c3.inverse(GA), B.obsm["spatial_ref"])  # where each bin of B belongs, in A's native frame
        return A, B, truth, None, target, f"{sec.section[a]}<-{sec.section[b]}"
    base = roots["landmark"] / "data/external_landmarks/eggplant" / dataset
    pitch = 100.0 if dataset == "heart_visium" else 200.0
    (A, ka), (B, kb) = s49.load(base / f"{a}.h5ad", pitch), s49.load(base / f"{b}.h5ad", pitch)
    shared = A.var_names.intersection(B.var_names)
    A, B = A[:, shared].copy(), B[:, shared].copy()
    la, lb = [pd.read_csv(base / f"{s}.tsv", sep="\t", index_col=0) for s in (a, b)]
    common = la.index.intersection(lb.index)
    pa, pb = la.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * ka, lb.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * kb
    return A, B, c3.fit_rigid(pb, pa, False), pb, pa, f"{a}<-{b}"


def thin(X, fraction, rng):
    X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
    if not np.array_equal(X.data, np.rint(X.data)) or (X.data < 0).any():
        raise ValueError("thinning requires nonnegative integer counts")
    if fraction < 1:
        X.data = rng.binomial(np.rint(X.data).astype(np.int64), fraction).astype(np.float64)
        X.eliminate_zeros()
    return X


def choose_genes(XA, XB, n, select, rng):
    if select:
        keep = (np.asarray((XA > 0).mean(0)).ravel() >= .05) & (np.asarray((XB > 0).mean(0)).ravel() >= .05)
        X = sparse.vstack([XA, XB]).tocsr()
        X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
        X.data = np.log1p(X.data)
        mean = np.asarray(X.mean(0)).ravel()
        var = np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2
        var[~keep] = -1
        index = np.argsort(-var)[:min(2000, int(keep.sum()))]
    else:
        index = np.arange(XA.shape[1])
    if n < len(index):
        index = rng.choice(index, n, replace=False)
    return np.sort(index)


def run_pair(job):
    dataset, a, b, roots = job
    import anndata as ad
    A, B, truth, pb_points, target, pair = load_pair(dataset, a, b, roots)
    levels, rows = LEVELS[dataset], []
    conditions = [("grid", g, s, 1) for g in levels["genes"] for s in levels["spots"]]
    conditions += [("depth", levels["genes"][0], 1, d) for d in levels["depth"][1:]]
    for axis, n_genes, spot_fraction, depth in conditions:
        full = n_genes == levels["genes"][0] and spot_fraction == 1 and depth == 1
        for seed in (SEEDS[:1] if full else SEEDS):
            rng = np.random.default_rng([seed, int(n_genes), int(round(spot_fraction * 1000)), int(round(depth * 1000))])
            ia = np.sort(rng.choice(A.n_obs, max(3, int(round(A.n_obs * spot_fraction))), replace=False))
            ib = np.sort(rng.choice(B.n_obs, max(3, int(round(B.n_obs * spot_fraction))), replace=False))
            XA, XB = thin(A.X[ia], depth, rng), thin(B.X[ib], depth, rng)
            genes = choose_genes(XA, XB, n_genes, dataset != "allen_merfish", rng)
            na, nb = A.obsm["spatial"][ia], B.obsm["spatial"][ib]
            common = dict(dataset=dataset, pair=pair, axis=axis, genes_requested=n_genes, spot_fraction=spot_fraction,
                          depth_fraction=depth, seed=seed, n_genes=len(genes), n_spots_reference=len(ia), n_spots_moving=len(ib),
                          median_counts_per_spot=float(np.median(np.asarray(XB[:, genes].sum(1)).ravel())) if len(genes) else 0.)
            try:
                if len(genes) < 2:
                    raise ValueError("fewer than two usable genes")
                SA, SB = ad.AnnData(XA[:, genes].tocsr()), ad.AnnData(XB[:, genes].tocsr())
                za, zb = shared_embedding(SA, SB, na, nb)
                failure = ""
            except Exception as error:  # recorded as an outcome, never hidden
                failure = f"{type(error).__name__}: {error}"
            placed = c3.apply(truth, nb)
            score_from = pb_points if pb_points is not None else nb
            goal = target if pb_points is not None else target[ib]
            for label, pose in s49.PERTURBATIONS.items():
                T = c3.compose(s49.pose_transform(placed, pose), truth)
                xb = c3.apply(T, nb)
                error = lambda extra: float(np.median(np.linalg.norm(c3.apply(c3.compose(extra, T), score_from) - goal, axis=1)))
                identity = (np.eye(2), np.zeros(2))
                row = dict(common, case=label, error_before_um=error(identity), failure=failure)
                if failure:
                    row.update(verdict="not run", expression_change="none", assessable=False, reason="embedding_failed",
                               chirality="unverifiable", automatic_expression=False, automatic_conditional_prior=False,
                               current_score=np.nan, error_expression_um=row["error_before_um"],
                               error_conditional_prior_um=row["error_before_um"])
                else:
                    p = audit(za, zb, na, xb, nb, native_a=na)
                    e = s49.pose_transform(xb, p["expression_pose"]) if p["expression_change"] == "gross" else identity
                    c = s49.pose_transform(xb, p["best_pose"]) if p["automatic_correction"] else identity
                    row.update(verdict=p["verdict"], expression_change=p["expression_change"], assessable=bool(p["assessable"]),
                               reason=p["reason"], chirality=p["chirality"], automatic_expression=p["expression_change"] == "gross",
                               automatic_conditional_prior=bool(p["automatic_correction"]), current_score=p["current_score"],
                               error_expression_um=error(e), error_conditional_prior_um=error(c))
                rows.append(row)
    return rows


def outcome(r, policy):
    moved = r["automatic_expression"] if policy == "expression" else r["automatic_conditional_prior"]
    after = r[f"error_{policy}_um"]
    if r["case"] == "identity":
        return "harmed" if moved and after > GROSS_UM else ("abstained" if not r["assessable"] else "kept")
    if moved:
        return "repaired" if after <= GROSS_UM else "wrong_move"
    if not r["assessable"]:
        return "abstained"
    return "suggested" if r["expression_change"] in ("fine", "gross_uncertain") else "missed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--landmark-root", type=Path, required=True)
    parser.add_argument("--allen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    roots = dict(landmark=args.landmark_root.resolve(), allen=args.allen_root.resolve())
    jobs, rows = [(d, a, b, roots) for d, a, b in tasks()], []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, result in enumerate(pool.map(run_pair, jobs)):
            rows.extend(result)
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            print(f"{k+1}/{len(jobs)} {result[0]['dataset']} {result[0]['pair']}: {len(result)} runs", flush=True)
    R = pd.DataFrame(rows)
    R["version"] = __version__
    for policy in ("expression", "conditional_prior"):
        R[f"outcome_{policy}"] = [outcome(r, policy) for r in R.to_dict("records")]
    R.to_csv(out / "runs.csv", index=False)
    keys = ["dataset", "axis", "genes_requested", "spot_fraction", "depth_fraction"]
    table = []
    for key, g in R.groupby(keys, sort=False):
        planted, correct = g[g.case != "identity"], g[g.case == "identity"]
        row = dict(zip(keys, key), n_pairs=g.pair.nunique(), n_genes_median=g.n_genes.median(),
                   n_spots_moving_median=g.n_spots_moving.median(), median_counts_per_spot=g.median_counts_per_spot.median(),
                   n_planted=len(planted), n_correct=len(correct), embedding_failures=int((g.failure != "").sum()))
        for policy in ("expression", "conditional_prior"):
            for name in ("repaired", "suggested", "abstained", "missed", "wrong_move"):
                row[f"{name}_{policy}"] = float((planted[f"outcome_{policy}"] == name).mean())
            row[f"harmed_{policy}"] = float((correct[f"outcome_{policy}"] == "harmed").mean())
            row[f"correct_abstained_{policy}"] = float((correct[f"outcome_{policy}"] == "abstained").mean())
        for case in ("rotation180", "mirror", "translation800"):
            h = planted[planted.case == case]
            row[f"repaired_{case}_expression"] = float((h.outcome_expression == "repaired").mean())
            row[f"repaired_{case}_conditional_prior"] = float((h.outcome_conditional_prior == "repaired").mean())
        table.append(row)
    T = pd.DataFrame(table)
    T.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    show = ["dataset", "axis", "genes_requested", "spot_fraction", "depth_fraction", "n_spots_moving_median", "median_counts_per_spot",
            "repaired_expression", "repaired_conditional_prior", "missed_expression", "wrong_move_expression", "harmed_expression",
            "wrong_move_conditional_prior", "harmed_conditional_prior", "abstained_expression"]
    text = f"AlignQC {__version__}: operating range under planted gross errors (fractions of runs).\n\n" + T[show].round(3).to_string(index=False)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
