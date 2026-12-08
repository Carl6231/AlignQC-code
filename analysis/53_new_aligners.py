"""Step 53: three aligners that played no part in development, evaluated with the unchanged v0.6 rules.

CAST, STAligner and Spateo were run by analysis/workers/align_worker_new.py on the 12 DLPFC and 11 Allen MERFISH
pairs used for moscot, STalign and SLAT. This script scores every output exactly as analysis/18_calibration.py
scores the six earlier aligners (same embedding, same audit call, same reference metrics and thresholds):
  DLPFC  nearest-spot layer agreement within 150 um; failure below 0.7 x the best rigid pose of step 05;
         improved / worsened when agreement changes by more than 0.02
  Allen  median deviation from the registered CCF position; failure above 500 um; improved / worsened beyond 50 um
Both branches are reported: expression only (package default) and with the same-side mounting assumption.
Aligner runs that failed are listed and are not scored. Pairs share sections and donors; counts are descriptive.

    python analysis/53_new_aligners.py --data-root D:/lizhenhan --output results/53_new_aligners/evaluation_v0.6
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest import __version__, audit, shared_embedding

METHODS = {"cast": "CAST", "staligner": "STAligner", "spateo": "Spateo"}
KEEP = ("current_score", "chirality_gap", "self_symmetry", "verdict", "change", "chirality", "reflected_input",
        "mounting_prior_applied", "assessable", "reason", "automatic_correction", "correction_source", "expression_change")


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return float(agree.mean())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root, out = args.data_root.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    source = ROOT / "results/53_new_aligners"
    runs = pd.concat([pd.read_csv(source / m / d / "runs.csv", dtype={"A": str, "B": str}) for m in METHODS for d in ("dlpfc", "allen")],
                     ignore_index=True)
    expected = {"dlpfc": 12, "allen": 11}
    for (m, d), g in runs.groupby(["method", "dataset"]):
        if len(g) != expected[d] or g.duplicated(["A", "B"]).any():
            parser.error(f"{m}/{d}: {len(g)} runs, expected {expected[d]} distinct pairs")
    if len(runs) != 3 * 23:
        parser.error("every aligner must have been attempted on all 23 pairs")
    out.mkdir(parents=True)
    runs.to_csv(out / "runs.csv", index=False)
    ok = runs[runs.status.eq("success")]
    oracle = pd.read_csv(root / "results/05_oracle/oracle.csv", dtype={"A": str, "B": str}).set_index(["A", "B"]).Q_oracle
    hvg = (root / "results/02_paste/hvg.txt").read_text().split()
    rows = []
    for (dataset, a_id, b_id), group in ok.groupby(["dataset", "A", "B"], sort=False):
        if dataset == "dlpfc":
            A = ad.read_h5ad(root / "data/DLPFC/h5ad" / f"{a_id}.h5ad")[:, hvg].copy()
            B = ad.read_h5ad(root / "data/DLPFC/h5ad" / f"{b_id}.h5ad")[:, hvg].copy()
            na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
            la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        else:
            A = ad.read_h5ad(root / "data/AllenMERFISH/bins100" / f"{a_id}.h5ad")
            B = ad.read_h5ad(root / "data/AllenMERFISH/bins100" / f"{b_id}.h5ad")
            keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
            if "gene_symbol" in A.var:
                keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
            A, B = A[:, keep].copy(), B[:, keep].copy()
            na, nb = A.obsm["spatial"], B.obsm["spatial"]
        za, zb = shared_embedding(A, B, na, nb)
        for run in group.itertuples():
            z = np.load(source / run.method / dataset / f"{a_id}__{b_id}.npz")
            xa, xb = z["xa"], z["xb"]
            for branch, prior in (("expression", False), ("mounting_prior", True)):
                p = audit(za, zb, xa, xb, nb, native_a=na, mounting_prior=prior)
                if dataset == "dlpfc":
                    before, after = q_layers(xa, la, xb, lb), q_layers(xa, la, p["best_pose_xb"], lb)
                    mirrored, higher, threshold = c3.handed(na, xa) != c3.handed(nb, xb), True, .7 * oracle.loc[(a_id, b_id)]
                else:
                    ref = z["xb_ref"]
                    before = float(np.median(np.linalg.norm(xb - ref, axis=1)))
                    after = float(np.median(np.linalg.norm(p["best_pose_xb"] - ref, axis=1)))
                    mirrored, higher, threshold = c3.handed(nb, xb) != c3.handed(nb, ref), False, 500.
                final = after if p["automatic_correction"] else before
                margin = .02 if higher else 50.
                gain = (final - before) if higher else (before - final)
                rows.append(dict(branch=branch, dataset="DLPFC" if dataset == "dlpfc" else "Allen pairs", aligner=METHODS[run.method],
                                 A=a_id, B=b_id, version=__version__, **{k: p[k] for k in KEEP}, mirrored=bool(mirrored),
                                 reference_before=before, reference_after_candidate=after, reference_after_automatic=final,
                                 reference_higher_is_better=higher, fail_thr=threshold,
                                 failed_before=bool(before < threshold if higher else before > threshold),
                                 failed_after=bool(final < threshold if higher else final > threshold),
                                 moved=bool(p["automatic_correction"]), improved=bool(p["automatic_correction"] and gain > margin),
                                 worsened=bool(p["automatic_correction"] and gain < -margin), runtime_aligner_s=run.runtime_s))
            pd.DataFrame(rows).to_csv(out / "alignments.csv", index=False)
            print(f"{dataset} {a_id}-{b_id} {run.method}: {rows[-2]['verdict']} / {rows[-1]['correction_source']}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "alignments.csv", index=False)
    table = []
    for keys, g in list(R.groupby(["branch", "aligner", "dataset"], sort=False)) + [((b, a, "all"), g) for (b, a), g in R.groupby(["branch", "aligner"], sort=False)] \
            + [((b, "all three", "all"), g) for b, g in R.groupby("branch", sort=False)]:
        attempted = int((runs.method.map(METHODS) == keys[1]).sum()) if keys[2] == "all" and keys[1] in METHODS.values() else np.nan
        table.append(dict(branch=keys[0], aligner=keys[1], dataset=keys[2], attempted=attempted, scored=len(g), failures_before=int(g.failed_before.sum()),
                          reflected=int(g.mirrored.sum()), not_assessable=int((~g.assessable).sum()), moved=int(g.moved.sum()),
                          improved=int(g.improved.sum()), worsened=int(g.worsened.sum()), failures_after=int(g.failed_after.sum()),
                          acceptable_made_failure=int((~g.failed_before & g.failed_after).sum())))
    T = pd.DataFrame(table)
    T.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    failed = runs[runs.status.ne("success")]
    text = "\n".join([f"AlignQC {__version__}: fixed rules on CAST, STAligner and Spateo outputs ({len(ok)} of {len(runs)} runs succeeded).",
                      "Aligner failures: " + ("none" if failed.empty else "; ".join(f"{r.method} {r.dataset} {r.A}-{r.B}: {r.message}" for r in failed.itertuples())),
                      "", T.to_string(index=False)])
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
