"""Step 49: fixed-rule AlignQC evaluation on two further manual-landmark pairs (inputs verified in step 45).

  mob_st1k      mouse olfactory bulb, ST1K (200-um spot pitch), Rep1_MOB <- Rep2_MOB, 14 author landmarks
  heart_visium  human developing heart, Visium (100-um pitch), V10F24-105_A1 <- V10F24-105_B1, 16 author landmarks

Nothing is tuned here: v0.6 defaults, the same cases as step 30 where they exist. Pixel coordinates are converted
to micrometres with the platform's spot pitch divided by the median nearest-neighbour spot distance. Genes: shared
identifiers detected in >= 5% of spots of both sections, the 2,000 with the largest variance of log-normalised
expression over both sections (fixed before any evaluation).

Input placements of the moving section (B):
  fgw_so2 / fgw_o2            PASTE objective solved with POT's FGW solver, proper / reflection-permitting fit
  landmark_rigid_<perturb>    proper rigid fit to the author landmarks, then identity, 180 deg, mirror, +800 um.
                              Landmarks build these INPUTS only (there is no published alignment to perturb);
                              AlignQC never sees landmarks.
Primary policy: expression only. The mounting-prior policy is a conditional secondary analysis.
All decisions are written before landmark errors are computed. Two pairs, one per tissue: not a population estimate.

    python analysis/49_external_landmarks.py --data-root <root with data/external_landmarks> --output results/49_external_landmarks_v0.6
"""
import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest import __version__, audit, place_pose, shared_embedding, spot_confidence

PAIRS = {"mob_st1k": ("Rep1_MOB", "Rep2_MOB", 200.0), "heart_visium": ("V10F24-105_A1", "V10F24-105_B1", 100.0)}
PERTURBATIONS = {"identity": (False, 0., 0., 0.), "rotation180": (False, 180., 0., 0.), "mirror": (True, 0., 0., 0.),
                 "translation800": (False, 0., 800., 0.)}
N_GENES = 2000


def load(path, pitch):
    a = ad.read_h5ad(path)
    key = "gene_ids" if "gene_ids" in a.var else None
    a.var_names = a.var[key].astype(str) if key else a.var_names.astype(str)
    xy = np.asarray(a.obsm["spatial"], float)
    nn = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    scale = pitch / nn
    a.obsm["spatial"] = xy * scale
    a.X = sparse.csr_matrix(a.X).astype(np.float64)
    return a, scale


def select_genes(A, B):
    shared = A.var_names.intersection(B.var_names)
    A, B = A[:, shared].copy(), B[:, shared].copy()
    keep = (np.asarray((A.X > 0).mean(0)).ravel() >= .05) & (np.asarray((B.X > 0).mean(0)).ravel() >= .05)
    X = sparse.vstack([A.X, B.X]).tocsr()
    X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
    X.data = np.log1p(X.data)
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2
    var[~keep] = -1
    index = np.sort(np.argsort(-var)[:N_GENES])
    assert keep[index].all()
    return A[:, index].copy(), B[:, index].copy(), int(len(shared)), int(keep.sum())


def pose_transform(x, pose):
    return c3.fit_rigid(x, place_pose(x, pose), allow_reflection=True)


def finite_mean(x):
    x = np.asarray(x)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite an external test: {out}")
    (out / "placements").mkdir(parents=True)
    base = args.data_root.resolve() / "data/external_landmarks/eggplant"
    rows, stored, inputs = [], {}, []
    for dataset, (sa, sb, pitch) in PAIRS.items():
        (A, ka), (B, kb) = load(base / dataset / f"{sa}.h5ad", pitch), load(base / dataset / f"{sb}.h5ad", pitch)
        A, B, n_shared, n_detected = select_genes(A, B)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        la, lb = [pd.read_csv(base / dataset / f"{s}.tsv", sep="\t", index_col=0) for s in (sa, sb)]
        assert la.index.equals(lb.index)
        pa, pb = la[["xcoord", "ycoord"]].to_numpy(float) * ka, lb[["xcoord", "ycoord"]].to_numpy(float) * kb
        inputs.append(dict(dataset=dataset, reference=sa, moving=sb, spot_pitch_um=pitch, um_per_pixel_reference=ka,
                           um_per_pixel_moving=kb, n_reference_spots=A.n_obs, n_moving_spots=B.n_obs, n_shared_genes=n_shared,
                           n_detected_genes=n_detected, n_genes=A.n_vars, n_landmarks=len(pa)))
        za, zb = shared_embedding(A, B, na, nb)
        cases = []
        for name, reflection in (("fgw_so2", False), ("fgw_o2", True)):
            start = time.monotonic()
            _, aligned = c3.run_fgw(A, B, allow_reflection=reflection)
            T = c3.fit_rigid(nb, aligned, True)
            cases.append(dict(name=name, base=name, transform=T))
            print(f"{dataset} {name}: FGW in {time.monotonic()-start:.1f}s", flush=True)
        G = c3.fit_rigid(pb, pa, False)                       # landmark-based proper rigid placement (input only)
        placed = c3.apply(G, nb)
        for label, pose in PERTURBATIONS.items():
            cases.append(dict(name=f"landmark_rigid_{label}", base="landmark_rigid", transform=c3.compose(pose_transform(placed, pose), G)))
        for case in cases:
            start = time.monotonic()
            xb = c3.apply(case["transform"], nb)
            p = audit(za, zb, na, xb, nb, native_a=na)
            conf = spot_confidence(za, zb, na, xb, nb)
            identity = (np.eye(2), np.zeros(2))
            expression = pose_transform(xb, p["expression_pose"]) if p["expression_change"] == "gross" else identity
            conditional = pose_transform(xb, p["best_pose"]) if p["automatic_correction"] else identity
            g, l = finite_mean(conf["confidence"]), finite_mean(conf["local_rank"])
            row = dict(dataset=dataset, case=case["name"], base=case["base"], version=__version__, n_genes=A.n_vars,
                       automatic_expression=p["expression_change"] == "gross", automatic_conditional_prior=p["automatic_correction"],
                       mean_global_percentile=g, mean_local_rank=l, pair_score=(g + l) / 2,
                       mean_expression_cosine=finite_mean(conf["similarity"]), runtime_qc_s=time.monotonic() - start,
                       **{k: p[k] for k in ("verdict", "change", "assessable", "reason", "chirality", "chirality_gap", "self_symmetry",
                                            "reflected_input", "mounting_prior_applied", "correction_source", "expression_change",
                                            "expression_score", "current_score", "selected_score", "current_overlap", "selected_overlap")})
            rows.append(row)
            stored[(dataset, case["name"])] = dict(case=case, expression=expression, conditional=conditional, pa=pa, pb=pb)
            np.savez_compressed(out / "placements" / f"{dataset}__{case['name']}.npz", native_a=na, native_b=nb, aligned_before=xb,
                                aligned_expression=c3.apply(expression, xb), aligned_conditional_prior=c3.apply(conditional, xb),
                                R_before=case["transform"][0], t_before=case["transform"][1],
                                R_expression=expression[0], t_expression=expression[1], R_conditional=conditional[0],
                                t_conditional=conditional[1], confidence=conf["confidence"], landmarks_a=pa, landmarks_b=pb)
            pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
            print(f"{dataset} {case['name']}: expression={p['expression_change']}; conditional={p['correction_source']}; "
                  f"score={p['current_score']:.3f}; verdict={p['verdict']}", flush=True)
    pd.DataFrame(inputs).to_csv(out / "inputs.csv", index=False)

    # Evaluation starts only after every decision above has been saved.
    points, summaries = [], []
    for row in rows:
        obj = stored[(row["dataset"], row["case"])]
        before = c3.apply(obj["case"]["transform"], obj["pb"])
        positions = dict(before=before, expression=c3.apply(obj["expression"], before), conditional_prior=c3.apply(obj["conditional"], before))
        distances = {k: np.linalg.norm(v - obj["pa"], axis=1) for k, v in positions.items()}
        summaries.append({**row, "n_landmarks": len(obj["pa"]),
                          **{f"median_tre_{k}_um": float(np.median(v)) for k, v in distances.items()},
                          **{f"mean_tre_{k}_um": float(np.mean(v)) for k, v in distances.items()}})
        for k in range(len(obj["pa"])):
            points.append(dict(dataset=row["dataset"], case=row["case"], point=k, **{f"tre_{key}_um": v[k] for key, v in distances.items()}))
    pd.DataFrame(points).to_csv(out / "landmark_errors.csv", index=False)
    S = pd.DataFrame(summaries)
    S.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    text = "\n".join([f"AlignQC {__version__}: fixed rules on two further manual-landmark pairs (one pair per tissue; not a population estimate).",
                      "landmark_rigid_* inputs are built from the landmarks; decisions never use landmarks.", "",
                      pd.DataFrame(inputs).to_string(index=False), "",
                      S[["dataset", "case", "verdict", "automatic_expression", "automatic_conditional_prior", "current_score", "pair_score",
                         "median_tre_before_um", "median_tre_expression_um", "median_tre_conditional_prior_um"]].round(3).to_string(index=False)])
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
