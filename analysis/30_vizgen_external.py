"""Fixed-parameter external test on Vizgen S2R3 -> S2R2 and 13 manual landmarks.

The two animals are separate from the Moffitt development animal. This is one
external pair, not population calibration. Primary corrections use expression
only: a common mounting orientation across animals has not been verified. The
mounting-prior policy is a conditional secondary analysis. All decisions are
saved before reading landmarks; no landmarks or supervised affine results fit a
transform. Published STalign coordinates are an input, never the reference.
"""
import argparse
from pathlib import Path
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common3d as c3
from alignqc import __version__, audit, place_pose, shared_embedding, spot_confidence

ROOT = Path(__file__).resolve().parents[1]
PERTURBATIONS = {
    "identity": (False, 0., 0., 0.),
    "rotation180": (False, 180., 0., 0.),
    "mirror": (True, 0., 0., 0.),
    "translation800": (False, 0., 800., 0.),
}


def pose_transform(x, pose):
    """Export a pose in x's frame, retaining its rotation/reflection centre."""
    return c3.fit_rigid(x, place_pose(x, pose), allow_reflection=True)


def finite_mean(x):
    x = np.asarray(x)
    good = np.isfinite(x)
    return float(x[good].mean()) if good.any() else np.nan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/STalign_Vizgen/bins100")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/STalign_Vizgen/raw")
    parser.add_argument("--raw-cache", type=Path, help="reuse already completed FGW placements from an interrupted step-30 run")
    parser.add_argument("--native-stalign", type=Path, help="evaluate only completed step-31 native STalign fits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.raw_cache and args.native_stalign:
        parser.error("raw-cache and native-stalign select different input runs")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite an external test: {out}")
    A, B = [ad.read_h5ad(args.data / f"{sample}.h5ad") for sample in ("S2R2", "S2R3")]
    if (not A.var_names.equals(B.var_names) or A.n_vars != 483
            or any(a.uns.get("coordinate_units") != "micrometres" for a in (A, B))):
        parser.error("expected the matched 483-gene tables in micrometres from step 29")
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    za, zb = shared_embedding(A, B, na, nb)
    Ac, Bc = c3.coarse(A, "a"), c3.coarse(B, "b")
    out.mkdir(parents=True, exist_ok=True)
    (out / "placements").mkdir()
    cases, rows, stored = [], [], {}
    if args.native_stalign:
        runs = pd.read_csv(args.native_stalign / "runs.csv")
        if sorted(runs.initial_angle_deg.tolist()) != list(range(0, 360, 45)) or not runs.status.eq("success").all():
            raise ValueError("expected eight completed native STalign fits")
        for deg in sorted(runs.initial_angle_deg):
            file = args.native_stalign / f"angle_{deg:03d}.npz"
            with np.load(file) as z:
                if (not np.array_equal(z["native_a"], na) or not np.array_equal(z["native_b"], nb)
                        or "landmark_positions" not in z.files):
                    raise ValueError("native STalign inputs do not match, or query-point mapping is incomplete")
                cases.append(dict(name=f"native_stalign_{deg:03d}", base="native_stalign", xb=z["aligned_b"].copy(),
                                  native_model_file=file, native_posterior=z["matching_probability"].copy(), negative=False,
                                  native_image_scaling=str(z["image_scaling"]) if "image_scaling" in z.files else "unit_max_legacy"))
    for name, reflection in (() if args.native_stalign else (("fgw_so2", False), ("fgw_o2", True))):
        start = time.monotonic()
        if args.raw_cache:
            with np.load(args.raw_cache / "placements" / f"{name}.npz") as cache:
                if not np.array_equal(cache["native_a"], na) or not np.array_equal(cache["native_b"], nb):
                    raise ValueError("raw-cache coordinates do not match the current input")
                T = c3.fit_rigid(nb, cache["aligned_before"], True)
                if not np.allclose(c3.apply(T, nb), cache["aligned_before"], atol=1e-7, rtol=0):
                    raise ValueError("cached FGW placement is not a rigid transform")
        else:
            _, aligned = c3.run_fgw(Ac, Bc, allow_reflection=reflection)
            T = c3.fit_rigid(Bc.obsm["spatial"], aligned, True)
        cases.append(dict(name=name, base=name, xb=c3.apply(T, nb), base_transform=T,
                          perturb=(np.eye(2), np.zeros(2)), negative=False))
        print(f"{name}: raw alignment in {time.monotonic()-start:.1f}s", flush=True)
    published = B.obsm["published_stalign"]
    for label, pose in (() if args.native_stalign else PERTURBATIONS.items()):
        T = pose_transform(published, pose)
        cases.append(dict(name=f"published_stalign_{label}", base="published_stalign",
                          xb=c3.apply(T, published), perturb=T, negative=False))
    T = (np.eye(2), 10 * np.ptp(na, axis=0) + 10000.)
    if not args.native_stalign:
        cases.append(dict(name="no_overlap", base="published_stalign", xb=c3.apply(T, published),
                          perturb=T, negative=True))
        cases.append(dict(name="uninformative", base="published_stalign", xb=published.copy(),
                          perturb=(np.eye(2), np.zeros(2)), negative=True, uninformative=True))
    for seed in (() if args.native_stalign else range(5)):
        cases.append(dict(name=f"shuffled_expression_{seed}", base="published_stalign", xb=published.copy(),
                          perturb=(np.eye(2), np.zeros(2)), negative=True, shuffle_seed=seed))
    for case in cases:
        start = time.monotonic()
        ea, eb = za, zb
        if case.get("uninformative"):
            ea, eb = np.zeros_like(za), np.zeros_like(zb)
        if "shuffle_seed" in case:
            shuffled = B.copy()
            shuffled.X = B.X[np.random.default_rng(100+case["shuffle_seed"]).permutation(B.n_obs)].copy()
            ea, eb = shared_embedding(A, shuffled, na, nb)
        xb = case["xb"]
        p = audit(ea, eb, na, xb, nb, native_a=na)
        conf = (spot_confidence(ea, eb, na, xb, nb) if np.any(cKDTree(na).query(xb)[0] <= 250) else
                {key: np.full(len(xb), np.nan) for key in ("confidence", "local_rank", "similarity")})
        identity = (np.eye(2), np.zeros(2))
        expression = (pose_transform(xb, p["expression_pose"]) if p["expression_change"] == "gross" else identity)
        conditional = (pose_transform(xb, p["best_pose"]) if p["automatic_correction"] else identity)
        global_score, local_score = finite_mean(conf["confidence"]), finite_mean(conf["local_rank"])
        row = dict(case=case["name"], base=case["base"], negative_control=case["negative"],
                   version=__version__, frozen_method_commit="e993280", decision_rules_commit="ef3fc97", n_reference_bins=A.n_obs,
                   n_moving_bins=B.n_obs, n_genes=A.n_vars, n_boot=1000,
                   min_pose_score=0.5, min_overlap=0.5,
                   automatic_expression=p["expression_change"] == "gross",
                   automatic_conditional_prior=p["automatic_correction"],
                   mean_global_percentile=global_score, mean_local_rank=local_score,
                   pair_score=(global_score + local_score) / 2,
                   mean_expression_cosine=finite_mean(conf["similarity"]),
                   symmetric_nn_distance_um=float((cKDTree(na).query(xb)[0].mean() + cKDTree(xb).query(na)[0].mean()) / 2),
                   runtime_qc_s=time.monotonic()-start,
                   **{key: p[key] for key in ("verdict", "change", "assessable", "reason", "chirality",
                                              "reflected_input", "mounting_prior_applied", "correction_source",
                                              "expression_change", "expression_score", "current_score",
                                              "selected_score", "current_overlap", "selected_overlap")})
        if "native_posterior" in case:
            wm = case["native_posterior"]
            row.update(mean_native_matching_probability=finite_mean(wm),
                       native_image_scaling=case["native_image_scaling"],
                       native_posterior_domain_fraction=float(np.isfinite(wm).mean()),
                       mean_native_match_outside_zero=float(np.nan_to_num(wm, nan=0).mean()))
        rows.append(row)
        stored[case["name"]] = dict(case=case, expression=expression, conditional=conditional, conf=conf)
        np.savez_compressed(out / "placements" / f"{case['name']}.npz", native_a=na, native_b=nb,
                            aligned_before=xb, aligned_expression=c3.apply(expression, xb),
                            aligned_conditional_prior=c3.apply(conditional, xb),
                            R_expression=expression[0], t_expression=expression[1],
                            R_conditional=conditional[0], t_conditional=conditional[1],
                            confidence=conf["confidence"], local_rank=conf["local_rank"], similarity=conf["similarity"])
        pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
        print(f"{case['name']}: expression={p['expression_change']}; conditional={p['correction_source']}; "
              f"score={p['current_score']:.3f}; {row['runtime_qc_s']:.1f}s", flush=True)

    # Evaluation starts only after every algorithmic decision above has been saved.
    pa, pb = [np.asarray(np.load(args.raw / f"Merfish_S2_R{r}_points.npy", allow_pickle=True).item()["all"], float)
              for r in (2, 3)]
    if pa.shape != (13, 2) or pb.shape != pa.shape or not np.isfinite([pa, pb]).all():
        raise ValueError("expected 13 paired finite landmarks from the pinned authors' files")
    cells = pd.read_csv(args.raw / "STalign_S2R3_to_S2R2.csv.gz",
                        usecols=["center_x", "center_y", "STalign_x", "STalign_y"])
    native_cells = cells[["center_x", "center_y"]].to_numpy()
    published_cells = cells[["STalign_x", "STalign_y"]].to_numpy()
    mapped_published = LinearNDInterpolator(native_cells, published_cells)(pb)
    source_cell_distance = cKDTree(native_cells).query(pb)[0]
    proxy_distance, proxy_index = cKDTree(nb).query(pb)
    point_rows, summaries = [], []
    for row in rows:
        obj = stored[row["case"]]
        case = obj["case"]
        native_point_posterior = np.full(len(pb), np.nan)
        if case["base"] == "native_stalign":
            with np.load(case["native_model_file"]) as z:
                if not np.array_equal(z["landmark_source"], pb):
                    raise ValueError("native STalign query-point identities differ")
                before = z["landmark_positions"].copy()
                native_point_posterior = z["landmark_matching_probability"].copy()
        else:
            before = (c3.apply(case["base_transform"], pb) if case["base"].startswith("fgw_")
                      else c3.apply(case["perturb"], mapped_published))
        positions = dict(before=before, expression=c3.apply(obj["expression"], before),
                         conditional_prior=c3.apply(obj["conditional"], before))
        distances = {key: np.linalg.norm(pos-pa, axis=1) for key, pos in positions.items()}
        summary = {**row, "n_landmarks": len(pa), "n_evaluable": int(np.isfinite(distances["before"]).sum()),
                   "published_map_interpolated": case["base"] == "published_stalign"}
        for key, values in distances.items():
            finite = values[np.isfinite(values)]
            summary[f"median_tre_{key}_um"] = float(np.median(finite)) if len(finite) else np.nan
            summary[f"mean_tre_{key}_um"] = finite_mean(values)
        summaries.append(summary)
        for k in range(len(pa)):
            point_rows.append(dict(case=case["name"], point=k, source_x=pb[k, 0], source_y=pb[k, 1],
                                   target_x=pa[k, 0], target_y=pa[k, 1],
                                   native_source_cell_distance_um=source_cell_distance[k],
                                   confidence_proxy_distance_um=proxy_distance[k],
                                   native_matching_probability_at_landmark=native_point_posterior[k],
                                   native_matching_probability_nearby_bin=(case["native_posterior"][proxy_index[k]]
                                       if "native_posterior" in case and proxy_distance[k] <= 250 else np.nan),
                                   nearby_bin_confidence=(obj["conf"]["confidence"][proxy_index[k]]
                                                          if proxy_distance[k] <= 250 else np.nan),
                                   **{f"tre_{key}_um": values[k] for key, values in distances.items()}))
    pd.DataFrame(point_rows).to_csv(out / "landmark_errors.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary[["case", "n_evaluable", "median_tre_before_um", "median_tre_expression_um",
                   "median_tre_conditional_prior_um"]].round(2).to_string(index=False), flush=True)
    print("One external cross-animal pair. Perturbations and landmarks are not independent biological replicates.", flush=True)


if __name__ == "__main__":
    main()
