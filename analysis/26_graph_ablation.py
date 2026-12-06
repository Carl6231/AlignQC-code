"""Re-evaluate cached raw edges with a reflection-aware solver and matched policies.

No aligner is rerun. Source edges and scientific inputs are read-only. Each policy
uses the same sections, edge set, anchor and O(2) solver. The geometry policy finds
the closest proper rigid map to the raw placement without expression. The mounting
policy instead uses expression to search a prior-triggered pose. Neither makes
the dataset's reference coordinates into anatomical ground truth.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common3d as c3
from alignqc import __version__, audit, place_pose, shared_embedding
from alignqc.graph import chain, solve_graph, weight


POLICIES = ("raw_uniform", "geometry_uniform", "mounting_uniform", "expression_uniform", "combined_uniform",
            "combined_weighted", "combined_weighted_alternatives")


def edge_variants(raw, native_b, result):
    transforms = {name: raw for name in ("raw", "mounting", "expression", "combined", "alternative")}
    scores = {name: result["current_score"] for name in transforms}
    transforms["geometry"] = (raw if np.linalg.det(raw[0]) > 0 else
                              c3.fit_rigid(native_b, c3.apply(raw, native_b), False))
    # No expression search or scoring in this mounting-only comparator.
    scores["geometry"] = np.nan
    if result["expression_change"] == "gross":
        x = place_pose(c3.apply(raw, native_b), result["expression_pose"])
        transforms["expression"] = c3.fit_rigid(native_b, x, True)
        scores["expression"] = result["expression_score"]
    if result["mounting_prior_applied"]:
        transforms["mounting"] = c3.fit_rigid(native_b, result["best_pose_xb"], True)
        scores["mounting"] = result["selected_score"]
    if result["automatic_correction"]:
        transforms["combined"] = c3.fit_rigid(native_b, result["best_pose_xb"], True)
        scores["combined"] = result["selected_score"]
    transforms["alternative"] = transforms["combined"]
    scores["alternative"] = scores["combined"]
    if result["change"] == "gross_uncertain" and result["assessable"]:
        transforms["alternative"] = c3.fit_rigid(native_b, result["best_pose_xb"], True)
        scores["alternative"] = result["selected_score"]
    return transforms, scores


def reconstruct(N, anchor, G, edge_rows, transforms):
    raw_neighbours = {(i, j): transforms[(i, j)]["raw"] for i, j in transforms if j == i + 1}
    if set(raw_neighbours) != {(i, i + 1) for i in range(N - 1)}:
        raise ValueError("each aligner must supply every adjacent edge; no silent section subset")
    init = chain(N, anchor, G, raw_neighbours)
    poses, diagnostics = {"chain_raw": init}, []
    for policy in POLICIES:
        variant = policy.split("_")[0]
        weighted = "weighted" in policy
        edges = [(int(r["i"]), int(r["j"]), *transforms[(r["i"], r["j"])][variant],
                  weight(r[f"score_{variant}"]) if weighted else 1.0) for r in edge_rows]
        if policy.endswith("alternatives"):
            edges += [(int(r["i"]), int(r["j"]), *transforms[(r["i"], r["j"])]["alternative"],
                       weight(r["score_alternative"])) for r in edge_rows
                      if r["change"] == "gross_uncertain" and r["assessable"]]
        poses[policy], info = solve_graph(N, anchor, G, edges, init, return_diagnostics=True)
        diagnostics.append({"policy": policy, **info})
    return poses, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=("AllenMERFISH", "Zhuang-ABCA-3", "Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-4", "mHypothalamus",
                                 "Slideseq-Macosko"))
    parser.add_argument("--data-root", type=Path, default=c3.ROOT,
                        help="original project root containing data/ and section catalogues")
    parser.add_argument("--source-graph", type=Path, required=True,
                        help="existing step-16 directory with edges.csv and raw transforms")
    parser.add_argument("--output", type=Path, required=True, help="new, empty result directory")
    parser.add_argument("--aligner", action="append", help="restrict to named cached aligner(s)")
    parser.add_argument("--min-section-bins", type=int, default=1500)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    c3.ROOT = args.data_root.resolve()
    source = args.source_graph.resolve()
    if not (source / "edges.csv").is_file():
        parser.error(f"missing cached edge table: {source / 'edges.csv'}")
    sec = c3.sections(args.dataset, min_bins=args.min_section_bins)
    N, anchor = len(sec), len(sec) // 2
    if N < 2:
        parser.error("at least two contiguous sections are required")
    if not (source / "sections.csv").is_file():
        parser.error("source sections.csv is required to verify cached edge identities")
    original_sections = pd.read_csv(source / "sections.csv").sort_values("idx")
    if (original_sections.idx.tolist() != list(range(N))
            or original_sections.section.astype(str).tolist() != sec.section.astype(str).tolist()):
        parser.error("source section identities/order differ from the selected data catalogue")
    for col in ("n_bins", "units_per_um", "sampling_seed", "reference_kind", "expression_scale"):
        if col in sec and col in original_sections and not np.array_equal(sec[col], original_sections[col]):
            parser.error(f"source section {col} differs from the selected data catalogue")
    table = pd.read_csv(source / "edges.csv")
    if "status" in table and not table.status.eq("success").all():
        parser.error("source contains failed alignments; failures cannot be scored as successful outputs")
    if args.aligner:
        missing = set(args.aligner) - set(table.aligner)
        if missing:
            parser.error(f"aligners not present: {sorted(missing)}")
        table = table[table.aligner.isin(args.aligner)].copy()
    if table.empty or table.duplicated(["aligner", "i", "j"]).any():
        parser.error("empty or duplicated edge table")
    for r in table.itertuples():
        if not (0 <= r.i < r.j < N) or int(r.i) != r.i or int(r.j) != r.j:
            parser.error("edge indices do not match the selected section catalogue")
        f = source / "edges" / f"{r.aligner}__{int(r.i):03d}_{int(r.j):03d}.npz"
        if not f.is_file():
            parser.error(f"missing raw transform: {f}")
    for name, group in table.groupby("aligner"):
        adjacent = set(zip(group.loc[group.j == group.i + 1, "i"], group.loc[group.j == group.i + 1, "j"]))
        if adjacent != {(i, i + 1) for i in range(N - 1)}:
            parser.error(f"{name}: missing adjacent edges; cannot evaluate the full series")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite existing results: {out}")
    if out == source or source in out.parents:
        parser.error("output must be separate from the source graph")
    unit = float(sec.units_per_um.iloc[0]) if "units_per_um" in sec else 1.0
    if not np.isfinite(unit) or unit <= 0 or ("units_per_um" in sec and not np.allclose(sec.units_per_um, unit)):
        parser.error("all sections must share one finite positive coordinate scale")
    reference_kind = str(sec.reference_kind.iloc[0]) if "reference_kind" in sec else "legacy_unspecified_reference"
    cache = {}

    def load(i):
        if i not in cache:
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[i] = c3.load(args.dataset, sec, i)
        return cache[i]

    # Reading a real section precedes creation of any output.
    first = load(anchor)
    G = c3.fit_rigid(first.obsm["spatial"], first.obsm["spatial_ref"], False)
    out.mkdir(parents=True, exist_ok=True)
    (out / "edges").mkdir(exist_ok=True)
    edge_rows, transforms = [], {}
    for (i, j), group in table.groupby(["i", "j"], sort=True):
        i, j = int(i), int(j)
        A, B = load(i), load(j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        za, zb = shared_embedding(A, B, na, nb)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], False)
        reference_handedness = c3.handed(na, A.obsm["spatial_ref"]) * c3.handed(nb, B.obsm["spatial_ref"])
        for r in group.itertuples():
            f = source / "edges" / f"{r.aligner}__{i:03d}_{j:03d}.npz"
            with np.load(f) as z:
                raw = (z["R_raw"].copy(), z["t_raw"].copy())
            p = audit(za, zb, na, c3.apply(raw, nb), nb, native_a=na, n_boot=args.n_boot)
            tr, scores = edge_variants(raw, nb, p)
            transforms[(r.aligner, i, j)] = tr
            row = {"dataset": args.dataset, "aligner": r.aligner, "i": i, "j": j,
                   "reference_kind": reference_kind,
                   "section_a": sec.section[i], "section_b": sec.section[j],
                   "section_separation_um": float(sec.z_um[j]-sec.z_um[i]),
                   "reference_relative_handedness": reference_handedness,
                   "version": __version__, "n_boot": args.n_boot, "min_pose_score": 0.5, "min_overlap": 0.5,
                   **{key: p[key] for key in ("verdict", "change", "assessable", "reason", "chirality",
                                             "reflected_input", "mounting_prior_applied", "correction_source",
                                             "expression_change", "current_overlap", "selected_overlap",
                                             "automatic_correction", "chirality_gap", "improvement", "improvement_p", "n_blocks")},
                   "chirality_ci_lower": p["chirality_ci"][0], "chirality_ci_upper": p["chirality_ci"][1],
                   "improvement_ci_lower": p["improvement_ci"][0], "improvement_ci_upper": p["improvement_ci"][1],
                   **{f"score_{v}": s for v, s in scores.items()}}
            for v, T in tr.items():
                pos = c3.apply(c3.compose(GA, T), nb)
                row[f"deviation_{v}_um"] = float(np.median(np.linalg.norm(pos - B.obsm["spatial_ref"], axis=1))) / unit
                row[f"reflected_{v}_against_reference"] = int(np.sign(np.linalg.det(T[0]))) != reference_handedness
            proposed = c3.apply(GA, p["best_pose_xb"])
            row["deviation_proposed_um"] = float(np.median(np.linalg.norm(proposed-B.obsm["spatial_ref"], axis=1))) / unit
            edge_rows.append(row)
            np.savez_compressed(out / "edges" / f"{r.aligner}__{i:03d}_{j:03d}.npz",
                                **{f"R_{v}": T[0] for v, T in tr.items()},
                                **{f"t_{v}": T[1] for v, T in tr.items()})
            pd.DataFrame(edge_rows).to_csv(out / "edges.csv", index=False)
            print(f"{len(edge_rows)}/{len(table)} {r.aligner} {i}->{j}: {p['verdict']} / {p['correction_source']}", flush=True)
    section_rows, diagnostic_rows = [], []
    for name in sorted(table.aligner.unique()):
        rows = [r for r in edge_rows if r["aligner"] == name]
        ts = {(i, j): T for (a, i, j), T in transforms.items() if a == name}
        poses, ds = reconstruct(N, anchor, G, rows, ts)
        diagnostic_rows.extend({"aligner": name, **d} for d in ds)
        for n in range(N):
            s = load(n)
            nat, ref = s.obsm["spatial"], s.obsm["spatial_ref"]
            floor = np.median(np.linalg.norm(c3.apply(c3.fit_rigid(nat, ref, False), nat) - ref, axis=1)) / unit
            for policy, pp in poses.items():
                err = np.median(np.linalg.norm(c3.apply(pp[n], nat) - ref, axis=1)) / unit
                section_rows.append({"dataset": args.dataset, "aligner": name, "policy": policy,
                                     "idx": n, "section": sec.section[n], "z_um": sec.z_um[n],
                                     "is_anchor": n == anchor,
                                     "reference_kind": reference_kind, "reference_deviation_um": err,
                                     "rigid_floor_um": floor})
    sections = pd.DataFrame(section_rows)
    sections.to_csv(out / "sections.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(out / "graph_diagnostics.csv", index=False)
    summary = sections.groupby(["dataset", "aligner", "policy"]).agg(
        n_sections=("idx", "size"), reference_kind=("reference_kind", "first"),
        median_reference_deviation_um=("reference_deviation_um", "median"),
        mean_reference_deviation_um=("reference_deviation_um", "mean"),
        sections_gt500um=("reference_deviation_um", lambda x: int((x > 500).sum())))
    summary.to_csv(out / "summary.csv")
    print(summary.round(2).to_string(), flush=True)
    print(f"Reference: {reference_kind}. Deviations depend on that reference, not on anatomical ground truth by default.", flush=True)
    print("These are within-series comparisons, not independent-animal calibration.", flush=True)


if __name__ == "__main__":
    main()
