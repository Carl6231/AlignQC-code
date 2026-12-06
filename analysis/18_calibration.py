"""Step 18: re-evaluate evidence and correction decisions against independent reference information.

The primary set contains DLPFC layer labels and Allen/Zhuang registered CCF references.
The legacy 1,407-row set included 90 hypothalamus alignments against independently
centred slice layouts; those do not establish registration correctness and are excluded.
Actual totals are derived from the input catalogues, not assumed from the manuscript.
All inputs and cache identities are checked before workers start. The mounting prior
requires an explicit --mounting-prior flag; expression-only evaluation is the default.
"""
import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common3d as c3  # noqa: E402
from alignqc import __version__ as VERSION, audit, shared_embedding  # noqa: E402
from evaluation_io import pair_catalog, read_cache, require_files, settings, write_csv  # noqa: E402

ROOT = c3.ROOT
MOUNTING_PRIOR = False
MIN_SECTION_BINS = 1500
OUT = ROOT / "results" / f"18_calibration_{VERSION}"
PARTS = OUT / "parts"
GRAPH_DIR = {"AllenMERFISH": "v0.3.1", "Zhuang-ABCA-3": "v0.3.1", "Zhuang-ABCA-1": "v0.3.1"}
DL_SETS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
AL_SETS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]


def audit_cols(p):
    return {k: p[k] for k in ("current_score", "best_unmirrored_score", "best_mirrored_score", "chirality_gap",
                              "chirality_p", "improvement", "improvement_p", "self_symmetry", "verdict", "change",
                              "chirality", "n_blocks", "reflected_input", "mounting_prior_applied",
                              "assessable", "reason", "automatic_correction", "correction_source",
                              "expression_change", "current_overlap", "selected_overlap", "selected_score")} | {"pose_mirror": bool(p["best_pose"][0]), "chirality_lo": p["chirality_ci"][0], "chirality_hi": p["chirality_ci"][1],
                                                          "improvement_lo": p["improvement_ci"][0]}


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    if not ok_a.any() or not ok_b.any():
        return np.nan
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return float(agree.mean()) if len(agree) else np.nan


def job(task):
    kind = task[0]
    f = part_path(task)
    if f.exists():
        read_part(task)
        return f
    if kind == "dlpfc":
        _, a_id, b_id = task
        H5 = ROOT / "data" / "DLPFC" / "h5ad"
        hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        za, zb = shared_embedding(A, B, na, nb)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        rows = []
        for k in DL_SETS:
            fz = ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz"
            z = np.load(fz)
            xa, xb = z["xa"], z["xb"]
            p = audit(za, zb, xa, xb, nb, native_a=na, mounting_prior=MOUNTING_PRIOR)
            mir = c3.handed(na, xa) != c3.handed(nb, xb)
            q0, q1 = q_layers(xa, la, xb, lb), q_layers(xa, la, p["best_pose_xb"], lb)
            rows.append({"dataset": "DLPFC", "aligner": k, "A": a_id, "B": b_id, **audit_cols(p), "mirrored": mir,
                         "reference_before": q0, "reference_after_candidate": q1, "reference_higher_is_better": True})
    elif kind == "allen":
        _, a_id, b_id = task
        BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
        A, B = ad.read_h5ad(BINS / f"{a_id}.h5ad"), ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        nb = B.obsm["spatial"]
        za, zb = shared_embedding(A, B, A.obsm["spatial"], nb)
        rows = []
        for k in AL_SETS:
            fz = ROOT / "results" / "07_allen_align" / "aligned" / k / f"{a_id}__{b_id}.npz"
            z = np.load(fz)
            xa, xb, ref = z["xa"], z["xb"], z["xb_ref"]
            p = audit(za, zb, xa, xb, nb, native_a=A.obsm["spatial"], mounting_prior=MOUNTING_PRIOR)
            rows.append({"dataset": "Allen pairs", "aligner": k, "A": a_id, "B": b_id, **audit_cols(p),
                         "mirrored": c3.handed(nb, xb) != c3.handed(nb, ref),
                         "reference_before": np.median(np.linalg.norm(xb - ref, axis=1)),
                         "reference_after_candidate": np.median(np.linalg.norm(p["best_pose_xb"] - ref, axis=1)),
                         "reference_higher_is_better": False})
    else:  # pose-graph edge
        _, ds, name, i, j = task
        sec = c3.sections(ds, min_bins=MIN_SECTION_BINS)
        A, B = c3.load(ds, sec, i), c3.load(ds, sec, j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        z = np.load(ROOT / "results" / f"16_graph_{ds}_{GRAPH_DIR[ds]}" / "edges" / f"{name}__{i:03d}_{j:03d}.npz")
        u = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0  # errors reported in um
        T = (z["R_raw"], z["t_raw"])
        za, zb = shared_embedding(A, B, na, nb)
        xb = c3.apply(T, nb)
        p = audit(za, zb, na, xb, nb, native_a=na, mounting_prior=MOUNTING_PRIOR)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
        ref = B.obsm["spatial_ref"]
        x0 = c3.apply(GA, xb)
        x1 = c3.apply(GA, p["best_pose_xb"])
        rows = [{"dataset": ds, "aligner": name, "A": i, "B": j, **audit_cols(p),
                 "mirrored": c3.handed(nb, x0) != c3.handed(nb, ref),
                 "reference_before": np.median(np.linalg.norm(x0 - ref, axis=1)) / u,
                 "reference_after_candidate": np.median(np.linalg.norm(x1 - ref, axis=1)) / u, "reference_higher_is_better": False}]
    for row in rows:
        row.update(run_settings())
        row["A"], row["B"] = str(row["A"]), str(row["B"])
        row["reference_kind"] = ("manual_cortical_layer_labels" if kind == "dlpfc"
                                  else "registered_Allen_CCF_coordinates")
        row["reference_after_automatic"] = (row["reference_after_candidate"] if row["automatic_correction"]
                                             else row["reference_before"])
    write_csv(pd.DataFrame(rows), f)
    print(task, "done", flush=True)
    return f


def configure(root, out, mounting_prior, min_section_bins, graph_version="v0.3.1"):
    global ROOT, OUT, PARTS, MOUNTING_PRIOR, MIN_SECTION_BINS, GRAPH_DIR
    ROOT, OUT = Path(root), Path(out)
    PARTS = OUT / "parts"
    MOUNTING_PRIOR, MIN_SECTION_BINS = mounting_prior, min_section_bins
    GRAPH_DIR = dict.fromkeys(GRAPH_DIR, graph_version)
    c3.ROOT = ROOT


def run_settings():
    return settings(ROOT, mounting_prior_enabled=MOUNTING_PRIOR, min_section_bins=MIN_SECTION_BINS,
                    source_graph_version=next(iter(GRAPH_DIR.values())))


def part_path(task):
    return PARTS / ("__".join(str(t) for t in task).replace("/", "_") + ".csv")


def expected_rows(task):
    if task[0] in ("dlpfc", "allen"):
        dataset, aligners = ("DLPFC", DL_SETS) if task[0] == "dlpfc" else ("Allen pairs", AL_SETS)
        return {(dataset, al, str(task[1]), str(task[2])) for al in aligners}
    _, ds, al, i, j = task
    return {(ds, al, str(i), str(j))}


def read_part(task):
    return read_cache(part_path(task), ("dataset", "aligner", "A", "B"), expected_rows(task),
                      ("assessable", "reason", "automatic_correction", "correction_source", "chirality", "change",
                       "mirrored", "reference_kind", "reference_before", "reference_after_candidate",
                       "reference_after_automatic", "reference_higher_is_better"), run_settings(), complete=True)


def input_tasks():
    pairs = pair_catalog(ROOT / "results/02b_fgw/pairs.csv")
    allen = pair_catalog(ROOT / "results/07_allen_align/pair_list.csv")
    tasks = [("dlpfc", r.A, r.B) for r in pairs.itertuples()]
    tasks += [("allen", r.A, r.B) for r in allen.itertuples()]
    files = [ROOT / "results/02_paste/hvg.txt"]
    for table, folder in ((pairs, "DLPFC/h5ad"), (allen, "AllenMERFISH/bins100")):
        files += [ROOT / "data" / folder / f"{sid}.h5ad" for sid in set(table.A) | set(table.B)]
    files += [ROOT / "results" / al / "pairs" / f"{r.A}_{r.B}.npz"
              for r in pairs.itertuples() for al in DL_SETS]
    files += [ROOT / "results/07_allen_align/aligned" / al / f"{r.A}__{r.B}.npz"
              for r in allen.itertuples() for al in AL_SETS]
    for ds, version in GRAPH_DIR.items():
        source = ROOT / "results" / f"16_graph_{ds}_{version}"
        require_files([source / "edges.csv", source / "sections.csv"])
        sec = c3.sections(ds, min_bins=MIN_SECTION_BINS)
        original = pd.read_csv(source / "sections.csv").sort_values("idx")
        if (len(sec) < 2 or original.idx.tolist() != list(range(len(sec)))
                or original.section.astype(str).tolist() != sec.section.astype(str).tolist()):
            raise ValueError(f"cached graph sections differ from the selected input series: {source}")
        for col in ("n_bins", "units_per_um", "sampling_seed", "reference_kind", "expression_scale"):
            if col in sec and col in original and not np.array_equal(sec[col], original[col]):
                raise ValueError(f"cached graph {col} differs from the selected inputs: {source}")
        unit = sec.units_per_um if "units_per_um" in sec else pd.Series([1.])
        if not (np.isfinite(unit) & (unit > 0)).all() or not np.allclose(unit, unit.iloc[0]):
            raise ValueError(f"one positive finite coordinate scale is required: {ds}")
        ed = pd.read_csv(source / "edges.csv")
        if not {"aligner", "i", "j"} <= set(ed) or ed.empty or ed.duplicated(["aligner", "i", "j"]).any():
            raise ValueError(f"nonempty unique graph edges required: {source}")
        if "status" in ed and not ed.status.eq("success").all():
            raise ValueError(f"failed graph alignments cannot be evaluated as successes: {source}")
        expected = {(name, i, j) for name in c3.ALIGNERS for i in range(len(sec))
                    for j in range(i + 1, min(i + 4, len(sec)))}
        if set(zip(ed.aligner, ed.i, ed.j)) != expected:
            raise ValueError(f"all three aligners and all neighbour-1/2/3 edges are required: {source}")
        for r in ed.itertuples():
            if not (0 <= r.i < r.j < len(sec)) or int(r.i) != r.i or int(r.j) != r.j:
                raise ValueError(f"invalid cached edge indices: {source}")
            tasks.append(("edge", ds, r.aligner, int(r.i), int(r.j)))
            files.append(source / "edges" / f"{r.aligner}__{int(r.i):03d}_{int(r.j):03d}.npz")
        files += [ROOT / "data" / ds / "bins100" / f"{sid}.h5ad" for sid in sec.section]
    require_files(files)
    if not (ROOT / "results/02_paste/hvg.txt").read_text().split():
        raise ValueError("empty shared-gene list")
    return tasks


def summarize(d):
    lines = [f"AlignQC {VERSION}: {len(d)} evaluated alignments",
             "Rows share animals, sections and aligners; counts are not independent biological replicates.",
             "Percentile scores are not correctness probabilities; bootstrap intervals condition on selected poses."]
    valid_refs = d.reference_kind.isin(["manual_cortical_layer_labels", "registered_Allen_CCF_coordinates"])
    lines.append(f"Independent reference information: {int(valid_refs.sum())}; descriptive-only layouts: {int((~valid_refs).sum())}")
    d = d.loc[valid_refs].copy()
    lines.append(f"Assessable: {int(d.assessable.sum())}/{len(d)}; abstention reasons: "
                 f"{d.loc[~d.assessable, 'reason'].value_counts().to_dict()}")
    called = d.assessable & d.chirality.isin(["as aligned", "mirrored fits better"]) & d.mirrored.notna()
    wrong = called & ((d.chirality == "as aligned") == d.mirrored)
    lines.append(f"Handedness calls: {int(called.sum())}; discordant with reference: {int(wrong.sum())}")
    for dataset, g in d.groupby("dataset"):
        lines.append(f"\n{dataset}: n={len(g)}, assessable={int(g.assessable.sum())}, automatic={int(g.automatic_correction.sum())}")
        finite = np.isfinite(g.reference_before) & np.isfinite(g.reference_after_candidate)
        higher = g.reference_higher_is_better
        better = finite & np.where(higher, g.reference_after_candidate > g.reference_before + 0.02,
                                   g.reference_after_candidate < g.reference_before - 50)
        worse = finite & np.where(higher, g.reference_after_candidate < g.reference_before - 0.02,
                                  g.reference_after_candidate > g.reference_before + 50)
        auto = g.assessable & g.automatic_correction
        for label, select in (("automatic", auto), ("automatic from expression", auto & g.correction_source.eq("expression")),
                              ("automatic from mounting prior", auto & g.correction_source.eq("mounting_prior")),
                              ("fine candidates (not applied)", g.assessable & g.change.eq("fine")),
                              ("uncertain gross candidates (not applied)", g.assessable & g.change.eq("gross_uncertain"))):
            lines.append(f"  {label}: selected={int(select.sum())}, evaluable={int((select & finite).sum())}, "
                         f"improved={int((select & better).sum())}, worsened={int((select & worse).sum())}")
        residual = auto & ~higher & np.isfinite(g.reference_after_automatic) & (g.reference_after_automatic > 500)
        lines.append(f"  Automatic moves with residual reference deviation >500 um: {int(residual.sum())}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workers", type=int, nargs="?", default=1, help="worker count (default: 1)")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mounting-prior", action="store_true", help="only if same-side mounting is known")
    parser.add_argument("--min-section-bins", type=int, default=1500)
    parser.add_argument("--graph-version", default="v0.3.1",
                        help="suffix of results/16_graph_<dataset>_<suffix>; record new raw caches separately")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.min_section_bins < 0:
        parser.error("workers must be positive and min-section-bins nonnegative")
    suffix = "_mounting_prior" if args.mounting_prior else "_expression"
    out = (args.output or args.data_root / "results" / f"18_calibration_{VERSION}{suffix}").resolve()
    configure(args.data_root.resolve(), out, args.mounting_prior, args.min_section_bins, args.graph_version)
    tasks = input_tasks()
    if OUT.exists() and any(p.name not in {"parts", "audits.csv", "summary.txt", "audits.csv.tmp"} for p in OUT.iterdir()):
        raise ValueError("output directory contains unrelated files; choose a separate output")
    expected_paths = {part_path(t) for t in tasks}
    if PARTS.exists() and set(PARTS.glob("*.csv")) - expected_paths:
        raise ValueError("output contains parts from another task set; choose a new output directory")
    for task in tasks:
        read_part(task)
    if (OUT / "audits.csv").exists():
        expected = set().union(*(expected_rows(t) for t in tasks))
        read_cache(OUT / "audits.csv", ("dataset", "aligner", "A", "B"), expected,
                   ("assessable", "reason", "reference_kind"), run_settings(), complete=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    print(f"{len(tasks)} tasks; {sum(len(expected_rows(t)) for t in tasks)} expected alignment rows", flush=True)
    if args.workers == 1:
        for task in tasks:
            job(task)
    else:
        with get_context("spawn").Pool(args.workers, initializer=configure,
                                       initargs=(ROOT, OUT, MOUNTING_PRIOR, MIN_SECTION_BINS, args.graph_version)) as pool:
            for _ in pool.imap_unordered(job, tasks):
                pass
    # Read only these tasks, in a stable order; never glob unrelated cached results into the analysis.
    d = pd.concat([read_part(t) for t in tasks], ignore_index=True)
    write_csv(d, OUT / "audits.csv")
    text = summarize(d)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    print("STEP 18 DONE", flush=True)


if __name__ == "__main__":
    main()
