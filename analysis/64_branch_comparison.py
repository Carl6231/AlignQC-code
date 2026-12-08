"""Step 64: compare the parallel fix branches by the rules of docs/PLAN_branch_comparison.md.

One process per configuration, with PYTHONPATH pointing at the `src` of the revision under test (this script never
adds a source tree itself). Options are passed to `poisest.check_pair` as a JSON object.

  dlpfc      rerun the 72 DLPFC development outputs (six aligners x 12 pairs; stored inputs outside the repository)
             and score layer agreement before and after the automatic move
  speed      time one configuration on the Slide-seq pair of steps 56 and 62 (N beads, 200 genes, moving section
             rotated by 180 degrees), with the same calls as step 62: shared_embedding, spot_confidence, audit
  summarize  read the per-placement tables of all configurations -- the DLPFC tables of this script and the
             landmark / controlled-shift tables written by analysis/exploration/compare_versions.py of commit
             565aefe (branch codex/alignqc-feasibility), which is used unchanged -- and count outcomes per data set

Layer agreement Q: share of labelled B spots that have a labelled A spot of the same layer as nearest neighbour within
150 um (step 05). Failure: Q below 0.7 x the label-optimal Q of the pair (fail_thr of step 47). Margin 0.02.

    PYTHONPATH=<revision>/src python analysis/64_branch_comparison.py dlpfc --data-root D:/lizhenhan \
        --label R0 --revision 6a7f651 --options "{}" --output results/64_branch_comparison/dlpfc/R0.csv
    python analysis/64_branch_comparison.py summarize --reference R0 --output results/64_branch_comparison \
        --landmarks results/64_branch_comparison/landmarks/*.csv --dlpfc results/64_branch_comparison/dlpfc/*.csv \
        --speed results/64_branch_comparison/speed/*.csv

analysis/64_launch_configurations.py starts every configuration (landmarks, dlpfc, speed).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
# handedness is known by construction only for the planted cases of step 50 (built from the landmark-rigid placement)
PLANTED = {"landmark_rigid_mirror": "mirrored fits better", "landmark_rigid_identity": "as aligned",
           "landmark_rigid_rotation180": "as aligned", "landmark_rigid_translation800": "as aligned"}


def layer_index(labels):
    out = np.full(len(labels), -1)
    for k, name in enumerate(LAYERS):
        out[np.asarray([str(v) == name for v in labels])] = k
    return out


def layer_agreement(xa, xb, ia, ib):
    from scipy.spatial import cKDTree
    oka, okb = ia >= 0, ib >= 0
    d, j = cKDTree(xa[oka]).query(xb[okb], distance_upper_bound=150.0)
    hit = np.isfinite(d)
    under = np.full(okb.sum(), -1)
    under[hit] = ia[oka][j[hit]]
    return float(np.mean(under == ib[okb]))


def dlpfc(args):
    import anndata as ad
    import poisest
    if args.output.exists():
        raise FileExistsError(args.output)
    opts = json.loads(args.options)
    root = args.data_root.resolve()
    hvg = (root / "results/02_paste/hvg.txt").read_text().split()
    frame = pd.read_csv(ROOT / "results/47_v06_development_comparison/expression/frame.csv", dtype={"A": str, "B": str})
    frame = frame[frame.dataset.eq("DLPFC")].sort_values(["A", "B", "aligner"])
    rows, cache = [], {}
    for r in frame.itertuples():
        if (r.A, r.B) not in cache:
            cache.clear()
            A, B = (ad.read_h5ad(root / "data/DLPFC/h5ad" / f"{s}.h5ad")[:, hvg].copy() for s in (r.A, r.B))
            na, nb = (np.asarray(S.obsm["spatial"], float) * S.uns["microns_per_pixel"] for S in (A, B))
            cache[(r.A, r.B)] = A, B, na, nb, layer_index(np.asarray(A.obs["layer"], dtype=object)), layer_index(np.asarray(B.obs["layer"], dtype=object))
        A, B, na, nb, ia, ib = cache[(r.A, r.B)]
        with np.load(root / "results" / r.aligner / "pairs" / f"{r.A}_{r.B}.npz") as z:
            xa, xb = np.asarray(z["xa"], float), np.asarray(z["xb"], float)
        before = layer_agreement(xa, xb, ia, ib)
        if not np.isclose(before, r.truth_before, atol=1e-6):
            raise ValueError(f"{r.aligner} {r.A}->{r.B}: layer agreement {before} differs from the stored {r.truth_before}")
        then = perf_counter()
        rep = poisest.check_pair(A, B, xa, xb, native_a=na, native_b=nb, unit_spacing=100.0, mounting_prior=False, **opts)
        seconds = perf_counter() - then
        rows.append(dict(label=args.label, revision=args.revision, dataset="DLPFC", pair=f"{r.A}->{r.B}", case=r.aligner,
                         fail_thr=r.fail_thr, before=before, after=layer_agreement(xa, rep.corrected_xb, ia, ib),
                         suggested=layer_agreement(xa, rep.suggested_xb, ia, ib), auto=bool(rep.automatic_correction),
                         change=rep.change, chirality=rep.chirality, gain=rep.details.get("improvement", np.nan), seconds=seconds))
        print(args.label, len(rows), "/", len(frame), r.aligner, r.A, r.B, rows[-1]["change"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(args.label, args.revision, Path(poisest.__file__).resolve(), args.output, flush=True)


def speed(args):
    import anndata as ad
    import poisest  # from PYTHONPATH; imported before the helpers below, which may add this checkout's src to sys.path
    from poisest import audit, place_pose, shared_embedding, spot_confidence
    sys.path.append(str(ROOT / "analysis"))
    import common3d as c3
    spec = importlib.util.spec_from_file_location("step56", ROOT / "analysis" / "56_runtime_scaling.py")
    s56 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s56)
    root, n, n_genes = args.data_root.resolve(), args.beads, 200
    rng = np.random.default_rng([n, n_genes])  # the subsample and gene subset of steps 56 and 62
    panel = pd.read_csv(root / "results/15_Slideseq-Macosko/genes.csv").gene.astype(str).to_numpy()
    chosen = np.sort(rng.choice(panel, n_genes, replace=False))
    parts = []
    for s in s56.PAIR:
        X, xy, ref = s56.beads(root, s, chosen)
        pick = np.sort(rng.choice(X.shape[0], min(n, X.shape[0]), replace=False))
        parts.append((ad.AnnData(X[pick]), xy[pick], ref[pick]))
    (A, na, ra), (B, nb, rb) = parts
    truth = c3.compose(c3.inverse(c3.fit_rigid(na, ra, False)), c3.fit_rigid(nb, rb, False))
    target = c3.apply(truth, nb)
    xb = place_pose(target, (False, 180., 0., 0.))
    t0 = perf_counter()
    za, zb = shared_embedding(A, B, na, nb)
    t1 = perf_counter()
    spot_confidence(za, zb, na, xb, nb, **json.loads(args.confidence_options))
    t2 = perf_counter()
    p = audit(za, zb, na, xb, nb, native_a=na, **json.loads(args.audit_options))
    t3 = perf_counter()
    after = p["best_pose_xb"] if p["automatic_correction"] else xb
    row = dict(label=args.label, revision=args.revision, package=str(Path(poisest.__file__).resolve().parents[2].name), n_requested=n,
               n_genes=n_genes, embedding_s=t1 - t0, confidence_s=t2 - t1, audit_s=t3 - t2, total_s=t3 - t0,
               peak_memory_gb=s56.peak_memory_gb(), verdict=p["verdict"], change=p["change"], chirality=p["chirality"],
               moved=bool(p["automatic_correction"]), selected_score=p["selected_score"],
               median_error_after_um=float(np.median(np.linalg.norm(after - target, axis=1))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(args.output, index=False)
    print(json.dumps(row), flush=True)


def losses(table, kind):
    """Common form: loss before / after the automatic move (lower is better), margin and gross threshold."""
    if kind == "dlpfc":
        return pd.DataFrame(dict(label=table.label, dataset=table.dataset, pair=table.pair, case=table.case, before=-table.before,
                                 after=-table.after, margin=0.02, gross=-table.fail_thr, auto=table.auto.astype(bool),
                                 chirality=table.chirality, seconds=table.seconds))
    return pd.DataFrame(dict(label=table.label, dataset=table.dataset, pair=table.pair, case=table.case, before=table.before_um,
                             after=np.where(table.auto.astype(bool), table.after_um, table.before_um), margin=table.margin_um, gross=500.0,
                             auto=table.auto.astype(bool), chirality=table.chirality, seconds=table.seconds))


def count(g):
    m = g.auto & np.isfinite(g.after)
    err = np.where(m, g.after, g.before)
    return dict(n=len(g), moved=int(g.auto.sum()), improved=int((m & (err < g.before - g.margin)).sum()),
                worsened=int((m & (err > g.before + g.margin)).sum()), repaired=int(((g.before > g.gross) & (err <= g.gross)).sum()),
                harmed=int(((g.before <= g.gross) & (err > g.gross)).sum()), gross_before=int((g.before > g.gross).sum()),
                gross_after=int((err > g.gross).sum()), seconds=round(float(g.seconds.sum()), 1))


def summarize(args):
    out = args.output.resolve()
    T = pd.concat([losses(pd.read_csv(f), "landmarks") for f in args.landmarks] + [losses(pd.read_csv(f), "dlpfc") for f in args.dlpfc],
                  ignore_index=True)
    keys = ["dataset", "pair", "case"]
    ref = T[T.label.eq(args.reference)].set_index(keys)
    rows, changes = [], []
    for (dataset, label), g in T.groupby(["dataset", "label"], sort=False):
        r = ref.loc[pd.MultiIndex.from_frame(g[keys])]
        if not np.allclose(r.before.to_numpy(), g.before.to_numpy(), atol=1e-5):
            raise ValueError(f"{label} / {dataset}: inputs differ from the reference configuration")
        r_auto, r_after = r.auto.to_numpy(), r.after.to_numpy()
        added, removed = g.auto.to_numpy() & ~r_auto, ~g.auto.to_numpy() & r_auto
        gb, ga, gm = g.before.to_numpy(), g.after.to_numpy(), g.margin.to_numpy()
        same = (g.auto.to_numpy() == r_auto) & (np.abs(ga - r_after) <= 1e-6)
        rows.append(dict(dataset=dataset, configuration=label, **count(g), same_as_reference=int(same.sum()),
                         added_moves=int(added.sum()), added_improved=int((added & (ga < gb - gm)).sum()),
                         added_worsened=int((added & (ga > gb + gm)).sum()),
                         added_harmed=int((added & (gb <= g.gross.to_numpy()) & (ga > g.gross.to_numpy())).sum()),
                         removed_moves=int(removed.sum()), removed_improved=int((removed & (r_after < gb - gm)).sum()),
                         removed_worsened=int((removed & (r_after > gb + gm)).sum()),
                         removed_repaired=int((removed & (gb > g.gross.to_numpy()) & (r_after <= g.gross.to_numpy())).sum()),
                         other_pose=int((g.auto.to_numpy() & r_auto & (np.abs(ga - r_after) > gm)).sum())))
        diff = g[~same].assign(reference_auto=r_auto[~same], reference_after=r_after[~same])
        changes.append(diff)
    S = pd.DataFrame(rows)
    base = S[S.configuration.eq(args.reference)].set_index("dataset")
    S["harms_beyond_reference"] = S.harmed - S.dataset.map(base.harmed)
    S["worsened_beyond_reference"] = S.worsened - S.dataset.map(base.worsened)
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "counts.csv", index=False)
    pd.concat(changes, ignore_index=True).to_csv(out / "placements_that_differ_from_reference.csv", index=False)
    by_case = pd.DataFrame([dict(dataset=d, case=c, configuration=l, **count(g)) for (d, c, l), g in T.groupby(["dataset", "case", "label"], sort=False)])
    by_case.to_csv(out / "counts_by_case.csv", index=False)
    text = S.to_string(index=False)
    if args.landmarks:
        lm = pd.concat([pd.read_csv(f) for f in args.landmarks], ignore_index=True)
        known = lm[lm.case.isin(PLANTED) & ~lm.dataset.str.contains("controlled")]
        known = known.assign(resolved=known.chirality.ne("unverifiable"), right=known.chirality.eq(known.case.map(PLANTED)))
        H = known.groupby("label", sort=False).agg(planted=("right", "size"), resolved=("resolved", "sum"), right=("right", "sum"))
        H["wrong"] = H.resolved - H.right
        H.to_csv(out / "handedness_planted_cases.csv")
        text += "\n\nHandedness verdicts on the planted landmark cases (truth by construction)\n" + H.to_string()
    if args.speed:
        V = pd.concat([pd.read_csv(f) for f in args.speed], ignore_index=True)
        V.round(3).to_csv(out / "speed.csv", index=False)
        text += ("\n\nSlide-seq pair, sequential runs in the order of the launcher (the machine load changed during the runs)\n"
                 + V[["label", "n_requested", "confidence_s", "audit_s", "total_s", "peak_memory_gb", "verdict", "moved",
                      "median_error_after_um"]].round(2).to_string(index=False))
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("dlpfc")
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--options", default="{}")
    t = sub.add_parser("speed")
    t.add_argument("--data-root", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--label", required=True)
    t.add_argument("--revision", required=True)
    t.add_argument("--beads", type=int, default=20000)
    t.add_argument("--audit-options", default="{}")
    t.add_argument("--confidence-options", default="{}")
    s = sub.add_parser("summarize")
    s.add_argument("--landmarks", type=Path, nargs="*", default=[])
    s.add_argument("--dlpfc", type=Path, nargs="*", default=[])
    s.add_argument("--speed", type=Path, nargs="*", default=[])
    s.add_argument("--reference", required=True)
    s.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    {"dlpfc": dlpfc, "speed": speed, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
