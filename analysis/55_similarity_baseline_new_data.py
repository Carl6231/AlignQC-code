"""Step 55: the similarity-driven correction of step 34b on the data added after development.

The development comparison (steps 34b, 37, 47) asked whether a pose search scored by raw expression similarity
corrects as safely as AlignQC. Here the same comparator, unchanged (analysis/34b_naive_correction.py: the same
search engine, mean cosine similarity of the moving section to the expression underneath), is run on
  slideseq   the 594 FGW placements of the independent Slide-seq brain (step 51; registered CCF reference), and
  landmarks  the 432 placements of the olfactory-bulb and heart collections (step 50; author landmarks),
and compared with the AlignQC decisions already stored for exactly these placements. Nothing is refitted.

Policies
  AlignQC, expression only           stored decisions (package default)
  AlignQC, mounting assumption       stored conditional decisions
  Similarity, any gain               move whenever the best pose has higher similarity
  Similarity, same number of moves   the placements with the largest similarity gain, as many as AlignQC moved
                                     (expression only) in the same dataset and fit; ties broken by order
  Similarity, development threshold  move when the gain exceeds the threshold that was best, with truth, on the
                                     1,402 alignments of the archived development table of step 34b
                                     (results/34_baselines/naive/naive.csv; 0.144); frozen here
Outcomes use the thresholds of the steps that produced the placements: Slide-seq, improved / worsened beyond
50 um and gross above 500 um of reference deviation; landmarks, beyond one spot pitch and above 500 um of median
landmark error. 'harmed' counts placements that were not gross before and are gross afterwards.
Placements share sections; one animal or donor per collection; counts are descriptive.

    python analysis/55_similarity_baseline_new_data.py --data-root D:/lizhenhan/AlignQC --output results/55_similarity_baseline_new_data_v0.6
"""
import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from alignqc import __version__, place_pose, shared_embedding


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def slideseq_job(task):
    root, i, j = task
    naive = module("s34b", "34b_naive_correction.py").naive
    c3.ROOT = root
    sec = c3.sections("Slideseq-Macosko", min_bins=1400)
    A, B = c3.load("Slideseq-Macosko", sec, i), c3.load("Slideseq-Macosko", sec, j)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    za, zb = shared_embedding(A, B, na, nb)
    GA = c3.fit_rigid(na, A.obsm["spatial_ref"], False)
    rows = []
    for fit in ("fgw_correct", "fgw_o2"):
        with np.load(ROOT / "results/28_raw_Slideseq-Macosko_v0.6/edges" / f"{fit}__{i:03d}_{j:03d}.npz") as z:
            xb = c3.apply((z["R_raw"], z["t_raw"]), nb)
        current, best, pose = naive(za, zb, na, xb)
        deviation = lambda x: float(np.median(np.linalg.norm(c3.apply(GA, x) - B.obsm["spatial_ref"], axis=1)))
        rows.append(dict(collection="slideseq", group=fit, i=i, j=j, naive_current=current, naive_best=best, naive_mirror=bool(pose[0]),
                         naive_before=deviation(xb), naive_after=deviation(place_pose(xb, pose))))
    return rows


def landmark_job(task):
    root, dataset, sa, sb = task
    naive = module("s34b", "34b_naive_correction.py").naive
    s49, s50 = module("s49", "49_external_landmarks.py"), module("s50", "50_external_landmarks_all_pairs.py")
    base, pitch = root / "data/external_landmarks/eggplant" / dataset, s50.FILES[dataset][1]
    (A, ka), (B, kb) = s49.load(base / f"{sa}.h5ad", pitch), s49.load(base / f"{sb}.h5ad", pitch)
    A, B, _, _ = s49.select_genes(A, B)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    la, lb = [pd.read_csv(base / f"{s}.tsv", sep="\t", index_col=0) for s in (sa, sb)]
    common = la.index.intersection(lb.index)
    pa, pb = la.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * ka, lb.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * kb
    za, zb = shared_embedding(A, B, na, nb)
    rows = []
    for case in ("fgw_so2", "fgw_o2", *(f"landmark_rigid_{k}" for k in s49.PERTURBATIONS)):
        with np.load(ROOT / "results/50_external_landmarks_all_pairs_v0.6/placements" / f"{dataset}__{sa}__{sb}__{case}.npz") as z:
            T = (z["R_before"], z["t_before"])
        xb = c3.apply(T, nb)
        current, best, pose = naive(za, zb, na, xb)
        before = c3.apply(T, pb)
        after = c3.apply(s49.pose_transform(xb, pose), before)
        rows.append(dict(collection="landmarks", group=dataset, pair=f"{sa}<-{sb}", case=case, naive_current=current, naive_best=best,
                         naive_mirror=bool(pose[0]), naive_before=float(np.median(np.linalg.norm(before - pa, axis=1))),
                         naive_after=float(np.median(np.linalg.norm(after - pa, axis=1)))))
    return rows


def outcome(before, after, moved, margin):
    improved, worsened = moved & (after < before - margin), moved & (after > before + margin)
    return dict(n=len(before), gross_before=int((before > 500).sum()), moved=int(moved.sum()), improved=int(improved.sum()),
                worsened=int(worsened.sum()), within=int((moved & ~improved & ~worsened).sum()), gross_after=int((after > 500).sum()),
                harmed=int(((before <= 500) & (after > 500)).sum()))


def top_k(gain, k):
    chosen = np.zeros(len(gain), bool)
    if k:
        chosen[np.argsort(-gain.to_numpy(), kind="stable")[:k]] = True
    return chosen & (gain.to_numpy() > 1e-9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    root, out = args.data_root.resolve(), args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    development = pd.read_csv(ROOT / "results/34_baselines/naive/naive.csv", usecols=["naive_tuned_threshold"]).naive_tuned_threshold
    if development.nunique() != 1:
        parser.error("development threshold is not unique")
    threshold = float(development.iloc[0])
    E = pd.read_csv(ROOT / "results/26_ablation_Slideseq-Macosko_v0.6/edges.csv")
    L = pd.read_csv(ROOT / "results/50_external_landmarks_all_pairs_v0.6/summary.csv")
    s50 = module("s50", "50_external_landmarks_all_pairs.py")
    out.mkdir(parents=True)
    tasks_a = [(root, int(i), int(j)) for i, j in E[["i", "j"]].drop_duplicates().itertuples(index=False)]
    tasks_b = [(root, r.dataset, r.reference, r.moving) for r in L[["dataset", "reference", "moving"]].drop_duplicates().itertuples(index=False)]
    rows = []
    with Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(landmark_job, tasks_b)):
            rows.extend(part)
        print(f"landmarks: {len(tasks_b)} pairs done", flush=True)
        for k, part in enumerate(pool.imap_unordered(slideseq_job, tasks_a)):
            rows.extend(part)
            if (k + 1) % 20 == 0:
                print(f"slideseq: {k+1}/{len(tasks_a)} pairs", flush=True)
                pd.DataFrame(rows).to_csv(out / "naive_partial.csv", index=False)
    N = pd.DataFrame(rows)
    (out / "naive_partial.csv").unlink(missing_ok=True)
    a = E.rename(columns={"aligner": "group"}).merge(N[N.collection.eq("slideseq")], on=["group", "i", "j"], validate="one_to_one")
    np.testing.assert_allclose(a.naive_before, a.deviation_raw_um, rtol=1e-6, atol=1e-3)
    a = a.assign(collection="slideseq", before=a.deviation_raw_um, alignqc_expression=a.deviation_expression_um,
                 alignqc_mounting=a.deviation_combined_um, moved_expression=a.expression_change.eq("gross"),
                 moved_mounting=a.automatic_correction.astype(bool), margin=50.)
    b = L.rename(columns={"dataset": "group"}).merge(N[N.collection.eq("landmarks")], on=["group", "pair", "case"], validate="one_to_one")
    np.testing.assert_allclose(b.naive_before, b.median_tre_before_um, rtol=1e-6, atol=1e-3)
    b = b.assign(collection="landmarks", before=b.median_tre_before_um, alignqc_expression=b.median_tre_expression_um,
                 alignqc_mounting=b.median_tre_conditional_prior_um, moved_expression=b.automatic_expression.astype(bool),
                 moved_mounting=b.automatic_conditional_prior.astype(bool), margin=b.group.map({k: v[1] for k, v in s50.FILES.items()}))
    keep = ["collection", "group", "before", "margin", "alignqc_expression", "alignqc_mounting", "moved_expression", "moved_mounting",
            "naive_current", "naive_best", "naive_mirror", "naive_after"]
    D = pd.concat([a[keep + ["i", "j"]], b[keep + ["pair", "case"]]], ignore_index=True)
    D["gain"] = D.naive_best - D.naive_current
    D["version"], D["development_threshold"] = __version__, threshold
    D["moved_any"] = D.gain > 1e-9
    D["moved_threshold"] = D.gain > threshold
    D["moved_matched"] = False
    for _, g in D.groupby(["collection", "group"]):
        D.loc[g.index, "moved_matched"] = top_k(g.gain, int(g.moved_expression.sum()))
    D.to_csv(out / "placements.csv", index=False)
    policies = [("AlignQC, expression only", "alignqc_expression", "moved_expression"),
                ("AlignQC, mounting assumption", "alignqc_mounting", "moved_mounting"),
                ("Similarity, any gain", None, "moved_any"), ("Similarity, same number of moves", None, "moved_matched"),
                ("Similarity, development threshold", None, "moved_threshold")]
    table = []
    for scope, g in [(("all", "all"), D)] + [((c, "all"), g) for c, g in D.groupby("collection", sort=False)] + list(D.groupby(["collection", "group"], sort=False)):
        for name, column, moved in policies:
            after = g[column] if column else g.naive_after.where(g[moved], g.before)
            table.append(dict(collection=scope[0], group=scope[1], policy=name,
                              **{k: sum(outcome(h.before, after.loc[h.index], h[moved].astype(bool), m)[k] for m, h in g.groupby("margin"))
                                 for k in ("n", "gross_before", "moved", "improved", "worsened", "within", "gross_after", "harmed")}))
    T = pd.DataFrame(table)
    T.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    text = (f"AlignQC {__version__} against similarity-driven correction on data added after development "
            f"(development threshold {threshold:.4f}; descriptive counts on dependent placements).\n\n" + T.to_string(index=False))
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
