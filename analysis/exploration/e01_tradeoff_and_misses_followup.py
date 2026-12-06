"""Exploration e01 (after the v0.6 freeze; not part of the frozen manuscript results).

Question 1 (trade-off): the frozen comparison of step 55 sets one operating point per method. Here both methods
  are swept over their own acceptance threshold on the same placements, without changing either method:
    AlignQC      move a placement to its stored candidate pose when the candidate is a gross change supported by
                 expression (change 'gross' or 'gross_uncertain', assessable) and its score improvement >= m
                 (m = 0.1 is the frozen rule; the candidate poses are those the v0.6 audit already returned)
    Similarity   move to the similarity-optimal pose when the similarity gain > t
  Curves are computed on the 1,317 development outputs (results/47) and on the 1,026 later placements. A margin
  chosen on development (most repaired with no harmed placement there) is then read off on the later
  placements, so that no number on the later placements is used to choose anything.
Question 2 (misses): where do the gross errors that remain after the frozen expression-only rule sit: a candidate
  was suggested but not applied, no better pose was found, not assessable, or moved and still wrong; and for
  each, whether the stored candidate or the similarity pose would have repaired it.

Candidate poses of the landmark placements were not stored by step 50 and are recomputed here with the same
audit call (v0.6 defaults); the recomputed decisions must equal the stored ones.
'harmed' = not gross before and gross after; 'repaired' = gross before and not gross after.

    python analysis/exploration/e01_tradeoff_and_misses.py --data-root D:/lizhenhan/AlignQC --output results/exploration/e01_tradeoff_and_misses
"""
import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from alignqc import __version__, audit, shared_embedding


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def landmark_job(task):
    root, dataset, sa, sb = task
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
        p = audit(za, zb, na, xb, nb, native_a=na, mounting_prior=False)
        before = c3.apply(T, pb)
        after = c3.apply(s49.pose_transform(xb, p["best_pose"]), before)
        rows.append(dict(group=dataset, pair=f"{sa}<-{sb}", case=case, change=p["change"], assessable=bool(p["assessable"]),
                         improvement=p["improvement"], chirality=p["chirality"],
                         candidate=float(np.median(np.linalg.norm(after - pa, axis=1)))))
    return rows


def frames(root, workers):
    """One table per evaluation set with a common schema; lower 'error' is better in every row."""
    dev = pd.read_csv(ROOT / "results/47_v06_development_comparison/expression/frame.csv")
    sign = np.where(dev.truth_higher_is_better, -1., 1.)       # DLPFC agreement is turned into a loss
    D = pd.DataFrame(dict(set="development", group=dev.dataset, before=sign * dev.truth_before, candidate=sign * dev.reference_after_candidate,
                          frozen=sign * dev.truth_after, naive=sign * dev.naive_truth, gain=dev.gain, improvement=dev.improvement,
                          change=dev.change, assessable=dev.assessable.astype(bool), gross_threshold=sign * dev.fail_thr,
                          margin=np.where(dev.truth_higher_is_better, .02, 50.), chirality=dev.chirality, reflected=dev.mirrored.astype(bool)))
    new = pd.read_csv(ROOT / "results/55_similarity_baseline_new_data_v0.6/placements.csv")
    E = pd.read_csv(ROOT / "results/26_ablation_Slideseq-Macosko_v0.6/edges.csv").rename(columns={"aligner": "group"})
    s = new[new.collection.eq("slideseq")].merge(E, on=["group", "i", "j"], validate="one_to_one")
    # Step 26 stored the pose proposed with the mounting prior enabled. Where the prior fired on an uncertain expression
    # candidate (4 placements), the expression candidate itself was not stored; these are left out of the AlignQC sweep.
    unknown = s.mounting_prior_applied.astype(bool) & s.expression_change.eq("gross_uncertain")
    print(f"slideseq: {int(unknown.sum())} uncertain expression candidates not stored (prior pose stored instead); not swept", flush=True)
    S = pd.DataFrame(dict(set="later", group="slideseq " + s.group, before=s.before,
                          candidate=np.where(s.expression_change.eq("gross"), s.deviation_expression_um, s.deviation_proposed_um), frozen=s.alignqc_expression,
                          naive=s.naive_after, gain=s.gain, improvement=s.improvement,
                          change=s.expression_change.where(~unknown, "gross_uncertain_candidate_not_stored"), assessable=s.assessable.astype(bool),
                          gross_threshold=500., margin=50., chirality=s.chirality, reflected=s.reflected_raw_against_reference.astype(bool)))
    stored = pd.read_csv(ROOT / "results/50_external_landmarks_all_pairs_v0.6/summary.csv")
    tasks = [(root, r.dataset, r.reference, r.moving) for r in stored[["dataset", "reference", "moving"]].drop_duplicates().itertuples(index=False)]
    with Pool(workers) as pool:
        recomputed = pd.DataFrame([row for part in pool.imap_unordered(landmark_job, tasks) for row in part])
    keep = stored.rename(columns={"dataset": "group"})[["group", "pair", "case", "expression_change", "reflected_input"]]
    l = new[new.collection.eq("landmarks")].merge(recomputed, on=["group", "pair", "case"], validate="one_to_one").merge(
        keep, on=["group", "pair", "case"], validate="one_to_one")
    if not (l.change == l.expression_change).all():
        raise ValueError("recomputed landmark decisions differ from the stored step-50 decisions")
    moved = l.change.eq("gross")
    np.testing.assert_allclose(l.candidate[moved], l.alignqc_expression[moved], rtol=1e-6, atol=1e-3)
    Lm = pd.DataFrame(dict(set="later", group="landmarks " + l.group, before=l.before, candidate=l.candidate, frozen=l.alignqc_expression,
                           naive=l.naive_after, gain=l.gain, improvement=l.improvement, change=l.change, assessable=l.assessable.astype(bool),
                           gross_threshold=500., margin=l.margin, chirality=l.chirality, reflected=l.reflected_input.astype(bool)))
    return pd.concat([D, S, Lm], ignore_index=True)


def score(g, after, moved):
    gross0, gross1 = g.before > g.gross_threshold, after > g.gross_threshold
    return dict(moved=int(moved.sum()), improved=int((moved & (after < g.before - g.margin)).sum()),
                worsened=int((moved & (after > g.before + g.margin)).sum()), repaired=int((gross0 & ~gross1).sum()),
                harmed=int((~gross0 & gross1).sum()), gross_after=int(gross1.sum()))


def alignqc_moves(g, m):
    return g.assessable & g.change.isin(["gross", "gross_uncertain"]) & (g.improvement >= m)


def curves(F):
    rows = []
    for name, g in F.groupby("set", sort=False):
        eligible = g.assessable & g.change.isin(["gross", "gross_uncertain"])
        common = dict(set=name, n=len(g), gross_before=int((g.before > g.gross_threshold).sum()))
        for m in np.unique(np.r_[0.02, 0.1, g.improvement[eligible].dropna().round(4)]):
            moved = alignqc_moves(g, m)
            rows.append(dict(common, method="AlignQC candidate, improvement >= m", threshold=float(m), **score(g, g.candidate.where(moved, g.before), moved)))
        for t in np.unique(np.r_[0., g.gain.clip(lower=0).round(4)]):
            moved = g.gain > t
            rows.append(dict(common, method="Similarity, gain > t", threshold=float(t), **score(g, g.naive.where(moved, g.before), moved)))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true", help="reuse placements.csv already written to the output directory")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if args.resume:
        F = pd.read_csv(out / "placements.csv")
        if not F.version.eq(__version__).all():
            parser.error("placements.csv was written by another version")
    else:
        if out.exists() and any(out.iterdir()):
            parser.error(f"refusing to overwrite: {out}")
        out.mkdir(parents=True)
        F = frames(args.data_root.resolve(), args.workers)
        F["version"] = __version__
        F.to_csv(out / "placements.csv", index=False)
    C = curves(F)
    C.to_csv(out / "curves.csv", index=False)
    lines = [f"e01 (exploration, AlignQC {__version__}; frozen results are untouched)", ""]
    for name in ("development", "later"):
        c = C[C.set.eq(name)]
        lines.append(f"== {name}: {int(c.n.iloc[0])} placements, {int(c.gross_before.iloc[0])} gross before")
        for method, g in c.groupby("method", sort=False):
            for budget in (0, 1, 2, 5):
                best = g[g.harmed <= budget].sort_values(["repaired", "improved"], ascending=False).iloc[0]
                lines.append(f"  {method:38s} harmed <= {budget}: threshold {best.threshold:.4f} moved {best.moved:4d} improved {best.improved:4d} "
                             f"worsened {best.worsened:3d} repaired {best.repaired:4d} gross left {best.gross_after:4d}")
    lines.append("\n== thresholds chosen on development (most repaired with no harmed placement there), read on the later placements")
    chosen, later = {}, F[F.set.eq("later")]
    for method, g in C[C.set.eq("development")].groupby("method", sort=False):
        ok = g[g.harmed == 0].sort_values(["repaired", "improved", "threshold"], ascending=[False, False, True]).iloc[0]
        chosen[method] = float(ok.threshold)
        if method.startswith("AlignQC"):
            moved = alignqc_moves(later, ok.threshold)
            s = score(later, later.candidate.where(moved, later.before), moved)
        else:
            moved = later.gain > ok.threshold
            s = score(later, later.naive.where(moved, later.before), moved)
        lines.append(f"  {method:38s} threshold {ok.threshold:.4f} (development: moved {ok.moved}, repaired {ok.repaired}, worsened {ok.worsened}) -> later: {s}")
    pd.Series(chosen).to_csv(out / "development_chosen_thresholds.csv", header=["threshold"])
    left = later[later.frozen > later.gross_threshold].copy()
    left["state"] = np.select([~left.assessable, left.change.eq("gross"), left.change.eq("gross_uncertain"), left.change.eq("fine")],
                              ["not assessable", "moved, still gross", "gross change suggested, not applied", "fine change suggested"],
                              "no better pose found")
    left["candidate_repairs"] = left.candidate <= left.gross_threshold
    left["similarity_repairs"] = left.naive <= left.gross_threshold
    left["handedness"] = pd.Series(np.where(left.reflected, "reflected input", "proper input"), index=left.index) + ", " + left.chirality.astype(str)
    agg = dict(n=("before", "size"), candidate_repairs=("candidate_repairs", "sum"), similarity_repairs=("similarity_repairs", "sum"))
    Q = left.groupby(["group", "state"]).agg(**agg).reset_index()
    H = left.groupby(["state", "handedness"]).agg(**agg).reset_index()
    Q.to_csv(out / "remaining_gross_by_state.csv", index=False)
    H.to_csv(out / "remaining_gross_by_handedness.csv", index=False)
    lines += ["", f"== later placements: {len(left)} gross errors remain after the frozen expression-only rule", left.groupby("state").agg(**agg).to_string(), "",
              H.to_string(index=False), "", Q.to_string(index=False)]
    sugg = later[later.assessable & later.change.eq("gross_uncertain")]
    lines.append(f"\nall 'gross change suggested, not applied' on later placements: {len(sugg)}; applying them would improve "
                 f"{int((sugg.candidate < sugg.before - sugg.margin).sum())}, worsen {int((sugg.candidate > sugg.before + sugg.margin).sum())}, "
                 f"harm {int(((sugg.before <= sugg.gross_threshold) & (sugg.candidate > sugg.gross_threshold)).sum())}")
    text = "\n".join(lines)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
