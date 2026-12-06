"""Step 57: repair-harm trade-off of AlignQC candidates and similarity-driven correction, and what the candidates
that the frozen rule does not apply would have done.

Descriptive analysis added after the results were frozen (tag v0.6-frozen-20261111); no rule is changed.

Inputs
  results/47_v06_development_comparison/expression/frame.csv        1,317 development outputs
  results/exploration/e01_tradeoff_and_misses/placements.csv        1,026 later placements (step 55 placements with the
                                                                    candidate outcome of every audit; exploration e01)
Every outcome is expressed as a loss (lower is better); DLPFC label agreement is negated.

Outputs
  curves.csv       every threshold of 'apply the AlignQC candidate if the change is gross or uncertain gross and the
                   improvement statistic >= m' and of 'apply the most similar pose if its similarity gain > t'
  points.csv       the frozen AlignQC rule and the similarity threshold frozen on development in step 55 (gain > 0.144)
  transfer.csv     thresholds chosen on development for a harm budget of 0 or 1 output, read on the later placements
  unapplied.csv    effect of applying, on top of the frozen rule, the candidates it leaves unapplied (fine; uncertain gross)
  remaining.csv    gross errors left by the frozen rule, by reason
  The four uncertain Slide-seq candidates whose pose was not stored are never applied in the sweeps.

python analysis/57_tradeoff_and_unapplied_candidates.py --output results/57_tradeoff_unapplied_v0.6
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIMILARITY_FROZEN = float(pd.read_csv(ROOT / "results/34_baselines/naive/naive.csv", usecols=["naive_tuned_threshold"]).naive_tuned_threshold.iloc[0])
ALIGNQC, SIMILARITY = "AlignQC candidates", "Similarity-driven"


def frames():
    dev = pd.read_csv(ROOT / "results/47_v06_development_comparison/expression/frame.csv")
    sign = np.where(dev.truth_higher_is_better, -1., 1.)
    D = pd.DataFrame(dict(set="development", group=dev.collection, before=sign * dev.truth_before, candidate=sign * dev.reference_after_candidate,
                          frozen=sign * dev.truth_after, naive=sign * dev.naive_truth, gain=dev.gain, improvement=dev.improvement,
                          change=dev.expression_change, assessable=dev.assessable.astype(bool), gross_threshold=sign * dev.fail_thr,
                          margin=np.where(dev.truth_higher_is_better, .02, 50.)))
    later = pd.read_csv(ROOT / "results/exploration/e01_tradeoff_and_misses/placements.csv")
    F = pd.concat([D, later[later.set.eq("later")][list(D.columns)]], ignore_index=True)
    applied = F.change.eq("gross") & F.assessable
    if not np.allclose(F.frozen[applied], F.candidate[applied], rtol=1e-6, atol=1e-3) or not np.allclose(F.frozen[~applied], F.before[~applied]):
        raise ValueError("stored outcome is not 'candidate if gross else unchanged'")
    return F


def score(g, after, moved, start="before"):
    s = g[start]
    gross0, gross1 = s > g.gross_threshold, after > g.gross_threshold
    return dict(moved=int(moved.sum()), improved=int((moved & (after < s - g.margin)).sum()), worsened=int((moved & (after > s + g.margin)).sum()),
                repaired=int((gross0 & ~gross1).sum()), harmed=int((~gross0 & gross1).sum()), gross_after=int(gross1.sum()))


def apply(g, method, threshold):
    if method == ALIGNQC:
        moved = g.assessable & g.change.isin(["gross", "gross_uncertain"]) & (g.improvement >= threshold)
        return g.candidate.where(moved, g.before), moved
    moved = g.gain > threshold
    return g.naive.where(moved, g.before), moved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    F = frames()
    curves, points, unapplied, remaining = [], [], [], []
    for name, g in F.groupby("set", sort=False):
        common = dict(set=name, n=len(g), gross_before=int((g.before > g.gross_threshold).sum()))
        eligible = g.assessable & g.change.isin(["gross", "gross_uncertain"])
        grids = {ALIGNQC: np.unique(np.r_[0., g.improvement[eligible].dropna().round(4)]), SIMILARITY: np.unique(np.r_[0., g.gain.clip(lower=0).round(4)])}
        for method, grid in grids.items():
            for t in grid:
                curves.append(dict(common, method=method, threshold=float(t), **score(g, *apply(g, method, t))))
        points.append(dict(common, rule="AlignQC frozen rule (expression only)", **score(g, g.frozen, g.frozen.ne(g.before) | (g.change.eq("gross") & g.assessable))))
        points.append(dict(common, rule=f"Similarity, frozen development threshold (gain > {SIMILARITY_FROZEN:.3f})", **score(g, *apply(g, SIMILARITY, SIMILARITY_FROZEN))))
        for cls in ("fine", "gross_uncertain"):
            e = g.assessable & g.change.eq(cls)
            unapplied.append(dict(set=name, candidate_class=cls, **score(g, g.candidate.where(e, g.frozen), e, start="frozen")))
        left = g[g.frozen > g.gross_threshold]
        state = np.select([~left.assessable, left.change.eq("gross"), left.change.eq("gross_uncertain"), left.change.eq("gross_uncertain_candidate_not_stored"), left.change.eq("fine")],
                          ["not assessable", "moved, still gross", "uncertain gross change, not applied", "uncertain gross change, not applied (pose not stored)",
                           "fine change, not applied"], "no better pose found")
        r = left.assign(state=state, candidate_repairs=left.candidate <= left.gross_threshold).groupby("state").agg(
            n=("before", "size"), candidate_would_repair=("candidate_repairs", "sum")).reset_index()
        remaining.append(r.assign(set=name))
    C, P, U, R = pd.DataFrame(curves), pd.DataFrame(points), pd.DataFrame(unapplied), pd.concat(remaining, ignore_index=True)
    R.loc[~R.state.isin(["uncertain gross change, not applied", "fine change, not applied"]), "candidate_would_repair"] = 0
    dev, later, transfer = F[F.set.eq("development")], F[F.set.eq("later")], []
    for method in (ALIGNQC, SIMILARITY):
        c = C[C.set.eq("development") & C.method.eq(method)]
        for budget in (0, 1):
            best = c[c.harmed <= budget].sort_values(["repaired", "improved", "threshold"], ascending=[False, False, True]).iloc[0]
            transfer.append(dict(method=method, development_harm_budget=budget, threshold=float(best.threshold),
                                 **{f"development_{k}": int(best[k]) for k in ("moved", "improved", "worsened", "repaired", "harmed")},
                                 **{f"later_{k}": v for k, v in score(later, *apply(later, method, float(best.threshold))).items()}))
    T = pd.DataFrame(transfer)
    for name, table in dict(curves=C, points=P, transfer=T, unapplied=U, remaining=R).items():
        table.to_csv(out / f"{name}.csv", index=False)
    lines = ["Step 57 (descriptive; rules unchanged)", "", "Frozen rules:", P.to_string(index=False), ""]
    for name in ("development", "later"):
        lines.append(f"Most repaired within a harm budget, thresholds read on the same set ({name}):")
        for method in (ALIGNQC, SIMILARITY):
            c = C[C.set.eq(name) & C.method.eq(method)]
            for budget in (0, 1, 2, 5):
                b = c[c.harmed <= budget].sort_values(["repaired", "improved"], ascending=False).iloc[0]
                lines.append(f"  {method:20s} harmed <= {budget}: threshold {b.threshold:.4f} moved {b.moved:4d} improved {b.improved:4d} worsened {b.worsened:3d} "
                             f"repaired {b.repaired:4d} gross left {b.gross_after:4d}")
    lines += ["", "Thresholds chosen on development, read on the later placements:", T.to_string(index=False), "",
              "Candidates the frozen rule does not apply, if all were applied on top of it:", U.to_string(index=False), "",
              "Gross errors left by the frozen rule:", R.to_string(index=False)]
    text = "\n".join(lines)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
