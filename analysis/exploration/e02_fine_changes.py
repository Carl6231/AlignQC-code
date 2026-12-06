"""Exploration e02: could 'fine' and 'uncertain gross' candidates be applied under a rule fixed on development data?

Exploration only; the frozen v0.6 results (tag v0.6-frozen-20261111) are not changed.

The frozen expression-only rule applies a candidate pose only when the change is 'gross'. e01 showed that many gross
errors left on the later placements had a 'fine' candidate that would have repaired them. Here each extra class is
added on top of the frozen rule with one threshold m on the audit's improvement statistic:

    apply the candidate if assessable and expression_change == <class> and improvement >= m.

m is chosen on the 1,317 development outputs only (smallest m at which no added move worsens or harms a development
output), then read unchanged on the 1,026 later placements. A second table shows every threshold on both sets so the
choice can be inspected. Note: e01 swept the development outputs with the pose-level 'change' column, which holds only
applied gross changes; this script uses 'expression_change', which also holds the fine and uncertain candidates.

python analysis/exploration/e02_fine_changes.py --output results/exploration/e02_fine_changes
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("fine", "gross_uncertain")


def frames():
    dev = pd.read_csv(ROOT / "results/47_v06_development_comparison/expression/frame.csv")
    sign = np.where(dev.truth_higher_is_better, -1., 1.)       # DLPFC agreement is turned into a loss
    D = pd.DataFrame(dict(set="development", group=dev.collection, before=sign * dev.truth_before, candidate=sign * dev.reference_after_candidate,
                          frozen=sign * dev.truth_after, improvement=dev.improvement, change=dev.expression_change,
                          assessable=dev.assessable.astype(bool), gross_threshold=sign * dev.fail_thr,
                          margin=np.where(dev.truth_higher_is_better, .02, 50.)))
    applied = D.change.eq("gross") & D.assessable
    if not np.allclose(D.frozen[applied], D.candidate[applied], rtol=1e-6, atol=1e-6) or not np.allclose(D.frozen[~applied], D.before[~applied]):
        raise ValueError("development frame: stored outcome is not 'candidate if gross else unchanged'")
    later = pd.read_csv(ROOT / "results/exploration/e01_tradeoff_and_misses/placements.csv")
    L = later[later.set.eq("later")][list(D.columns)]
    return pd.concat([D, L], ignore_index=True)


def score(g, moved):
    """Effect of the added moves, relative to the frozen outcome."""
    after = g.candidate.where(moved, g.frozen)
    gross0, gross1 = g.frozen > g.gross_threshold, after > g.gross_threshold
    return dict(added_moves=int(moved.sum()), improved=int((moved & (after < g.frozen - g.margin)).sum()),
                worsened=int((moved & (after > g.frozen + g.margin)).sum()), repaired=int((gross0 & ~gross1).sum()),
                harmed=int((~gross0 & gross1).sum()), gross_left=int(gross1.sum()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    F = frames()
    rows, lines, chosen = [], ["e02 (exploration; frozen results are untouched)", ""], []
    for name, g in F.groupby("set", sort=False):
        lines.append(f"== {name}: {len(g)} placements; after the frozen rule {int((g.frozen > g.gross_threshold).sum())} gross errors remain")
        for cls in CLASSES:
            e = g.assessable & g.change.eq(cls)
            lines.append(f"  class {cls}: {int(e.sum())} candidates; applying all of them: {score(g, e)}")
            for m in np.unique(np.r_[0., g.improvement[e].dropna().round(4)]):
                rows.append(dict(set=name, added_class=cls, threshold=float(m), **score(g, e & (g.improvement >= m))))
            for grp, h in g[e].groupby("group"):
                lines.append(f"      {grp:28s} {score(h, pd.Series(True, index=h.index))}")
    C = pd.DataFrame(rows)
    C.to_csv(out / "sweeps.csv", index=False)
    dev, later = F[F.set.eq("development")], F[F.set.eq("later")]
    lines.append("\n== threshold fixed on development (smallest m with no worsened and no harmed development output), read on later placements")
    for cls in CLASSES:
        c = C[C.set.eq("development") & C.added_class.eq(cls)]
        safe = c[(c.worsened == 0) & (c.harmed == 0)]
        # the smallest threshold above the last unsafe one, so that every looser threshold on development is also checked
        unsafe = c[(c.worsened > 0) | (c.harmed > 0)]
        safe = safe[safe.threshold > (unsafe.threshold.max() if len(unsafe) else -1)]
        if safe.empty:
            lines.append(f"  {cls}: no threshold is safe on development; class is not added")
            chosen.append(dict(added_class=cls, threshold=np.nan))
            continue
        m = float(safe.threshold.min())
        d = score(dev, dev.assessable & dev.change.eq(cls) & (dev.improvement >= m))
        l = score(later, later.assessable & later.change.eq(cls) & (later.improvement >= m))
        chosen.append(dict(added_class=cls, threshold=m, **{f"development_{k}": v for k, v in d.items()}, **{f"later_{k}": v for k, v in l.items()}))
        lines.append(f"  {cls}: m = {m:.4f}\n      development: {d}\n      later:       {l}")
        e = later.assessable & later.change.eq(cls) & (later.improvement >= m)
        for grp, h in later[e].groupby("group"):
            lines.append(f"      later, {grp:28s} {score(h, pd.Series(True, index=h.index))}")
    pd.DataFrame(chosen).to_csv(out / "development_chosen.csv", index=False)
    text = "\n".join(lines)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
