"""Step 68, post hoc: descriptive look at the Stage-2 result AFTER the fixed reading had been made.

Nothing here was planned and nothing here changes the reading of record (results/68_hold_rule_stage2/evaluation).
It answers three questions that the fixed tables raised:

  1. What did the 115 withheld moves do to the placement (is it still mirrored; where does it end up)?
  2. The frozen rule also worsened 18 placements outside the state, 8 of them placements that the reference calls
     correct. Is the released orientation of the sections involved consistent with the other sections? For every
     section and each of the 3,000 most widely detected genes, the correlation of log expression with the
     dorsal-ventral template coordinate is computed; a section whose released coordinates are upside down shows the
     opposite gene pattern from the other 60 sections.
  3. The fixed counts again without the pairs that involve the sections found in (2).

    python -I analysis/68_stage2_posthoc.py --prepared <dir> --results results/68_hold_rule_stage2 \
        --output results/68_hold_rule_stage2/posthoc
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

GROSS, MARGIN = 500.0, 100.0


def counts(F, moved, kind):
    b, a = F[f"before_{kind}"], np.where(moved, F[f"expression_{kind}"], F[f"before_{kind}"])
    return dict(moved=int(moved.sum()), improved=int((moved & (a < b - MARGIN)).sum()), worsened=int((moved & (a > b + MARGIN)).sum()),
                repaired=int(((b > GROSS) & (a <= GROSS)).sum()), harmed=int(((b <= GROSS) & (a > GROSS)).sum()),
                gross_before=int((b > GROSS).sum()), gross_after=int((a > GROSS).sum()))


def reading(c):
    return "uninformative" if c["moved"] < 10 else ("contradicted" if c["harmed"] == 0 and c["improved"] >= 5 * max(c["worsened"], 1) else "supported")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    E = pd.read_csv(args.results / "evaluation" / "placements.csv")
    S = pd.read_csv(args.prepared / "sections.csv")
    lines = ["POST HOC (after the fixed reading; descriptive; decides nothing)", ""]
    quant = lambda s: np.round(np.quantile(s, [.1, .5, .9])).astype(int).tolist()

    # 1. what the withheld moves did
    W = E[E.withheld]
    still = []
    for r in W.itertuples():
        with np.load(args.results / "decisions" / "placements" / f"{r.mouse}__{r.ka:02d}__{r.kb:02d}__{r.case}.npz", allow_pickle=False) as z:
            still.append(bool(np.linalg.det(z["R_expression"] @ z["R_before"]) < 0))
    state = E[E.in_state]
    lines += [f"1. withheld moves: {len(W)}; placement still mirrored after the v0.6 move: {int(np.sum(still))}",
              f"   error against the reference as given, um (10/50/90%): before {quant(W.before_as_given)} -> after the v0.6 move {quant(W.expression_as_given)}; "
              f"after the mounting-assumption policy {quant(W.prior_as_given)}",
              f"   error up to a left-right exchange: before {quant(W.before_side_tolerant)} -> after the v0.6 move {quant(W.expression_side_tolerant)}",
              f"   all {len(state)} placements in the state: gross (as given) before {int((state.before_as_given > GROSS).sum())}, after the v0.6 expression moves "
              f"{int((state.expression_as_given > GROSS).sum())}, after the mounting-assumption policy {int((state.prior_as_given > GROSS).sum())}; "
              f"assumption applied in {int(state.prior_applied.sum())}",
              "   handedness verdicts by case:", pd.crosstab(E.case, E.chirality).to_string(), ""]

    # 2. orientation of every section against the others
    X, y = {}, {}
    for k in S.k:
        with np.load(args.prepared / "sections" / f"{k:02d}.npz", allow_pickle=False) as z:
            M = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).astype(float)
            X[k] = np.log1p(np.asarray((sparse.diags(1e4 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M).todense()))
            y[k] = z["common"][:, 1].astype(float)
    genes = np.argsort(-np.mean([(X[k] > 0).mean(0) for k in S.k], axis=0))[:3000]

    def pattern(k):
        x, v = X[k][:, genes] - X[k][:, genes].mean(0), y[k] - y[k].mean()
        return (x * v[:, None]).sum(0) / np.maximum(np.sqrt((x ** 2).sum(0) * (v ** 2).sum()), 1e-12)

    dv = {k: pattern(k) for k in S.k}
    S["dorsal_ventral_agreement"] = [float(np.corrcoef(dv[k], np.mean([dv[j] for j in S.k if j != k], axis=0))[0, 1]) for k in S.k]
    out.mkdir(parents=True, exist_ok=True)
    S.round(3).to_csv(out / "section_orientation.csv", index=False, encoding="utf-8")
    outside = E.automatic_expression & ~E.in_state
    worse = outside & (E.expression_as_given - E.before_as_given > MARGIN)
    harmed = outside & (E.before_as_given <= GROSS) & (E.expression_as_given > GROSS)
    ident = E[E.case.eq("landmark_rigid_identity") & E.automatic_expression]
    suspect = sorted(ident.reference.unique())
    involved = E.reference.isin(suspect) | E.moving.isin(suspect)
    lines += ["2. agreement of each section's dorsal-ventral gene pattern with the other 60 sections (correlation over 3,000 genes)",
              f"   quantiles 0/5/25/50/75/100%: {np.round(np.quantile(S.dorsal_ventral_agreement, [0, .05, .25, .5, .75, 1]), 2).tolist()}",
              "   lowest five:", S.sort_values("dorsal_ventral_agreement").head(5)[["id", "mouse", "n_spots", "dorsal_ventral_agreement"]].round(2).to_string(index=False),
              f"   placements that the reference calls correct (landmark_rigid_identity) and v0.6 moved: {len(ident)}; their reference sections: {ident.reference.value_counts().to_dict()}",
              f"   moves outside the state: {int(outside.sum())}; worsened as given {int(worse.sum())}, of them with one of these sections in the pair {int((worse & involved).sum())}; "
              f"harmed {int(harmed.sum())}, of them {int((harmed & involved).sum())}", ""]

    # 3. the fixed counts without those sections
    lines.append(f"3. the fixed counts without the {int(involved.sum())} placements ({int(involved.sum()) // 6} pairs) that involve {suspect}")
    table = []
    for label, F in (("all placements", E), ("without the two sections", E[~involved])):
        for kind in ("as_given", "side_tolerant"):
            for name, moved in (("v0.6 expression only", F.automatic_expression), ("v0.7 hold, expression only", F.automatic_expression & ~F.in_state),
                                ("moves withheld by the hold rule", F.withheld),
                                ("withheld, aligner outputs only", F.withheld & F.case.isin(["fgw_so2", "fgw_o2"]))):
                c = counts(F, moved, kind)
                table.append(dict(placements=label, n=len(F), error=kind, policy=name, **c, reading=reading(c) if "withheld" in name else ""))
        b, a = F.before_as_given, np.where(F.automatic_prior, F.prior_as_given, F.before_as_given)
        table.append(dict(placements=label, n=len(F), error="as_given", policy="v0.6 with mounting assumption", moved=int(F.automatic_prior.sum()),
                          improved=int((F.automatic_prior & (a < b - MARGIN)).sum()), worsened=int((F.automatic_prior & (a > b + MARGIN)).sum()),
                          repaired=int(((b > GROSS) & (a <= GROSS)).sum()), harmed=int(((b <= GROSS) & (a > GROSS)).sum()),
                          gross_before=int((b > GROSS).sum()), gross_after=int((a > GROSS).sum()), reading=""))
    T = pd.DataFrame(table)
    T.to_csv(out / "counts_sensitivity.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    lines.append(T.to_string(index=False))
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
