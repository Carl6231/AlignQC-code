"""Step 58: robustness of the comparison on the 1,026 placements added after development (step 55).

Descriptive analysis added after the results were frozen (tag v0.6-frozen-20261111); no rule is changed.

1. Gross-error threshold. The counts of step 55 use 500 um. They are recomputed for 300, 500, 750 and 1,000 um.
2. Dependence between placements. Placements share sections (two fits per Slide-seq pair, six inputs per landmark
   pair, and every section enters several pairs). Sections are resampled with replacement within each dataset
   (101 Slide-seq sections, 12 olfactory-bulb sections, 4 heart sections) and each placement is weighted by the product
   of the draws of its two sections (pigeonhole bootstrap). Percentile intervals are given for each policy and for the
   differences between the AlignQC expression-only rule and the two thresholded similarity policies.
   One Slide-seq animal and few landmark sections: the intervals describe section sampling, not animals.

python analysis/58_later_data_robustness.py --output results/58_later_data_robustness_v0.6
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POLICIES = {"AlignQC, expression only": ("alignqc_expression", "moved_expression"), "AlignQC, mounting assumption": ("alignqc_mounting", "moved_mounting"),
            "Similarity, same number of moves": ("naive_after", "moved_matched"), "Similarity, development threshold": ("naive_after", "moved_threshold")}
THRESHOLDS = (300., 500., 750., 1000.)
CONTRASTS = (("AlignQC, expression only", "Similarity, same number of moves"), ("AlignQC, expression only", "Similarity, development threshold"))
MEASURES = ("improved", "worsened", "repaired", "harmed", "gross_after")


def indicators(P, policy, gross):
    column, moved = POLICIES[policy]
    moved = P[moved].astype(bool).to_numpy()
    after = np.where(moved, P[column].to_numpy(float), P.before.to_numpy(float))
    before, margin = P.before.to_numpy(float), P.margin.to_numpy(float)
    g0, g1 = before > gross, after > gross
    return dict(moved=moved, improved=moved & (after < before - margin), worsened=moved & (after > before + margin),
                repaired=g0 & ~g1, harmed=~g0 & g1, gross_after=g1, gross_before=g0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    out.mkdir(parents=True)
    P = pd.read_csv(ROOT / "results/55_similarity_baseline_new_data_v0.6/placements.csv")
    S = pd.read_csv(ROOT / "results/55_similarity_baseline_new_data_v0.6/summary.csv")
    S = S[S.collection.eq("all")].set_index("policy")
    rows = []
    for gross in THRESHOLDS:
        for policy in POLICIES:
            I = indicators(P, policy, gross)
            rows.append(dict(gross_threshold_um=gross, policy=policy, n=len(P), **{k: int(v.sum()) for k, v in I.items()}))
            if gross == 500.:
                for k in ("moved", "improved", "worsened", "harmed", "gross_after", "gross_before"):
                    if rows[-1][k] != int(S.loc[policy, k]):
                        raise ValueError(f"{policy}: {k} differs from step 55")
    T = pd.DataFrame(rows)
    T.to_csv(out / "threshold_sensitivity.csv", index=False)

    slide = P.collection.eq("slideseq")
    pair = P.pair.fillna("<-").str.split("<-", expand=True)
    a = np.where(slide, "slideseq:" + P.i.fillna(-1).astype(int).astype(str), P.group + ":" + pair[0])
    b = np.where(slide, "slideseq:" + P.j.fillna(-1).astype(int).astype(str), P.group + ":" + pair[1])
    dataset = np.where(slide, "slideseq", P.group)
    sections = pd.DataFrame(dict(section=np.r_[a, b], dataset=np.r_[dataset, dataset])).drop_duplicates().reset_index(drop=True)
    code = pd.Series(sections.index, index=sections.section)
    ia, ib = code[a].to_numpy(), code[b].to_numpy()
    blocks = [g.index.to_numpy() for _, g in sections.groupby("dataset")]
    I = {policy: {m: indicators(P, policy, 500.)[m].astype(float) for m in MEASURES} for policy in POLICIES}
    rng = np.random.default_rng(args.seed)
    draws = {(p, m): np.empty(args.draws) for p in POLICIES for m in MEASURES}
    for d in range(args.draws):
        count = np.zeros(len(sections))
        for block in blocks:
            count[block] = np.bincount(rng.integers(0, len(block), len(block)), minlength=len(block))
        w = count[ia] * count[ib]
        w *= len(P) / w.sum()                                   # counts are expressed per 1,026 placements
        for p in POLICIES:
            for m in MEASURES:
                draws[p, m][d] = w @ I[p][m]
    rows = []
    for p in POLICIES:
        for m in MEASURES:
            lo, hi = np.percentile(draws[p, m], [2.5, 97.5])
            rows.append(dict(quantity=p, measure=m, observed=I[p][m].sum(), lo=lo, hi=hi, share_of_draws_below_zero=np.nan))
    for p, q in CONTRASTS:
        for m in MEASURES:
            diff = draws[p, m] - draws[q, m]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append(dict(quantity=f"{p} minus {q}", measure=m, observed=I[p][m].sum() - I[q][m].sum(), lo=lo, hi=hi,
                             share_of_draws_below_zero=float((diff < 0).mean())))
    B = pd.DataFrame(rows)
    B.to_csv(out / "section_bootstrap.csv", index=False)
    text = (f"Step 58 (descriptive; rules unchanged). {len(P)} placements, {len(sections)} sections in {len(blocks)} datasets "
            f"({', '.join(f'{k}: {len(g)}' for k, g in sections.groupby('dataset'))}); {args.draws} draws, seed {args.seed}.\n\n"
            "Gross-error threshold:\n" + T.to_string(index=False) + "\n\nSection bootstrap at 500 um (counts per 1,026 placements, 95% percentile interval):\n"
            + B.round(3).to_string(index=False))
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
