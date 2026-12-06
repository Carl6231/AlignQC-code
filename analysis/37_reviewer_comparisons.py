"""Reviewer-facing sensitivity comparisons from retained development tables.

No alignment is refitted. Exclude the 90 centred hypothalamus layouts. Match
intervention counts without outcome labels; choose cosine thresholds using only
other data collections. Allen pairs and Allen graph edges stay in one fold.
This is retrospective development sensitivity, not new external validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/37_reviewer_comparisons"
KEY = ["dataset", "aligner", "A", "B"]


def outcome(d, after, moved):
    moved = np.asarray(moved, bool)
    after = np.asarray(after, float)
    hi = d.truth_higher_is_better.to_numpy(bool)
    before = d.truth_before.to_numpy(float)
    improved = moved & np.where(hi, after > before + .02, after < before - 50)
    worsened = moved & np.where(hi, after < before - .02, after > before + 50)
    failed = np.where(hi, after < d.fail_thr, after > d.fail_thr)
    return dict(n=len(d), moved=int(moved.sum()), improved=int(improved.sum()),
                worsened=int(worsened.sum()), within=int((moved & ~improved & ~worsened).sum()),
                failures_before=int(d.failed_before.sum()), failures_after=int(failed.sum()))


def raw_outcome(d, moved):
    return outcome(d, np.where(moved, d.naive_truth, d.truth_before), moved)


def gross(d):
    return d.naive_mirror | d.naive_deg.abs().gt(20) | d.naive_shift.gt(500)


def fit_threshold(train, gross_only=False):
    eligible = gross(train) if gross_only else np.ones(len(train), bool)
    candidates = np.unique(np.r_[0., train.gain.clip(lower=0), np.inf])
    # Ties choose fewer interventions. Evaluation outcomes never enter this fit.
    ranked = []
    for threshold in candidates:
        s = raw_outcome(train, eligible & train.gain.gt(threshold))
        ranked.append((s["improved"]-s["worsened"], -s["moved"], threshold))
    return max(ranked)[2]


def main():
    d = pd.read_csv(ROOT/"results/34_baselines/naive/naive.csv", dtype={"A": str, "B": str})
    d = d[d.dataset.ne("mHypothalamus")].copy()
    s = pd.read_csv(ROOT/"results/34_baselines/scores.csv", dtype={"A": str, "B": str})
    s = s[s.dataset.ne("mHypothalamus")].merge(d[KEY+["failed_before"]], on=KEY, validate="one_to_one")
    assert len(d) == len(s) == 1317 and not d.duplicated(KEY).any()
    assert np.isfinite(d[["gain", "naive_truth", "truth_before", "truth_after", "qc_after"]]).all().all()
    d["collection"] = d.dataset.replace({"Allen pairs": "Allen", "AllenMERFISH": "Allen"})
    policies = []
    for name, mask in [("AlignQC combined", d.change.eq("gross")),
                       ("AlignQC expression-triggered subset", d.change.eq("gross") & ~d.mounting_prior_applied)]:
        policies.append(dict(policy=name, **outcome(d, np.where(mask, d.truth_after, d.truth_before), mask)))
    for name, mask in [("Cosine any gain", d.gain.gt(1e-9)),
                       ("Cosine gross only", d.gain.gt(1e-9) & gross(d))]:
        policies.append(dict(policy=name, **raw_outcome(d, mask)))
    budgets = []
    for gross_only in (False, True):
        eligible = d[d.gain.gt(1e-9) & (gross(d) if gross_only else True)]
        ordered = eligible.sort_values(["gain"]+KEY, ascending=[False]+[True]*4).index
        for budget in sorted(set([0, 102, 207]+list(range(25, len(ordered)+1, 25))+[len(ordered)])):
            mask = d.index.isin(ordered[:min(budget, len(ordered))])
            row = dict(gross_only=gross_only, budget=budget, **raw_outcome(d, mask))
            budgets.append(row)
            if budget in (102, 207):
                policies.append(dict(policy=f"Cosine top {budget}"+(" gross" if gross_only else ""), **raw_outcome(d, mask)))
        threshold = fit_threshold(d, gross_only)
        policies.append(dict(policy="Cosine in-sample upper bound"+(" gross" if gross_only else ""),
                             threshold=threshold, **raw_outcome(d, d.gain.gt(threshold) & (gross(d) if gross_only else True))))
    folds = []
    for gross_only in (False, True):
        for collection, test in d.groupby("collection"):
            train = d[d.collection.ne(collection)]
            assert set(train.collection).isdisjoint(set(test.collection))
            threshold = fit_threshold(train, gross_only)
            mask = test.gain.gt(threshold) & (gross(test) if gross_only else True)
            folds.append(dict(collection=collection, policy="Cosine held-collection threshold", gross_only=gross_only,
                              threshold=threshold, training_n=len(train), **raw_outcome(test, mask)))
            q = test.change.eq("gross")
            folds.append(dict(collection=collection, policy="AlignQC archived combined", gross_only=gross_only,
                              threshold=np.nan, training_n=np.nan, **outcome(test, test.qc_after, q)))
    detection = []
    for group, sub in [("All", s)]+list(s.groupby("dataset")):
        for method in ["alignqc", "expr_sim", "gene_corr", "overlap", "outline", "consensus"]:
            ok = np.isfinite(sub[method])
            detection.append(dict(dataset=group, score=method, n=int(ok.sum()), failures=int(sub.loc[ok,"failed_before"].sum()),
                auroc=roc_auc_score(sub.loc[ok,"failed_before"], -sub.loc[ok,method]) if sub.loc[ok,"failed_before"].nunique()==2 else np.nan))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("policies", policies), ("budgets", budgets), ("held_collection", folds), ("detection", detection)]:
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv", index=False)
    q = policies[0]
    assert (q["moved"], q["improved"], q["worsened"], q["failures_after"]) == (207, 204, 2, 100)
    print(pd.DataFrame(policies).to_string(index=False))
    print(pd.DataFrame(folds).groupby(["gross_only","policy"])[["moved","improved","worsened","failures_after"]].sum().to_string())


if __name__ == "__main__":
    # Outcome tolerance and a retain-input policy must not invent improvements.
    t = pd.DataFrame(dict(truth_higher_is_better=[False, True], truth_before=[1000., .5],
                          fail_thr=[500., .7], failed_before=[True, True]))
    assert outcome(t, [900., .6], [True, True])["improved"] == 2
    assert outcome(t, t.truth_before, [False, False])["moved"] == 0
    main()
