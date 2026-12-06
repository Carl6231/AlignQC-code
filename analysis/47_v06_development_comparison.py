"""Step 47: the development comparison recomputed with v0.6 AlignQC decisions.

Replaces the archived v0.5 decisions in the 1,317-output comparison (steps 34b/37/43) by decisions from
complete v0.6 reruns of step 18 on the original inputs:
  expression   results/18_calibration_<version>_expression/audits.csv      (no mounting prior)
  mounting     results/18_calibration_<version>_mounting_prior/audits.csv  (explicit same-side prior)
The raw-cosine comparator (same pose search, archived in results/34_baselines/naive/naive.csv) does not use
AlignQC decision rules and is reused unchanged; its input placements are checked to be the same placements
(reference metric before any move agrees with the v0.6 rerun). Simple detection scores are reused from
results/34_baselines/scores.csv. The AlignQC detection score is the v0.6 pose score of the submitted
placement (available for every output); the v0.6 pair score is reported for the 138 benchmark outputs.

For each branch: policy outcomes, cosine at matched intervention counts, cosine thresholds fitted on other
collections (Allen pairs and graph edges in one fold), detection AUROCs, exact cluster bootstrap over
subject-connected blocks and over within-subject clusters, and subject-deletion influence. The helper
functions of steps 37 and 43 are imported, so definitions are identical. Hypothalamus layouts are excluded.
This is still a retrospective development analysis: the rules were designed on these data.

    python analysis/47_v06_development_comparison.py --data-root <work-root> --output results/47_v06_development_comparison
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = ["dataset", "aligner", "A", "B"]
SIMPLE = ["expr_sim", "gene_corr", "overlap", "outline", "consensus"]


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame(audits, naive, scores):
    """v0.6 decisions joined one-to-one to the archived comparator, in the schema steps 37/43 expect."""
    a = audits[audits.dataset.ne("mHypothalamus")].copy()
    n = naive[naive.dataset.ne("mHypothalamus")]
    keep = KEY + ["naive_current", "naive_best", "naive_mirror", "naive_deg", "naive_shift", "naive_truth", "gain",
                  "fail_thr", "truth_before"]
    d = a.merge(n[keep].rename(columns={"truth_before": "archived_before"}), on=KEY, validate="one_to_one")
    d = d.merge(scores[KEY + SIMPLE + ["alignqc"]].rename(columns={"alignqc": "pair_score_archived"}), on=KEY,
                validate="one_to_one")
    assert len(d) == len(a) == 1317, (len(d), len(a))
    d["truth_higher_is_better"] = d.reference_higher_is_better.astype(bool)
    d["truth_before"] = d.reference_before.astype(float)
    # same submitted placements as the archived comparator
    tol = np.where(d.truth_higher_is_better, 1e-6, 1e-3)
    d["same_input"] = (d.truth_before - d.archived_before).abs() <= tol
    auto = d.automatic_correction.astype(bool)
    d["truth_after"] = np.where(auto, d.reference_after_automatic, d.truth_before).astype(float)
    d["qc_after"] = d.truth_after
    d["archived_change"] = d.change
    d["change"] = np.where(auto, "gross", "none")  # 'gross' = automatic move, as steps 37/43 read it
    d["mounting_prior_applied"] = d.mounting_prior_applied.astype(bool)
    d["failed_before"] = np.where(d.truth_higher_is_better, d.truth_before < d.fail_thr, d.truth_before > d.fail_thr)
    d["alignqc"] = d.current_score.astype(float)
    d["alignqc"] = d.alignqc.fillna(d.alignqc.min() - 1e-6)  # no score = least supported
    return d.reset_index(drop=True)


def run_branch(d, out, label, r37, r43, donors, pair13):
    out.mkdir(parents=True, exist_ok=True)
    moves = int(d.change.eq("gross").sum())
    expr_moves = int((d.change.eq("gross") & ~d.mounting_prior_applied).sum())
    policies = [dict(policy=f"AlignQC v0.6 {label}", **r37.outcome(d, d.truth_after, d.change.eq("gross")))]
    if d.mounting_prior_applied.any():
        m = d.change.eq("gross") & ~d.mounting_prior_applied
        policies.append(dict(policy="AlignQC v0.6 moves not triggered by the prior",
                             **r37.outcome(d, np.where(m, d.truth_after, d.truth_before), m)))
    policies.append(dict(policy="Cosine any gain", **r37.raw_outcome(d, d.gain.gt(1e-9))))
    policies.append(dict(policy="Cosine gross only", **r37.raw_outcome(d, d.gain.gt(1e-9) & r37.gross(d))))
    for gross_only in (False, True):
        eligible = d[d.gain.gt(1e-9) & (r37.gross(d) if gross_only else True)]
        ordered = eligible.sort_values(["gain"] + KEY, ascending=[False] + [True] * 4).index
        for budget in sorted({moves, expr_moves}):
            mask = d.index.isin(ordered[:min(budget, len(ordered))])
            policies.append(dict(policy=f"Cosine top {budget}" + (" gross" if gross_only else ""),
                                 **r37.raw_outcome(d, mask)))
    d = d.assign(collection=d.dataset.replace({"Allen pairs": "Allen", "AllenMERFISH": "Allen"}))
    folds = []
    for gross_only in (False, True):
        for collection, test in d.groupby("collection"):
            train = d[d.collection.ne(collection)]
            thr = r37.fit_threshold(train, gross_only)
            mask = test.gain.gt(thr) & (r37.gross(test) if gross_only else True)
            folds.append(dict(collection=collection, policy="Cosine held-collection threshold", gross_only=gross_only,
                              threshold=thr, **r37.raw_outcome(test, mask)))
            folds.append(dict(collection=collection, policy=f"AlignQC v0.6 {label}", gross_only=gross_only,
                              threshold=np.nan, **r37.outcome(test, test.qc_after, test.change.eq("gross"))))
    det = []
    for group, sub in [("All", d)] + list(d.groupby("dataset")):
        for method in ["alignqc", "pair_score_archived"] + SIMPLE:
            if sub.failed_before.nunique() == 2:
                det.append(dict(dataset=group, score=method, n=len(sub), failures=int(sub.failed_before.sum()),
                                auroc=roc_auc_score(sub.failed_before, -sub[method])))
    if pair13 is not None:
        b = d.merge(pair13, on=KEY, validate="one_to_one")
        for group, sub in [("Benchmark outputs (138)", b)] + list(b.groupby("dataset")):
            for method in ["pair_score_v06", "alignqc"] + SIMPLE:
                det.append(dict(dataset=group, score=method, n=len(sub), failures=int(sub.failed_before.sum()),
                                auroc=roc_auc_score(sub.failed_before, -sub[method])))
    P, F, D = pd.DataFrame(policies), pd.DataFrame(folds), pd.DataFrame(det)
    P.to_csv(out / "policies.csv", index=False)
    F.to_csv(out / "held_collection.csv", index=False)
    D.to_csv(out / "detection.csv", index=False)
    d.drop(columns=["source_root"], errors="ignore").to_csv(out / "frame.csv", index=False)

    s = r43.assign_subjects(d, donors)
    assert s.block.nunique() == 4 and (~s.within_subject).sum() == 18
    within = s[s.within_subject].copy()
    ivs, pts = [], []
    for subset, col, scheme in ((s, "block", "full_connected_blocks"), (within, "subject_a", "within_subject_clusters")):
        _, ci, _ = r43.bootstrap(subset, col, scheme)
        ivs.append(ci)
        pts.append(dict(scheme=scheme, **r43.statistics(subset)))
    I = pd.concat(ivs, ignore_index=True)
    I.to_csv(out / "intervals.csv", index=False)
    pd.DataFrame(pts).to_csv(out / "estimates.csv", index=False)
    dele = []
    for subject in sorted(set(s.subject_a) | set(s.subject_b)):
        sub = r43.delete_subject(s, subject)
        dele.append(dict(omitted_subject=subject, n_removed=len(s) - len(sub), **r43.statistics(sub)))
    Dl = pd.DataFrame(dele)
    Dl.to_csv(out / "subject_deletion.csv", index=False)
    show = I[I.metric.isin(["auroc_delta", "harm_reduction_per_output", "harm_reduction_per_accepted",
                            "net_benefit_gain_per_output"])]
    pd.set_option("display.width", 250)
    text = "\n".join([
        f"Step 47, branch '{label}': {len(d)} outputs, {int(d.failed_before.sum())} failures before intervention; "
        f"{int((~d.same_input).sum())} outputs whose input metric differs from the archived comparator",
        "Rows share sections, donors, animals and aligners; counts are not independent replicates.",
        "", P.to_string(index=False), "",
        "Held-collection thresholds (sum over collections):",
        F.groupby(["gross_only", "policy"])[["moved", "improved", "worsened", "failures_after"]].sum().to_string(), "",
        "Detection AUROC:", D[D.dataset.isin(["All", "Benchmark outputs (138)"])].round(3).to_string(index=False), "",
        "Exact cluster bootstrap (AlignQC vs cosine at matched counts):",
        show[["scheme", "n_clusters", "metric", "estimate", "lower", "upper"]].round(4).to_string(index=False), "",
        "Subject deletion:",
        Dl[["omitted_subject", "n_removed", "accepted_each", "improved_alignqc", "worsened_alignqc", "improved_cosine",
            "worsened_cosine", "net_benefit_gain_per_output"]].round(4).to_string(index=False)])
    print(text + "\n", flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=ROOT, help="root holding results/18_calibration_<version>_*")
    p.add_argument("--version", default="0.6.0.dev0")
    p.add_argument("--output", type=Path, default=ROOT / "results/47_v06_development_comparison")
    args = p.parse_args(argv)
    r37, r43 = load("37_reviewer_comparisons"), load("43_cluster_dependence")
    naive = pd.read_csv(ROOT / "results/34_baselines/naive/naive.csv", dtype={"A": str, "B": str})
    scores = pd.read_csv(ROOT / "results/34_baselines/scores.csv", dtype={"A": str, "B": str})
    donors = pd.read_csv(ROOT / "results/v0.5_legacy/01_data/dlpfc_summary.csv", dtype={"sample": str}) \
        .set_index("sample").donor.to_dict()
    res = args.data_root / "results"
    pair13 = None
    e13 = res / f"13_eval_{args.version}"
    if (e13 / "dlpfc.csv").exists():
        dl = pd.read_csv(e13 / "dlpfc.csv", dtype={"A": str, "B": str})
        al = pd.read_csv(e13 / "allen.csv", dtype={"A": str, "B": str})
        pair13 = pd.concat([pd.DataFrame({"dataset": "DLPFC", "aligner": dl["set"], "A": dl.A, "B": dl.B,
                                          "pair_score_v06": dl.pair_score}),
                            pd.DataFrame({"dataset": "Allen pairs", "aligner": al["set"], "A": al.A, "B": al.B,
                                          "pair_score_v06": al.pair_score})], ignore_index=True)
    done = []
    for branch, label in (("expression", "expression-only"), ("mounting_prior", "with mounting prior")):
        f = res / f"18_calibration_{args.version}_{branch}" / "audits.csv"
        if not f.exists():
            print(f"skipping {branch}: {f} not found", flush=True)
            continue
        d = frame(pd.read_csv(f, dtype={"A": str, "B": str}), naive, scores)
        run_branch(d, args.output / branch, label, r37, r43, donors, pair13)
        done.append(branch)
    if not done:
        sys.exit("no v0.6 audits found")


if __name__ == "__main__":
    main()
