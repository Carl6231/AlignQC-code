"""Diagnose DLPFC candidate coverage using retained step-39 outputs.

Separate expression/label ranking conflict, finite-search limitations, and
calibration-source shift. Compare the published cross-domain threshold with
subject-disjoint pooled, DLPFC-source, and source-plus-pair-type calibration.
Both subjects of a cross-donor test pair are excluded from calibration. Pair
types are the original adjacent-10um, distant-300um and cross-donor metadata.
All policies and both scorers are retained, including empty-stratum fallbacks.

This is retrospective diagnosis in three previously used donors. DLPFC layer
agreement is a proxy, not geometric truth. No pose search, production threshold,
alignment, or automatic-correction policy is changed.
"""
import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from poisest.posesets import conformal_threshold

KEY = ["dataset", "aligner", "A", "B"]
POLICIES = ("published_cross_domain", "subject_disjoint_pooled",
            "subject_disjoint_dlpfc", "subject_disjoint_dlpfc_pair_type")
ALPHA = .1
LABEL_TOLERANCE = .02  # Existing DLPFC outcome tolerance, not fitted to these misses.


def calibration_rows(table, held_subjects, policy, pair_type):
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    mask = ~table.subject_a.isin(held_subjects) & ~table.subject_b.isin(held_subjects)
    if policy == "published_cross_domain":
        mask &= table.dataset.ne("DLPFC")
    elif policy.startswith("subject_disjoint_dlpfc"):
        mask &= table.dataset.eq("DLPFC")
        if policy.endswith("pair_type"):
            mask &= table.pair_type.eq(pair_type)
    return table.loc[mask]


def evaluate_set(candidates, q):
    """Coverage of the label-best searched candidate; input row -1 is separate."""
    c = candidates[candidates.cand.ge(0)].sort_values(
        ["score", "cand"], ascending=[False, True])
    if c.empty or not np.isfinite(c[["score", "loss"]].to_numpy()).all():
        raise ValueError("Finite scored candidates are required")
    selected = c[c.score.max() - c.score <= q + 1e-12]
    if selected.empty:
        raise ValueError("A nonnegative threshold must retain a score maximizer")
    best_loss = c.loss.min()
    # A tied label optimum is covered if any tied candidate is retained.
    covered = bool(selected.loss.min() <= best_loss + 1e-12)
    input_loss = float(candidates.loc[candidates.cand.eq(-1), "loss"].item())
    move = len(selected) == 1 and not bool(selected.iloc[0].is_current)
    return dict(covered=covered, within_label_tolerance=bool(
                    selected.loss.min() <= best_loss + LABEL_TOLERANCE + 1e-12),
                set_size=len(selected), n_candidates=len(c), ambiguous=len(selected) > 1,
                retains_all=len(selected) == len(c),
                selected_candidates=";".join(str(int(k)) for k in selected.cand),
                singleton_noncurrent=move,
                singleton_improved=bool(move and selected.iloc[0].loss < input_loss-LABEL_TOLERANCE),
                singleton_worsened=bool(move and selected.iloc[0].loss > input_loss+LABEL_TOLERANCE))


def summarize(table):
    rows = []
    for (scorer, policy), g in table.groupby(["scorer", "policy"]):
        groups = [("all", "all", g)]
        for column in ("pair_type", "held_subjects"):
            groups.extend((column, str(value), subset) for value, subset in g.groupby(column))
        for scope, group, subset in groups:
            rows.append(dict(scorer=scorer, policy=policy, scope=scope, group=group,
                n=len(subset), n_pairs=len(subset[["A", "B"]].drop_duplicates()),
                covered=int(subset.covered.sum()), coverage=subset.covered.mean(),
                tolerant_coverage=subset.within_label_tolerance.mean(),
                mean_size=subset.set_size.mean(), ambiguous=int(subset.ambiguous.sum()),
                retains_all=int(subset.retains_all.sum()),
                empty_calibration_outputs=int(subset.n_calibration.eq(0).sum()),
                singleton_noncurrent=int(subset.singleton_noncurrent.sum()),
                singleton_improved=int(subset.singleton_improved.sum()),
                singleton_worsened=int(subset.singleton_worsened.sum())))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/44_dlpfc_coverage")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to replace existing results: {out}")
    extension = importlib.import_module("39_conformal_pose_sets")
    candidates = pd.read_csv(ROOT / "results/39_conformal/candidates.csv", dtype={"A": str, "B": str})
    candidates = candidates[candidates.dataset.ne("mHypothalamus")]
    assignments = pd.read_csv(ROOT / "results/43_cluster_dependence/assignments.csv",
                              dtype={"A": str, "B": str})
    pairs = pd.read_csv(ROOT / "results/v0.5_legacy/05_oracle/oracle.csv",
                       dtype={"A": str, "B": str}).rename(columns={"type": "pair_type"})
    pairs["dataset"] = "DLPFC"
    per_output = extension.per_alignment(candidates).merge(
        assignments[KEY + ["subject_a", "subject_b", "within_subject"]],
        on=KEY, validate="many_to_one").merge(
        pairs[["dataset", "A", "B", "pair_type", "Q_oracle"]],
        on=["dataset", "A", "B"], how="left", validate="many_to_one")
    assert len(per_output) == 2634
    dlpfc = per_output[per_output.dataset.eq("DLPFC")].copy()
    assert len(dlpfc) == 144 and dlpfc.pair_type.notna().all()
    candidate_groups = dict(tuple(candidates[candidates.dataset.eq("DLPFC")].groupby(KEY + ["scorer"])))
    thresholds = {scorer: conformal_threshold(g.loc[g.dataset.ne("DLPFC"), "nc"], ALPHA)
                  for scorer, g in per_output.groupby("scorer")}

    diagnostics = []
    for row in dlpfc.itertuples():
        key = tuple(getattr(row, k) for k in KEY + ["scorer"])
        g = candidate_groups[key]
        searched = g[g.cand.ge(0)].sort_values(["score", "cand"], ascending=[False, True])
        top = searched.iloc[0]
        label_best = searched.loc[searched.loss.idxmin()]
        gap = float(top.score - label_best.score)
        assert np.isclose(gap, row.nc, atol=1e-12)
        diagnostics.append(dict(zip(KEY + ["scorer"], key),
            subject_a=row.subject_a, subject_b=row.subject_b, within_subject=row.within_subject,
            pair_type=row.pair_type, Q_oracle=row.Q_oracle,
            nc=gap, published_q=thresholds[row.scorer],
            top_candidate=int(top.cand), label_best_candidate=int(label_best.cand),
            top_score=top.score, label_best_score=label_best.score,
            label_best_rank=1+int((searched.score > label_best.score+1e-12).sum()),
            top_mirror=bool(top.mirror), label_best_mirror=bool(label_best.mirror),
            opposite_handedness=bool(top.mirror != label_best.mirror),
            input_relative_quality=1-row.loss_input, top_relative_quality=1-top.loss,
            candidate_relative_quality=1-label_best.loss, label_regret=top.loss-label_best.loss,
            candidate_below_quality_threshold=bool(label_best.loss > .3),
            input_better_than_candidates=bool(row.loss_input < label_best.loss-LABEL_TOLERANCE),
            **evaluate_set(g, thresholds[row.scorer])))
    diagnostics = pd.DataFrame(diagnostics)
    assert diagnostics.groupby("scorer").covered.sum().to_dict() == {"raw": 54, "reference": 54}

    evaluations = []
    for scorer, table in per_output.groupby("scorer"):
        for (a, b), test in dlpfc[dlpfc.scorer.eq(scorer)].groupby(["A", "B"]):
            held = sorted(set(test.subject_a) | set(test.subject_b))
            pair_type = test.pair_type.iloc[0]
            assert test.pair_type.nunique() == 1 and len(test) == 6
            for policy in POLICIES:
                cal = calibration_rows(table, held, policy, pair_type)
                train_subjects = sorted(set(cal.subject_a) | set(cal.subject_b))
                assert not set(held) & set(train_subjects)
                q = conformal_threshold(cal.nc, ALPHA)
                for row in test.itertuples():
                    key = tuple(getattr(row, k) for k in KEY + ["scorer"])
                    evaluations.append(dict(zip(KEY + ["scorer"], key), policy=policy,
                        pair_type=pair_type, held_subjects=";".join(held),
                        training_subjects=";".join(train_subjects), n_training_subjects=len(train_subjects),
                        n_calibration=len(cal), q=q, alpha=ALPHA,
                        **evaluate_set(candidate_groups[key], q)))
    evaluations = pd.DataFrame(evaluations)
    assert len(evaluations) == 144 * len(POLICIES)
    summary = summarize(evaluations)
    pair_summary = diagnostics.groupby(["scorer", "A", "B", "pair_type"], as_index=False).agg(
        n=("aligner", "size"), covered=("covered", "sum"), nc_min=("nc", "min"), nc_max=("nc", "max"),
        regret_mean=("label_regret", "mean"), regret_max=("label_regret", "max"),
        candidate_quality_mean=("candidate_relative_quality", "mean"),
        top_quality_mean=("top_relative_quality", "mean"), Q_oracle=("Q_oracle", "first"),
        candidate_failures=("candidate_below_quality_threshold", "sum"),
        input_better=("input_better_than_candidates", "sum"))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("output_diagnostics", diagnostics), ("calibration_outputs", evaluations),
                        ("calibration_summary", summary), ("pair_summary", pair_summary)):
        table.to_csv(out / f"{name}.csv", index=False)
    print(summary[summary.scope.eq("all")].to_string(index=False), flush=True)
    print("Saved retrospective diagnostics; production rules and retained candidates are unchanged.", flush=True)


if __name__ == "__main__":
    main()
