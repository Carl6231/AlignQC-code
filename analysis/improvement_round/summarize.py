"""Summarize the saved controlled experiments and replay the third-section decisions."""

import argparse
from pathlib import Path

import pandas as pd


RESULTS = Path(__file__).resolve().parents[2] / "results" / "improvement_round"
KEYS = ["dataset", "pair", "case"]
SEARCH_METHODS = ("frozen", "split_search", "score_082", "review")
THIRD_METHODS = (
    "frozen", "split_search", "score_082", "heldout_gradient", "side_score",
    "side_pose_agreement", "either", "both", "side_if_insufficient_common_support",
)


def third_slice_replay():
    local = pd.read_csv(RESULTS / "heldout-gene-local.csv")
    rows = pd.read_csv(RESULTS / "third-slice-validation.csv")
    rows = rows.merge(local[KEYS + ["review_status", "common_support_spots"]], on=KEYS,
                      how="left", validate="one_to_one")
    grad = rows.heldout_gradient_after_um.ne(rows.before_um)
    side = rows.side_score_ok
    assert side.eq(rows.side_score_after_um.ne(rows.before_um)).all()
    conditions = {
        "either": grad | side,
        "both": grad & side,
        # The local gradient table supplies this status for the ABCA cases.
        "side_if_insufficient_common_support": grad | (side & rows.review_status.eq("insufficient_common_support")),
    }
    for method, accepted in conditions.items():
        rows[f"{method}_after_um"] = rows.split_search_after_um.where(accepted, rows.before_um)
    return rows


def outcomes(rows, experiment, method):
    assert rows[["before_um", "after_um"]].notna().all().all()
    rows = rows.assign(displaced=rows.before_um.gt(500), severe=rows.after_um.gt(500))
    rows["repaired"] = rows.displaced & ~rows.severe
    rows["newly_severe"] = ~rows.displaced & rows.severe
    records = []
    for dataset, part in [("all", rows), *rows.groupby("dataset", sort=False)]:
        for case, subset in [("all", part), *part.groupby("case", sort=False)]:
            records.append(dict(
                experiment=experiment, dataset=dataset, case=case, method=method, n=len(subset),
                displaced=int(subset.displaced.sum()), controls=int((~subset.displaced).sum()),
                repaired=int(subset.repaired.sum()), newly_severe=int(subset.newly_severe.sum()),
                severe_after=int(subset.severe.sum()), median_after_um=subset.after_um.median(),
            ))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ("partial-overlap-landmark", "partial-overlap-brain"):
        frame = pd.read_csv(RESULTS / f"{name}.csv")
        for method, part in frame.groupby("method", sort=False):
            records.extend(outcomes(part, name, method))
    replay = third_slice_replay()
    for name, methods in (
        ("heldout-gene-local", SEARCH_METHODS),
        ("heldout-gene-barseq-D076_1L", SEARCH_METHODS),
        ("third-slice-validation", THIRD_METHODS),
    ):
        frame = replay if name == "third-slice-validation" else pd.read_csv(RESULTS / f"{name}.csv")
        for method in methods:
            subset = frame.rename(columns={f"{method}_after_um": "after_um"})
            records.extend(outcomes(subset, name, method))
    pd.DataFrame(records).to_csv(args.output / "summary.csv", index=False)
    replay.to_csv(args.output / "third-slice-replay.csv", index=False)


if __name__ == "__main__":
    main()
