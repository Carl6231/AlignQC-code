"""Summarize fixed decisions separately for each held-out animal and fit setting.

The 50-um improvement/worsening margin follows the original step-18 evaluation;
the 500-um residual threshold follows the original graph evaluation. Neither is
fitted here. An improvement is distinct from a small residual error. CCF positions
remain registered references. Edges/fit variants are not biological replicates;
no pooled confidence interval or population-calibration claim is produced.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def boolean(series):
    result = series.map({True: True, False: False, "True": True, "False": False})
    if result.isna().any():
        raise ValueError(f"unknown boolean value in {series.name}")
    return result.astype(bool)


def summarize(table):
    # Slideseq-Macosko (step 51) was added after the two Zhuang animals; the rules below are unchanged.
    if (not set(table.dataset).issubset({"Zhuang-ABCA-2", "Zhuang-ABCA-4", "Slideseq-Macosko"})
            or not table.reference_kind.eq("registered_Allen_CCF_coordinates").all()
            or table.duplicated(["dataset", "aligner", "i", "j"]).any()):
        raise ValueError("expected distinct edges from the two held-out atlas-reference animals")
    if not set(table.chirality).issubset({"unverifiable", "as aligned", "mirrored fits better"}):
        raise ValueError("unknown chirality decision")
    rows = []
    for (dataset, aligner), g in table.groupby(["dataset", "aligner"], sort=True):
        called = g.chirality.ne("unverifiable")
        reflected = boolean(g.reflected_raw_against_reference)
        wrong = called & (g.chirality.eq("as aligned") == reflected)
        common = dict(dataset=dataset, aligner=aligner, biological_units=1, n_edges=len(g),
                      reference_kind=g.reference_kind.iloc[0], improvement_margin_um=50,
                      residual_threshold_um=500, n_not_assessable=int((~boolean(g.assessable)).sum()),
                      n_chirality_called=int(called.sum()), n_chirality_wrong=int(wrong.sum()),
                      chirality_wrong_fraction=float(wrong.sum()/called.sum()) if called.any() else np.nan,
                      n_reflected_raw=int(reflected.sum()), median_raw_deviation_um=float(g.deviation_raw_um.median()))
        policies = {"expression": g.expression_change.eq("gross"),
                    "mounting": boolean(g.mounting_prior_applied),
                    "combined": boolean(g.automatic_correction)}
        for name, accepted in policies.items():
            after = g[f"deviation_{name}_um"]
            if not np.isfinite(g.deviation_raw_um).all() or not np.isfinite(after).all():
                raise ValueError("reference deviation must be finite for every evaluated edge")
            better = accepted & ((g.deviation_raw_um-after) > 50)
            worse = accepted & ((after-g.deviation_raw_um) > 50)
            unresolved = accepted & (after > 500)
            n = int(accepted.sum())
            rows.append(dict(**common, policy=name, n_automatic=n,
                             automatic_fraction=n/len(g), n_improved_gt50um=int(better.sum()),
                             n_worsened_gt50um=int(worse.sum()), n_within50um=n-int(better.sum())-int(worse.sum()),
                             n_automatic_residual_gt500um=int(unresolved.sum()),
                             worsened_fraction_among_automatic=float(worse.sum()/n) if n else np.nan,
                             unresolved_fraction_among_automatic=float(unresolved.sum()/n) if n else np.nan,
                             n_reflected_after=int(boolean(g[f"reflected_{name}_against_reference"]).sum()),
                             median_after_deviation_um=float(after.median())))
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, action="append", required=True, help="step-26 edges.csv with reference orientation fields")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("refusing to overwrite an existing decision summary")
    table = pd.concat([pd.read_csv(file) for file in args.input], ignore_index=True)
    result = summarize(table)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False), flush=True)
    print("Per-animal descriptive checks against registered references; no probability calibration or independent-edge inference.", flush=True)


if __name__ == "__main__":
    main()
