"""Step 63: what the v0.7 hold rule changes, tabulated from stored audit tables (no audit is rerun).

Hold rule (alignqc.audit, hold_unverifiable_reflection=True): an expression-supported gross candidate is reported
('gross_held') but not applied when the placement is reflected relative to the native slides (reflected_input) and the
handedness verdict is 'unverifiable'. Both conditions are computed by the tool without a reference. The rule removes
moves from the frozen v0.6 expression-only rule and adds none, so its effect can be read from the stored v0.6 tables.

  seen      development (1,317 outputs), later placements (1,026) and the BARseq test (916). The rule was derived after
            these data had been inspected: this tabulation is retrospective and tests nothing.
  heldout   the two held-out Zhuang animals (ABCA-2, ABCA-4; steps 26/33). Fixed beforehand in
            docs/PLAN_hold_rule_locked_test.md; run once, after that plan was committed.

Outcomes as in steps 33, 55 and 60: reference deviation of the moving section in um (DLPFC: layer agreement, negated);
improved or worsened: change beyond the margin (50 um; the spot pitch for the landmark collections; 0.02 for DLPFC);
gross: above the failure threshold (500 um; DLPFC: below 0.7 x the label-optimal agreement); repaired: gross before,
not gross after; harmed: not gross before, gross after.

    python analysis/63_hold_rule_tabulation.py seen --output results/63_hold_rule/seen
    python analysis/63_hold_rule_tabulation.py heldout --output results/63_hold_rule/heldout
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
COLUMNS = ["set", "group", "setting", "id", "before", "after_expression", "margin", "gross", "expression_gross", "reflected_input",
           "chirality", "after_prior", "moved_prior", "prior_applied"]


def boolean(series):
    """True only for an explicit true value; missing handedness (not observable) is not 'reflected'."""
    return series.map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")).astype(bool)


def development():
    d = pd.read_csv(R / "47_v06_development_comparison/expression/frame.csv", dtype={"A": str, "B": str})
    hi = d.truth_higher_is_better.astype(bool)
    sign = np.where(hi, -1.0, 1.0)
    auto = boolean(d.automatic_correction)
    if boolean(d.mounting_prior_enabled).any() or not (auto == (d.expression_change.eq("gross") & boolean(d.assessable))).all():
        raise ValueError("development frame is not the expression-only v0.6 rule")
    return pd.DataFrame(dict(set="development", group=d.collection, setting=d.aligner, id=d.dataset + " " + d.A + "->" + d.B,
                             before=sign * d.truth_before, after_expression=sign * np.where(auto, d.reference_after_automatic, d.truth_before),
                             margin=np.where(hi, 0.02, 50.0), gross=sign * d.fail_thr, expression_gross=auto,
                             reflected_input=boolean(d.reflected_input), chirality=d.chirality,
                             after_prior=np.nan, moved_prior=False, prior_applied=False))


def later():
    p = pd.read_csv(R / "55_similarity_baseline_new_data_v0.6/placements.csv")
    land = p[p.collection.eq("landmarks")].merge(
        pd.read_csv(R / "50_external_landmarks_all_pairs_v0.6/summary.csv").rename(columns={"dataset": "group"})[
            ["group", "pair", "case", "reflected_input", "chirality", "expression_change", "assessable", "mounting_prior_applied"]],
        on=["group", "pair", "case"], validate="one_to_one")
    land = land.assign(setting=land.case, id=land.pair.astype(str))
    e = pd.read_csv(R / "26_ablation_Slideseq-Macosko_v0.6/edges.csv").rename(columns={"aligner": "group"})
    slide = p[p.collection.ne("landmarks")].merge(
        e[["group", "i", "j", "reflected_input", "reflected_raw_against_reference", "chirality", "expression_change", "assessable",
           "mounting_prior_applied"]], on=["group", "i", "j"], validate="one_to_one")
    slide = slide.assign(setting=slide.group, id=slide.i.astype(int).astype(str) + "-" + slide.j.astype(int).astype(str), group="Slide-seq brain")
    both = pd.concat([land, slide], ignore_index=True)
    if len(both) != len(p):
        raise ValueError("later placements did not all find their audit row")
    gross = both.expression_change.eq("gross") & boolean(both.assessable)
    if not (gross == boolean(both.moved_expression)).all():
        raise ValueError("stored expression moves are not 'expression_change == gross'")
    same = (boolean(slide.reflected_input) == boolean(slide.reflected_raw_against_reference)).mean()
    print(f"Slide-seq: reflected_input (seen by the tool) equals the reflection against the reference in {same:.1%} of {len(slide)} placements")
    return pd.DataFrame(dict(set="later", group=both.group, setting=both.setting, id=both.id, before=both.before,
                             after_expression=both.alignqc_expression, margin=both.margin, gross=500.0, expression_gross=gross,
                             reflected_input=boolean(both.reflected_input), chirality=both.chirality, after_prior=both.alignqc_mounting,
                             moved_prior=boolean(both.moved_mounting), prior_applied=boolean(both.mounting_prior_applied)))


def barseq():
    b = pd.read_csv(R / "60_barseq_locked_test_v0.6/placements.csv")
    gross = b.expression_change.eq("gross") & boolean(b.assessable)
    return pd.DataFrame(dict(set="BARseq", group=np.where(b.k.eq(1), "BARseq consecutive", "BARseq two apart"), setting=b.fit,
                             id=b.brain.astype(str) + " " + b.i.astype(str) + "-" + b.j.astype(str), before=b.before,
                             after_expression=np.where(gross, b.candidate, b.before), margin=50.0, gross=500.0, expression_gross=gross,
                             reflected_input=boolean(b.reflected_input), chirality=b.chirality, after_prior=b.mounting_after,
                             moved_prior=boolean(b.mounting_automatic), prior_applied=boolean(b.mounting_prior_applied)))


def heldout():
    e = pd.concat([pd.read_csv(R / "26_ablation_Zhuang-ABCA-2_v0.6/edges.csv"),
                   pd.read_csv(R / "26_ablation_Zhuang-ABCA-4_v0.6_decisions/edges.csv")], ignore_index=True)
    if not e.reference_kind.eq("registered_Allen_CCF_coordinates").all() or e.duplicated(["dataset", "aligner", "i", "j"]).any():
        raise ValueError("expected distinct edges of the two held-out atlas-registered animals")
    gross = e.expression_change.eq("gross")  # the expression policy of step 33
    return pd.DataFrame(dict(set="held-out animals", group=e.dataset, setting=e.aligner, id=e.i.astype(str) + "-" + e.j.astype(str),
                             before=e.deviation_raw_um, after_expression=np.where(gross, e.deviation_expression_um, e.deviation_raw_um),
                             margin=50.0, gross=500.0, expression_gross=gross, reflected_input=boolean(e.reflected_input),
                             chirality=e.chirality, after_prior=e.deviation_combined_um, moved_prior=boolean(e.automatic_correction),
                             prior_applied=boolean(e.mounting_prior_applied)))


def outcome(F, moved, after):
    err = np.where(moved, after, F.before)
    return dict(n=len(F), moved=int(moved.sum()), improved=int((moved & (err < F.before - F.margin)).sum()),
                worsened=int((moved & (err > F.before + F.margin)).sum()),
                repaired=int(((F.before > F.gross) & (err <= F.gross)).sum()), harmed=int(((F.before <= F.gross) & (err > F.gross)).sum()),
                gross_before=int((F.before > F.gross).sum()), gross_after=int((err > F.gross).sum()))


def tabulate(F, out):
    F = F[COLUMNS].copy()
    F["in_state"] = F.reflected_input & F.chirality.eq("unverifiable")
    F["withheld"] = F.expression_gross & F.in_state
    rows = []
    for (st, group), g in list(F.groupby(["set", "group"], sort=False)) + [((s, "all"), g) for s, g in F.groupby("set", sort=False)]:
        rows.append(dict(set=st, group=group, policy="v0.6 expression only", in_state=int(g.in_state.sum()), **outcome(g, g.expression_gross, g.after_expression)))
        rows.append(dict(set=st, group=group, policy="v0.7 hold, expression only", in_state=int(g.in_state.sum()),
                         **outcome(g, g.expression_gross & ~g.in_state, g.after_expression)))
        rows.append(dict(set=st, group=group, policy="  moves withheld by the hold rule", in_state=int(g.in_state.sum()), **outcome(g, g.withheld, g.after_expression)))
        if g.after_prior.notna().all():
            rows.append(dict(set=st, group=group, policy="v0.6 with mounting assumption", in_state=int(g.in_state.sum()), **outcome(g, g.moved_prior, g.after_prior)))
            kept = g.moved_prior & ~(g.withheld & ~g.prior_applied)
            rows.append(dict(set=st, group=group, policy="v0.7 hold with mounting assumption", in_state=int(g.in_state.sum()), **outcome(g, kept, g.after_prior)))
    counts = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out / "counts.csv", index=False)
    w = F[F.withheld].assign(delta=lambda t: t.after_expression - t.before)
    w["effect"] = np.where(w.delta < -w.margin, "improved", np.where(w.delta > w.margin, "worsened", "within margin"))
    w.drop(columns=["after_prior", "moved_prior", "prior_applied", "withheld"]).to_csv(out / "withheld_moves.csv", index=False)
    by = F[F.withheld].groupby(["set", "group", "setting"], sort=False).size().rename("withheld_moves").reset_index()
    by.to_csv(out / "withheld_by_setting.csv", index=False)
    text = counts.to_string(index=False)
    (out / "summary.txt").write_text(text + "\n\nwithheld moves by setting\n" + by.to_string(index=False) + "\n", encoding="utf-8")
    print(text)
    print("\nwithheld moves by setting\n" + by.to_string(index=False))
    return counts, w


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["seen", "heldout"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite: {out}")
    if args.mode == "seen":
        tabulate(pd.concat([development(), later(), barseq()], ignore_index=True), out)
        print("\nRetrospective: the rule was derived after these data had been inspected.")
        return
    counts, w = tabulate(heldout(), out)
    n, improved, worsened = len(w), int(w.effect.eq("improved").sum()), int(w.effect.eq("worsened").sum())
    harmed = int(((w.before <= w.gross) & (w.after_expression > w.gross)).sum())
    if n < 10:
        reading = "uninformative (fewer than 10 withheld moves)"
    elif harmed == 0 and improved >= 5 * max(worsened, 1):
        reading = "contradicted (the withheld moves meet the standard for automatic moves)"
    else:
        reading = "supported (the withheld moves do not meet the standard for automatic moves)"
    line = (f"\nReading fixed in docs/PLAN_hold_rule_locked_test.md: withheld moves {n}, improved {improved}, worsened {worsened}, "
            f"harmed {harmed} -> {reading}")
    print(line)
    with (out / "summary.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
