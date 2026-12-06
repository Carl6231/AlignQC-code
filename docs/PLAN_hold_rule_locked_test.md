# Analysis plan fixed before the hold rule is read on held-out data

Written and committed on 2026-12-05 (machine clock, UTC−7; 2026-12-06 in Beijing), before the stored audit tables of
the two held-out Zhuang animals were tabulated by the state this rule concerns. Any later deviation from this plan
will be listed at the end of this file with its reason.

## What had already been seen (disclosure)

The rule was derived from data that had been inspected, so none of these can test it:

- Development (1,317 outputs), the later placements (1,026: Slide-seq brain 594, olfactory bulb 396, heart 36) and
  the BARseq test (916). The retrospective tabulation is in `results/63_hold_rule/seen` and is labelled as such.
- Of the two held-out Zhuang animals only this was known when the plan was written: the file structure of
  `results/26_ablation_Zhuang-ABCA-2_v0.6/edges.csv` (312 rows) and
  `results/26_ablation_Zhuang-ABCA-4_v0.6_decisions/edges.csv` (6 rows), their aligner names and reference kind; and
  four aggregate statements in the project notes: the expression policy accepted 13 of 156 moves in the proper fits of
  ABCA-2; one retained harmful case (ABCA-2 sections .010 → .013, a proper fit, 815 → 2,066 µm); no ABCA-2 output has
  a self-symmetry of 0.9 or more; and the frozen risk-control rule gave 17 improvements and one worsening in 18
  accepted moves. None of these is broken down by the state below. The known harmful case comes from a fit that
  cannot reflect, so it is expected to lie outside the state; the rule is not expected to remove it.
- `results/26_ablation_mHypothalamus_135genes_800_v0.6` is not used: its reference is per-section centred
  coordinates, not a registered reference. This was decided from the reference kind alone.

## Why

On the later placements all 18 moves of the frozen expression-only rule that made a placement worse were made in one
state that the tool can recognise by itself: the submitted placement is reflected relative to the native slides and
the handedness verdict is 'unverifiable'. In that state the rule moved 56 placements: 15 improved, 18 worsened, none
repaired. Everywhere else it moved 319 placements, all improved. Development shows the same direction with few cases
(6 moves in the state: none improved, 2 worsened). A rule read off the data it is scored on proves nothing, and the
BARseq test contains no placement in this state, so it could not speak either way.

## Rule (v0.7 candidate, `hold_unverifiable_reflection=True`)

An expression-supported gross candidate is reported as `gross_held` and not applied when `reflected_input` is true
and `chirality` is `unverifiable`. Nothing else changes: the rule removes moves from v0.6 and adds none; the
same-side mounting assumption, when the user supplies it, still removes the reflection. Both conditions are computed
without a reference, so the effect of the rule can be read from stored v0.6 audit tables without rerunning an audit.

## Stage 1: stored held-out animals (run once, after this plan is committed)

Data: Zhuang-ABCA-2 (312 placements, proper fits and fits permitting reflection) and Zhuang-ABCA-4 (6 placements),
audited with the frozen v0.6 in step 26 and summarised without this state in step 33. No audit is rerun.

Policies:

1. v0.6 expression only: move when `expression_change == 'gross'` (the expression policy of step 33).
2. v0.7 hold: policy 1 without the moves made in the state.
3. v0.6 with the mounting assumption (the stored combined policy), for context.
4. v0.7 hold with the mounting assumption: policy 3, except that a move in the state for which the assumption did
   not fire stays unapplied.

Outcomes, as in step 33: registered-reference deviation of the moving section; improved or worsened: change beyond
50 µm; gross: above 500 µm; repaired: gross before, not gross after; harmed: not gross before, gross after.

Primary quantity: the moves withheld by the rule (policy 1 minus policy 2) — how many, and how many of them improved,
worsened, repaired or harmed a placement. Reported per animal and per fit.

Command: `python analysis/63_hold_rule_tabulation.py heldout --output results/63_hold_rule/heldout`.

## Reading of the result (fixed beforehand)

The project's standard for an automatic class of moves, set in the BARseq plan, is: harm no placement and improve at
least five times as many placements as it worsens. The hold rule is judged by whether the moves it withholds meet it.

- Uninformative: fewer than 10 withheld moves in the two animals together. The rule then stays an option whose only
  evidence is retrospective, and Stage 2 is needed before any claim is made.
- Supported: 10 or more withheld moves that do not meet the standard (at least one harmed placement, or fewer than
  five improved per worsened; with no worsened move, fewer than five improved).
- Contradicted: 10 or more withheld moves that meet the standard. The rule is then not made the default, and the
  state is only described in the manuscript as the place where the later worsened moves occurred.

In every case the frozen v0.6 results of the manuscript stay as they are; a supported rule is reported as a v0.7
candidate next to them. The data are analysed once and reported whatever they show.

## Uncertainty

Two animals, one of them with six placements; the placements of an animal share sections and are not independent.
Counts are reported per animal with no pooled interval and no population claim.

## Stage 2: data that have played no part (not started when Stage 1 was run; the plan is at the end of this file)

Stage 1 can only speak if the state occurs in these animals. A data set from another laboratory in which reflected
placements of left–right symmetric tissue occur is needed for a full test; BARseq hemisections do not produce the
state. Choosing and downloading such data is a separate decision and nothing has been downloaded. The same policies,
outcomes and reading will apply, with animals as the unit of resampling when there are enough of them.

## Deviations

None. Stage 1 was run once, after this plan had been committed and pushed (85e8695).

## Result of Stage 1 (2026-12-05; `results/63_hold_rule/heldout`)

- Zhuang-ABCA-2: 16 of 312 placements are in the state; the frozen rule moved 6 of them, all from fits permitting
  reflection: 3 improved but stayed above 500 um, 2 changed by less than 50 um, 1 worsened (906 -> 1,545 um); none
  repaired, none harmed. That worsened move is the only worsened move of the expression policy in this animal.
  Without the six moves: 31 moves, 31 improved, none worsened; repaired gross errors unchanged (29 of 80).
- Zhuang-ABCA-4: no placement in the state.
- With the mounting assumption the rule changes nothing (47 moves, 46 improved, 1 worsened in both versions).
- Reading by the criteria above: **uninformative** (6 withheld moves, fewer than 10). The direction agrees with the
  seen data (no repair lost, one worsened move removed), but this is not a test.

Consequence: `hold_unverifiable_reflection` is an option that is off by default; the default decision of the package
is the frozen v0.6 decision. No claim that the rule is validated is made. Stage 2 remains open.

Note on the disclosure: the harmful case known beforehand (sections .010 -> .013, 815 -> 2,066 um) is not a move of
the expression policy tabulated here; it belongs to the risk-control analysis of step 40.

# Stage 2: plan fixed before the expression data are read

Written on 2026-12-05 (machine clock, UTC−7), after the data set had been chosen and its four files downloaded, and
before the expression matrix was opened, before any aligner or audit was run on these sections and before any
handedness in these data was looked at. This section is committed and pushed before the analysis script is written.
Deviations will be listed at the end of this section with their reason.

## Data

GEO GSE184369 (Kathe et al., Nature 2022; public since 2022-06-20): mouse lumbar spinal cord, 10x Visium, transverse
sections. Files used: `GSE184369_meta.txt.gz`, `GSE184369_barcodes.txt.gz`, `GSE184369_features.txt.gz`,
`GSE184369_courtine_lumbar-EES-rehab-spatial_UMI.mtx.gz` (143,374,728 bytes). The transverse spinal cord is
left–right symmetric, which is the kind of tissue in which the state arose in the seen data. The data come from a
laboratory, a tissue and a platform-by-tissue combination that have played no part in this project.

## What had been seen when this was written (disclosure)

- The GEO series page (file names and sizes, sample names) and the methods text of the paper: the authors registered
  the histological image of every section to a common template and released the spots in that common frame.
- `meta`: the ten column names (`id, label, replicate, lowres, medres, highres, barcode, coord_y, coord_x, spot`) and
  two example rows; 9,755 spots; 61 values of `id` (the sections), 16 of `spot` (capture areas, 3–4 sections each,
  never two sections of one mouse), 12 of `replicate` (mice), 4 of `label` (experimental groups, 3 mice each); 103–200
  spots per section (median 161); sections per mouse 4, 4, 4, 4, 4, 5, 6, 6, 6, 6, 6, 6, hence 130 pairs of sections
  within a mouse; `coord_x` 27–482 and `coord_y` 25–336, integers; the names of the region labels (Rexed laminae and
  white matter, none of them side-specific); two ids contain a non-breaking space.
- Slide positions: all 9,755 barcodes occur in the barcode table of a Visium slide already on this machine
  (`tissue_positions_list.csv` of DLPFC section 151507; the table is the same for every Visium v1 slide). With
  x = 50 µm × array column and y = 50√3 µm × array row, every section is a compact group of spots 100 µm apart, at
  least 173 µm from the next section on its capture area.
- Relation of the two coordinate sets, per section, from coordinates only: a least-squares affine map from the
  released coordinates to the slide positions leaves a median residual of 30 µm (sections: 14–48 µm; 95th percentile
  of spots at most 89 µm); a similarity leaves 40 µm (19–72 µm), with 3.6–4.7 µm per coordinate unit and an
  anisotropy of 1.02–1.34. So the released coordinates are a per-section affine map plus a mild warp of the slide
  positions, each section scaled to the template. **The determinant of these fits (whether the provider's
  registration mirrors a section relative to its slide) was not printed or inspected.**
- `barcodes`: 9,755 lines and the first line; `features`: 22,127 lines and the first two gene names.
- The expression matrix: downloaded and its gzip integrity tested; not opened.
- For planning only, the frequency of the state in the seen olfactory-bulb pairs (30 of 66 reflection-permitting
  fits, 65 of 66 planted mirrors); nothing about how often it occurs here is known.

## Design (the design of steps 49 and 50, with the registered coordinates in the place of the landmarks)

- Sections: all 61. Slide positions in µm from the array positions as above; these are the native coordinates.
- Pairs: the 130 unordered pairs of sections of the same mouse. The section whose id sorts first is the reference
  (A), the other one moves (B), as in step 50.
- Reference points of a pair: `pb` = the slide positions of all spots of B; `pa` = the positions that the provider's
  registration assigns to them on the slide of A, obtained by sending B's released coordinates through the
  least-squares affine map from A's released coordinates to A's slide positions. They take the place of the
  landmarks: they build the planted inputs and score the outputs, and AlignQC never sees them.
- Genes (rule of step 49): shared genes detected in at least 5% of the spots of both sections, the 2,000 with the
  largest variance of log-normalised expression over both sections (all of them when fewer than 2,000 qualify).
- Six input placements of B per pair, as in steps 49 and 50: `fgw_so2` and `fgw_o2` (PASTE objective solved with
  POT's FGW solver, proper and reflection-permitting rigid fit), and `landmark_rigid_identity`, `_rotation180`,
  `_mirror`, `_translation800` (the proper rigid fit of `pb` to `pa`, then the perturbation). 780 placements.
- Audit: `shared_embedding` and `audit(za, zb, na, xb, nb, native_a=na)` with the default arguments, i.e. the frozen
  v0.6 decision. Every decision and every placement is saved before any reference error is computed.
- Policies 1–4 and the definition of the state as in Stage 1: policy 1 moves when `expression_change == 'gross'`;
  the state is `reflected_input` true and `chirality == 'unverifiable'`; policy 2 is policy 1 without the moves
  made in the state; policies 3 and 4 add the mounting assumption, for context.
- Outcome: median distance between the placed spots of B and `pa`, before and after a move. Improved or worsened:
  change beyond one spot pitch (100 µm), the convention of step 50 for spot-based data. Gross: above 500 µm.
  Repaired and harmed as in Stage 1.

## Primary quantity and reading

The moves withheld by the rule (policy 1 minus policy 2), pooled over the 780 placements: how many, and how many of
them improved, worsened, repaired or harmed a placement. The reading is the one fixed above for Stage 1, unchanged:
fewer than 10 withheld moves — uninformative; 10 or more that do not meet the standard for automatic moves (at least
one harmed placement, or fewer than five improved per worsened; with no worsened move, fewer than five improved) —
supported; 10 or more that meet it — contradicted.

One addition, made necessary by this tissue and fixed here: the side on which the provider's registration puts a
symmetric section may be a convention that nobody can verify. The same counts are therefore also computed with a
side-exchange-tolerant error — the smaller of the error against `pa` and the error against the mirror image of `pa`
about the midline of the template (the median `coord_x` of the spots labelled `10Sp`, the grey matter around the
central canal; the median over all spots if fewer than 30 spots carry that label). 'Supported' or 'contradicted' is
reported only if both errors give that reading; otherwise the result is reported as unresolved because it depends on
the side assignment of the reference.

## Secondary summaries (descriptive, fixed here)

- The withheld moves separately for the two aligner outputs and for the four planted inputs; if the aligner outputs
  alone contain 10 or more withheld moves, their own reading is given as well.
- Per case, per mouse and per experimental group; the reading recomputed twelve times with one mouse left out.
- Split by whether the reference relation of the pair is itself a reflection (the unrestricted rigid fit of `pb` to
  `pa` has a negative determinant), computed in the evaluation stage only.
- Counts with a margin of 50 µm instead of 100 µm.
- The rigid floor of each pair (error of the best rigid placement, reflection permitted) and how many placements
  the tool calls assessable.
- Check of the implementation: every audit is repeated with `hold_unverifiable_reflection=True`; it must report
  `gross_held` on exactly the withheld moves and be identical elsewhere. A difference is reported as a defect of
  the option; the tabulated policy 2 remains the one that is read.

## Unit, order of work and stopping conditions

- The mouse is the unit. Pairs of a mouse share sections; counts are reported per mouse, with no pooled interval
  and no population claim.
- Order: this plan is committed and pushed; the script (`analysis/68_hold_rule_stage2.py`) is then written and
  checked on synthetic files of the same format only; the real data are analysed once, with new output under
  `results/68_hold_rule_stage2/`, and reported whatever they show.
- The run stops and the fact is reported before anything else is done if the matrix does not have 22,127 × 9,755
  entries matching the gene and barcode files, or if its values are not non-negative integers (raw counts). An audit
  that raises an error is recorded as 'no move' and counted.

## Consequences (fixed beforehand)

In every case the frozen v0.6 results and the default of the package stay as they are. Supported: the rule is
reported as a v0.7 candidate with one external test; making it the default remains a separate decision.
Contradicted: the option is not recommended and the state is only described as the place where the later worsened
moves occurred. Uninformative or unresolved: the option stays off, with retrospective evidence only.

## Limitations known beforehand

- The reference is a registration to a template by another laboratory, not manual landmarks; its precision is a few
  tens of µm and every section is scaled to the template, so no rigid placement reaches zero error.
- The sections are small (1.2–2.2 mm across, 103–200 spots): 500 µm is about a third of a section, and the tool may
  call many placements not assessable.
- Planted inputs built from the reference will probably provide most placements in the state, as in the seen data.
- The mice had a spinal cord injury and different treatments; the two sections of a pair lie on different capture
  areas. One laboratory, one tissue.

## Deviations (Stage 2)

None in design, order or reading. The plan was pushed as 8aef210, the script as 6af0c77 (checked on synthetic files
only), and the real data were then analysed once: `prepare` (the first time the matrix was opened; it is stored as
genes × spots and holds raw counts, 48,083,437 non-zero entries), `decide` for the twelve mice, `evaluate`. One
implementation detail the plan does not mention: the matrix is first split into one file per section (`prepare`).
No audit raised an error; every pair had 2,000 genes (11,530–12,671 detected).

## Result of Stage 2 (2026-12-05; `results/68_hold_rule_stage2/evaluation`)

780 placements, 130 pairs, 12 mice. Rigid floor of the pairs: median 40 µm (22–97). The handedness verdict was
'unverifiable' in 694 of 780 audits. No pair has a reflected reference relation: the provider's registration keeps
the handedness of the slides in every pair. 174 placements are in the state (51 reflection-permitting fits, 123
planted mirrors); the frozen rule moved 115 of them (20 and 95).

| policy, error as given (margin 100 µm) | moved | improved | worsened | repaired | harmed | gross before → after |
|---|---|---|---|---|---|---|
| v0.6 expression only | 454 | 319 | 79 | 316 | 13 | 513 → 210 |
| v0.7 hold, expression only | 339 | 314 | 18 | 313 | 9 | 513 → 209 |
| moves withheld by the rule | 115 | 5 | 61 | 3 | 4 | |
| v0.6 with mounting assumption | 513 | 481 | 25 | 475 | 9 | 513 → 47 |
| v0.7 hold with mounting assumption | 513 | 481 | 25 | 475 | 9 | 513 → 47 |

- Reading, error as given: 115 withheld moves, 5 improved, 61 worsened, 4 harmed → **supported**. Margin 50 µm:
  5 and 69, supported. Aligner outputs alone (20 moves): none improved, 16 worsened, 4 harmed, supported. One mouse
  left out: supported twelve times.
- Reading, side-exchange-tolerant error: 115 withheld moves, 101 improved, 5 worsened, 71 repaired, 2 harmed →
  **supported, but only because two placements were harmed**; the ratio of improved to worsened is 20 to 1. Aligner
  outputs alone: 20 improved, none worsened, none harmed → contradicted. One mouse left out: supported eleven times,
  contradicted once (without M8, which holds both harmed placements).
- Result by the rule fixed above (both errors give the same reading): **supported**.
- Check of the option: `gross_held` on exactly the 115 withheld moves; identical to the default in the other 665.

What this result does and does not say. The two errors answer different questions and give opposite pictures of
the same 115 moves. Against the reference as released — which keeps the handedness of the slides — the moves of
the frozen rule in this state do not help: the placement stays mirrored in all 115, the error goes from a median of
660 to 815 µm, and of the 174 placements in the state 169 are gross before and 170 after. Up to an exchange of
left and right, the same moves bring the anatomy into register (median 542 → 98 µm). So the rule withholds moves
that produce a well-fitting but still mirrored overlay. It is supported as a rule that prevents moves which do not
bring a section closer to its registered position; it is not shown that withholding them is better for a user who
accepts a mirrored overlay of a symmetric tissue. With the mounting assumption the rule changes nothing, and that
policy removes the mirror itself (gross 513 → 47). Whether the reference's side is knowledge or convention cannot
be told from these data: a provider who never mirrors a section gives the same picture.

## Post hoc observations (after the reading; `analysis/68_stage2_posthoc.py`, `results/68_hold_rule_stage2/posthoc`)

Not planned; they decide nothing.

- Outside the state the frozen rule worsened 18 placements and harmed 9, among them 8 placements that the
  reference calls correct. All 18 are pairs whose reference section is `Slide1_3_B2_M8_TT` or `Slide1_4_B1_M3_NT`.
  The dorsal–ventral gene pattern of these two sections, computed from the released coordinates, disagrees with the
  other sections (correlation over 3,000 genes −0.81 and 0.01; median of all sections 0.83): their released
  orientation is probably wrong (about 180° for the first), so these 'worsened' moves are probably corrections that
  the reference scores as errors. This was not checked against the histological images.
- Without the 8 pairs (48 placements) that involve these two sections: v0.6 expression only 420 moves, 305
  improved, 60 worsened, 4 harmed; with the hold rule 312 moves, 305 improved, none worsened, none harmed, the same
  304 repairs; with the mounting assumption 477 moves, 470 improved, none worsened, none harmed, gross 483 → 18.
  The withheld moves: as given 0 improved, 60 worsened, 4 harmed (supported); side-exchange-tolerant 100 improved,
  none worsened, none harmed (contradicted). The agreement of the two readings in the fixed analysis therefore
  rests on two placements that involve a section whose released orientation is doubtful.
- Of 75 resolved handedness verdicts on planted inputs, 74 are right and one is wrong (a translated input).

## Consequence

As fixed beforehand: the frozen v0.6 results and the default of the package stay as they are. The rule is a v0.7
candidate with one external test, and the statement that goes with it is the one above — it prevents moves that
leave a section mirrored, at the price of a worse-fitting overlay when no mounting assumption is supplied. Making
it the default remains a separate decision.
