# Analysis plan fixed before the BARseq test

Written and committed on 2026-11-11, before any alignment, audit or outcome was computed on these data.
At this point only the file structure has been inspected (field names, array shapes, number of sections and cells
per section). Any later deviation from this plan will be listed at the end of this file with its reason.

## Why

On the 1,026 placements added after development (one Slide-seq animal and two landmark collections), AlignQC made no
acceptable placement grossly wrong and worsened fewer placements than similarity-driven correction, but section-level
bootstrap intervals for the differences included zero (step 58). A rule for applying 'fine' changes was derived on
development data only after the later data had been inspected (exploration e02), so the later data cannot test it.
A data set that has played no part so far is needed for both questions.

## Data

BARseq in situ sequencing of mouse cortex, Chen et al., Nature 2024 (Mendeley Data 10.17632/8bhhk7c5n9.1 and
10.17632/5xfzcb4kn8.1, CC BY 4.0), downloaded with `analysis/tools/download_barseq_cortex.py`.

- Pilot brain: one hemisphere, 40 hemi-coronal sections.
- Seven brains of the enucleation experiment present in `Data.zip` (D076_1L, D077_1L, D077_2L, D078_1L, D078_2L,
  D079_3L, D079_4L), 28 to 31 sections each after the authors' own exclusions.
- 114 genes (pilot: the genes it shares with these; the panel is used as released, with no gene selection).
- Another laboratory, another chemistry and other animals than any data used so far. No AlignQC setting, threshold
  or rule will be chosen on these data.

Reference: the authors' registration of every cell to the Allen CCF. As for the other atlas-registered series it is
a registered reference, not manual ground truth.

## Preparation (as for the Slide-seq brain, step 51)

- Native cell positions (`pos`) are converted to micrometres with one isotropic factor per section from a similarity
  fit to the in-plane CCF coordinates; rotation, translation and handedness are not taken from the reference and
  every section is re-posed at random before alignment (`common3d.load`).
- Cells are summed in 100-um bins of the native grid; bins with fewer than three cells are dropped.
- Sections with fewer than 1,400 bins are not used (the value used for the Slide-seq brain); the number excluded is
  reported.
- Pairs: consecutive retained sections of the same brain (primary). Pairs two sections apart are a secondary set.
- Input placements: FGW fits restricted to proper rotations and FGW fits permitting reflection, as in step 51.

## Policies compared (all fixed beforehand)

1. AlignQC v0.6, expression only (frozen rule).
2. AlignQC v0.6 with the same-side mounting assumption.
3. Similarity-driven correction, as many moves as policy 1 in the same brain and fit (largest gains).
4. Similarity-driven correction, gain above the threshold frozen in development (0.144; step 55).
5. Similarity-driven correction, any positive gain.
6. Candidate rule 'v0.7-fine': policy 1, and in addition a 'fine' candidate is applied when the audit is assessable
   and its improvement statistic is at least 0.069 (the development-derived threshold of exploration e02).

## Outcomes (as in steps 51 and 55)

Reference deviation of the moving section; gross error: more than 500 um; improved or worsened: change beyond 50 um;
harmed: an acceptable placement made grossly wrong; repaired: a gross error no longer gross.

Primary comparisons, policy 1 against policies 3 and 4:
- harmed placements; worsened placements; repaired gross errors; gross errors left.

Secondary: policy 6 against policy 1 (added moves: improved, worsened, harmed, repaired); policy 2; handedness calls
(wrong calls among resolved ones); gross-error thresholds of 300, 750 and 1,000 um.

## Uncertainty

Animals are the unit. The eight brains are resampled with replacement (all sections and placements of a drawn brain
together), 5,000 draws, percentile 95% intervals for each count per 1,000 placements and for the differences between
policies. A section-level pigeonhole bootstrap within brains is reported alongside (as in step 58).

## Reading of the result (fixed beforehand)

- The safety claim is supported if policy 1 harms and worsens fewer placements than policies 3 and 4 and the
  animal-level interval of the difference in worsened or harmed placements excludes zero; it is not supported if the
  intervals include zero; it is contradicted if policy 1 harms or worsens more.
- 'v0.7-fine' is adopted for a later version only if its added moves harm no placement and improve at least five
  times as many placements as they worsen; otherwise it is reported and dropped.
- The data are analysed once. Results are reported whatever they are, including with the frozen results of the
  manuscript left unchanged.

## Deviations

None. The test was run once (results committed in 4a8844c) and read by the criteria above.

## Checks made after the result (2026-11-12; verification only, nothing changed)

`analysis/tools/check_step60.py`, output in `results/60_barseq_locked_test_v0.6/check_step60.txt`. These were not in
the plan and do not alter its reading.

- The main counts were recomputed with separate code and agree.
- Every move of the expression-only rule on consecutive sections was also made by the similarity threshold; the 24
  additional similarity moves were all placements whose candidate AlignQC had classed as a fine change.
- The reference is a non-rigid atlas registration: the best possible rigid placement of a section already lies a
  median of 291 um (maximum 485 um) from its registered positions, so the 500-um line is less than twice this floor.
- By size of the error before, consecutive sections: above 1,000 um, both approaches repaired 13 of 13; 750 to
  1,000 um, 2 of 8 each; 500 to 750 um, AlignQC 2 of 32 and the similarity threshold 10 of 32. Two apart: above
  1,000 um, AlignQC 20 of 22 and the similarity threshold 17 of 22; 500 to 750 um, 0 and 6 of 46.
