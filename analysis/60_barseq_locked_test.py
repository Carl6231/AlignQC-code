"""Step 60: the locked test on the BARseq cortex brains (plan: docs/PLAN_barseq_locked_test.md, fixed beforehand).

Eight brains prepared by step 59. For every pair of retained sections one or two apart, the moving section is placed
by an FGW fit restricted to proper rotations and by an FGW fit permitting reflection (the aligner calls of step 28).
Each placement is audited once with AlignQC v0.6 (expression only, and with the mounting assumption) and searched once
by the similarity comparator of step 34b. Nothing is tuned here: thresholds are those frozen earlier.

Policies
  1 AlignQC, expression only        apply the candidate when the expression change is 'gross'
  2 AlignQC, mounting assumption    apply the automatic correction of audit(..., mounting_prior=True)
  3 Similarity, same number of moves  largest gains, as many as policy 1 moved in the same brain, fit and pair set
  4 Similarity, development threshold gain above the threshold frozen in development (results/34_baselines)
  5 Similarity, any gain
  6 v0.7-fine (candidate)           policy 1, plus 'fine' candidates with improvement >= 0.069 (exploration e02)
Reference deviation: median distance of the placed bins from their registered positions, after the best rigid map
of the reference section's native frame to its registered frame (reflection allowed, since a section may have been
imaged from the other side). Gross error > 500 um; improved / worsened beyond 50 um.

    python analysis/60_barseq_locked_test.py --data-root D:/lizhenhan/AlignQC --output results/60_barseq_locked_test_v0.6
    (--summarize-only recomputes the tables from placements.csv)
"""
import argparse
import importlib.util
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest import __version__, audit, place_pose, shared_embedding

BRAINS = ("pilot", "D076_1L", "D077_1L", "D077_2L", "D078_1L", "D078_2L", "D079_3L", "D079_4L")
FITS, MIN_BINS, FINE_THRESHOLD, MARGIN = ("fgw_correct", "fgw_o2"), 1400, 0.069, 50.
POLICIES = ("AlignQC, expression only", "AlignQC, mounting assumption", "Similarity, same number of moves",
            "Similarity, development threshold", "Similarity, any gain", "v0.7-fine (candidate)")
CONTRASTS = ((POLICIES[0], POLICIES[2]), (POLICIES[0], POLICIES[3]), (POLICIES[5], POLICIES[0]))
MEASURES = ("moved", "improved", "worsened", "repaired", "harmed", "gross_after")


def job(task):
    root, brain, i, j = task
    spec = importlib.util.spec_from_file_location("s34b", ROOT / "analysis" / "34b_naive_correction.py")
    s34b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s34b)
    c3.ROOT = root
    c3.ALIGNERS["fgw_o2"] = partial(c3.run_fgw, allow_reflection=True)
    dataset = f"BARseq-{brain}"
    sec = c3.sections(dataset, min_bins=MIN_BINS)
    A, B = c3.load(dataset, sec, i), c3.load(dataset, sec, j)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    za, zb = shared_embedding(A, B, na, nb)
    GA = c3.fit_rigid(na, A.obsm["spatial_ref"], True)
    deviation = lambda x: float(np.median(np.linalg.norm(c3.apply(GA, x) - B.obsm["spatial_ref"], axis=1)))
    truly_flipped = bool(sec.native_to_reference_handedness[i] != sec.native_to_reference_handedness[j])
    rows = []
    for fit in FITS:
        start = time.monotonic()
        R, t = c3.align_rigid(fit, A, B)
        xb = c3.apply((R, t), nb)
        e = audit(za, zb, na, xb, nb, native_a=na, mounting_prior=False, n_boot=1000)
        m = audit(za, zb, na, xb, nb, native_a=na, mounting_prior=True, n_boot=1000)
        current, best, pose = s34b.naive(za, zb, na, xb)
        before = deviation(xb)
        rows.append(dict(brain=brain, i=i, j=j, k=j - i, fit=fit, section_a=sec.section[i], section_b=sec.section[j],
                         n_bins_a=A.n_obs, n_bins_b=B.n_obs, fit_reflected=bool(np.linalg.det(R) < 0),
                         placement_mirrored=bool((np.linalg.det(R) < 0) != truly_flipped), before=before,
                         expression_change=e["change"], assessable=bool(e["assessable"]), verdict=e["verdict"], improvement=float(e["improvement"]),
                         chirality=e["chirality"], reflected_input=e["reflected_input"], candidate=deviation(place_pose(xb, e["best_pose"])),
                         mounting_prior_applied=bool(m["mounting_prior_applied"]), mounting_automatic=bool(m["automatic_correction"]),
                         mounting_after=deviation(m["best_pose_xb"]) if m["automatic_correction"] else before,
                         naive_current=float(current), naive_best=float(best), naive_mirror=bool(pose[0]), naive_after=deviation(place_pose(xb, pose)),
                         runtime_s=time.monotonic() - start))
    return rows


def decisions(P, threshold):
    """after-position and moved flag of every policy; similarity top-k is taken within brain, fit and pair set."""
    P = P.copy()
    P["gain"] = P.naive_best - P.naive_current
    expr = P.expression_change.eq("gross")
    fine = expr | (P.assessable & P.expression_change.eq("fine") & (P.improvement >= FINE_THRESHOLD))
    matched = np.zeros(len(P), bool)
    for _, g in P.groupby(["brain", "fit", "k"]):
        order = g.index[np.argsort(-g.gain.to_numpy(), kind="stable")[:int(expr[g.index].sum())]]
        matched[P.index.get_indexer(order)] = True
    matched &= (P.gain > 1e-9).to_numpy()
    moved = {POLICIES[0]: expr.to_numpy(), POLICIES[1]: P.mounting_automatic.to_numpy(bool), POLICIES[2]: matched,
             POLICIES[3]: (P.gain > threshold).to_numpy(), POLICIES[4]: (P.gain > 1e-9).to_numpy(), POLICIES[5]: fine.to_numpy()}
    source = {POLICIES[0]: P.candidate, POLICIES[1]: P.mounting_after, POLICIES[2]: P.naive_after, POLICIES[3]: P.naive_after,
              POLICIES[4]: P.naive_after, POLICIES[5]: P.candidate}
    return {p: (np.where(moved[p], source[p].to_numpy(float), P.before.to_numpy(float)), moved[p]) for p in POLICIES}


def indicators(before, after, moved, gross):
    g0, g1 = before > gross, after > gross
    return dict(moved=moved, improved=moved & (after < before - MARGIN), worsened=moved & (after > before + MARGIN),
                repaired=g0 & ~g1, harmed=~g0 & g1, gross_after=g1, gross_before=g0)


def intervals(I, weights, n, label):
    rows = []
    stat = {(p, m): weights @ I[p][m].astype(float) for p in POLICIES for m in MEASURES}      # draws x 1, per 1,000 placements
    for p in POLICIES:
        for m in MEASURES:
            lo, hi = np.percentile(stat[p, m], [2.5, 97.5])
            rows.append(dict(bootstrap=label, quantity=p, measure=m, observed_per_1000=1000 * I[p][m].sum() / n, lo=lo, hi=hi))
    for p, q in CONTRASTS:
        for m in MEASURES:
            d = stat[p, m] - stat[q, m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(dict(bootstrap=label, quantity=f"{p} minus {q}", measure=m, observed_per_1000=1000 * (I[p][m].sum() - I[q][m].sum()) / n,
                             lo=lo, hi=hi, share_of_draws_below_zero=float((d < 0).mean()), share_of_draws_above_zero=float((d > 0).mean())))
    return rows


def summarize(out, draws, seed):
    P = pd.read_csv(out / "placements.csv")
    threshold = float(pd.read_csv(ROOT / "results/34_baselines/naive/naive.csv", usecols=["naive_tuned_threshold"]).naive_tuned_threshold.iloc[0])
    counts, boots, lines = [], [], [f"Step 60, locked BARseq test (AlignQC {__version__}); similarity threshold {threshold:.4f}; fine threshold {FINE_THRESHOLD}", ""]
    for k, name in ((1, "primary: consecutive sections"), (2, "secondary: two sections apart")):
        S = P[P.k.eq(k)].reset_index(drop=True)
        D = decisions(S, threshold)
        before = S.before.to_numpy(float)
        for gross in (300., 500., 750., 1000.):
            for p in POLICIES:
                I = indicators(before, *D[p], gross)
                counts.append(dict(pair_set=name, gross_threshold_um=gross, policy=p, n=len(S), **{m: int(v.sum()) for m, v in I.items()}))
            for brain, idx in S.groupby("brain").groups.items():
                if gross == 500.:
                    for p in POLICIES:
                        I = indicators(before[idx], D[p][0][idx], D[p][1][idx], gross)
                        counts.append(dict(pair_set=name, gross_threshold_um=gross, policy=p, brain=brain, n=len(idx), **{m: int(v.sum()) for m, v in I.items()}))
        I = {p: indicators(before, *D[p], 500.) for p in POLICIES}
        rng = np.random.default_rng(seed)
        brains = S.brain.unique()
        code = pd.Series(np.arange(len(brains)), index=brains)[S.brain].to_numpy()
        W = np.stack([np.bincount(rng.integers(0, len(brains), len(brains)), minlength=len(brains))[code] for _ in range(draws)]).astype(float)
        W *= 1000 / W.sum(1, keepdims=True)
        boots += [dict(pair_set=name, **r) for r in intervals(I, W, len(S), "animals")]
        a, b = S.brain + ":" + S.section_a, S.brain + ":" + S.section_b
        sections = pd.DataFrame(dict(section=np.r_[a, b], brain=np.r_[S.brain, S.brain])).drop_duplicates().reset_index(drop=True)
        sc = pd.Series(sections.index, index=sections.section)
        ia, ib, blocks = sc[a].to_numpy(), sc[b].to_numpy(), [g.index.to_numpy() for _, g in sections.groupby("brain")]
        W = np.empty((draws, len(S)))
        for d in range(draws):
            c = np.zeros(len(sections))
            for block in blocks:
                c[block] = np.bincount(rng.integers(0, len(block), len(block)), minlength=len(block))
            W[d] = c[ia] * c[ib]
        W *= 1000 / W.sum(1, keepdims=True)
        boots += [dict(pair_set=name, **r) for r in intervals(I, W, len(S), "sections within brains")]
        resolved = S[S.chirality.isin(["as aligned", "mirrored fits better"])]
        wrong = int((resolved.chirality.eq("mirrored fits better") != resolved.placement_mirrored).sum())
        lines += [f"== {name}: {len(S)} placements of {S.groupby(['brain', 'i', 'j']).ngroups} pairs in {len(brains)} brains; "
                  f"{int((before > 500).sum())} gross before; mirrored placements {int(S.placement_mirrored.sum())}; "
                  f"handedness calls {len(resolved)} resolved, {wrong} wrong, {int(S.chirality.eq('unverifiable').sum())} unverifiable",
                  S.groupby("fit").before.describe().round(1).to_string(), ""]
    C, B = pd.DataFrame(counts), pd.DataFrame(boots)
    C.to_csv(out / "counts.csv", index=False)
    B.to_csv(out / "bootstrap.csv", index=False)
    overall = C[C.brain.isna()] if "brain" in C else C
    lines += ["Counts (all brains):", overall.drop(columns=["brain"], errors="ignore").to_string(index=False), "",
              f"Bootstrap at 500 um, per 1,000 placements, {draws} draws, seed {seed} (contrasts only):",
              B[B.quantity.str.contains(" minus ")].round(2).to_string(index=False)]
    text = "\n".join(lines)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args(argv)
    root, out = args.data_root.resolve(), args.output.resolve()
    if not args.summarize_only:
        if out.exists() and any(out.iterdir()):
            parser.error(f"refusing to overwrite: {out}")
        out.mkdir(parents=True)
        c3.ROOT = root
        tasks, catalog = [], []
        for brain in BRAINS:
            full = pd.read_csv(root / "results" / f"15_BARseq-{brain}" / "sections.csv")
            sec = c3.sections(f"BARseq-{brain}", min_bins=MIN_BINS)
            catalog.append(dict(brain=brain, sections=len(full), retained=len(sec), below_minimum=int((full.n_bins < MIN_BINS).sum())))
            tasks += [(root, brain, i, j) for i in range(len(sec) - 1) for j in range(i + 1, min(i + 3, len(sec)))]
        pd.DataFrame(catalog).to_csv(out / "sections_used.csv", index=False)
        print(pd.DataFrame(catalog).to_string(index=False), f"\n{len(tasks)} pairs", flush=True)
        rows = []
        with Pool(args.workers) as pool:
            for n, part in enumerate(pool.imap_unordered(job, tasks)):
                rows.extend(part)
                if (n + 1) % 20 == 0 or n + 1 == len(tasks):
                    pd.DataFrame(rows).to_csv(out / "placements_partial.csv", index=False)
                    print(f"{n+1}/{len(tasks)} pairs", flush=True)
        P = pd.DataFrame(rows).sort_values(["brain", "i", "j", "fit"]).reset_index(drop=True)
        P["version"] = __version__
        P.to_csv(out / "placements.csv", index=False)
        (out / "placements_partial.csv").unlink(missing_ok=True)
    summarize(out, args.draws, args.seed)
    print("STEP 60 DONE", flush=True)


if __name__ == "__main__":
    main()
