"""Compare candidate search on fixed partial-section perturbations, with aligned controls."""

import argparse
from contextlib import nullcontext
from functools import lru_cache
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "improvement_round"
DATA = Path(os.environ.get("ALIGNQC_DATA_ROOT", REPO)).expanduser()
BRAIN = Path(os.environ.get("ALIGNQC_BRAIN_DATA_ROOT", DATA)).expanduser()
sys.path[:0] = [str(REPO / "analysis" / "exploration"), str(REPO / "analysis")]

import alignqc
from alignqc import core
from alignqc._fft import _correlate, _raster
import common3d as c3
from compare_versions import LANDMARKS, controlled_inputs, load_helpers

OPTIONS = {
    "v06": {},
    "fft_bidirectional": dict(fft_search=True, bidirectional=True, protect_ambiguous_reflection=True),
    "fft_forward": dict(fft_search=True, protect_ambiguous_reflection=True),
    "overlap_centered_fft": dict(fft_search=True, protect_ambiguous_reflection=True),
}


def overlap_centered_starts(za, zb, xa, xb, angles, n_starts, place_pose):
    """Use correlation of expression after centering within the proposed overlap."""
    dims = min(4, za.shape[1])
    scale = np.maximum(np.std(np.vstack((za[:, :dims], zb[:, :dims])), axis=0), 1e-6)
    fa, fb = za[:, :dims] / scale, zb[:, :dims] / scale
    diameter = max(np.linalg.norm(np.ptp(xa, axis=0)), np.linalg.norm(np.ptp(xb, axis=0)))
    spacing = max(100.0, diameter / 128)
    a, mask_a, origin_a = _raster(xa, fa, spacing)
    energy_a = np.square(a).sum(axis=2)
    starts = {}
    for mirror in (False, True):
        peaks = []
        for angle in angles:
            rotated = place_pose(xb, (mirror, float(angle), 0.0, 0.0))
            b, mask_b, origin_b = _raster(rotated, fb, spacing)
            count = np.rint(_correlate(mask_a, mask_b))
            support = min(mask_a.sum(), mask_b.sum())
            denom = np.maximum(count, 1.0)
            sum_a = _correlate(a, mask_b[..., None])
            sum_b = _correlate(mask_a[..., None], b)
            cross = _correlate(a, b).sum(2) - (sum_a * sum_b).sum(2) / denom
            var_a = _correlate(energy_a, mask_b) - np.square(sum_a).sum(2) / denom
            var_b = _correlate(mask_a, np.square(b).sum(2)) - np.square(sum_b).sum(2) / denom
            valid = (count >= 0.5 * support) & (var_a > 1e-9) & (var_b > 1e-9)
            if not valid.any():
                continue
            score = np.full(count.shape, -np.inf)
            score[valid] = cross[valid] / np.sqrt(var_a[valid] * var_b[valid]) * np.sqrt(count[valid] / support)
            iy, ix = np.unravel_index(score.argmax(), score.shape)
            offset = np.array([ix, iy]) - np.array(b.shape[1::-1]) + 1
            dx, dy = origin_a - origin_b + spacing * offset
            peaks.append((float(score[iy, ix]), (mirror, float(angle), float(dx), float(dy))))
        starts[mirror] = [pose for _, pose in sorted(peaks, reverse=True)[:n_starts]]
    return starts


def benchmark_inputs(cohort, *, select_landmark_genes=True):
    if cohort == "landmark":
        helpers = load_helpers()
        table = pd.read_csv(LANDMARKS / "summary.csv")
        inputs = DATA / "data" / "external_landmarks" / "eggplant" / "original"
        settings = {"mob_st1k": ("mob", 200.0), "heart_visium": ("human-developmental-heart", 100.0)}

        @lru_cache(maxsize=4)
        def load(dataset, section):
            folder, pitch = settings[dataset]
            return helpers.load(inputs / folder / "curated" / f"{section}.h5ad", pitch)[0]

        for dataset, group in table[table.case.eq("landmark_rigid_identity")].groupby("dataset", sort=False):
            for index, row in enumerate(group.itertuples(), start=1):
                if dataset == "mob_st1k" and index % 11 != 6:
                    continue
                A, B = load(dataset, row.reference), load(dataset, row.moving)
                if select_landmark_genes:
                    A, B, _, _ = helpers.select_genes(A, B)
                xa, nb = A.obsm["spatial"], B.obsm["spatial"]
                with np.load(LANDMARKS / "placements" / f"{dataset}__{row.reference}__{row.moving}__{row.case}.npz") as z:
                    aligned = c3.apply((z["R_before"], z["t_before"]), nb)
                yield dataset, row.pair, index, A, B, xa, nb, aligned, row.spot_pitch_um
        return

    @lru_cache(maxsize=4)
    def read_brain(dataset, section):
        a = ad.read_h5ad(BRAIN / "data" / dataset / "bins100" / f"{section}.h5ad")
        keep = ~np.asarray(a.var_names.str.contains("blank", case=False))
        if "gene_symbol" in a.var:
            keep &= ~a.var["gene_symbol"].astype(str).str.contains("blank", case=False).to_numpy()
        return a[:, keep].copy()

    for dataset, cache in (("Zhuang-ABCA-2", "26_ablation_Zhuang-ABCA-2_v0.6"),
                           ("Zhuang-ABCA-4", "26_ablation_Zhuang-ABCA-4_v0.6_decisions")):
        table = pd.read_csv(REPO / "results" / cache / "sections.csv")
        names = table[table.aligner.eq("fgw_correct") & table.policy.eq("raw_uniform")].sort_values("idx").section.tolist()
        indices = np.linspace(0, len(names) - 2, min(6, len(names) - 1), dtype=int)
        for i, left in enumerate(indices, start=1):
            ra, rb = names[left:left + 2]
            A, B = read_brain(dataset, ra), read_brain(dataset, rb)
            shared = A.var_names.intersection(B.var_names, sort=False)
            A, B = A[:, shared].copy(), B[:, shared].copy()
            xa, nb = A.obsm["spatial"], B.obsm["spatial"]
            ga = c3.fit_rigid(xa, A.obsm["spatial_ref"], False)
            gb = c3.fit_rigid(nb, B.obsm["spatial_ref"], False)
            aligned = c3.apply(c3.compose(c3.inverse(ga), gb), nb)
            yield dataset, f"{ra}<-{rb}", i, A, B, xa, nb, aligned, 100.0


def controlled_cases(A, B, xa, native, aligned, index, include_two_crops):
    """Use the same planted shifts and already-aligned controls for each benchmark."""
    for case, moving, nb, target, moved in controlled_inputs(B, native, aligned, index):
        if case != "partial_shift":
            continue
        yield case, A, moving, xa, nb, target, moved
        yield "partial_aligned", A, moving, xa, nb, target, target
        if include_two_crops:
            # A second crop leaves both sections correctly placed with small mutual support.
            axis = c3.fit_rigid(nb, target, False)[0][:, 0]
            ordered = np.einsum("ni,i->n", xa, axis)
            crops = []
            for quantile in (0.25, 0.40, 0.55, 0.70):
                keep = ordered >= np.quantile(ordered, quantile)
                coverage = float(np.mean(cKDTree(xa[keep]).query(target)[0] <= 250.0))
                crops.append((abs(coverage - 0.35), coverage, keep))
            _, coverage, keep = min(crops, key=lambda crop: crop[0])
            if 0.10 <= coverage < 0.50:
                yield "two_crops_aligned", A[keep].copy(), moving, xa[keep], nb, target, target


def run(args):
    rows = []
    for dataset, pair, index, A, B, xa, native, aligned, margin in benchmark_inputs(args.cohort):
        for condition, reference, moving, ref_xy, nb, target, xb in controlled_cases(
            A, B, xa, native, aligned, index, args.cohort == "brain"
        ):
            original = float(np.median(np.linalg.norm(xb - target, axis=1)))
            incoming_overlap = float(np.mean(cKDTree(ref_xy).query(xb)[0] <= 250.0))
            for method in args.methods:
                scorer = patch.object(core, "translation_starts", overlap_centered_starts)
                context = scorer if method == "overlap_centered_fft" else nullcontext()
                t0 = perf_counter()
                with context:
                    report = alignqc.check_pair(reference, moving, ref_xy, xb, native_a=ref_xy, native_b=nb,
                                                unit_spacing=100.0, mounting_prior=False, **OPTIONS[method])
                after = float(np.median(np.linalg.norm(report.corrected_xb - target, axis=1)))
                proposed = float(np.median(np.linalg.norm(report.suggested_xb - target, axis=1)))
                details = report.details
                rows.append(dict(dataset=dataset, pair=pair, case=condition, method=method,
                                 n_ref=len(reference), n_moving=len(moving), margin_um=margin,
                                 input_overlap=incoming_overlap,
                                 before_um=original, after_um=after, suggested_um=proposed,
                                 auto=report.automatic_correction, change=report.change,
                                 reason=details.get("reason", ""), chirality=report.chirality,
                                 selected_score=details.get("selected_score"),
                                 unmirrored_score=details.get("best_unmirrored_score"),
                                 overlap=details.get("selected_overlap"), seconds=perf_counter()-t0))
        print(dataset, pair, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["landmark", "brain"])
    parser.add_argument("--methods", nargs="+", choices=list(OPTIONS), default=list(OPTIONS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args)
    with args.output.open("x") as stream:
        result.to_csv(stream, index=False)
    metrics = result.assign(severe=result.after_um.gt(500), candidate_severe=result.suggested_um.gt(500),
                            worsened=result.after_um.gt(result.before_um + result.margin_um))
    summary = metrics.groupby(["dataset", "case", "method"]).agg(
        n=("after_um", "size"), auto=("auto", "sum"), severe=("severe", "sum"),
        candidate_severe=("candidate_severe", "sum"), worsened=("worsened", "sum"),
        median_um=("after_um", "median"), candidate_median_um=("suggested_um", "median"))
    print(summary.round(1).to_string(), flush=True)


if __name__ == "__main__":
    main()
