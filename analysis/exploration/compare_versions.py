"""Compare AlignQC revisions on the frozen olfactory-bulb and heart inputs.

Use one process per revision, with PYTHONPATH pointing at that revision's src.
The evaluation data and reference transforms come from this checkout.
"""

import argparse
import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LANDMARKS = ROOT / "results" / "50_external_landmarks_all_pairs_v0.6"


def load_helpers():
    sys.path.append(str(ROOT / "analysis"))
    spec = importlib.util.spec_from_file_location("landmark_data", ROOT / "analysis" / "49_external_landmarks.py")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    return helpers


def project_landmarks(before, after, landmarks):
    """Recover the reported affine map for independent landmark evaluation."""
    design = np.column_stack([before, np.ones(len(before))])
    transform = np.linalg.lstsq(design, after, rcond=None)[0]
    if not np.allclose(np.einsum("ni,ij->nj", design, transform), after, atol=1e-4, rtol=0):
        return np.full_like(landmarks, np.nan, dtype=float)
    return np.einsum("ni,ij->nj", np.column_stack([landmarks, np.ones(len(landmarks))]), transform)


def controlled_inputs(B, native, aligned, pair_number):
    """Known large shifts with full or partial support on real input sections."""
    theta = np.deg2rad((45, -75, 105)[pair_number % 3])
    rotate = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    translate = np.array([2400 * (-1) ** pair_number, 850])
    for partial in (False, True):
        keep = native[:, 0] <= np.quantile(native[:, 0], 0.35) if partial else np.ones(len(native), bool)
        x = aligned[keep]
        centre = x.mean(axis=0)
        perturbed = np.einsum("ni,ji->nj", x - centre, rotate) + centre + translate
        name = "partial_shift" if partial else "large_shift"
        yield name, B[keep].copy(), native[keep], x, perturbed


def evaluate(args):
    import alignqc

    if args.output.exists():
        raise FileExistsError(args.output)
    opts = json.loads(args.options)
    if not isinstance(opts, dict):
        raise ValueError("--options must be a JSON object")
    helpers = load_helpers()
    table = pd.read_csv(LANDMARKS / "summary.csv")
    table = table[table.dataset.isin(args.dataset)]
    data = args.data_root / "data" / "external_landmarks" / "eggplant" / "original"
    formats = {"mob_st1k": ("mob", 200.0), "heart_visium": ("human-developmental-heart", 100.0)}

    @lru_cache(maxsize=4)
    def section(dataset, name):
        folder, pitch = formats[dataset]
        a, scale = helpers.load(data / folder / "curated" / f"{name}.h5ad", pitch)
        return a, np.asarray(a.uns["curated_landmarks"], dtype=float) * scale

    records = []
    groups = list(table.groupby(["dataset", "pair"], sort=False))
    pairs_seen = {d: 0 for d in args.dataset}

    def measure(dataset, pair, case, A, B, xa, nb, xb, reference, original, points, margin):
        then = perf_counter()
        result = alignqc.check_pair(A, B, xa, xb, native_a=xa, native_b=nb,
                                    unit_spacing=100.0, mounting_prior=False, **opts)
        elapsed = perf_counter() - then
        after, suggested = result.corrected_xb, result.suggested_xb
        if points is not None:
            after = project_landmarks(xb, after, points)
            suggested = project_landmarks(xb, suggested, points)
        records.append({
            "label": args.label, "revision": args.revision, "dataset": dataset, "pair": pair, "case": case,
            "margin_um": margin, "before_um": original,
            "after_um": float(np.median(np.linalg.norm(after - reference, axis=1))),
            "suggested_um": float(np.median(np.linalg.norm(suggested - reference, axis=1))),
            "auto": bool(result.automatic_correction), "gain": result.details.get("improvement", np.nan),
            "chirality": result.chirality, "seconds": elapsed,
        })

    for (dataset, pair), rows in groups:
        pairs_seen[dataset] += 1
        ra, rb = rows.iloc[0][["reference", "moving"]]
        A, pa = section(dataset, ra)
        B, pb = section(dataset, rb)
        A, B, _, _ = helpers.select_genes(A, B)
        xa, nb = A.obsm["spatial"], B.obsm["spatial"]
        for row in rows.itertuples():
            path = LANDMARKS / "placements" / f"{dataset}__{ra}__{rb}__{row.case}.npz"
            with np.load(path) as z:
                R, t = z["R_before"], z["t_before"]
            xb = np.einsum("ni,ji->nj", nb, R) + t
            p_before = np.einsum("ni,ji->nj", pb, R) + t
            tre_before = float(np.median(np.linalg.norm(p_before - pa, axis=1)))
            if len(pa) != row.n_landmarks or not np.isclose(tre_before, row.median_tre_before_um, atol=1e-3, rtol=0):
                raise ValueError(f"{dataset} / {pair} / {row.case}: landmark inputs disagree with the reference")
            measure(dataset, pair, row.case, A, B, xa, nb, xb, pa, tre_before, p_before, row.spot_pitch_um)
            if row.case == "landmark_rigid_identity" and (dataset == "heart_visium" or pairs_seen[dataset] % 11 == 6):
                for name, moving, nt, ref, source in controlled_inputs(B, nb, xb, pairs_seen[dataset]):
                    error = float(np.median(np.linalg.norm(source - ref, axis=1)))
                    measure(dataset + "_controlled", pair, name, A, moving, xa, nt, source, ref, error, None, row.spot_pitch_um)
        if sum(pairs_seen.values()) % 12 == 0 or sum(pairs_seen.values()) == len(groups):
            print(args.label, sum(pairs_seen.values()), "/", len(groups), "pairs", flush=True)
    result = pd.DataFrame.from_records(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        result.to_csv(stream, index=False)
    print(args.label, args.revision, Path(alignqc.__file__).resolve(), args.output, flush=True)


def outcomes(data, moved):
    before, margin = data.before_um.to_numpy(), data.margin_um.to_numpy()
    error = np.where(moved, data.after_um, before)
    finite = np.isfinite(error)
    return {
        "n": len(data), "moves": int(np.sum(moved)), "scoreable": int(finite.sum()),
        "improved": int(np.sum(moved & (error < before - margin))),
        "worsened": int(np.sum(moved & (error > before + margin))),
        "became_severe": int(np.sum((before <= 500) & (error > 500))),
        "severe_left": int(np.sum(error > 500)) if finite.all() else None,
        "median_um": round(float(np.median(error)), 1) if finite.all() else None,
        "seconds": round(float(data.seconds.sum()), 2),
    }


def compare(files):
    keys = ["dataset", "pair", "case"]
    frames = [pd.read_csv(f).set_index(keys, verify_integrity=True).sort_index() for f in files]
    base = frames[0]
    for frame in frames[1:]:
        if not frame.index.equals(base.index) or not np.allclose(frame.before_um, base.before_um, atol=1e-5, rtol=0):
            raise ValueError("Comparison requires the same placements and reference geometry")
    cohorts = pd.Index(base.index.get_level_values("dataset")).unique()
    for cohort in cohorts:
        block = [frame.xs(cohort, level="dataset") for frame in frames]
        budget = min(int(b.auto.sum()) for b in block)
        rows = []
        for b in block:
            method = b.label.iat[0]
            rows.append({"method": method, "policy": "native", **outcomes(b, b.auto.to_numpy())})
            if budget and b.loc[b.auto, "gain"].notna().all():
                picked = b[b.auto].sort_values("gain", ascending=False, kind="stable").head(budget).index
                rows.append({"method": method, "policy": f"matched {budget}", **outcomes(b, b.index.isin(picked))})
        print(cohort)
        print(pd.DataFrame(rows).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--options", default="{}")
    run.add_argument("--dataset", nargs="+", choices=["mob_st1k", "heart_visium"], default=["mob_st1k", "heart_visium"])
    summary = sub.add_parser("compare")
    summary.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    if args.command == "run":
        evaluate(args)
    else:
        compare(args.files)


if __name__ == "__main__":
    main()
