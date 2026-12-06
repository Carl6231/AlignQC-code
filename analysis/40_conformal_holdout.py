"""Transfer development-fitted conformal rules to the existing ABCA-2 animal.

Run freeze, score, then evaluate. Freeze uses only the retained development
tables. Scoring writes candidate poses and decisions without using CCF outcomes;
evaluation subsequently measures their effects. Proper and reflection-permitting
FGW are separate repeated analyses of the same 156 pairs in one animal.
"""
import argparse
from functools import lru_cache
import importlib.util
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common3d as c3
from alignqc import __version__, place_pose, shared_embedding
from alignqc.core import _pose_scorer, _pose_search
from alignqc.posesets import CALIBRATED_Q, CRC_MARGIN, conformal_threshold, pose_candidates, risk_controlled_margin
from evaluation_io import write_csv

DATASET = "Zhuang-ABCA-2"
ALIGNERS = ("fgw_correct", "fgw_o2")
KEY = ["dataset", "aligner", "A", "B"]
SEARCH = dict(angles=list(range(0, 360, 15)), n_starts=4, steps=[[5, 100], [2, 50], [1, 25]],
              sigma=100., radius=250., n_null=300, seed=0, deg_tol=15., shift_tol=300.)
POLICIES = ("crc_full_precision", "crc_shipped_precision", "crc_fixed_0.1",
            "symmetry_pose_set", "crc_and_singleton")


def development_module():
    spec = importlib.util.spec_from_file_location("development_conformal", ROOT / "analysis/39_conformal_pose_sets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze(out):
    target = out / "frozen_calibration.json"
    if target.exists():
        raise ValueError("frozen calibration already exists; it must not be refitted to test outcomes")
    source = ROOT / "results/39_conformal/candidates.csv"
    C = pd.read_csv(source, dtype={"A": str, "B": str})
    if C.dataset.str.contains("ABCA-2|ABCA-4").any():
        raise ValueError("held-out animals must be absent from calibration")
    C = C[C.scorer.eq("reference") & C.dataset.ne("mHypothalamus")].copy()
    P = development_module().per_alignment(C)
    expected = {"DLPFC": 72, "Allen pairs": 66, "AllenMERFISH": 432,
                "Zhuang-ABCA-1": 576, "Zhuang-ABCA-3": 171}
    if P.dataset.value_counts().to_dict() != expected or P.duplicated(KEY).any():
        raise ValueError("the original 1,317 development outputs are required")
    audits = ROOT / "results/v0.5_legacy/18_calibration_v0.5/audits.csv"
    A = pd.read_csv(audits, dtype={"A": str, "B": str})
    P = P.merge(A[KEY + ["self_symmetry"]], on=KEY, how="left", validate="one_to_one")
    if not np.isfinite(P[["nc", "self_symmetry"]]).all().all():
        raise ValueError("complete development nonconformity and symmetry values are required")
    margin = risk_controlled_margin(P.gain, P.harmful, alpha=.01)
    old = pd.read_csv(ROOT / "results/39_conformal/crc_lodo.csv")
    recorded = old[old.scorer.eq("reference") & old.alpha.eq(.01) & old.held_out.eq("Hypothalamus*")]
    if len(recorded) != 1 or not np.isclose(margin, recorded.margin.iloc[0], rtol=0, atol=1e-15):
        raise ValueError("full-development margin differs from the previously saved value")
    P["symmetry_bin"] = pd.cut(P.self_symmetry, [-np.inf, .8, .9, np.inf],
                               labels=["<0.8", "0.8-0.9", ">=0.9"], right=False)
    bins = {str(name): {"n_calibration": len(g), "q": conformal_threshold(g.nc, alpha=.1)}
            for name, g in P.groupby("symmetry_bin", observed=True)}
    payload = dict(schema="abca2-conformal-transfer-1", version=__version__,
                   source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   calibration_candidates=str(source.relative_to(ROOT)), calibration_symmetry=str(audits.relative_to(ROOT)),
                   development_counts=expected, n_calibration=len(P), crc_alpha=.01, crc_margin=margin,
                   pose_set_alpha=.1, pooled_q=conformal_threshold(P.nc, .1), symmetry_bins=bins,
                   shipped_crc_margin=CRC_MARGIN[.01], shipped_q=CALIBRATED_Q,
                   bin_convention="<0.8; 0.8<=symmetry<0.9; >=0.9; nonfinite uses the >=0.9 threshold",
                   search=SEARCH, embedding=dict(n_pcs=30, smooth_um=150., seed=0),
                   symmetry_n_starts=3, policies=list(POLICIES), primary_policy="crc_full_precision",
                   primary_fit="fgw_correct", sensitivity_fit="fgw_o2", expected_pairs_per_fit=156,
                   harmful_deviation_increase_um=50., spatial_failure_um=500.,
                   biological_replicates=1, nominal_risk_denominator="all evaluated outputs",
                   comparison_note="CRC and candidate-set thresholds are distinct rules; their intersection is secondary.",
                   evidence_note="Follow-up transfer to a previously examined animal excluded from calibration; no population guarantee.")
    out.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: payload[k] for k in ("n_calibration", "crc_margin", "symmetry_bins", "primary_policy")}, indent=2), flush=True)


def read_frozen(out):
    frozen = json.loads((out / "frozen_calibration.json").read_text())
    if (frozen["schema"] != "abca2-conformal-transfer-1" or frozen["version"] != __version__
            or frozen["search"] != SEARCH or frozen["policies"] != list(POLICIES)):
        raise ValueError("frozen protocol differs from this implementation")
    return frozen


def self_symmetry(zb, xa, xb):
    """Reproduce pose_audit's symmetry branch, including its prior RNG draw."""
    rng = np.random.default_rng(SEARCH["seed"])
    rng.choice(len(xa), size=min(SEARCH["n_null"], len(xa)), replace=False)
    score = _pose_scorer(zb, zb, xb, SEARCH["sigma"], SEARCH["radius"], SEARCH["n_null"], rng)
    identity = score(xb)
    reflected, _ = _pose_search(score, xb, True, SEARCH["angles"], 3, SEARCH["steps"], False)
    return reflected / identity if identity > 0 else np.nan


def symmetry_bin(value):
    return "<0.8" if value < .8 else "0.8-0.9" if value < .9 else ">=0.9"


def choose(candidates, symmetry, frozen):
    """Select solely from scores and frozen rules; no reference errors enter."""
    ordered = sorted(candidates, key=lambda row: (-row["score"], row["cand"]))
    best = ordered[0]
    current = [r["score"] for r in ordered if r["is_current"]]
    if not current:
        raise ValueError("the original current-pose cluster must be present")
    gain = -np.inf if best["is_current"] else best["score"] - max(current)
    name = symmetry_bin(symmetry)
    q = frozen["symmetry_bins"][name]["q"]
    members = [r for r in ordered if best["score"] - r["score"] <= q + 1e-12]
    singleton_move = len(members) == 1 and not members[0]["is_current"]
    accepted = {"crc_full_precision": gain >= frozen["crc_margin"],
                "crc_shipped_precision": gain >= frozen["shipped_crc_margin"],
                "crc_fixed_0.1": gain >= .1, "symmetry_pose_set": singleton_move,
                "crc_and_singleton": gain >= frozen["crc_margin"] and singleton_move}
    return [dict(policy=policy, accepted=bool(accepted[policy]), selected_cand=best["cand"] if accepted[policy] else -1,
                 best_cand=best["cand"], gain=gain, self_symmetry=symmetry, symmetry_bin=name,
                 q=q, set_size=len(members), n_candidates=len(ordered),
                 pose_set_decision=("correct" if singleton_move else "keep") if len(members) == 1 else "ambiguous")
            for policy in frozen["policies"]]


def inputs(root):
    c3.ROOT = root
    source = root / "results/28_raw_Zhuang-ABCA-2_v0.6"
    sec = c3.sections(DATASET, min_bins=0)
    original = pd.read_csv(source / "sections.csv")
    if len(sec) != 54 or original.section.tolist() != sec.section.tolist():
        raise ValueError("all 54 original evaluable sections, in their original order, are required")
    edges = pd.read_csv(source / "edges.csv")
    expected = {(al, i, j) for al in ALIGNERS for i in range(54) for j in range(i+1, min(i+4, 54))}
    if (edges.duplicated(["aligner", "i", "j"]).any() or not edges.status.eq("success").all()
            or set(zip(edges.aligner, edges.i, edges.j)) != expected):
        raise ValueError("complete original raw FGW caches are required for both fits")
    for al, i, j in expected:
        if not (source / "edges" / f"{al}__{i:03d}_{j:03d}.npz").is_file():
            raise FileNotFoundError(f"missing original raw edge: {al} {i} {j}")
    for name in sec.section:
        if not (root / "data" / DATASET / "bins100" / f"{name}.h5ad").is_file():
            raise FileNotFoundError(f"missing prepared section: {name}")
    if not np.allclose(sec.units_per_um, 1.):
        raise ValueError("the frozen search uses the original micrometre coordinates")
    return sec, source


def initialize(root, out):
    global WORK_ROOT, FROZEN, SECTIONS, RAW
    WORK_ROOT = Path(root)
    FROZEN = read_frozen(Path(out))
    SECTIONS, RAW = inputs(WORK_ROOT)
    load_section.cache_clear()


@lru_cache(maxsize=4)
def load_section(i):
    return c3.load(DATASET, SECTIONS, i)


def score_pair(pair):
    i, j = pair
    A, B = load_section(i), load_section(j)
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    start = time.monotonic()
    za, zb = shared_embedding(A, B, na, nb, **FROZEN["embedding"])
    embedding_seconds = time.monotonic()-start
    rows = []
    for al in ALIGNERS:
        with np.load(RAW / "edges" / f"{al}__{i:03d}_{j:03d}.npz") as z:
            raw = z["R_raw"], z["t_raw"]
        if not np.isfinite(raw[0]).all() or not np.isfinite(raw[1]).all() or not np.allclose(raw[0].T@raw[0], np.eye(2), atol=1e-6):
            raise ValueError("invalid cached rigid transform")
        xb = c3.apply(raw, nb)
        start = time.monotonic()
        symmetry = self_symmetry(zb, na, xb)
        candidates = pose_candidates(za, zb, na, xb, scorer="reference", **FROZEN["search"])
        seconds = time.monotonic()-start
        for k, row in enumerate(candidates):
            mirror, deg, dx, dy = row["pose"]
            rows.append(dict(dataset=DATASET, aligner=al, A=str(i), B=str(j), cand=k,
                             section_a=SECTIONS.section[i], section_b=SECTIONS.section[j],
                             mirror=bool(mirror), deg=deg, dx=dx, dy=dy, score=row["score"],
                             is_current=bool(row["is_current"]), self_symmetry=symmetry,
                             n_a=len(na), n_b=len(nb), embedding_seconds=embedding_seconds,
                             search_seconds=seconds, version=__version__))
    print(f"Scored pair {i}->{j}, both fits, {len(rows)} candidates; {sum(r['search_seconds'] for r in rows if r['cand']==0)+embedding_seconds:.1f}s; no reference outcomes used", flush=True)
    return rows


def score(root, out, workers):
    frozen = read_frozen(out)
    inputs(root)
    tasks = [(i, j) for i in range(54) for j in range(i+1, min(i+4, 54))]
    path = out / "candidates.csv"
    C = pd.read_csv(path, dtype={"A": str, "B": str}) if path.exists() else pd.DataFrame()
    done = set()
    if len(C):
        if (not C.version.eq(__version__).all() or C.duplicated(KEY+["cand"]).any()
                or not C.dataset.eq(DATASET).all() or not set(zip(C.A.astype(int), C.B.astype(int))) <= set(tasks)):
            raise ValueError("candidate cache does not match this fixed evaluation")
        for (a, b), g in C.groupby(["A", "B"]):
            if set(g.aligner) != set(ALIGNERS):
                raise ValueError("only complete paired-fit candidate records can be resumed")
            done.add((int(a), int(b)))
    todo = [pair for pair in tasks if pair not in done]
    with get_context("spawn").Pool(workers, initializer=initialize, initargs=(str(root), str(out))) as pool:
        for rows in pool.imap(score_pair, todo):
            C = pd.concat([C, pd.DataFrame(rows)], ignore_index=True)
            write_csv(C, path)
    decisions = []
    for key, g in C.groupby(KEY, sort=True):
        rows = g.to_dict("records")
        decisions.extend({**dict(zip(KEY, key)), **d} for d in choose(rows, float(g.self_symmetry.iloc[0]), frozen))
    D = pd.DataFrame(decisions)
    if len(D) != 312*len(POLICIES):
        raise ValueError("all decisions must be saved before reference evaluation")
    write_csv(D, out / "decisions.csv")
    print("Saved all candidates and fixed decisions; CCF evaluation is a separate command.", flush=True)


def summarize(d):
    rows = []
    for (aligner, policy), g in d.groupby(["aligner", "policy"], sort=False):
        moved = g.accepted.astype(bool)
        before, after = g.deviation_before_um, g.deviation_after_um
        improved = moved & (after < before-50)
        worsened = moved & (after > before+50)
        rows.append(dict(aligner=aligner, policy=policy, n=len(g), moves=int(moved.sum()),
                         improved=int(improved.sum()), worsened=int(worsened.sum()),
                         within_tolerance=int((moved & ~improved & ~worsened).sum()),
                         harm_per_output=float(worsened.mean()),
                         harm_per_accepted=float(worsened.sum()/moved.sum()) if moved.any() else np.nan,
                         failures_before=int((before>500).sum()), failures_after=int((after>500).sum()),
                         median_before_um=float(before.median()), median_after_um=float(after.median()),
                         biological_replicates=1))
    return pd.DataFrame(rows)


def evaluate(root, out):
    initialize(str(root), str(out))
    C = pd.read_csv(out / "candidates.csv", dtype={"A": str, "B": str})
    D = pd.read_csv(out / "decisions.csv", dtype={"A": str, "B": str})
    if len(D) != 312*len(POLICIES) or D.duplicated(KEY+["policy"]).any():
        raise ValueError("complete frozen decisions are required")
    evaluations, candidates, coverage = [], [], []
    for key, g in C.groupby(KEY, sort=True):
        _, al, a, b = key
        i, j = int(a), int(b)
        A, B = load_section(i), load_section(j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        with np.load(RAW / "edges" / f"{al}__{i:03d}_{j:03d}.npz") as z:
            xb = c3.apply((z["R_raw"], z["t_raw"]), nb)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], False)
        reference = B.obsm["spatial_ref"]
        loss = lambda x: float(np.median(np.linalg.norm(c3.apply(GA, x)-reference, axis=1)))
        before = loss(xb)
        losses = {-1: before}
        for row in g.to_dict("records"):
            value = loss(place_pose(xb, (row["mirror"], row["deg"], row["dx"], row["dy"])))
            losses[row["cand"]] = value
            candidates.append({**row, "reference_deviation_um": value})
        chosen = choose(g.to_dict("records"), float(g.self_symmetry.iloc[0]), FROZEN)
        saved = D[(D.aligner==al)&(D.A==a)&(D.B==b)].set_index("policy")
        for row in chosen:
            old = saved.loc[row["policy"]]
            if bool(old.accepted) != row["accepted"] or int(old.selected_cand) != row["selected_cand"]:
                raise ValueError("decision changed after scoring")
            evaluations.append({**dict(zip(KEY,key)), **row, "section_a":SECTIONS.section[i], "section_b":SECTIONS.section[j],
                                "deviation_before_um": before, "deviation_after_um": losses[row["selected_cand"]]})
        ordered = g.sort_values(["score", "cand"], ascending=[False, True])
        oracle = min(ordered.cand, key=lambda cand: losses[cand])
        q = chosen[0]["q"]
        covered = bool(ordered.score.max()-float(ordered.loc[ordered.cand.eq(oracle), "score"].iloc[0]) <= q+1e-12)
        coverage.append({**dict(zip(KEY,key)), "self_symmetry":chosen[0]["self_symmetry"],
                         "symmetry_bin":chosen[0]["symmetry_bin"], "q":q, "covered":covered,
                         "set_size":chosen[0]["set_size"], "n_candidates":len(g),
                         "decision":chosen[0]["pose_set_decision"], "oracle_deviation_um":losses[oracle]})
    E = pd.DataFrame(evaluations)
    if E.groupby(["aligner", "policy"]).size().ne(156).any():
        raise ValueError("the two fitting constraints must retain 156 pairs each")
    write_csv(pd.DataFrame(candidates), out / "evaluated_candidates.csv")
    write_csv(E, out / "evaluated_decisions.csv")
    write_csv(pd.DataFrame(coverage), out / "coverage.csv")
    S = summarize(E)
    write_csv(S, out / "summary.csv")
    print(S.to_string(index=False), flush=True)
    print("One animal, shared-section edges, two repeated fits; these are descriptive transfer results, not an independent-edge guarantee.", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "score", "evaluate"))
    p.add_argument("--data-root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=ROOT / "results/40_conformal_abca2")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("workers must be positive")
    out, root = args.output.resolve(), args.data_root.resolve()
    if args.stage == "freeze":
        freeze(out)
    elif args.stage == "score":
        score(root, out, args.workers)
    else:
        evaluate(root, out)


if __name__ == "__main__":
    main()
