"""Step 68: the hold rule on data that have played no part (Stage 2 of docs/PLAN_hold_rule_locked_test.md).

GEO GSE184369 (Kathe et al., Nature 2022): mouse lumbar spinal cord, 10x Visium, 61 transverse sections of 12 mice.
The design of steps 49 and 50 with the provider's registered coordinates in the place of the landmarks. Design,
outcomes and reading were fixed and pushed (commit 8aef210) before the expression matrix was opened; this script was
written afterwards and checked on synthetic files of the same format only.

  prepare   read the four GEO files once; rebuild the slide positions from the barcodes (array positions of a
            Visium v1 barcode table: x = 50 um x column, y = 50*sqrt(3) um x row); write one file per section
  decide    one mouse: every pair of its sections (the id that sorts first is the reference), six input
            placements, the frozen v0.6 audit and, as a check of the option, the same audit with
            hold_unverifiable_reflection=True. Decisions and placements are saved; no error is computed here
  evaluate  errors against the reference points, the policies of Stage 1 and the reading fixed in the plan

Reference points of a pair: pb = slide positions of the spots of B; pa = B's registered coordinates sent through the
least-squares affine map from A's registered coordinates to A's slide positions. They build the planted inputs and
score the outputs; the audit never sees them.

The downloaded files are data, not code: run with `python -I` and pass folders as arguments.

    python -I analysis/68_hold_rule_stage2.py prepare --raw <raw> --visium-table <tissue_positions_list.csv> --prepared <dir>
    python -I analysis/68_hold_rule_stage2.py decide --prepared <dir> --mouse M2 --output results/68_hold_rule_stage2/decisions
    python -I analysis/68_hold_rule_stage2.py evaluate --prepared <dir> --decisions results/68_hold_rule_stage2/decisions \
        --output results/68_hold_rule_stage2/evaluation
"""
import argparse
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]

FILES = dict(meta="GSE184369_meta.txt.gz", barcodes="GSE184369_barcodes.txt.gz", features="GSE184369_features.txt.gz",
             matrix="GSE184369_courtine_lumbar-EES-rehab-spatial_UMI.mtx.gz")
META_COLUMNS = ["id", "label", "replicate", "lowres", "medres", "highres", "barcode", "coord_y", "coord_x", "spot"]
N_GENES, PITCH_UM, GROSS_UM = 2000, 100.0, 500.0
ALIGNER_CASES = ("fgw_so2", "fgw_o2")
KINDS = ("as_given", "side_tolerant")
AUDIT_KEYS = ("verdict", "change", "assessable", "reason", "chirality", "chirality_gap", "self_symmetry", "reflected_input",
              "mounting_prior_applied", "correction_source", "expression_change", "expression_score", "current_score",
              "selected_score", "current_overlap", "selected_overlap")


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean(series):
    return series.astype(str).str.replace("\xa0", "", regex=False).str.strip()


def fresh(path, parser):
    path = path.resolve()
    if path.exists() and any(path.iterdir()):
        parser.error(f"refusing to overwrite: {path}")
    return path


# ---------------------------------------------------------------------------------------------------- prepare
def prepare(args, parser):
    from scipy.io import mmread

    out, raw = fresh(args.prepared, parser), args.raw.resolve()
    meta = pd.read_csv(raw / FILES["meta"], sep="\t")
    if list(meta.columns) != META_COLUMNS:
        raise SystemExit(f"STOP: unexpected metadata columns {list(meta.columns)}")
    for column in ("id", "label", "replicate", "highres", "barcode", "spot"):
        meta[column] = clean(meta[column])
    barcodes = clean(pd.read_csv(raw / FILES["barcodes"], header=None, sep="\t")[0])
    features = pd.read_csv(raw / FILES["features"], header=None, sep="\t")[0].astype(str)
    if (len(features), len(barcodes)) != tuple(args.expect) or len(meta) != len(barcodes):
        raise SystemExit(f"STOP: {len(features)} genes, {len(barcodes)} barcodes, {len(meta)} metadata rows; expected {args.expect}")
    if barcodes.duplicated().any() or meta.barcode.duplicated().any() or set(barcodes) != set(meta.barcode):
        raise SystemExit("STOP: the barcode file and the metadata do not list the same distinct spots")
    M = sparse.csr_matrix(mmread(str(raw / FILES["matrix"])))
    if M.shape == (len(features), len(barcodes)):
        M, orientation = M.T.tocsr(), "genes x spots"
    elif M.shape == (len(barcodes), len(features)):
        orientation = "spots x genes"
    else:
        raise SystemExit(f"STOP: matrix of shape {M.shape} does not match {len(features)} genes and {len(barcodes)} spots")
    if M.nnz == 0 or M.data.min() < 0 or not np.array_equal(M.data, np.round(M.data)):
        raise SystemExit("STOP: the matrix does not hold non-negative integers (raw counts)")
    M = M[pd.Index(barcodes).get_indexer(meta.barcode)].astype(np.int32)

    table = pd.read_csv(args.visium_table, header=None, names=["barcode", "in_tissue", "row", "col", "pixel_row", "pixel_col"]).set_index("barcode")
    prefix, suffix = meta.barcode.str.split("-", n=1).str[0], meta.barcode.str.split("-", n=1).str[1]
    if not (prefix == meta.spot).all() or not suffix.isin(table.index).all():
        raise SystemExit("STOP: barcodes do not match their capture area or the Visium barcode table")
    native = np.column_stack([table.loc[suffix, "col"].to_numpy(float) * PITCH_UM / 2,
                              table.loc[suffix, "row"].to_numpy(float) * PITCH_UM * np.sqrt(3) / 2])
    common = meta[["coord_x", "coord_y"]].to_numpy(float)
    (out / "sections").mkdir(parents=True)
    rows = []
    for k, (sid, g) in enumerate(meta.groupby("id", sort=True)):
        index = g.index.to_numpy()
        if g.replicate.nunique() != 1 or g.spot.nunique() != 1 or g.label.nunique() != 1:
            raise SystemExit(f"STOP: section {sid!r} is not from one mouse, capture area and group")
        X = M[index].tocsr()
        np.savez_compressed(out / "sections" / f"{k:02d}.npz", data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape),
                            native=native[index], common=common[index], highres=g.highres.to_numpy().astype("U"))
        rows.append(dict(k=k, id=sid, mouse=g.replicate.iloc[0], group=g.label.iloc[0], capture_area=g.spot.iloc[0], n_spots=len(g),
                         median_counts_per_spot=float(np.median(np.asarray(X.sum(1)).ravel()))))
    S = pd.DataFrame(rows)
    S.to_csv(out / "sections.csv", index=False, encoding="utf-8")
    features.to_csv(out / "genes.txt", index=False, header=False, encoding="utf-8")
    text = (f"matrix stored as {orientation}; {M.shape[0]} spots x {M.shape[1]} genes; {M.nnz} non-zero counts; largest count {int(M.data.max())}\n"
            f"{len(S)} sections, {S.mouse.nunique()} mice, {S.capture_area.nunique()} capture areas; spots per section {S.n_spots.min()}-{S.n_spots.max()}; "
            f"median counts per spot, range over sections {S.median_counts_per_spot.min():.0f}-{S.median_counts_per_spot.max():.0f}\n"
            f"within-mouse pairs: {int((S.groupby('mouse').size() * (S.groupby('mouse').size() - 1) // 2).sum())}\n")
    (out / "prepare.txt").write_text(text, encoding="utf-8")
    print(text)


def load_sections(prepared):
    S = pd.read_csv(prepared / "sections.csv", encoding="utf-8", dtype={"id": str, "mouse": str})
    data = {}
    for k in S.k:
        with np.load(prepared / "sections" / f"{k:02d}.npz", allow_pickle=False) as z:
            data[k] = dict(X=sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])).astype(np.float64),
                           native=z["native"].astype(float), common=z["common"].astype(float), highres=z["highres"].astype(str))
    return S, data


def reference_points(common_a, native_a, common_b):
    """Where the provider's registration puts the spots of B on the slide of A (affine approximation of A's map)."""
    design = np.column_stack([common_a, np.ones(len(common_a))])
    coef = np.linalg.lstsq(design, native_a, rcond=None)[0]
    return np.column_stack([common_b, np.ones(len(common_b))]) @ coef


def pairs_of(S, mouse):
    ks = S[S.mouse == mouse].sort_values("id").k.tolist()  # the id that sorts first is the reference
    return list(itertools.combinations(ks, 2))


# ----------------------------------------------------------------------------------------------------- decide
def select_genes(XA, XB):
    """Rule of step 49: detected in >= 5% of the spots of both sections; the 2,000 with the largest variance of
    log-normalised expression over both sections (all of them when fewer qualify)."""
    keep = (np.asarray((XA > 0).mean(0)).ravel() >= .05) & (np.asarray((XB > 0).mean(0)).ravel() >= .05)
    X = sparse.vstack([XA, XB]).tocsr()
    X = sparse.diags(1e4 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
    X.data = np.log1p(X.data)
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean ** 2
    var[~keep] = -1
    index = np.sort(np.argsort(-var)[:min(N_GENES, int(keep.sum()))])
    assert keep[index].all()
    return index, int(keep.sum())


def same_pose(p, q):
    return bool(np.allclose(np.asarray(p, float), np.asarray(q, float), rtol=0, atol=1e-9))


def same_value(p, q):
    if isinstance(p, (float, np.floating)) and isinstance(q, (float, np.floating)) and np.isnan(p) and np.isnan(q):
        return True
    return bool(p == q)


def decide(args, parser):
    import anndata as ad
    import common3d as c3
    from alignqc import __version__, audit, shared_embedding

    s49 = module("step49", "49_external_landmarks.py")
    prepared, out = args.prepared.resolve(), args.output.resolve()
    target = out / f"decisions_{args.mouse}.csv"
    if target.exists():
        parser.error(f"refusing to overwrite: {target}")
    (out / "placements").mkdir(parents=True, exist_ok=True)
    S, data = load_sections(prepared)
    names = S.set_index("k").id
    pairs = pairs_of(S, args.mouse)
    if not pairs:
        parser.error(f"no pair of sections for mouse {args.mouse!r}")
    identity = (np.eye(2), np.zeros(2))
    rows = []
    for ka, kb in pairs:
        a, b = data[ka], data[kb]
        index, n_detected = select_genes(a["X"], b["X"])
        var = pd.DataFrame(index=[f"g{j}" for j in index])
        A, B = ad.AnnData(X=a["X"][:, index].copy(), var=var), ad.AnnData(X=b["X"][:, index].copy(), var=var)
        na, nb = a["native"], b["native"]
        A.obsm["spatial"], B.obsm["spatial"] = na, nb
        za, zb = shared_embedding(A, B, na, nb)
        pa = reference_points(a["common"], na, b["common"])  # inputs only; the audit never sees pa
        cases = []
        for name, reflection in (("fgw_so2", False), ("fgw_o2", True)):
            _, aligned = c3.run_fgw(A, B, allow_reflection=reflection)
            cases.append((name, c3.fit_rigid(nb, aligned, True)))
        G = c3.fit_rigid(nb, pa, False)
        placed = c3.apply(G, nb)
        for label, pose in s49.PERTURBATIONS.items():
            cases.append((f"landmark_rigid_{label}", c3.compose(s49.pose_transform(placed, pose), G)))
        for name, transform in cases:
            start = time.monotonic()
            xb = c3.apply(transform, nb)
            row = dict(mouse=args.mouse, ka=ka, kb=kb, reference=names[ka], moving=names[kb], case=name, version=__version__,
                       n_reference_spots=len(na), n_moving_spots=len(nb), n_detected_genes=n_detected, n_genes=len(index))
            expression = conditional = identity
            try:
                p = audit(za, zb, na, xb, nb, native_a=na)
                q = audit(za, zb, na, xb, nb, native_a=na, hold_unverifiable_reflection=True)
                if p["expression_change"] == "gross":
                    expression = s49.pose_transform(xb, p["expression_pose"])
                if p["automatic_correction"]:
                    conditional = s49.pose_transform(xb, p["best_pose"])
                row.update(error="", automatic_expression=p["expression_change"] == "gross", automatic_prior=bool(p["automatic_correction"]),
                           **{k: p[k] for k in AUDIT_KEYS}, held_option=bool(q["held"]), change_option=q["expression_change"],
                           automatic_prior_option=bool(q["automatic_correction"]), prior_applied_option=bool(q["mounting_prior_applied"]),
                           option_identical=bool(all(same_value(p[k], q[k]) for k in AUDIT_KEYS)
                                                 and same_pose(p["expression_pose"], q["expression_pose"]) and same_pose(p["best_pose"], q["best_pose"])
                                                 and p["automatic_correction"] == q["automatic_correction"]))
            except Exception as exc:  # recorded as 'no move' and counted (plan)
                row.update(error=f"{type(exc).__name__}: {exc}"[:200], automatic_expression=False, automatic_prior=False)
            row["runtime_s"] = time.monotonic() - start
            rows.append(row)
            np.savez_compressed(out / "placements" / f"{args.mouse}__{ka:02d}__{kb:02d}__{name}.npz", R_before=transform[0], t_before=transform[1],
                                R_expression=expression[0], t_expression=expression[1], R_conditional=conditional[0], t_conditional=conditional[1])
        pd.DataFrame(rows).to_csv(target, index=False, encoding="utf-8")
        print(f"{args.mouse} {ka:02d}<-{kb:02d}: " + "; ".join(f"{r['case'].replace('landmark_rigid_', '')}={r.get('expression_change', 'error')}"
                                                                for r in rows[-len(cases):]), flush=True)


# --------------------------------------------------------------------------------------------------- evaluate
def read(n, improved, worsened, harmed):
    """The reading fixed for Stage 1 (analysis/63_hold_rule_tabulation.py), unchanged."""
    if n < 10:
        return "uninformative"
    return "contradicted" if harmed == 0 and improved >= 5 * max(worsened, 1) else "supported"


def evaluate(args, parser):
    import common3d as c3

    s63 = module("step63", "63_hold_rule_tabulation.py")
    prepared, dec, out = args.prepared.resolve(), args.decisions.resolve(), fresh(args.output, parser)
    S, data = load_sections(prepared)
    expected = {m: pairs_of(S, m) for m in sorted(S.mouse.unique())}
    D = pd.concat([pd.read_csv(dec / f"decisions_{m}.csv", encoding="utf-8", keep_default_na=False, dtype={"mouse": str}) for m in expected], ignore_index=True)
    got = D.groupby(["mouse", "ka", "kb"]).case.nunique()
    if len(D) != 6 * sum(map(len, expected.values())) or not got.eq(6).all() or D.duplicated(["mouse", "ka", "kb", "case"]).any():
        raise SystemExit(f"STOP: {len(D)} decisions; expected six cases for each of {sum(map(len, expected.values()))} pairs")
    labels = np.concatenate([data[k]["highres"] for k in S.k])
    xs = np.concatenate([data[k]["common"][:, 0] for k in S.k])
    central = labels == "10Sp"
    midline = float(np.median(xs[central])) if central.sum() >= 30 else float(np.median(xs))
    group_of = S.set_index("mouse").group.to_dict()

    rows = []
    for r in D.itertuples():
        a, b = data[r.ka], data[r.kb]
        pb = b["native"]
        pa = reference_points(a["common"], a["native"], b["common"])
        pm = reference_points(a["common"], a["native"], np.column_stack([2 * midline - b["common"][:, 0], b["common"][:, 1]]))
        with np.load(dec / "placements" / f"{r.mouse}__{r.ka:02d}__{r.kb:02d}__{r.case}.npz", allow_pickle=False) as z:
            before = c3.apply((z["R_before"], z["t_before"]), pb)
            positions = dict(before=before, expression=c3.apply((z["R_expression"], z["t_expression"]), before),
                             prior=c3.apply((z["R_conditional"], z["t_conditional"]), before))
        best = c3.fit_rigid(pb, pa, True)
        row = dict(reference_relation_reflected=bool(np.linalg.det(best[0]) < 0),
                   rigid_floor_um=float(np.median(np.linalg.norm(c3.apply(best, pb) - pa, axis=1))))
        for key, x in positions.items():
            given, mirrored = float(np.median(np.linalg.norm(x - pa, axis=1))), float(np.median(np.linalg.norm(x - pm, axis=1)))
            row[f"{key}_as_given"], row[f"{key}_side_tolerant"] = given, min(given, mirrored)
        rows.append(row)
    E = pd.concat([D, pd.DataFrame(rows)], axis=1)
    E["group"] = E.mouse.map(group_of)
    E["automatic_expression"], E["automatic_prior"] = s63.boolean(E.automatic_expression), s63.boolean(E.automatic_prior)
    E["reflected"] = s63.boolean(E.reflected_input) if "reflected_input" in E else False
    E["prior_applied"] = s63.boolean(E.mounting_prior_applied) if "mounting_prior_applied" in E else False
    E["in_state"] = E.reflected & E.get("chirality", pd.Series("", index=E.index)).eq("unverifiable")
    E["withheld"] = E.automatic_expression & E.in_state
    E["case_kind"] = np.where(E.case.isin(ALIGNER_CASES), "aligner output", "planted input")
    out.mkdir(parents=True, exist_ok=True)
    E.to_csv(out / "placements.csv", index=False, encoding="utf-8")

    def frame(sub, kind, margin):
        return pd.DataFrame(dict(before=sub[f"before_{kind}"], after_expression=sub[f"expression_{kind}"], after_prior=sub[f"prior_{kind}"],
                                 margin=margin, gross=GROSS_UM), index=sub.index)

    def policies(sub, kind, margin=PITCH_UM):
        F = frame(sub, kind, margin)
        kept = sub.automatic_prior & ~(sub.withheld & ~sub.prior_applied)
        return {"v0.6 expression only": s63.outcome(F, sub.automatic_expression, F.after_expression),
                "v0.7 hold, expression only": s63.outcome(F, sub.automatic_expression & ~sub.in_state, F.after_expression),
                "  moves withheld by the hold rule": s63.outcome(F, sub.withheld, F.after_expression),
                "v0.6 with mounting assumption": s63.outcome(F, sub.automatic_prior, F.after_prior),
                "v0.7 hold with mounting assumption": s63.outcome(F, kept, F.after_prior)}

    def withheld_reading(sub, kind, margin=PITCH_UM):
        w = policies(sub, kind, margin)["  moves withheld by the hold rule"]
        return w, read(w["moved"], w["improved"], w["worsened"], w["harmed"])

    counts = []
    groupings = [("all", None)] + [(c, c) for c in ("case_kind", "case", "mouse", "group", "reference_relation_reflected")]
    for kind in KINDS:
        for margin in (PITCH_UM, 50.0):
            for label, column in groupings:
                for value, sub in ([("all", E)] if column is None else list(E.groupby(column, sort=False))):
                    for policy, o in policies(sub, kind, margin).items():
                        counts.append(dict(error=kind, margin_um=margin, split=label, value=value, policy=policy, in_state=int(sub.in_state.sum()), **o))
    C = pd.DataFrame(counts)
    C.to_csv(out / "counts.csv", index=False, encoding="utf-8")

    W = E[E.withheld].copy()
    for kind in KINDS:
        delta = W[f"expression_{kind}"] - W[f"before_{kind}"]
        W[f"effect_{kind}"] = np.where(delta < -PITCH_UM, "improved", np.where(delta > PITCH_UM, "worsened", "within margin"))
    W.to_csv(out / "withheld_moves.csv", index=False, encoding="utf-8")

    readings, loo = {}, []
    for kind in KINDS:
        w, readings[kind] = withheld_reading(E, kind)
        for m in expected:
            wm, rm = withheld_reading(E[E.mouse != m], kind)
            loo.append(dict(error=kind, mouse_left_out=m, withheld=wm["moved"], improved=wm["improved"], worsened=wm["worsened"],
                            repaired=wm["repaired"], harmed=wm["harmed"], reading=rm))
    L = pd.DataFrame(loo)
    L.to_csv(out / "leave_one_mouse_out.csv", index=False, encoding="utf-8")
    final = readings["as_given"] if readings["as_given"] == readings["side_tolerant"] else "unresolved (depends on the side assignment of the reference)"

    ok = E.error.eq("") if "error" in E else pd.Series(True, index=E.index)
    held = s63.boolean(E.held_option) if "held_option" in E else pd.Series(False, index=E.index)
    identical = s63.boolean(E.option_identical) if "option_identical" in E else pd.Series(False, index=E.index)
    check = (f"option check: 'gross_held' reported on {int(held.sum())} placements, withheld by the tabulated policy {int(E.withheld.sum())}, "
             f"the same placements: {bool((held == E.withheld).all())}; outside them the option changed {int((ok & ~held & ~identical).sum())} "
             f"of {int((ok & ~held).sum())} audits; held with change 'gross_held': {bool(E.change_option[held].eq('gross_held').all()) if held.any() else 'n/a'}")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["policy", "in_state", "n", "moved", "improved", "worsened", "repaired", "harmed", "gross_before", "gross_after"]
    lines = [f"Stage 2 of the hold rule: {len(E)} placements, {E.groupby(['mouse', 'ka', 'kb']).ngroups} pairs, {E.mouse.nunique()} mice, {len(S)} sections.",
             f"audits that raised an error (counted as no move): {int((~ok).sum())}; assessable: {int(s63.boolean(E.assessable).sum()) if 'assessable' in E else 0}",
             f"midline of the template (coordinate units): {midline:.1f} ({int(central.sum())} spots labelled 10Sp; median of all spots {np.median(xs):.1f})",
             f"rigid floor of the pairs, um: median {E.rigid_floor_um.median():.0f}, range {E.rigid_floor_um.min():.0f}-{E.rigid_floor_um.max():.0f}; "
             f"pairs whose reference relation is a reflection: {int(E.drop_duplicates(['mouse', 'ka', 'kb']).reference_relation_reflected.sum())}",
             f"placements in the state: {int(E.in_state.sum())}; chirality verdicts: {E.chirality.value_counts().to_dict() if 'chirality' in E else {}}", ""]
    for kind in KINDS:
        sub = C[(C.error == kind) & (C.margin_um == PITCH_UM)]
        lines += [f"== error {kind.replace('_', ' ')}; improved / worsened beyond {PITCH_UM:.0f} um; gross above {GROSS_UM:.0f} um ==",
                  sub[sub.split == "all"][show].to_string(index=False), "",
                  "moves withheld by the hold rule, by kind of input, case, mouse, group and reference relation",
                  sub[(sub.split != "all") & sub.policy.str.contains("withheld")][["split", "value"] + show[1:]].to_string(index=False), ""]
        w, _ = withheld_reading(E, kind)
        lines.append(f"reading ({kind.replace('_', ' ')}): withheld {w['moved']}, improved {w['improved']}, worsened {w['worsened']}, "
                     f"repaired {w['repaired']}, harmed {w['harmed']} -> {readings[kind]}")
        w50, r50 = withheld_reading(E, kind, 50.0)
        lines.append(f"  with a margin of 50 um: improved {w50['improved']}, worsened {w50['worsened']} -> {r50}")
        aligner = E[E.case_kind == "aligner output"]
        wa, ra = withheld_reading(aligner, kind)
        lines.append(f"  aligner outputs alone: withheld {wa['moved']}, improved {wa['improved']}, worsened {wa['worsened']}, harmed {wa['harmed']}"
                     + (f" -> {ra}" if wa["moved"] >= 10 else " (fewer than 10: no separate reading)"))
        lm = L[L.error == kind]
        lines += [f"  one mouse left out: {lm.reading.value_counts().to_dict()}", ""]
    lines += [f"RESULT by the plan: {final}", "", check]
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--visium-table", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--expect", type=int, nargs=2, default=(22127, 9755), metavar=("GENES", "SPOTS"))
    d = sub.add_parser("decide")
    d.add_argument("--prepared", type=Path, required=True)
    d.add_argument("--mouse", required=True)
    d.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--prepared", type=Path, required=True)
    e.add_argument("--decisions", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    {"prepare": prepare, "decide": decide, "evaluate": evaluate}[args.mode](args, parser)


if __name__ == "__main__":
    main()
