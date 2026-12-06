"""Step 34b: can a simple check also FIX alignments if it is given the same pose search as AlignQC?

AlignQC's correction = pose search scored by its reference-normalised confidence + fixed decision rules
(chirality margin, gross margin, mounting prior; step 18 audits). The simple alternative tested here uses the
identical search engine (_pose_search: both handedness families, 24 rotations, pattern search) but scores a pose
by the raw expression similarity (mean cosine similarity of B spots to the A expression underneath, spots off A's
tissue count as 0) and moves B to the best pose it finds:
  naive_any      move whenever the best pose scores higher than the current one
  naive_tuned    move only if the gain exceeds a threshold chosen WITH the truth (best net outcome over all data;
                 an optimistic upper bound for the simple method)
AlignQC        apply AlignQC's gross corrections (step 18, v0.5 audit incl. mounting prior), as in the paper.
Truth exactly as step 18 (DLPFC nearest-spot layer agreement; Allen pairs raw median error; graph edges median
error after A's best proper fit to the CCF, in um).
Outputs: results/34_baselines/naive/{parts/, naive.csv, summary.txt}
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3d as c3  # noqa: E402
from alignqc import place_pose, shared_embedding  # noqa: E402
from alignqc.core import _pose_search, _profiles, _sim, _unit  # noqa: E402

ROOT = c3.ROOT
OUT = ROOT / "results" / "34_baselines" / "naive"
PARTS = OUT / "parts"
GRAPH_DIR = {"AllenMERFISH": "v0.3.1", "Zhuang-ABCA-3": "v0.3.1", "Zhuang-ABCA-1": "v0.3.1", "mHypothalamus": "v0.4b"}
DL_SETS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
AL_SETS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]
ANGLES, STEPS = tuple(range(0, 360, 15)), ((5, 100), (2, 50), (1, 25))


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return agree.mean()


def naive(za, zb, xa, xb):
    tree, ub = cKDTree(xa), _unit(zb)

    def score(x):
        return float(np.nan_to_num(_sim(ub, _profiles(za, tree, x, 100.0, 250.0)), nan=0.0).mean())
    cur = score(xb)
    s0, p0 = _pose_search(score, xb, False, ANGLES, 3, STEPS, True)
    s1, p1 = _pose_search(score, xb, True, ANGLES, 3, STEPS, False)
    s, p = (s0, p0) if s0 >= s1 else (s1, p1)
    return cur, s, p


def job(task):
    f = PARTS / ("__".join(str(t) for t in task) + ".csv")
    if f.exists():
        return
    kind, rows = task[0], []
    if kind == "dlpfc":
        _, a_id, b_id = task
        H5 = ROOT / "data" / "DLPFC" / "h5ad"
        hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        za, zb = shared_embedding(A, B, na, nb)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        for k in DL_SETS:
            fz = ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz"
            if not fz.exists():
                continue
            z = np.load(fz)
            xa, xb = z["xa"], z["xb"]
            cur, s, p = naive(za, zb, xa, xb)
            rows.append({"dataset": "DLPFC", "aligner": k, "A": a_id, "B": b_id, "naive_current": cur, "naive_best": s,
                         "naive_mirror": p[0], "naive_deg": p[1], "naive_shift": float(np.hypot(p[2], p[3])),
                         "naive_truth": q_layers(xa, la, place_pose(xb, p), lb)})
    elif kind == "allen":
        _, a_id, b_id = task
        BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
        A, B = ad.read_h5ad(BINS / f"{a_id}.h5ad"), ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        za, zb = shared_embedding(A, B, A.obsm["spatial"], B.obsm["spatial"])
        for k in AL_SETS:
            fz = ROOT / "results" / "07_allen_align" / "aligned" / k / f"{a_id}__{b_id}.npz"
            if not fz.exists():
                continue
            z = np.load(fz)
            xa, xb, ref = z["xa"], z["xb"], z["xb_ref"]
            cur, s, p = naive(za, zb, xa, xb)
            rows.append({"dataset": "Allen pairs", "aligner": k, "A": a_id, "B": b_id, "naive_current": cur,
                         "naive_best": s, "naive_mirror": p[0], "naive_deg": p[1], "naive_shift": float(np.hypot(p[2], p[3])),
                         "naive_truth": np.median(np.linalg.norm(place_pose(xb, p) - ref, axis=1))})
    else:
        _, ds, name, i, j = task
        sec = c3.sections(ds)
        A, B = c3.load(ds, sec, i), c3.load(ds, sec, j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        z = np.load(ROOT / "results" / f"16_graph_{ds}_{GRAPH_DIR[ds]}" / "edges" / f"{name}__{i:03d}_{j:03d}.npz")
        u = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0
        za, zb = shared_embedding(A, B, na, nb)
        xb = c3.apply((z["R_raw"], z["t_raw"]), nb)
        cur, s, p = naive(za, zb, na, xb)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
        x1 = c3.apply(GA, place_pose(xb, p))
        rows.append({"dataset": ds, "aligner": name, "A": i, "B": j, "naive_current": cur, "naive_best": s,
                     "naive_mirror": p[0], "naive_deg": p[1], "naive_shift": float(np.hypot(p[2], p[3])) / u,
                     "naive_truth": np.median(np.linalg.norm(x1 - B.obsm["spatial_ref"], axis=1)) / u})
    pd.DataFrame(rows).to_csv(f, index=False)
    print(task, "done", flush=True)


def outcome(before, after, higher):
    before, after, higher = np.asarray(before, float), np.asarray(after, float), np.asarray(higher, bool)
    better = np.where(higher, after > before + 0.02, after < before - 50)
    worse = np.where(higher, after < before - 0.02, after > before + 50)
    return better, worse


def stats():
    n = pd.concat([pd.read_csv(f, dtype={"A": str, "B": str}) for f in sorted(PARTS.glob("*.csv"))], ignore_index=True)
    a = pd.read_csv(ROOT / "results" / "18_calibration_v0.5" / "audits.csv", dtype={"A": str, "B": str})
    d = a.merge(n, on=["dataset", "aligner", "A", "B"], how="inner")
    hi = d.truth_higher_is_better.astype(bool)
    d["gain"] = d.naive_best - d.naive_current
    d["qc_after"] = np.where(d.change == "gross", d.truth_after, d.truth_before)
    orc = pd.read_csv(ROOT / "results" / "05_oracle" / "oracle.csv", dtype={"A": str, "B": str}).set_index(["A", "B"])
    d["fail_thr"] = [0.7 * orc.loc[(r.A, r.B), "Q_oracle"] if r.dataset == "DLPFC" else 500.0 for r in d.itertuples()]
    d["failed_before"] = np.where(hi, d.truth_before < d.fail_thr, d.truth_before > d.fail_thr)  # DLPFC: rel. quality < 0.7
    L = [f"Step 34b: correction by AlignQC vs pose search on raw expression similarity, {len(d)} alignments"]

    def policy(after, label, moved):
        b, w = outcome(d.truth_before, after, hi)
        fa = np.where(hi, after < d.fail_thr, after > d.fail_thr)
        L.append(f"  {label:34s} moved {int(moved.sum()):4d}  improved {int((b & moved).sum()):4d}  "
                 f"worsened {int((w & moved).sum()):4d}  failures {int(d.failed_before.sum())} -> {int(fa.sum())}")
        return b & moved, w & moved, fa
    res = {}
    res["alignqc"] = policy(d.qc_after, "AlignQC (gross corrections)", d.change == "gross")
    mv = d.gain > 1e-9
    res["naive_any"] = policy(np.where(mv, d.naive_truth, d.truth_before), "Raw similarity, move if better", mv)
    best_t, best_net = None, -1e9
    for t in np.unique(np.r_[0, d.gain.clip(lower=0)]):
        m = d.gain > t
        b, w = outcome(d.truth_before, np.where(m, d.naive_truth, d.truth_before), hi)
        net = int((b & m).sum()) - int((w & m).sum())
        if net > best_net:
            best_t, best_net = t, net
    mv = d.gain > best_t
    res["naive_tuned"] = policy(np.where(mv, d.naive_truth, d.truth_before),
                                f"Raw similarity, threshold {best_t:.3f} (tuned on truth)", mv)
    d["naive_tuned_move"] = mv
    d["naive_tuned_threshold"] = best_t
    for ds, g in d.groupby("dataset"):
        h = g.truth_higher_is_better.astype(bool)
        L.append(f"\n{ds}: n {len(g)}")
        for nm, after, moved in (("AlignQC", g.qc_after, g.change == "gross"),
                                 ("raw, move if better", np.where(g.gain > 1e-9, g.naive_truth, g.truth_before), g.gain > 1e-9),
                                 ("raw, tuned", np.where(g.gain > best_t, g.naive_truth, g.truth_before), g.gain > best_t)):
            b, w = outcome(g.truth_before, after, h)
            L.append(f"  {nm:22s} moved {int(moved.sum()):4d} improved {int((b & moved).sum()):4d} worsened {int((w & moved).sum()):4d}"
                     f"  median truth {g.truth_before.median():.3f} -> {np.median(after):.3f}")
    d.to_csv(OUT / "naive.csv", index=False)
    text = "\n".join(L)
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats()
        sys.exit(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = [("dlpfc", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype=str).itertuples()]
    tasks += [("allen", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "07_allen_align" / "pair_list.csv", dtype=str).itertuples()]
    for ds in GRAPH_DIR:
        ed = pd.read_csv(ROOT / "results" / f"16_graph_{ds}_{GRAPH_DIR[ds]}" / "edges.csv")
        tasks += [("edge", ds, r.aligner, int(r.i), int(r.j)) for r in ed.itertuples()]
    print(len(tasks), "tasks", flush=True)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(job, tasks):
            pass
    stats()
    print("STEP 34B DONE", flush=True)
