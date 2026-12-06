"""Step 09: global pose audit (AlignQC v0.3) on every real alignment, checked against the truth.

DLPFC (36 alignments: PASTE 1.4.0, correct FGW, PASTE2): quality Q = fraction of labelled B spots
with a same-layer A spot within 150 um, relative to the best rigid pose found with labels (step 05).
Allen MERFISH (33 alignments): median error in um against the CCF-registered truth, raw and
symmetry-aware (min over truth and its left-right mirror).
For each alignment: verdict, chirality call, and quality/error before and after taking the
suggested pose. Outputs: results/09_pose_audit_<version>/{dlpfc.csv, allen.csv, summary.txt}
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignqc import __version__ as VERSION, pose_audit, shared_embedding  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / f"09_pose_audit_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
print("AlignQC", VERSION, flush=True)


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return agree.mean()


def audit_row(r):
    p = r["best_pose"]
    return {"current_score": r["current_score"], "best_unmirrored": r["best_unmirrored_score"],
            "best_mirrored": r["best_mirrored_score"], "chirality_gap": r.get("chirality_gap", np.nan),
            "self_symmetry": r.get("self_symmetry", np.nan), "verdict": r["verdict"],
            "change": r.get("change", ""), "chirality": r["chirality"],
            "best_pose": str(tuple(np.round(p[1:], 1).tolist()) + (("mirror",) if p[0] else ()))}


# ------------------------------------------------------------------ DLPFC
H5 = ROOT / "data" / "DLPFC" / "h5ad"
hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
oracle = pd.read_csv(ROOT / "results" / "05_oracle" / "oracle.csv", dtype={"A": str, "B": str}).set_index(["A", "B"])
rows = []
for key, label in [("02_paste", "PASTE 1.4.0"), ("02b_fgw", "FGW correct"), ("02c_paste2", "PASTE2")]:
    pairs = pd.read_csv(ROOT / "results" / key / "pairs.csv", dtype={"A": str, "B": str})
    for _, pr in pairs.iterrows():
        a_id, b_id = pr["A"], pr["B"]
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        z = np.load(ROOT / "results" / key / "pairs" / f"{a_id}_{b_id}.npz")
        xa, xb = z["xa"], z["xb"]
        za, zb = shared_embedding(A, B, na, nb)
        r = pose_audit(za, zb, xa, xb)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        q0, q1 = q_layers(xa, la, xb, lb), q_layers(xa, la, r["best_pose_xb"], lb)
        qo = oracle.loc[(a_id, b_id), "Q_oracle"]
        rows.append({"aligner": label, "A": a_id, "B": b_id, "type": pr["type"], **audit_row(r),
                     "rel_quality_before": q0 / qo, "rel_quality_after": q1 / qo})
        print(rows[-1], flush=True)
dl = pd.DataFrame(rows)
dl.to_csv(OUT / "dlpfc.csv", index=False)

# ------------------------------------------------------------------ Allen MERFISH
BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
P07 = ROOT / "results" / "07_allen_align"
rows = []


def midline_mirror(ref):
    t = cKDTree(ref)
    ms = np.arange(np.percentile(ref[:, 0], 30), np.percentile(ref[:, 0], 70), 20)

    def asym(m):
        r = ref.copy()
        r[:, 0] = 2 * m - r[:, 0]
        return np.median(t.query(r)[0])
    m = ms[np.argmin([asym(m) for m in ms])]
    out = ref.copy()
    out[:, 0] = 2 * m - out[:, 0]
    return out, asym(m)


for _, pr in pd.read_csv(P07 / "pair_list.csv").iterrows():
    a_id, b_id = pr["A"], pr["B"]
    A = ad.read_h5ad(BINS / f"{a_id}.h5ad")
    B = ad.read_h5ad(BINS / f"{b_id}.h5ad")
    keep = ~A.var_names.str.contains("blank", case=False)
    if "gene_symbol" in A.var:
        keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
    A, B = A[:, keep].copy(), B[:, keep].copy()
    za, zb = shared_embedding(A, B, A.obsm["spatial"], B.obsm["spatial"])
    for al in ["paste_1.4.0", "fgw_correct", "paste2"]:
        f = P07 / "aligned" / al / f"{a_id}__{b_id}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        xa, xb, ref = z["xa"], z["xb"], z["xb_ref"]
        mir, asym = midline_mirror(ref)
        r = pose_audit(za, zb, xa, xb)

        def errs(x):
            e, em = np.median(np.linalg.norm(x - ref, axis=1)), np.median(np.linalg.norm(x - mir, axis=1))
            return e, min(e, em), em < e / 3
        e0, s0, sw0 = errs(xb)
        e1, s1, sw1 = errs(r["best_pose_xb"])
        rows.append({"aligner": al, "A": a_id, "B": b_id, "genes_used": int(keep.sum()),
                     "midline_asymmetry_um": asym, **audit_row(r),
                     "error_before": e0, "error_after": e1, "sym_error_before": s0, "sym_error_after": s1,
                     "lr_swapped_before": sw0, "lr_swapped_after": sw1})
        print(rows[-1], flush=True)
al = pd.DataFrame(rows)
al.to_csv(OUT / "allen.csv", index=False)

# ------------------------------------------------------------------ summary
lines = [f"AlignQC {VERSION} pose audit"]
for name, d, before, after, good in [("DLPFC", dl, "rel_quality_before", "rel_quality_after", "higher"),
                                     ("Allen", al, "sym_error_before", "sym_error_after", "lower")]:
    for policy, use in [("apply all", d["verdict"] == "better pose found"), ("apply gross only", d["change"] == "gross")]:
        res = d[after].where(use, d[before])
        better = (res > d[before]) if good == "higher" else (res < d[before])
        worse = (res < d[before]) if good == "higher" else (res > d[before])
        lines.append(f"\n{name} [{policy}]: {len(d)} alignments, pose changed for {int(use.sum())}; "
                     f"improved {int(better.sum())}, worsened {int(worse.sum())}")
        for aligner, g in d.assign(res=res).groupby("aligner"):
            lines.append(f"  {aligner}: median {before} {g[before].median():.3f} -> {g['res'].median():.3f}; "
                         f"mean {g[before].mean():.3f} -> {g['res'].mean():.3f}")
        if name == "Allen":
            raw = d["error_after"].where(use, d["error_before"])
            lines.append(f"  raw median error (all): {d['error_before'].median():.0f} -> {raw.median():.0f} um")
    lines.append(f"  change types: {d['change'].value_counts().to_dict()}")
    lines.append("  chirality gap |best unmirrored - best mirrored|: " + d["chirality_gap"].abs().describe().round(3).to_dict().__repr__())
    lines.append("  self symmetry: " + d["self_symmetry"].describe().round(3).to_dict().__repr__())
    lines.append("  chirality calls: " + d["chirality"].value_counts().to_dict().__repr__())
    lines.append(d.groupby(["aligner", "verdict"]).size().to_string())
if len(al):
    lines.append("\nAllen left-right swaps before audit: %d; flagged 'unverifiable' among them: %d"
                 % (al["lr_swapped_before"].sum(), (al["lr_swapped_before"] & (al["chirality"] == "unverifiable")).sum()))
text = "\n".join(lines)
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n")
print("STEP 09 DONE", flush=True)
