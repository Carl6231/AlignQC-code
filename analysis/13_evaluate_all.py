"""Step 13: one consistent evaluation of AlignQC on every real alignment of every aligner.

For each alignment (DLPFC: results/02*/pairs/*.npz; Allen: results/07_allen_align/aligned/*/*.npz):
  - label-free: pair score (mean global confidence + mean local rank) / 2, v0.6 expression-only pose audit (no mounting prior)
  - reference metrics before alignment correction, after the candidate, and after automatic correction:
      DLPFC  relative quality Q / Q_oracle (step 05), nearest-spot layer agreement, handedness
      Allen  median error (um) to the registered CCF reference, raw and symmetry-aware, handedness
All six aligners are required for each listed pair; missing inputs stop before evaluation.
Per-alignment results can resume only with the same version, source root and result schema.
The legacy *_after columns describe candidates, including suggestions that are not applied.
Outputs: results/13_eval_<version>/{dlpfc.csv, allen.csv, summary.txt, fig_main.png}
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alignqc import __version__ as VERSION, pose_audit, shared_embedding, spot_confidence  # noqa: E402
from evaluation_io import pair_catalog, read_cache, require_files, settings, write_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DLPFC_SETS = {"02_paste": "PASTE 1.4.0", "02b_fgw": "PASTE objective (correct solver)", "02c_paste2": "PASTE2",
              "02d_moscot": "moscot", "02e_stalign": "STalign", "02f_slat": "SLAT"}
ALLEN_SETS = {"paste_1.4.0": "PASTE 1.4.0", "fgw_correct": "PASTE objective (correct solver)", "paste2": "PASTE2",
              "moscot": "moscot", "stalign": "STalign", "slat": "SLAT"}


def handed(src, dst):
    U, _, Vt = np.linalg.svd(np.einsum("ni,nj->ij", src - src.mean(0), dst - dst.mean(0)))
    return int(np.sign(np.linalg.det(Vt.T @ U.T)))


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    if not ok_a.any() or not ok_b.any():
        return np.nan
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return agree.mean()


def nn_acc(xa, la, xb, lb):
    _, j = cKDTree(xa).query(xb)
    ok = pd.notna(lb) & pd.notna(la[j])
    return float(np.mean(lb[ok] == la[j][ok])) if ok.any() else np.nan


def label_free(za, zb, xa, xb, native_b):
    r = spot_confidence(za, zb, xa, xb, native_b)
    a = pose_audit(za, zb, xa, xb)
    p = a["best_pose"]
    mean_conf = pd.Series(r["confidence"]).mean()
    mean_local = pd.Series(r["local_rank"]).mean()
    row = {"pair_score": (mean_conf + mean_local) / 2,
           "mean_conf": mean_conf, "mean_local_rank": mean_local,
           "assessable": a["assessable"], "reason": a["reason"],
           "automatic_correction": a["automatic_correction"], "mounting_prior_applied": False,
           "correction_source": "expression" if a["automatic_correction"] else "none",
           "audit_current": a["current_score"], "chirality_gap": a["chirality_gap"],
           "self_symmetry": a["self_symmetry"], "verdict": a["verdict"], "change": a["change"],
           "chirality": a["chirality"], "pose_mirror": bool(p[0]), "pose_deg": p[1], "pose_dx": p[2], "pose_dy": p[3]}
    return row, a["best_pose_xb"]


def midline_mirror(ref):
    t = cKDTree(ref)
    ms = np.arange(np.percentile(ref[:, 0], 30), np.percentile(ref[:, 0], 70), 20)
    if not len(ms):
        ms = [float(np.median(ref[:, 0]))]

    def flip(m):
        r = ref.copy()
        r[:, 0] = 2 * m - r[:, 0]
        return r
    m = ms[np.argmin([np.median(t.query(flip(m))[0]) for m in ms])]
    return flip(m)


def inputs(root):
    pairs = pair_catalog(root / "results/02b_fgw/pairs.csv")
    allen = pair_catalog(root / "results/07_allen_align/pair_list.csv")
    if "type" not in pairs:
        raise ValueError("DLPFC pair catalogue needs its section-separation type")
    needed = [root / "results/02_paste/hvg.txt", root / "results/05_oracle/oracle.csv"]
    for table, folder in ((pairs, "DLPFC/h5ad"), (allen, "AllenMERFISH/bins100")):
        needed += [root / "data" / folder / f"{sid}.h5ad" for sid in set(table.A) | set(table.B)]
    needed += [root / "results" / k / "pairs" / f"{r.A}_{r.B}.npz"
               for r in pairs.itertuples() for k in DLPFC_SETS]
    needed += [root / "results/07_allen_align/aligned" / k / f"{r.A}__{r.B}.npz"
               for r in allen.itertuples() for k in ALLEN_SETS]
    require_files(needed)
    if not (root / "results/02_paste/hvg.txt").read_text().split():
        raise ValueError("empty shared-gene list")
    oracle = pd.read_csv(root / "results/05_oracle/oracle.csv", dtype={"A": str, "B": str})
    if not {"A", "B", "Q_oracle"} <= set(oracle) or oracle.duplicated(["A", "B"]).any():
        raise ValueError("oracle table must have unique A/B pairs and Q_oracle")
    q = oracle.set_index(["A", "B"]).reindex(list(zip(pairs.A, pairs.B))).Q_oracle
    if not (np.isfinite(q) & (q > 0)).all():
        raise ValueError("every DLPFC pair needs a finite positive Q_oracle")
    return pairs, allen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    ROOT = args.data_root.resolve()
    OUT = (args.output or ROOT / "results" / f"13_eval_{VERSION}").resolve()
    pairs, allen_pairs = inputs(ROOT)
    run_settings = settings(ROOT, mounting_prior_enabled=False)
    expected_dl = {(k, r.A, r.B) for r in pairs.itertuples() for k in DLPFC_SETS}
    expected_al = {(k, r.A, r.B) for r in allen_pairs.itertuples() for k in ALLEN_SETS}

    def cached(path, expected):
        metrics = (("nn_acc_before", "nn_acc_after", "nn_acc_after_automatic", "rel_quality_before",
                    "rel_quality_after", "rel_quality_after_automatic") if path.name == "dlpfc.csv" else
                   ("error_before", "error_after", "error_after_automatic", "sym_error_before",
                    "sym_error_after", "sym_error_after_automatic"))
        return read_cache(path, ("set", "A", "B"), expected,
                          ("assessable", "reason", "automatic_correction", "correction_source", "pair_score",
                           "aligner", "verdict", "change", "chirality", "pose_mirror", "chirality_gap", "self_symmetry",
                           "mirrored_before", "mirrored_after", "reference_kind", *metrics),
                          run_settings)

    # Validate both caches before writing either dataset.
    cached(OUT / "dlpfc.csv", expected_dl)
    cached(OUT / "allen.csv", expected_al)
    if OUT.exists() and any(p.name not in {"dlpfc.csv", "allen.csv", "summary.txt", "fig_main.png",
                                          "dlpfc.csv.tmp", "allen.csv.tmp"} for p in OUT.iterdir()):
        raise ValueError("output directory contains unrelated files; choose a separate output")
    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ DLPFC
    H5 = ROOT / "data" / "DLPFC" / "h5ad"
    hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
    oracle = pd.read_csv(ROOT / "results" / "05_oracle" / "oracle.csv", dtype={"A": str, "B": str}).set_index(["A", "B"])

    f_dl = OUT / "dlpfc.csv"
    dl = cached(f_dl, expected_dl)
    done = set(zip(dl.get("set", []), dl.get("A", []), dl.get("B", [])))
    for _, pr in pairs.iterrows():
        a_id, b_id = pr["A"], pr["B"]
        todo = [k for k in DLPFC_SETS if (k, a_id, b_id) not in done]
        if not todo:
            continue
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        za, zb = shared_embedding(A, B, na, nb)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        qo = oracle.loc[(a_id, b_id), "Q_oracle"]
        for k in todo:
            z = np.load(ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz")
            xa, xb = z["xa"], z["xb"]
            row, xb_new = label_free(za, zb, xa, xb, nb)
            mir0 = handed(na, xa) != handed(nb, xb)
            row = {"set": k, "aligner": DLPFC_SETS[k], "A": a_id, "B": b_id, "type": pr["type"], **run_settings, **row,
                   "reference_kind": "manual_cortical_layer_labels",
                   "nn_acc_before": nn_acc(xa, la, xb, lb), "nn_acc_after": nn_acc(xa, la, xb_new, lb),
                   "rel_quality_before": q_layers(xa, la, xb, lb) / qo, "rel_quality_after": q_layers(xa, la, xb_new, lb) / qo,
                   "mirrored_before": mir0, "mirrored_after": mir0 ^ row["pose_mirror"]}
            row["rel_quality_after_automatic"] = row["rel_quality_after"] if row["automatic_correction"] else row["rel_quality_before"]
            row["nn_acc_after_automatic"] = row["nn_acc_after"] if row["automatic_correction"] else row["nn_acc_before"]
            dl = pd.concat([dl, pd.DataFrame([row])], ignore_index=True)
            write_csv(dl, f_dl)
            print({c: (round(v, 3) if isinstance(v, float) else v) for c, v in row.items()}, flush=True)

    # ------------------------------------------------------------------ Allen MERFISH
    BINS = ROOT / "data" / "AllenMERFISH" / "bins100"
    P07 = ROOT / "results" / "07_allen_align"
    f_al = OUT / "allen.csv"
    al = cached(f_al, expected_al)
    done = set(zip(al.get("set", []), al.get("A", []), al.get("B", [])))
    for _, pr in allen_pairs.iterrows():
        a_id, b_id = pr["A"], pr["B"]
        todo = [k for k in ALLEN_SETS if (k, a_id, b_id) not in done]
        if not todo:
            continue
        A = ad.read_h5ad(BINS / f"{a_id}.h5ad")
        B = ad.read_h5ad(BINS / f"{b_id}.h5ad")
        keep = ~np.asarray(A.var_names.str.contains("blank", case=False))
        if "gene_symbol" in A.var:
            keep &= ~A.var["gene_symbol"].astype(str).str.contains("blank", case=False).values
        A, B = A[:, keep].copy(), B[:, keep].copy()
        nb = B.obsm["spatial"]
        za, zb = shared_embedding(A, B, A.obsm["spatial"], nb)
        for k in todo:
            z = np.load(P07 / "aligned" / k / f"{a_id}__{b_id}.npz")
            xa, xb, ref = z["xa"], z["xb"], z["xb_ref"]
            mir = midline_mirror(ref)
            row, xb_new = label_free(za, zb, xa, xb, nb)

            def errs(x):
                e, em = np.median(np.linalg.norm(x - ref, axis=1)), np.median(np.linalg.norm(x - mir, axis=1))
                return e, min(e, em)
            e0, s0 = errs(xb)
            e1, s1 = errs(xb_new)
            mir0 = handed(nb, xb) != handed(nb, ref)
            row = {"set": k, "aligner": ALLEN_SETS[k], "A": a_id, "B": b_id, **run_settings, **row,
                   "reference_kind": "registered_Allen_CCF_coordinates",
                   "error_before": e0, "error_after": e1, "sym_error_before": s0, "sym_error_after": s1,
                   "mirrored_before": mir0, "mirrored_after": mir0 ^ row["pose_mirror"]}
            row["error_after_automatic"] = e1 if row["automatic_correction"] else e0
            row["sym_error_after_automatic"] = s1 if row["automatic_correction"] else s0
            al = pd.concat([al, pd.DataFrame([row])], ignore_index=True)
            write_csv(al, f_al)
            print({c: (round(v, 3) if isinstance(v, float) else v) for c, v in row.items()}, flush=True)

    # ------------------------------------------------------------------ summary
    dl, al = cached(f_dl, expected_dl), cached(f_al, expected_al)
    L = [f"AlignQC {VERSION}: {len(dl)} DLPFC and {len(al)} Allen alignments",
         "Rows share sections, donors and aligners; they are not independent biological replicates.",
         "Pose decisions use expression only; no mounting prior. *_after columns are candidate metrics."]


    def corr(d, x, y, label):
        valid = d[np.isfinite(d[x]) & np.isfinite(d[y])]
        value = (spearmanr(valid[x], valid[y]).statistic
                 if len(valid) > 1 and valid[x].nunique() > 1 and valid[y].nunique() > 1 else np.nan)
        L.append(f"  Spearman({x}, {label}) = {value:.3f} (descriptive; {len(valid)}/{len(d)} evaluable)")


    def auroc(d, failed, label, metric):
        valid = np.isfinite(d["pair_score"]) & np.isfinite(d[metric])
        d, failed = d.loc[valid], failed.loc[valid]
        if 0 < failed.sum() < len(d):
            L.append(f"  {label}: {int(failed.sum())}/{len(d)} failed; AUROC(low pair score -> failed) = "
                     f"{roc_auc_score(failed, -d['pair_score']):.3f}")
        else:
            L.append(f"  {label}: AUROC not evaluable ({len(d)} finite rows; both classes required)")


    for name, d, before, after, higher in [("DLPFC", dl, "rel_quality_before", "rel_quality_after", True),
                                           ("Allen", al, "sym_error_before", "sym_error_after", False)]:
        if d.empty:
            continue
        L.append(f"\n== {name} ==")
        L.append(f"  assessable {int(d.assessable.sum())}/{len(d)}; reasons: {d.loc[~d.assessable, 'reason'].value_counts().to_dict()}")
        corr(d, "pair_score", before, before)
        if name == "DLPFC":
            corr(d, "pair_score", "nn_acc_before", "nn_acc_before")
            auroc(d, d[before] < 0.7, "relative quality < 0.7", before)
        else:
            corr(d, "pair_score", "error_before", "raw median error")
            auroc(d, d[before] > 500, "symmetry-aware median error > 500 um", before)
            auroc(d, d["error_before"] > 500, "raw median error > 500 um", "error_before")
        for policy, use in [("automatic corrections", d["automatic_correction"]),
                            ("all candidates (sensitivity only)", d["assessable"] & (d["verdict"] == "better pose found"))]:
            res = d[after].where(use, d[before])
            better = (res > d[before]) if higher else (res < d[before])
            worse = (res < d[before]) if higher else (res > d[before])
            L.append(f"  [{policy}] changed {int(use.sum())}: improved {int(better.sum())}, worsened {int(worse.sum())}")
            for al_name, g in d.assign(res=res).groupby("aligner"):
                L.append(f"    {al_name:34s} n={len(g):2d}  median {g[before].median():8.3f} -> {g['res'].median():8.3f}")
            if name == "Allen":
                raw = d["error_after"].where(use, d["error_before"])
                L.append(f"    raw median error, all aligners: {d['error_before'].median():.0f} -> {raw.median():.0f} um")
        L.append("  chirality call vs reference (mirrored before audit):")
        L.append("    " + pd.crosstab(d["mirrored_before"], d["chirality"]).to_string().replace("\n", "\n    "))
        L.append(f"    mirrored before {int(d['mirrored_before'].sum())}, after gross corrections "
                 f"{int(d['mirrored_after'].where(d['automatic_correction'], d['mirrored_before']).sum())}")
        L.append(f"  |chirality gap| range {d['chirality_gap'].abs().min():.3f}-{d['chirality_gap'].abs().max():.3f}; "
                 f"self symmetry {d['self_symmetry'].min():.2f}-{d['self_symmetry'].max():.2f}")
    text = "\n".join(L)
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, d, y, ylab, log in [(axes[0], dl, "rel_quality_before", "quality relative to best rigid pose (labels)", False),
                                (axes[1], al, "sym_error_before", "median error, left-right tolerant (um, registered CCF reference)", True)]:
        if d.empty:
            continue
        for al_name, g in d.groupby("aligner"):
            ax.scatter(g["pair_score"], g[y], s=35, label=al_name, edgecolors="white", linewidths=0.5)
        if log:
            ax.set_yscale("log")
        valid = d[np.isfinite(d["pair_score"]) & np.isfinite(d[y])]
        value = (spearmanr(valid["pair_score"], valid[y]).statistic
                 if len(valid) > 1 and valid.pair_score.nunique() > 1 and valid[y].nunique() > 1 else np.nan)
        ax.set_title(f"Spearman = {value:.2f}, evaluable n = {len(valid)}", fontsize=9)
        ax.set_xlabel(f"AlignQC {VERSION} pair score (label-free)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    axes[0].set_title("DLPFC Visium: " + axes[0].get_title(), fontsize=9)
    axes[1].set_title("Allen MERFISH: " + axes[1].get_title(), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_main.png", dpi=150)
    plt.close(fig)
    print("STEP 13 DONE", flush=True)


if __name__ == "__main__":
    main()
