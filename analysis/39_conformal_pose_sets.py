"""Step 39: exploratory conformal pose sets, including collection-held-out sensitivity.

    python analysis/39_conformal_pose_sets.py [n_workers]     candidates for every alignment (cached), then stats
    python analysis/39_conformal_pose_sets.py stats           statistics + figure from the cache
    python analysis/39_conformal_pose_sets.py grouped         collection-held-out summaries from retained candidates

Alignments: the 1,407 real alignments of steps 18/34b (DLPFC 72, Allen pairs 66, graph edges of Allen 432,
Zhuang sagittal 171, Zhuang coronal 576, hypothalamus 90 - the last against a per-section centred reference
layout, so its 'error' is a reference deviation, reported separately).
For each alignment and each scorer (AlignQC reference-normalised score; raw expression similarity), all
distinct local optima of the pose score are found (alignqc.posesets.pose_candidates) and every candidate is
evaluated against the truth: DLPFC layer agreement relative to the label oracle (loss = 1 - relative
quality), otherwise median distance to the reference (um; no mirror tolerance, so true handedness counts).
Nonconformity = best score - score of the truth-closest candidate. The threshold q is calibrated by split
conformal prediction at alpha = 0.1 and 0.2:
  LODO   calibrate on all other datasets, test on the held-out one (shift between datasets/platforms)
  split  random 50/50 split of dependent alignment rows, 200 repeats (descriptive, not independent animals)
Reported: coverage (set contains the truth-closest candidate), set size, decision rates (keep / correct /
ambiguous) and outcomes of the automatic corrections (improved / worsened: > 0.02 relative quality or > 50 um).
Outputs: results/39_conformal/. Historical summaries are retained; grouped summaries keep all Allen outputs
in the same fold. Harm is reported both per evaluated output and conditional on an accepted move.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
LOCAL = Path("D:/lizhenhan/scripts")  # common3d with the project's data paths
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(1, str(LOCAL if LOCAL.exists() else HERE))
import common3d as c3  # noqa: E402
from poisest import place_pose, shared_embedding  # noqa: E402
from poisest.posesets import conformal_threshold, pose_candidates, risk_controlled_margin  # noqa: E402

ROOT = c3.ROOT
OUT = ROOT / "results" / "39_conformal"
PARTS = OUT / "parts"
GRAPH_DIR = {"AllenMERFISH": "v0.3.1", "Zhuang-ABCA-3": "v0.3.1", "Zhuang-ABCA-1": "v0.3.1", "mHypothalamus": "v0.4b"}
DL_SETS = ["02_paste", "02b_fgw", "02c_paste2", "02d_moscot", "02e_stalign", "02f_slat"]
AL_SETS = ["paste_1.4.0", "fgw_correct", "paste2", "moscot", "stalign", "slat"]
DSN = {"DLPFC": "DLPFC", "Allen pairs": "Allen pairs", "AllenMERFISH": "Allen 3D edges",
       "Zhuang-ABCA-3": "Zhuang sagittal", "Zhuang-ABCA-1": "Zhuang coronal", "mHypothalamus": "Hypothalamus*"}


def q_layers(xa, la, xb, lb, match_um=150.0):
    ok_a, ok_b = pd.notna(la), pd.notna(lb)
    d, j = cKDTree(xa[ok_a]).query(xb[ok_b], distance_upper_bound=match_um)
    hit = np.isfinite(d)
    agree = np.zeros(ok_b.sum(), bool)
    agree[hit] = la[ok_a][j[hit]] == lb[ok_b][hit]
    return agree.mean()


def candidate_rows(meta, za, zb, xa, xb, loss):
    rows = []
    for scorer in ("reference", "raw"):
        for k, c in enumerate(pose_candidates(za, zb, xa, xb, scorer=scorer)):
            m, deg, dx, dy = c["pose"]
            rows.append({**meta, "scorer": scorer, "cand": k, "mirror": bool(m), "deg": deg, "dx": dx, "dy": dy,
                         "score": c["score"], "is_current": bool(c["is_current"]), "loss": loss(place_pose(xb, c["pose"]))})
        rows.append({**meta, "scorer": scorer, "cand": -1, "mirror": False, "deg": 0.0, "dx": 0.0, "dy": 0.0,
                     "score": np.nan, "is_current": True, "loss": loss(xb)})  # the input placement itself
    return rows


def job(task):
    f = PARTS / ("__".join(str(t) for t in task) + ".csv")
    if f.exists():
        return
    rows = []
    if task[0] == "dlpfc":
        _, a_id, b_id = task
        H5 = ROOT / "data" / "DLPFC" / "h5ad"
        hvg = (ROOT / "results" / "02_paste" / "hvg.txt").read_text().split()
        A = ad.read_h5ad(H5 / f"{a_id}.h5ad")[:, hvg].copy()
        B = ad.read_h5ad(H5 / f"{b_id}.h5ad")[:, hvg].copy()
        na, nb = A.obsm["spatial"] * A.uns["microns_per_pixel"], B.obsm["spatial"] * B.uns["microns_per_pixel"]
        za, zb = shared_embedding(A, B, na, nb)
        la, lb = np.asarray(A.obs["layer"], dtype=object), np.asarray(B.obs["layer"], dtype=object)
        qo = pd.read_csv(ROOT / "results" / "05_oracle" / "oracle.csv", dtype={"A": str, "B": str}) \
            .set_index(["A", "B"]).loc[(a_id, b_id), "Q_oracle"]
        for k in DL_SETS:
            fz = ROOT / "results" / k / "pairs" / f"{a_id}_{b_id}.npz"
            if fz.exists():
                z = np.load(fz)
                xa = z["xa"]
                rows += candidate_rows({"dataset": "DLPFC", "aligner": k, "A": a_id, "B": b_id}, za, zb, xa, z["xb"],
                                       lambda x: 1.0 - q_layers(xa, la, x, lb) / qo)
    elif task[0] == "allen":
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
            if fz.exists():
                z = np.load(fz)
                ref = z["xb_ref"]
                rows += candidate_rows({"dataset": "Allen pairs", "aligner": k, "A": a_id, "B": b_id}, za, zb, z["xa"],
                                       z["xb"], lambda x: float(np.median(np.linalg.norm(x - ref, axis=1))))
    else:
        _, ds, i, j = task
        sec = c3.sections(ds)
        A, B = c3.load(ds, sec, i), c3.load(ds, sec, j)
        na, nb = A.obsm["spatial"], B.obsm["spatial"]
        u = float(sec["units_per_um"].iloc[0]) if "units_per_um" in sec else 1.0
        za, zb = shared_embedding(A, B, na, nb)
        GA = c3.fit_rigid(na, A.obsm["spatial_ref"], allow_reflection=False)
        ref = B.obsm["spatial_ref"]
        for k in c3.ALIGNERS:
            fz = ROOT / "results" / f"16_graph_{ds}_{GRAPH_DIR[ds]}" / "edges" / f"{k}__{i:03d}_{j:03d}.npz"
            if fz.exists():
                z = np.load(fz)
                xb = c3.apply((z["R_raw"], z["t_raw"]), nb)
                rows += candidate_rows({"dataset": ds, "aligner": k, "A": str(i), "B": str(j)}, za, zb, na, xb,
                                       lambda x: float(np.median(np.linalg.norm(c3.apply(GA, x) - ref, axis=1))) / u)
    pd.DataFrame(rows).to_csv(f, index=False)
    print(task, "done", flush=True)


# ------------------------------------------------------------------ statistics
def per_alignment(C):
    """One row per (alignment, scorer): nonconformity and what each threshold would do."""
    out = []
    for key, g in C.groupby(["dataset", "aligner", "A", "B", "scorer"], sort=False):
        inp = g[g.cand == -1].iloc[0]
        g = g[g.cand >= 0].sort_values("score", ascending=False)
        best = g.score.max()
        orc = g.loc[g.loss.idxmin()]
        top, cur = g.iloc[0], g[g.is_current]
        dl = 0.02 if key[0] == "DLPFC" else 50.0
        gain = -np.inf if top.is_current else top.score - (cur.score.max() if len(cur) else -np.inf)
        out.append({"gain": gain, "harmful": top.loss > inp.loss + dl, "helpful": top.loss < inp.loss - dl,
                    "loss_best": top.loss,
                    "dataset": key[0], "aligner": key[1], "A": key[2], "B": key[3], "scorer": key[4],
                    "n_cand": len(g), "nc": best - orc.score, "loss_input": inp.loss, "loss_oracle": orc.loss,
                    "gaps": list(best - g.score), "losses": list(g.loss), "current": list(g.is_current)})
    return pd.DataFrame(out)


def evaluate(T, q):
    """Apply threshold q to test alignments T."""
    r = []
    for t in T.itertuples():
        gaps, losses, cur = np.array(t.gaps), np.array(t.losses), np.array(t.current)
        inset = gaps <= q + 1e-12
        oracle_in = bool(inset[np.argmin(losses)])
        n = int(inset.sum())
        decision = ("keep" if cur[inset][0] else "correct") if n == 1 else "ambiguous"
        after = losses[np.argmax(inset)] if decision == "correct" else t.loss_input
        dl = 0.02 if t.dataset == "DLPFC" else 50.0
        r.append({"covered": oracle_in, "size": n, "decision": decision,
                  "improved": decision == "correct" and after < t.loss_input - dl,
                  "worsened": decision == "correct" and after > t.loss_input + dl,
                  "failed_before": t.loss_input > (0.3 if t.dataset == "DLPFC" else 500),
                  "failed_after": after > (0.3 if t.dataset == "DLPFC" else 500)})
    return pd.DataFrame(r)


def summarise(E):
    return {"n": len(E), "coverage": E.covered.mean(), "mean_size": E["size"].mean(),
            "keep": (E.decision == "keep").mean(), "correct": int((E.decision == "correct").sum()),
            "ambiguous": (E.decision == "ambiguous").mean(), "improved": int(E.improved.sum()),
            "worsened": int(E.worsened.sum()), "failed_before": int(E.failed_before.sum()),
            "failed_after": int(E.failed_after.sum())}


def mondrian_stats(P, alpha=0.1):
    """Pose sets with thresholds calibrated separately per tissue-symmetry bin (Mondrian conformal).

    self_symmetry (how well B's own mirror image fits B; label-free) comes from the step-18 audits."""
    audit_path = ROOT / "results/18_calibration_v0.5/audits.csv"
    if not audit_path.exists():
        audit_path = ROOT / "results/v0.5_legacy/18_calibration_v0.5/audits.csv"
    a = pd.read_csv(audit_path, dtype={"A": str, "B": str})
    a["dataset"] = a.dataset.replace({"Allen pairs": "Allen pairs"})
    key = ["dataset", "aligner", "A", "B"]
    S = P[P.scorer == "reference"].merge(a[key + ["self_symmetry"]].drop_duplicates(key), on=key, how="left")
    S["bin"] = pd.cut(S.self_symmetry, [-np.inf, 0.8, 0.9, np.inf], labels=["<0.8", "0.8-0.9", ">=0.9"])
    rows = []
    for ds in DSN:
        cal, test = S[(S.dataset != ds) & (S.dataset != "mHypothalamus")], S[S.dataset == ds]
        if test.empty:
            continue
        parts = []
        for b, tb in test.groupby("bin", observed=True):
            q = conformal_threshold(cal[cal.bin == b].nc, alpha)
            e = evaluate(tb, q)
            e["bin"] = b
            parts.append(e)
        E = pd.concat(parts)
        rows.append({"alpha": alpha, "scorer": "reference, per symmetry bin", "held_out": DSN[ds], **summarise(E)})
    return pd.DataFrame(rows), S[["dataset", "bin"]].value_counts().sort_index()


def crc_eval(T, m):
    mv = T.gain >= m
    fail = lambda loss, ds: loss > np.where(ds == "DLPFC", 0.3, 500)  # noqa: E731
    after = np.where(mv, T.loss_best, T.loss_input)
    return {"n": len(T), "margin": m, "moves": int(mv.sum()), "improved": int((mv & T.helpful).sum()),
            "worsened": int((mv & T.harmful).sum()), "harm_rate": float((mv & T.harmful).mean()),
            "failed_before": int(fail(T.loss_input, T.dataset).sum()), "failed_after": int(fail(after, T.dataset).sum())}


def crc_stats(P):
    rows, srows = [], []
    for alpha in (0.01, 0.02, 0.05):
        for scorer in ("reference", "raw"):
            S = P[P.scorer == scorer]
            for ds in DSN:
                cal, test = S[S.dataset != ds], S[S.dataset == ds]
                if test.empty:
                    continue
                if ds != "mHypothalamus":
                    cal = cal[cal.dataset != "mHypothalamus"]
                m = risk_controlled_margin(cal.gain, cal.harmful, alpha)
                rows.append({"alpha": alpha, "scorer": scorer, "held_out": DSN[ds], **crc_eval(test, m)})
            S2 = S[S.dataset != "mHypothalamus"].reset_index(drop=True)
            rng = np.random.default_rng(1)
            for rep in range(200):
                perm = rng.permutation(len(S2))
                cal, test = S2.iloc[perm[: len(S2) // 2]], S2.iloc[perm[len(S2) // 2:]]
                m = risk_controlled_margin(cal.gain, cal.harmful, alpha)
                srows.append({"alpha": alpha, "scorer": scorer, "rep": rep, **crc_eval(test, m)})
            fixed = S2.gain >= 0.1 if scorer == "reference" else None
            if fixed is not None and alpha == 0.01:
                rows.append({"alpha": np.nan, "scorer": "reference, fixed margin 0.1", "held_out": "all (no hypothalamus)",
                             **crc_eval(S2, 0.1)})
    return pd.DataFrame(rows), pd.DataFrame(srows)



def stats():
    parts = sorted(PARTS.glob("*.csv"))
    C = (pd.concat([pd.read_csv(f, dtype={"A": str, "B": str}) for f in parts], ignore_index=True)
         if parts else pd.read_csv(OUT / "candidates.csv", dtype={"A": str, "B": str}))
    C.to_csv(OUT / "candidates.csv", index=False)
    P = per_alignment(C)
    rows, srows = [], []
    for alpha in (0.1, 0.2):
        for scorer in ("reference", "raw"):
            S = P[P.scorer == scorer]
            for ds in DSN:
                cal, test = S[S.dataset != ds], S[S.dataset == ds]
                if test.empty:
                    continue
                if ds != "mHypothalamus":
                    cal = cal[cal.dataset != "mHypothalamus"]  # its reference is not an anatomical truth
                q = conformal_threshold(cal.nc, alpha)
                rows.append({"alpha": alpha, "scorer": scorer, "held_out": DSN[ds], "q": q, **summarise(evaluate(test, q))})
            rng = np.random.default_rng(0)
            S2 = S[S.dataset != "mHypothalamus"].reset_index(drop=True)
            for rep in range(200):
                perm = rng.permutation(len(S2))
                cal, test = S2.iloc[perm[: len(S2) // 2]], S2.iloc[perm[len(S2) // 2:]]
                q = conformal_threshold(cal.nc, alpha)
                srows.append({"alpha": alpha, "scorer": scorer, "rep": rep, "q": q, **summarise(evaluate(test, q))})
    L = pd.DataFrame(rows)
    Sp = pd.DataFrame(srows)
    R, Rs = crc_stats(P)
    M, bins = mondrian_stats(P)
    M.to_csv(OUT / "mondrian_lodo.csv", index=False)
    R.to_csv(OUT / "crc_lodo.csv", index=False)
    Rs.to_csv(OUT / "crc_split.csv", index=False)
    P.drop(columns=["gaps", "losses", "current"]).to_csv(OUT / "alignments.csv", index=False)
    L.to_csv(OUT / "lodo.csv", index=False)
    Sp.to_csv(OUT / "split.csv", index=False)
    pd.set_option("display.width", 250)
    agg = Sp.groupby(["alpha", "scorer"]).agg(q=("q", "median"), coverage=("coverage", "mean"),
                                              coverage_min=("coverage", "min"), size=("mean_size", "mean"),
                                              ambiguous=("ambiguous", "mean"), correct=("correct", "mean"),
                                              improved=("improved", "mean"), worsened=("worsened", "mean")).round(3)
    text = (f"Step 39: exploratory conformal pose sets on {P[P.scorer == 'reference'].shape[0]} alignments "
            f"(median candidates per alignment: reference {P[P.scorer == 'reference'].n_cand.median():.0f}, "
            f"raw {P[P.scorer == 'raw'].n_cand.median():.0f})\n\nleave-one-dataset-out (* = reference deviation):\n"
            + L.round(3).to_string(index=False) + "\n\nrandom 50/50 splits (200 repeats, without hypothalamus):\n"
            + agg.to_string()
            + "\n\npose sets calibrated per tissue-symmetry bin (alpha 0.1), leave-one-dataset-out:\n"
            + M.round(3).to_string(index=False) + "\n" + bins.to_string()
            + "\n\nconformal risk control of harmful automatic corrections, leave-one-dataset-out:\n"
            + R.round(4).to_string(index=False)
            + "\n\nconformal risk control, random 50/50 splits (200 repeats, without hypothalamus):\n"
            + Rs.groupby(["alpha", "scorer"]).agg(margin=("margin", "median"), harm_rate=("harm_rate", "mean"),
                                                  harm_rate_p95=("harm_rate", lambda v: v.quantile(0.95)),
                                                  moves=("moves", "mean"), improved=("improved", "mean"),
                                                  worsened=("worsened", "mean")).round(4).to_string())
    print(text, flush=True)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    plot(L, Sp, R, Rs, M)


def grouped_stats():
    """Recalibrate cached candidates with all outputs from one collection held out.

    No aligner, embedding or pose search is rerun. These development collections
    have few animals and different distributions; this is a sensitivity analysis,
    not a proof of exchangeability or an animal-population guarantee.
    """
    C = pd.read_csv(OUT / "candidates.csv", dtype={"A": str, "B": str})
    P = per_alignment(C)
    P = P[P.dataset.ne("mHypothalamus")].copy()
    key = ["dataset", "aligner", "A", "B"]
    audits = ROOT / "results/18_calibration_v0.5/audits.csv"
    if not audits.exists():
        audits = ROOT / "results/v0.5_legacy/18_calibration_v0.5/audits.csv"
    A = pd.read_csv(audits, dtype={"A": str, "B": str})
    P = P.merge(A[key + ["self_symmetry"]], on=key, how="left", validate="many_to_one")
    assert len(P) == 2634 and P.self_symmetry.notna().all()
    assert not P.duplicated(key + ["scorer"]).any()
    P["collection"] = P.dataset.replace({"Allen pairs": "Allen", "AllenMERFISH": "Allen"})
    P["bin"] = pd.cut(P.self_symmetry, [-np.inf, .8, .9, np.inf], labels=["<0.8", "0.8-0.9", ">=0.9"], right=False)
    pose_rows, risk_rows, bin_rows = [], [], []
    for scorer, S in P.groupby("scorer"):
        for collection, test in S.groupby("collection"):
            cal = S[S.collection.ne(collection)]
            assert set(cal.collection).isdisjoint(set(test.collection))
            for alpha in (.1, .2):
                q = conformal_threshold(cal.nc, alpha)
                pose_rows.append(dict(scorer=scorer, held_out=collection, alpha=alpha,
                                      policy="pooled", q=q, **summarise(evaluate(test, q))))
                if scorer == "reference":
                    evaluations = []
                    for b, tb in test.groupby("bin", observed=True):
                        cb = cal[cal.bin.eq(b)]
                        qb = conformal_threshold(cb.nc, alpha)
                        bin_rows.append(dict(held_out=collection, alpha=alpha, symmetry_bin=b,
                                             n_calibration=len(cb), n_test=len(tb), q=qb))
                        evaluations.append(evaluate(tb, qb))
                    pose_rows.append(dict(scorer=scorer, held_out=collection, alpha=alpha,
                                          policy="symmetry bins", q=np.nan,
                                          **summarise(pd.concat(evaluations, ignore_index=True))))
            for alpha in (.01, .02, .05):
                margin = risk_controlled_margin(cal.gain, cal.harmful, alpha)
                outcome = crc_eval(test, margin)
                outcome["harm_among_moves"] = (outcome["worsened"] / outcome["moves"]
                                                 if outcome["moves"] else np.nan)
                risk_rows.append(dict(scorer=scorer, held_out=collection, alpha=alpha, **outcome))
    pose = pd.DataFrame(pose_rows)
    risk = pd.DataFrame(risk_rows)
    pose.to_csv(OUT / "grouped_pose_sets.csv", index=False)
    risk.to_csv(OUT / "grouped_risk.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(OUT / "grouped_bins.csv", index=False)
    print(pose[pose.alpha.eq(.1)].to_string(index=False))
    print(risk[risk.alpha.eq(.01)].to_string(index=False))


def plot(L, Sp, R, Rs, M):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    INK2, GRID, AXIS, CRIT, GOOD = "#52514e", "#e1e0d9", "#c3c2b7", "#d03b3b", "#1baf7a"
    MM = 1 / 25.4
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 6, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42, "axes.titlelocation": "left"})
    col = {"reference": C[0], "raw": C[1]}
    lab = {"reference": "AlignQC score (vs random placements)", "raw": "raw expression similarity"}
    fig, ax = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM), gridspec_kw={"wspace": 0.45, "width_ratios": [1.3, 1, 1]})
    a = L[L.alpha == 0.1]
    names = list(DSN.values())
    y = np.arange(len(names))
    for k, s in enumerate(("reference", "raw")):
        v = a[a.scorer == s].set_index("held_out").reindex(names)
        ax[0].scatter(v.coverage, y + (k - 1) * 0.25, color=col[s], s=18, label=lab[s], zorder=3)
    v = M.set_index("held_out").reindex(names)
    ax[0].scatter(v.coverage, y + 0.25, color=C[2], s=18, marker="D", label="AlignQC, calibrated per symmetry bin", zorder=3)
    ax[0].axvline(0.9, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax[0].set_yticks(y, names)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0.4, 1.02)
    ax[0].set_xlabel("Coverage on the held-out dataset (target 0.9)")
    ax[0].set_title("a  Pose sets, calibrated on the other datasets", fontsize=7)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, -0.48))
    ax[0].grid(axis="x", color=GRID, lw=0.5)
    s10 = Sp[Sp.alpha == 0.1]
    for k, s in enumerate(("reference", "raw")):
        v = s10[s10.scorer == s]
        ax[1].scatter(v.mean_size, v.coverage, color=col[s], s=4, alpha=0.4, lw=0)
    ax[1].axhline(0.9, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax[1].set_xlabel("Mean pose-set size")
    ax[1].set_ylabel("Coverage")
    ax[1].set_title("b  Pose sets, 50/50 splits", fontsize=7)
    ax[1].grid(color=GRID, lw=0.5)
    r = Rs[Rs.alpha == 0.01]
    for k, s in enumerate(("reference", "raw")):
        v = r[r.scorer == s]
        ax[2].bar(k - 0.18, v.improved.mean(), 0.34, color=GOOD)
        ax[2].bar(k + 0.18, v.worsened.mean(), 0.34, color=CRIT)
        ax[2].text(k - 0.18, v.improved.mean(), f"{v.improved.mean():.0f}", ha="center", va="bottom", fontsize=5.5)
        ax[2].text(k + 0.18, v.worsened.mean(), f"{v.worsened.mean():.1f}", ha="center", va="bottom", fontsize=5.5)
    ax[2].set_xticks([0, 1], ["AlignQC", "raw"])
    ax[2].set_ylabel("Automatic corrections per test half")
    ax[2].set_title("c  Risk-controlled correction (alpha 1%)\n     green improved, red worsened", fontsize=7)
    ax[2].grid(axis="y", color=GRID, lw=0.5)
    for e in ("pdf", "png"):
        fig.savefig(OUT / f"fig11_conformal.{e}", dpi=300, bbox_inches="tight")
    print("wrote fig11_conformal", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "grouped":
        grouped_stats()
        sys.exit(0)
    PARTS.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        stats()
        sys.exit(0)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    tasks = [("dlpfc", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "02b_fgw" / "pairs.csv", dtype=str).itertuples()]
    tasks += [("allen", r.A, r.B) for r in pd.read_csv(ROOT / "results" / "07_allen_align" / "pair_list.csv", dtype=str).itertuples()]
    for ds in GRAPH_DIR:
        ed = pd.read_csv(ROOT / "results" / f"16_graph_{ds}_{GRAPH_DIR[ds]}" / "edges.csv")
        tasks += [("edge", ds, int(i), int(j)) for i, j in ed[["i", "j"]].drop_duplicates().itertuples(index=False)]
    print(len(tasks), "tasks", flush=True)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(job, tasks, chunksize=1):
            pass
    stats()
    print("STEP 39 DONE", flush=True)
