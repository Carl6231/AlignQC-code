"""Step 21b: alignment errors -> wrong brain regions -> wrong region marker genes (Allen MERFISH).

Common practice: a 3D reconstruction is annotated by looking up a reference atlas (Allen CCFv3) at each
reconstructed position, and region marker genes are then found by differential expression. Here the
atlas is the CCF parcellation of the truth positions (parcellation_index of every cell, majority per
100 um bin, Allen-CCF-2020 terms at division and structure level). Each reconstruction of step 16 is
annotated by the label of the nearest truth bin of the same section (within 150 um, else 'outside').

Per reconstruction:
  accuracy          fraction of bins given their true region (division / structure level)
  marker recall     overlap of the top-10 marker genes per region (Welch t, log-normalised expression)
                    with the top-10 found with the true labels, averaged over regions with >= 300 bins
  regions_changed   regions whose top marker gene differs from the truth's
Outputs: results/21b_regions_AllenMERFISH/{metrics.csv, markers_<level>.csv, summary.txt}
"""
import importlib
import sys
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
DATASET = "AllenMERFISH"
sys.argv = [sys.argv[0], DATASET]
import common3d as c3  # noqa: E402
from alignqc import __version__ as VERSION

g16 = importlib.import_module("16_pose_graph")
GRAPH = c3.ROOT / "results" / f"16_graph_{DATASET}_{VERSION}b"
RAW = c3.ROOT / "data" / DATASET / "raw"
OUT = c3.ROOT / "results" / f"21b_regions_{DATASET}_{VERSION}"
OUT.mkdir(parents=True, exist_ok=True)
TERMS = RAW / "parcellation_to_parcellation_term_membership_acronym.csv"
URL = ("https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/metadata/Allen-CCF-2020/20230630/views/"
       "parcellation_to_parcellation_term_membership_acronym.csv")
TOPG, MIN_BINS, R_NB = 10, 300, 150.0

if not TERMS.exists():
    urllib.request.urlretrieve(URL, TERMS)
terms = pd.read_csv(TERMS).set_index("parcellation_index")
print("terms:", list(terms.columns), flush=True)

# ---------------- region label of every bin (majority over its cells; binning exactly as step 06)
meta = pd.read_csv(RAW / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y"],
                   dtype={"cell_label": str}).set_index("cell_label")
rec = pd.read_csv(RAW / "reconstructed_coordinates.csv", usecols=["cell_label", "parcellation_index"],
                  dtype={"cell_label": str}).set_index("cell_label")
cells = meta.join(rec, how="inner")
cells["bin_key"] = (cells["brain_section_label"] + "|" + np.floor(cells["x"] * 1000 / 100).astype(int).astype(str)
                    + "|" + np.floor(cells["y"] * 1000 / 100).astype(int).astype(str))
labels = {}
for level in ("division", "structure"):
    cells[level] = cells["parcellation_index"].map(terms[level]).fillna("unassigned").astype(str)
    labels[level] = cells.groupby("bin_key")[level].agg(lambda s: s.value_counts().index[0])
del meta, rec

sec = c3.sections(DATASET)
N, anchor = len(sec), len(sec) // 2
secs = [c3.load(DATASET, sec, n) for n in range(N)]
truth_lab = {lv: [labels[lv].reindex(s.obs_names).fillna("unassigned").to_numpy() for s in secs] for lv in labels}

# ---------------- reconstructions (as step 16 / 21)
G = c3.fit_rigid(secs[anchor].obsm["spatial"], secs[anchor].obsm["spatial_ref"], allow_reflection=False)
ed = pd.read_csv(GRAPH / "edges.csv")
recon = {"truth": [s.obsm["spatial_ref"] for s in secs]}
recon["rigid_oracle"] = [c3.apply(c3.fit_rigid(s.obsm["spatial"], s.obsm["spatial_ref"], False), s.obsm["spatial"])
                        for s in secs]  # best achievable rigid placement of each section
for name in c3.ALIGNERS:
    T = {}
    for e in ed[ed["aligner"] == name].itertuples():
        z = np.load(GRAPH / "edges" / f"{name}__{e.i:03d}_{e.j:03d}.npz")
        for k in ("raw", "qc", "alt"):
            T[(e.i, e.j, k)] = (z[f"R_{k}"], z[f"t_{k}"])
    g = ed[ed["aligner"] == name]
    P = {"chain_raw": g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "raw")] for i in range(N - 1)}),
         "chain_qc": g16.chain(N, anchor, G, {(i, i + 1): T[(i, i + 1, "qc")] for i in range(N - 1)})}
    e_raw = [(int(e.i), int(e.j), *T[(e.i, e.j, "raw")], 1.0) for e in g.itertuples()]
    e_qc = [(int(e.i), int(e.j), *T[(e.i, e.j, "qc")], g16.weight(e.score_qc)) for e in g.itertuples()]
    e_qc += [(int(e.i), int(e.j), *T[(e.i, e.j, "alt")], g16.weight(e.score_alt)) for e in g.itertuples()
             if e.change == "gross_uncertain"]
    P["graph_robust"] = g16.solve_graph(N, anchor, G, e_raw, P["chain_raw"])
    P["graph_qc"] = g16.solve_graph(N, anchor, G, e_qc, P["chain_qc"])
    for m in g16.METHODS:
        recon[f"{name}|{m}"] = [c3.apply(P[m][n], s.obsm["spatial"]) for n, s in enumerate(secs)]

# ---------------- expression
X = ad.concat(secs, join="inner", merge="same")
sym = X.var["gene_symbol"].astype(str).to_numpy() if "gene_symbol" in X.var else X.var_names.to_numpy()
sc.pp.normalize_total(X, target_sum=1e4)
sc.pp.log1p(X)
E = np.nan_to_num(X.X.toarray() if sparse.issparse(X.X) else np.asarray(X.X))
S1, S2 = E.sum(0), (E ** 2).sum(0)
n_tot = len(E)


def markers(lab, regions):
    """Top-TOPG genes per region by Welch t (region vs rest)."""
    out = {}
    for r in regions:
        m = lab == r
        k = m.sum()
        if k < 30:
            out[r] = []
            continue
        a1, a2 = E[m].sum(0), (E[m] ** 2).sum(0)
        mu1, mu0 = a1 / k, (S1 - a1) / (n_tot - k)
        v1 = a2 / k - mu1 ** 2
        v0 = (S2 - a2) / (n_tot - k) - mu0 ** 2
        t = (mu1 - mu0) / np.sqrt(v1 / k + v0 / (n_tot - k) + 1e-12)
        out[r] = list(np.argsort(-t)[:TOPG])
    return out


rows, mk_tables = [], {lv: {} for lv in truth_lab}
true_flat = {lv: np.concatenate(truth_lab[lv]) for lv in truth_lab}
regions = {lv: [r for r, c in pd.Series(true_flat[lv]).value_counts().items() if c >= MIN_BINS and r != "unassigned"]
           for lv in truth_lab}
true_mk = {lv: markers(true_flat[lv], regions[lv]) for lv in truth_lab}
err = pd.read_csv(GRAPH / "sections.csv")
for key, xs in recon.items():
    emed = {"truth": 0.0, "rigid_oracle": float(err["floor_um"].median())}
    row = {"reconstruction": key, "median_error_um": emed.get(key, float(err[key].median()) if key in err else np.nan)}
    for lv in truth_lab:
        lab = []
        for n in range(N):
            d, j = cKDTree(recon["truth"][n]).query(xs[n], distance_upper_bound=R_NB)
            ok = np.isfinite(d)
            l = np.full(len(xs[n]), "outside", dtype=object)
            l[ok] = truth_lab[lv][n][j[ok]]
            lab.append(l)
        lab = np.concatenate(lab)
        mk = markers(lab, regions[lv])
        rec_ = [len(set(mk[r]) & set(true_mk[lv][r])) / TOPG for r in regions[lv]]
        row[f"{lv}_accuracy"] = float((lab == true_flat[lv]).mean())
        row[f"{lv}_outside"] = float((lab == "outside").mean())
        row[f"{lv}_marker_recall"] = float(np.mean(rec_))
        row[f"{lv}_regions_top1_changed"] = int(sum((not mk[r]) or mk[r][0] != true_mk[lv][r][0] for r in regions[lv]))
        row[f"{lv}_n_regions"] = len(regions[lv])
        mk_tables[lv][key] = {r: ", ".join(sym[mk[r]]) for r in regions[lv]}
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
q = pd.DataFrame(rows)
q.to_csv(OUT / "metrics.csv", index=False)
for lv in mk_tables:
    pd.DataFrame(mk_tables[lv]).to_csv(OUT / f"markers_{lv}.csv")

pd.set_option("display.width", 250)
worst = q.iloc[2:].sort_values("division_marker_recall").iloc[0]["reconstruction"]
best_qc = worst.split("|")[0] + "|graph_qc"
ex = pd.DataFrame({"truth": mk_tables["division"]["truth"], worst: mk_tables["division"][worst],
                   best_qc: mk_tables["division"][best_qc]})
text = (f"Step 21b {DATASET}: {N} sections, {n_tot} bins; regions with >= {MIN_BINS} bins: "
        f"{len(regions['division'])} divisions, {len(regions['structure'])} structures; top {TOPG} markers\n"
        + q.round(3).to_string(index=False)
        + f"\n\ndivision markers (top {TOPG}): truth vs {worst} vs {best_qc}\n" + ex.to_string())
print(text, flush=True)
(OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
print("STEP 21B DONE", flush=True)
