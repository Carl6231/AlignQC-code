"""Step 51: prepare an independent whole mouse brain measured by another laboratory with another technology.

Slide-seq adult mouse brain, 101 coronal sections of one animal (Langlieb et al., Nature 2023; Macosko laboratory),
downloaded with analysis/tools/download_slideseq_macosko.py. It shares no animal, laboratory or chemistry with
the MERFISH series used elsewhere in this repository, and no AlignQC setting was chosen on it.

Per section (one puck):
  * beads the authors placed inside the atlas (IsOutsideCCF == 0) with finite coordinates are kept;
  * the reference is the authors' registered Allen CCF position in the coronal plane, (CCF_Z, CCF_Y) x 25 um.
    As for the other atlas-registered series, this is a registered reference, not manual ground truth;
  * native bead coordinates are in puck units whose size differs among pucks and is not documented in the
    release. One isotropic factor per section, estimated by a similarity fit of native to registered positions,
    converts them to micrometres. This sets the unit of length only: rotation, translation and handedness are
    not taken from the reference, and common3d.load re-poses every section at random before any alignment;
  * beads are summed in 100-um bins of the native grid; bins with fewer than three beads are dropped.
Genes: symbols present in every section and detected in >= 5% of all bins; of these the 2,000 with the largest
variance of log-normalised bin expression over the whole series (fixed before any alignment or evaluation).
Existing prepared data are never replaced.

    python analysis/51_prepare_slideseq_brain.py --data-root D:/lizhenhan/AlignQC
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

DATASET, N_GENES, BIN_UM, MIN_BEADS, VOXEL_UM = "Slideseq-Macosko", 2000, 100.0, 3, 25.0


def similarity_scale(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() / (a ** 2).sum())


def bin_section(path):
    a = ad.read_h5ad(path)
    o = a.obs
    raw = o[["Raw_Slideseq_X", "Raw_Slideseq_Y"]].to_numpy(float)
    ccf = o[["CCF_X", "CCF_Y", "CCF_Z"]].to_numpy(float)
    keep = (o["IsOutsideCCF"].astype(float).to_numpy() == 0) & np.isfinite(raw).all(1) & np.isfinite(ccf).all(1)
    X = sparse.csr_matrix(a.X)[keep]
    if not np.array_equal(X.data, np.rint(X.data)) or (X.data < 0).any():
        raise ValueError(f"{path.name}: expected nonnegative integer counts")
    raw, ccf = raw[keep], ccf[keep]
    ref = ccf[:, [2, 1]] * VOXEL_UM
    scale = similarity_scale(raw, ref)
    xy = raw * scale
    key = pd.Series(list(zip(np.floor(xy[:, 0] / BIN_UM).astype(int), np.floor(xy[:, 1] / BIN_UM).astype(int))))
    codes, uniq = pd.factorize(key)
    P = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    n = np.asarray(P.sum(1)).ravel()
    ok = n >= MIN_BEADS
    genes = a.var["features"].astype(str).to_numpy() if "features" in a.var else a.var_names.astype(str).to_numpy()
    if len(set(genes)) != len(genes):
        raise ValueError(f"{path.name}: duplicated gene symbols")
    grid = np.array(list(uniq), float)
    return dict(X=sparse.csr_matrix(P @ X)[ok], genes=genes, spatial=((grid + .5) * BIN_UM)[ok],
                ref=(np.asarray(P @ ref) / n[:, None])[ok], n_beads=n[ok], scale=scale,
                z_um=float(np.median(ccf[:, 0]) * VOXEL_UM), n_raw=a.n_obs, n_inside=int(keep.sum()),
                puck=str(o["PuckID"].iloc[0]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    raw_dir, bins = root / "data/slideseq_macosko/raw", root / "data" / DATASET / "bins100"
    out, tmp = root / "results" / f"15_{DATASET}", root / "data" / DATASET / "tmp_bins"
    for directory in (bins, out):
        if directory.exists() and any(directory.iterdir()):
            parser.error(f"refusing to overwrite prepared data: {directory}")
    files = sorted(raw_dir.glob("Puck_Num_*.h5ad"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(files) != 101:
        parser.error(f"expected 101 puck files, found {len(files)}")
    tmp.mkdir(parents=True, exist_ok=True)
    # Pass 1: bin every section, accumulate gene statistics over all bins.
    shared, stats, meta = None, {}, []
    for k, path in enumerate(files):
        s = bin_section(path)
        sparse.save_npz(tmp / f"{path.stem}.npz", s["X"].astype(np.float32))
        np.savez(tmp / f"{path.stem}_meta.npz", genes=np.asarray(s["genes"], dtype=str), spatial=s["spatial"], ref=s["ref"], n_beads=s["n_beads"])
        X = sparse.diags(1e4 / np.maximum(np.asarray(s["X"].sum(1)).ravel(), 1)) @ s["X"]
        X.data = np.log1p(X.data)
        frame = pd.DataFrame(dict(detected=np.asarray((s["X"] > 0).sum(0)).ravel(), s1=np.asarray(X.sum(0)).ravel(),
                                  s2=np.asarray(X.multiply(X).sum(0)).ravel()), index=s["genes"])
        shared = frame.index if shared is None else shared.intersection(frame.index)
        stats[path.stem] = frame
        meta.append(dict(section=path.stem, puck=s["puck"], z_um=s["z_um"], n_bins=s["X"].shape[0], n_cells=int(s["n_beads"].sum()),
                         n_raw_beads=s["n_raw"], n_registered_beads=s["n_inside"], native_um_per_unit=s["scale"],
                         median_counts_per_bin=float(np.median(np.asarray(s["X"].sum(1)).ravel()))))
        print(f"{k+1}/101 {path.stem}: {meta[-1]['n_bins']} bins, AP {s['z_um']:.0f} um, {s['scale']:.3f} um/unit", flush=True)
    total = sum(f.loc[shared] for f in stats.values())
    n_bins = sum(m["n_bins"] for m in meta)
    mean = total.s1 / n_bins
    variance = total.s2 / n_bins - mean ** 2
    eligible = total.detected >= .05 * n_bins
    chosen = variance[eligible].sort_values(ascending=False).index[:N_GENES].sort_values()
    if len(chosen) != N_GENES:
        parser.error("fewer eligible genes than the fixed panel size")
    # Pass 2: write the fixed gene panel.
    bins.mkdir(parents=True)
    out.mkdir(parents=True)
    for m in meta:
        X = sparse.load_npz(tmp / f"{m['section']}.npz").tocsc()
        with np.load(tmp / f"{m['section']}_meta.npz", allow_pickle=False) as handle:
            z = {key: handle[key] for key in handle.files}
        index = pd.Index(z["genes"]).get_indexer(chosen)
        assert (index >= 0).all()
        result = ad.AnnData(sparse.csr_matrix(X[:, index]), var=pd.DataFrame(index=chosen))
        result.obs_names = [f"{m['section']}|{int(x)}|{int(y)}" for x, y in z["spatial"]]
        result.obs["n_cells"] = z["n_beads"]
        result.obsm["spatial"], result.obsm["spatial_ref"] = z["spatial"], z["ref"]
        result.uns.update(reference_kind="registered_Allen_CCF_coordinates", reference_is_ground_truth=False,
                          coordinate_units="micrometres", expression_scale="summed_raw_counts", biological_replicate=DATASET,
                          z_um=m["z_um"], native_um_per_unit=m["native_um_per_unit"], puck=m["puck"])
        result.write_h5ad(bins / f"{m['section']}.h5ad", compression="gzip")
    catalog = pd.DataFrame(meta).sort_values("z_um", kind="stable").reset_index(drop=True)
    catalog.insert(0, "idx", np.arange(len(catalog)))
    catalog = catalog.assign(units_per_um=1., biological_replicate=DATASET, reference_kind="registered_Allen_CCF_coordinates",
                             reference_is_ground_truth=False, expression_scale="summed_raw_counts")
    catalog.to_csv(out / "sections.csv", index=False)
    pd.Series(chosen, name="gene").to_csv(out / "genes.csv", index=False)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print(f"{DATASET}: {len(catalog)} sections, {n_bins} bins, {len(shared)} shared genes, {int(eligible.sum())} eligible, "
          f"{N_GENES} kept; {(catalog.n_bins >= 1500).sum()} sections with >= 1500 bins", flush=True)


if __name__ == "__main__":
    main()
