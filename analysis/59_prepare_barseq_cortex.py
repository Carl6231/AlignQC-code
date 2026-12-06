"""Step 59: prepare the BARseq cortex brains for the locked test (docs/PLAN_barseq_locked_test.md).

BARseq in situ sequencing, Chen et al., Nature 2024: one pilot brain (40 hemi-coronal sections) and seven brains of
the enucleation experiment, downloaded with analysis/tools/download_barseq_cortex.py. Every brain becomes one data
set (BARseq-pilot, BARseq-D076_1L, ...) in the layout of the other series.

Per section, as for the Slide-seq brain (step 51):
  * cells with finite native and CCF coordinates are kept (the authors' own section exclusions are already applied);
  * the reference is the authors' registered Allen CCF position in the coronal plane, (CCF axis 3, CCF axis 2) x 25 um;
    the first CCF axis is the cutting axis. It is a registered reference, not manual ground truth;
  * native positions (`pos`, image pixels) are converted to micrometres with one isotropic factor per section from a
    similarity fit to the reference. This sets the unit of length only; common3d.load re-poses every section at
    random before any alignment;
  * cells are summed in 100-um bins of the native grid; bins with fewer than three cells are dropped.
Genes: the released panel of each brain, without selection. Existing prepared data are never replaced.
The handedness of the native image relative to the reference is recorded per section (structure, not an outcome).

    python analysis/59_prepare_barseq_cortex.py --data-root D:/lizhenhan/AlignQC
"""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat

BIN_UM, MIN_CELLS, VOXEL_UM = 100.0, 3, 25.0
BRAINS = ("D076_1L", "D077_1L", "D077_2L", "D078_1L", "D078_2L", "D079_3L", "D079_4L")


def similarity_scale(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() / (a ** 2).sum())


def handedness(src, dst):
    a, b = src - src.mean(0), dst - dst.mean(0)
    return float(np.sign(np.linalg.det(np.linalg.lstsq(a, b, rcond=None)[0])))


def read_pilot(raw):
    m = loadmat(raw / "pilot/wholecortexBARseq_filt_neurons_fixedbent_CCF.mat", squeeze_me=True, struct_as_record=False)["filt_neurons"]
    genes = np.array([str(g) for g in np.asarray(m.genes)[:, 0]])
    return sparse.csr_matrix(m.expmat), genes, np.asarray(m.pos, float), np.asarray(m.CCF, float), np.asarray(m.slice).ravel().astype(int)


def read_brain(raw, brain):
    with h5py.File(raw / "perturbation/Raw data Nov 2023" / f"filt_neurons_{brain}_CCFv2_newtypes.mat", "r") as h:
        g = h["filt_neurons"]
        pos, ccf, sl = np.asarray(g["pos"]).T, np.asarray(g["CCF"]).T, np.asarray(g["slice"]).ravel().astype(int)
        genes = np.array(["".join(chr(c) for c in np.asarray(h[r]).ravel()) for r in np.asarray(g["genes"])[0]])
        e = g["expmat"]
        X = sparse.csc_matrix((np.asarray(e["data"]), np.asarray(e["ir"]), np.asarray(e["jc"])), shape=(int(e.attrs["MATLAB_sparse"]), len(genes))).tocsr()
    return X, genes, pos, ccf, sl


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    raw = root / "data/barseq_cortex/raw"
    for brain in ("pilot", *BRAINS):
        dataset = f"BARseq-{brain}"
        bins, out = root / "data" / dataset / "bins100", root / "results" / f"15_{dataset}"
        if any(d.exists() and any(d.iterdir()) for d in (bins, out)):
            parser.error(f"refusing to overwrite prepared data: {dataset}")
        X, genes, pos, ccf, sl = read_pilot(raw) if brain == "pilot" else read_brain(raw, brain)
        if X.shape[0] != len(sl) or len(set(genes)) != len(genes):
            parser.error(f"{dataset}: inconsistent arrays or duplicated genes")
        if not np.array_equal(X.data, np.rint(X.data)) or (X.data < 0).any():
            parser.error(f"{dataset}: expected nonnegative integer counts")
        bins.mkdir(parents=True)
        out.mkdir(parents=True)
        meta = []
        for s in np.unique(sl):
            keep = np.flatnonzero((sl == s) & np.isfinite(pos).all(1) & np.isfinite(ccf).all(1))
            ref = ccf[keep][:, [2, 1]] * VOXEL_UM
            scale = similarity_scale(pos[keep], ref)
            xy = pos[keep] * scale
            key = pd.Series(list(zip(np.floor(xy[:, 0] / BIN_UM).astype(int), np.floor(xy[:, 1] / BIN_UM).astype(int))))
            codes, uniq = pd.factorize(key)
            P = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
            n = np.asarray(P.sum(1)).ravel()
            ok = n >= MIN_CELLS
            grid = np.array(list(uniq), float)
            name = f"s{int(s):02d}"
            a = ad.AnnData(sparse.csr_matrix(P @ X[keep])[ok].astype(np.float32), var=pd.DataFrame(index=genes))
            a.obs_names = [f"{name}|{int(x)}|{int(y)}" for x, y in grid[ok]]
            a.obs["n_cells"] = n[ok]
            a.obsm["spatial"], a.obsm["spatial_ref"] = ((grid + .5) * BIN_UM)[ok], (np.asarray(P @ ref) / n[:, None])[ok]
            z_um = float(np.median(ccf[keep, 0]) * VOXEL_UM)
            a.uns.update(reference_kind="registered_Allen_CCF_coordinates", reference_is_ground_truth=False, coordinate_units="micrometres",
                         expression_scale="summed_raw_counts", biological_replicate=dataset, z_um=z_um, native_um_per_unit=scale)
            a.write_h5ad(bins / f"{name}.h5ad", compression="gzip")
            meta.append(dict(section=name, slice=int(s), z_um=z_um, n_bins=int(ok.sum()), n_cells=int(n[ok].sum()), n_raw_cells=int((sl == s).sum()),
                             native_um_per_unit=scale, native_to_reference_handedness=handedness(pos[keep], ref),
                             median_counts_per_bin=float(np.median(np.asarray(a.X.sum(1)).ravel()))))
        catalog = pd.DataFrame(meta).sort_values("z_um", kind="stable").reset_index(drop=True)
        catalog.insert(0, "idx", np.arange(len(catalog)))
        catalog = catalog.assign(units_per_um=1., biological_replicate=dataset, reference_kind="registered_Allen_CCF_coordinates",
                                 reference_is_ground_truth=False, expression_scale="summed_raw_counts")
        catalog.to_csv(out / "sections.csv", index=False)
        pd.Series(genes, name="gene").to_csv(out / "genes.csv", index=False)
        print(f"{dataset}: {len(catalog)} sections, bins min/median/max {catalog.n_bins.min()}/{int(catalog.n_bins.median())}/{catalog.n_bins.max()}, "
              f"{(catalog.n_bins >= 1400).sum()} with >= 1400 bins, {len(genes)} genes, um per pixel {catalog.native_um_per_unit.median():.3f}, "
              f"handedness {dict(catalog.native_to_reference_handedness.value_counts())}, z order monotone in slice: "
              f"{bool(np.all(np.diff(catalog.slice) > 0) or np.all(np.diff(catalog.slice) < 0))}", flush=True)
    print("STEP 59 DONE", flush=True)


if __name__ == "__main__":
    main()
