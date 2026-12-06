"""Atlas labels for the 100-um bins of the Slide-seq series (step 51), for evaluation only.

Each bead carries the CCF region assigned by the original authors' registration (TopStruct, DeepCCF). Beads are
binned exactly as in analysis/51_prepare_slideseq_brain.py (same kept beads, same per-section unit factor) and
each bin receives the majority label of its beads. Labels are evaluation references; they never enter AlignQC.

    python analysis/tools/slideseq_bin_labels.py --data-root D:/lizhenhan/AlignQC
"""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd


def column(f, key):
    d = f["obs"][key]
    if isinstance(d, h5py.Group):
        categories = d["categories"].asstr()[()] if d["categories"].dtype.kind in "OS" else d["categories"][()]
        codes = d["codes"][()]
        out = np.asarray(categories, dtype=object)[np.maximum(codes, 0)]
        if (codes < 0).any():
            out[codes < 0] = "NA"
        return out
    return d.asstr()[()] if d.dtype.kind in "OS" else d[()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    out = root / "results/15_Slideseq-Macosko/bin_labels.csv.gz"
    if out.exists():
        parser.error(f"refusing to overwrite {out}")
    catalog = pd.read_csv(root / "results/15_Slideseq-Macosko/sections.csv")
    frames = []
    for row in catalog.itertuples():
        with h5py.File(root / "data/slideseq_macosko/raw" / f"{row.section}.h5ad", "r") as f:
            raw = np.column_stack([np.asarray(column(f, k), float) for k in ("Raw_Slideseq_X", "Raw_Slideseq_Y")])
            ccf = np.column_stack([np.asarray(column(f, k), float) for k in ("CCF_X", "CCF_Y", "CCF_Z")])
            keep = (np.asarray(column(f, "IsOutsideCCF"), float) == 0) & np.isfinite(raw).all(1) & np.isfinite(ccf).all(1)
            labels = {level: np.asarray(column(f, level), dtype=object)[keep].astype(str) for level in ("TopStruct", "DeepCCF")}
        if int(keep.sum()) != row.n_registered_beads:
            raise ValueError(f"{row.section}: kept beads differ from step 51")
        xy = raw[keep] * row.native_um_per_unit
        beads = pd.DataFrame(dict(bx=np.floor(xy[:, 0] / 100).astype(int), by=np.floor(xy[:, 1] / 100).astype(int), **labels))
        beads["bin"] = [f"{row.section}|{int((x + .5) * 100)}|{int((y + .5) * 100)}" for x, y in zip(beads.bx, beads.by)]
        names = ad.read_h5ad(root / "data/Slideseq-Macosko/bins100" / f"{row.section}.h5ad", backed="r").obs_names
        frame = pd.DataFrame(index=pd.Index(names, name="bin"))
        for level in labels:
            counts = beads.groupby(["bin", level], sort=False).size().reset_index(name="n")
            frame[level] = counts.sort_values("n", ascending=False, kind="stable").drop_duplicates("bin").set_index("bin")[level].reindex(names)
        if frame.isna().any().any():
            raise ValueError(f"{row.section}: bins without labels")
        frames.append(frame.assign(section=row.section).reset_index())
        print(f"{row.idx + 1}/{len(catalog)} {row.section}: {len(frame)} bins, {frame.TopStruct.nunique()} top structures", flush=True)
    pd.concat(frames, ignore_index=True)[["section", "bin", "TopStruct", "DeepCCF"]].to_csv(out, index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
