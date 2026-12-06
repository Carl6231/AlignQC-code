"""Prepare two new manual-landmark pilot pairs without running alignment or QC.

The four H5AD files are the ELD authors' public Figshare copies. Their curated
landmarks must match the Eggplant authors' pinned manual TSV annotations exactly.
The MOB source is ST1K, despite the Figshare item's 'MOB Visium' title. Both heart
sections belong to Eggplant individual 0; the MOB animal mapping is unresolved.

This downloads two sections per dataset, not the full 12-section MOB or seven-
section heart collection. Native coordinates remain image pixels. No annotations
fit an alignment, select a threshold, or constitute an external performance result.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
EGGPLANT_COMMIT = "69f8796f7384d2a321177db52db13ad89327095e"
ANNOTATIONS = f"https://raw.githubusercontent.com/almaan/eggplant/{EGGPLANT_COMMIT}/data"
SAMPLES = [
    ("mob_st1k", "ST1K", "mob", "Rep1_MOB", 40581404, 31285410, 14, "NOT_RESOLVED"),
    ("mob_st1k", "ST1K", "mob", "Rep2_MOB", 40581407, 31435088, 14, "NOT_RESOLVED"),
    ("heart_visium", "Visium", "human-developmental-heart", "V10F24-105_A1", 40645037, 101362276, 16, "eggplant_individual_0"),
    ("heart_visium", "Visium", "human-developmental-heart", "V10F24-105_B1", 40645043, 102263920, 16, "eggplant_individual_0"),
]


def download(url, path, expected_bytes=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {path.name}", flush=True)
        with requests.get(url, stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1024*1024):
                    stream.write(chunk)
        if expected_bytes is not None and temporary.stat().st_size != expected_bytes:
            raise ValueError(f"Incomplete download: {temporary}")
        temporary.replace(path)
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise ValueError(f"Existing input has unexpected size: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Work root containing data/")
    parser.add_argument("--output", type=Path, default=ROOT / "results/45_external_landmark_inputs")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to replace existing outputs: {out}")
    data = args.data_root.resolve() / "data/external_landmarks/eggplant"
    summaries, points, gene_sets = [], [], {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, item in zip(axes.ravel(), SAMPLES):
        dataset, platform, source, sample, file_id, size, n_points, donor = item
        url = f"https://ndownloader.figshare.com/files/{file_id}"
        annotation_url = f"{ANNOTATIONS}/{source}/landmarks/{sample}.tsv"
        path = data / dataset / f"{sample}.h5ad"
        annotation_path = data / dataset / f"{sample}.tsv"
        download(url, path, size)
        download(annotation_url, annotation_path)
        labels = pd.read_csv(annotation_path, sep="\t", index_col=0)
        assert labels.index.is_unique and len(labels) == n_points
        manual = labels[["xcoord", "ycoord"]].to_numpy(float)
        assert np.isfinite(manual).all()
        with h5py.File(path, "r") as f:
            curated = f["uns/curated_landmarks"]
            assert curated["_index"].asstr()[()].tolist() == labels.index.tolist()
            saved = np.column_stack([curated["xcoord"][()], curated["ycoord"][()]])
            np.testing.assert_allclose(manual, saved, rtol=0, atol=1e-9)
            xy = f["obsm/spatial"][()]
            assert xy.shape[1] == 2 and np.isfinite(xy).all()
            x = f["X"]
            shape = x.shape if isinstance(x, h5py.Dataset) else tuple(x.attrs["shape"])
            values = x[()] if isinstance(x, h5py.Dataset) else x["data"][()]
            assert np.isfinite(values).all() and (values >= 0).all()
            assert np.equal(values, np.round(values)).all()
            del values
            names = f["var"][f["var"].attrs.get("_index", "_index")].asstr()[()]
            field = "gene_ids" if "gene_ids" in f["var"] else f["var"].attrs.get("_index", "_index")
            identifiers = f["var"][field].asstr()[()]
            assert len(identifiers) == shape[1] and len(set(identifiers)) == shape[1]
            gene_sets[sample] = set(identifiers)
            library = next(iter(f["uns/spatial"].values()))
            scale = float(library["scalefactors/tissue_hires_scalef"][()])
            image = library["images/hires"][()]
            ax.imshow(image)
            ax.scatter(*(manual*scale).T, s=38, marker="+", linewidths=1.3, color="#ffb000")
            for name, (px, py) in zip(labels.index, manual*scale):
                ax.annotate(str(name).replace("Landmark_", ""), (px, py), xytext=(3, 3),
                            textcoords="offset points", fontsize=6, color="black",
                            bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=.5))
            ax.set_title(f"{platform} | {sample}\n{shape[0]:,} spots; {n_points} author-annotated points", fontsize=10)
            ax.axis("off")
            summaries.append(dict(dataset=dataset, platform=platform, sample=sample,
                donor=donor, n_spots=shape[0], n_features=shape[1],
                n_unique_gene_names=len(set(names)), canonical_gene_field=field,
                n_landmarks=n_points, coordinate_unit="full_resolution_image_pixel",
                annotation_matches_pinned_tsv=True, integer_counts=True,
                source_url=url, annotation_url=annotation_url,
                status="INPUTS_VERIFIED_NOT_PERFORMANCE_EVALUATED"))
        for name, (px, py) in zip(labels.index, manual):
            points.append(dict(dataset=dataset, sample=sample, landmark_id=name, x=px, y=py,
                               coordinate_unit="full_resolution_image_pixel"))
    for i in (0, 2):
        pair = summaries[i:i+2]
        shared = len(gene_sets[pair[0]["sample"]] & gene_sets[pair[1]["sample"]])
        assert shared > 100
        for row in pair:
            row["shared_gene_ids_in_pilot_pair"] = shared
    fig.suptitle("Two new external landmark datasets\nNative histology and manual points; alignment and QC have not been evaluated",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .95))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out / "samples.csv", index=False)
    pd.DataFrame(points).to_csv(out / "landmarks.csv", index=False)
    fig.savefig(out / "input_landmarks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(pd.DataFrame(summaries)[["dataset", "sample", "n_spots", "n_features", "n_landmarks",
                                  "shared_gene_ids_in_pilot_pair"]].to_string(index=False), flush=True)
    print("Verified two pilot pairs. No fit, correction, TRE, or external-validation result was computed.", flush=True)


if __name__ == "__main__":
    main()
