"""Prepare the preselected BARseq sample from byte ranges of the public archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from heldout_gene_validation import BARSEQ_ANIMALS
from partial_overlap import REPO

# This is the public redirect issued by the Mendeley Data file for DOI 10.17632/5xfzcb4kn8.1.
URL = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/f0e3bd43-280e-4e04-b34c-fde9ffa2357b"
SIZE = 2495954226
FOOTER = 65536
REQUIRED_FREE = 6 * 2**30


def read_range(start, end, path):
    length = end - start + 1
    result = subprocess.run(
        ["curl", "-fsSL", "--max-time", "150", "--max-filesize", str(length + 64),
         "--range", f"{start}-{end}", "--dump-header", "-", "--output", str(path), URL],
        check=False, capture_output=True, text=True,
    )
    final = result.stdout.lower()
    returned = re.findall(r"content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)", final)
    if result.returncode or not returned or tuple(map(int, returned[-1])) != (start, end, SIZE):
        raise OSError(f"archive range {start}-{end} unavailable (curl status {result.returncode})")
    if path.stat().st_size != length:
        raise OSError(f"short archive range {start}-{end}")


def binned_sections(mat, metadata, selected):
    with h5py.File(mat, "r") as handle:
        g = handle["filt_neurons"]
        labels = np.asarray(g["slice"]).ravel().astype(int)
        expr = g["expmat"]
        genes = np.array(["".join(chr(c) for c in np.asarray(handle[r]).ravel()) for r in np.asarray(g["genes"])[0]])
        if len(set(genes)) != len(genes) or int(expr.attrs["MATLAB_sparse"]) != len(labels):
            raise ValueError("inconsistent BARseq matrix dimensions")
        print("Inspecting selected slices of", len(labels), "cells,", len(genes), "genes.", flush=True)
        cell_to_bin = np.full(len(labels), -1, dtype=np.int32)
        outputs = {}
        offset = 0
        for name in selected:
            row = metadata.loc[metadata.section.eq(name)].iloc[0]
            q = np.flatnonzero(labels == int(row.slice))
            first, stop = int(q[0]), int(q[-1]) + 1
            # The deposited cells are ordered in slice groups.
            if stop-first > 3 * len(q):
                raise ValueError(f"{name}: slice rows too fragmented for a bounded read")
            pos = np.asarray(g["pos"][:, first:stop]).T[q-first].astype(float)
            ccf = np.asarray(g["CCF"][:, first:stop]).T[q-first].astype(float)
            finite = np.isfinite(pos).all(1) & np.isfinite(ccf).all(1)
            q, pos, ccf = q[finite], pos[finite], ccf[finite]
            ref = ccf[:, [2, 1]] * 25.0
            centered_a, centered_b = pos - pos.mean(0), ref - ref.mean(0)
            scale = np.linalg.svd(np.einsum("ni,nj->ij", centered_a, centered_b), compute_uv=False).sum() / np.square(centered_a).sum()
            np.testing.assert_allclose(scale, row.native_um_per_unit, rtol=1e-6, atol=1e-8)
            xy = pos * scale
            grid = np.floor(xy / 100.0).astype(int)
            labels_xy = pd.Series(list(map(tuple, grid)))
            ids, unique = pd.factorize(labels_xy)
            counts = np.bincount(ids)
            keep = counts >= 3
            if int(keep.sum()) != row.n_bins:
                raise ValueError(f"{name} bin count {keep.sum()} differs from archived {row.n_bins}")
            mapping = np.full(len(counts), -1, dtype=np.int32)
            mapping[keep] = offset + np.arange(keep.sum())
            cell_to_bin[q] = mapping[ids]
            centers = (np.array(unique.tolist(), dtype=float)[keep] + 0.5) * 100.0
            ref_centroid = np.column_stack([np.bincount(ids, weights=v)[keep]/counts[keep] for v in ref.T])
            outputs[name] = (slice(offset, offset + len(centers)), centers, ref_centroid, counts[keep])
            offset += len(centers)

        binned = np.zeros((offset, len(genes)), dtype=np.float32)
        indptr = np.asarray(expr["jc"]).ravel()
        if len(indptr) != len(genes) + 1:
            raise ValueError("incorrect number of columns in BARseq data")
        for gene, (start, end) in enumerate(zip(indptr[:-1], indptr[1:])):
            rows = np.asarray(expr["ir"][int(start):int(end)]).ravel().astype(np.intp)
            mapped = cell_to_bin[rows]
            valid = mapped >= 0
            if valid.any():
                values = np.asarray(expr["data"][int(start):int(end)]).ravel()[valid]
                binned[:, gene] = np.bincount(mapped[valid], weights=values, minlength=offset)

    for name, (sl, coords, refs, counts) in outputs.items():
        a = ad.AnnData(sparse.csr_matrix(binned[sl]), var=pd.DataFrame(index=genes))
        a.obs["n_cells"] = counts
        a.obsm["spatial"], a.obsm["spatial_ref"] = coords, refs
        a.uns["coordinate_units"] = "micrometres"
        a.uns["reference_kind"] = "registered_Allen_CCF_coordinates"
        yield name, a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("animal", choices=BARSEQ_ANIMALS)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--temporary-directory", required=True, type=Path)
    p.add_argument("--resume-dir", type=Path)
    args = p.parse_args()
    dataset = f"BARseq-{args.animal}"
    data_dir = args.root / "data" / dataset / "bins100"
    catalog_dir = args.root / "results" / f"15_{dataset}"
    if data_dir.exists() or catalog_dir.exists():
        raise FileExistsError(f"files for {dataset} already present")
    if shutil.disk_usage(args.temporary_directory).free < REQUIRED_FREE:
        raise OSError("insufficient disk space for one selected animal")
    metadata = pd.read_csv(REPO / "results" / f"15_{dataset}" / "sections.csv").sort_values("z_um")
    imported = metadata.n_bins.ge(1400).to_numpy()
    first = int(np.flatnonzero(imported)[0])
    stop = next((i for i in range(first, len(imported)) if not imported[i]), len(imported))
    section_names = metadata.iloc[first:stop].section.tolist()
    left = np.linspace(0, len(section_names)-2, 3, dtype=int)
    selected = [section_names[i] for a in left for i in (a,a+1)]
    print(f"Selected {dataset}: " + ", ".join(selected), flush=True)

    with tempfile.TemporaryDirectory(prefix=f"alignqc-{args.animal}-", dir=args.temporary_directory) as tmp_name:
        tmp = Path(tmp_name)
        download = args.resume_dir or tmp
        archive = download / "archive.sparse"
        if not archive.exists():
            footer = download / "footer.part"
            read_range(SIZE-FOOTER, SIZE-1, footer)
            with archive.open("xb") as f:
                f.seek(SIZE-FOOTER)
                f.write(footer.read_bytes())
        member = f"Raw data Nov 2023/filt_neurons_{args.animal}_CCFv2_newtypes.mat"
        with zipfile.ZipFile(archive) as z:
            entry = z.getinfo(member)
        length = entry.compress_size + 4096
        print(f"Reading {length/2**20:.1f} MiB for one animal in segments.", flush=True)
        end = entry.header_offset + length
        chunk_size = 8 * 2**20
        spans = [(start, min(start + chunk_size, end) - 1)
                 for start in range(entry.header_offset, end, chunk_size)]

        def fetch(span):
            first, last = span
            part = download / f"{first}.part"
            present = part.stat().st_size if part.exists() else 0
            expected = last - first + 1
            if present == expected:
                return first, part
            if present > expected:
                raise OSError(f"oversized partial archive range at {first}")
            if present:
                suffix = download / f"{first}.suffix"
                read_range(first + present, last, suffix)
                with part.open("ab") as destination, suffix.open("rb") as source:
                    shutil.copyfileobj(source, destination, length=2**20)
                suffix.unlink()
            else:
                read_range(first, last, part)
            return first, part

        if args.resume_dir:
            # Complete segments already written are backed by nonzero compressed data at both ends.
            remaining = []
            with archive.open("rb") as f:
                for first, last in spans:
                    f.seek(first)
                    has_start = any(f.read(64))
                    f.seek(last - 63)
                    has_end = any(f.read(64))
                    if not (has_start and has_end):
                        remaining.append((first, last))
            print(f"Retained {len(spans)-len(remaining)} assembled segments.", flush=True)
            spans = remaining
        errors = []
        with ThreadPoolExecutor(max_workers=5) as workers, archive.open("r+b") as out:
            pending = [workers.submit(fetch, span) for span in spans]
            for step, job in enumerate(as_completed(pending), start=1):
                try:
                    first, part = job.result()
                except OSError as error:
                    errors.append(str(error))
                    continue
                out.seek(first)
                with part.open("rb") as source:
                    shutil.copyfileobj(source, out, length=2**20)
                part.unlink()
                if step % 5 == 0 or step == len(spans):
                    print(f"{step}/{len(spans)} segments", flush=True)
        if errors:
            raise OSError(", ".join(errors))
        mat = tmp / "animal.mat"
        with zipfile.ZipFile(archive) as z, z.open(member) as source, mat.open("wb") as out:
            shutil.copyfileobj(source, out, length=2**20)
        samples = list(binned_sections(mat, metadata, selected))

    data_dir.mkdir(parents=True)
    catalog_dir.mkdir(parents=True)
    (catalog_dir / "sections.csv").write_bytes(catalog_bytes)
    for name, a in samples:
        a.write_h5ad(data_dir / f"{name}.h5ad", compression="gzip")
        print(dataset, name, a.shape, flush=True)


if __name__ == "__main__":
    main()
