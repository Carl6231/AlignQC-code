"""Fetch the exact public inputs used in the development and held-out evaluations.

Choose a separate data root when reproducing the tracked result tables. Downloads
are sequential across files, optionally parallel within one file, and may resume a
partial file only if the server honors its byte range,
and never overwrite a completed file of an unexpected size. No environment is
installed or changed. Dataset interpretation remains in the preparation scripts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import requests

S3 = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
GITHUB = "https://raw.githubusercontent.com/JEFworks-Lab/STalign/8a84bf1facc5173f7155400867a09c302125904e/docs/merfish_data/"


def sources(dataset):
    if dataset == "STalign_Vizgen":
        counts = [(name, "https://zenodo.org/api/records/8384019/files/"+name+"/content", size)
                  for name, size in (("STalign_S2R2.csv.gz", 12517332), ("STalign_S2R3_to_S2R2.csv.gz", 17110794))]
        return counts + [(f"Merfish_S2_R{r}_points.npy", GITHUB+f"Merfish_S2_R{r}_points.npy", 984) for r in (2, 3)]
    if dataset == "mHypothalamus":
        name = "Moffitt_hypothalamus_full.h5ad"
        return [(name, "https://huggingface.co/datasets/Shaow/mousehypothalamus_merfish_moffitt/resolve/main/"+name, 48373136)]
    if dataset == "AllenMERFISH":
        return [("C57BL6J-638850-raw.h5ad", S3+"expression_matrices/MERFISH-C57BL6J-638850/20230830/C57BL6J-638850-raw.h5ad", 7627589574),
                ("cell_metadata.csv", S3+"metadata/MERFISH-C57BL6J-638850/20241115/cell_metadata.csv", 709894064),
                ("reconstructed_coordinates.csv", S3+"metadata/MERFISH-C57BL6J-638850-CCF/20231215/reconstructed_coordinates.csv", 256489776)]
    sizes = {"Zhuang-ABCA-1": (1193452436, 661035596, 220766326),
             "Zhuang-ABCA-2": (520384543, 285532200, 89087322),
             "Zhuang-ABCA-3": (658305677, 369078900, 132290292),
             "Zhuang-ABCA-4": (64247492, 37955304, 13750526)}[dataset]
    names = ("raw.h5ad", "cell_metadata.csv", "ccf_coordinates.csv")
    keys = (f"expression_matrices/{dataset}/20230830/{dataset}-raw.h5ad",
            f"metadata/{dataset}/20241115/cell_metadata.csv",
            f"metadata/{dataset}-CCF/20230830/ccf_coordinates.csv")
    return [(name, S3+key, size) for name, key, size in zip(names, keys, sizes)]


def download(url, target, expected, workers=1, chunk_bytes=8*1024*1024):
    if expected <= 0:
        raise ValueError("expected download size must be positive")
    if workers < 1 or chunk_bytes < 1:
        raise ValueError("workers and chunk size must be positive")
    target = Path(target)
    if target.exists():
        if target.stat().st_size != expected:
            raise ValueError(f"existing file has an unexpected size: {target}")
        print(f"Already complete: {target}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name+".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected:
        raise ValueError(f"oversized partial file retained: {partial}")
    if offset < expected and workers > 1:
        def fetch_range(bounds):
            start, end = bounds
            for attempt in range(3):
                try:
                    with requests.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                      timeout=(15, 60)) as response:
                        response.raise_for_status()
                        if (response.status_code != 206 or
                                response.headers.get("Content-Range") != f"bytes {start}-{end}/{expected}"):
                            raise ValueError("server did not honor the bounded range; contiguous partial retained")
                        block = response.content
                        if len(block) != end-start+1:
                            raise ValueError("incomplete bounded range; contiguous partial retained")
                        return block
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                    if attempt == 2:
                        raise
                    print(f"Retrying interrupted byte range {start}-{end} ({attempt+1}/2)", flush=True)
                    time.sleep(2**attempt)

        # Bounded batches keep memory below workers * chunk_bytes; only a validated
        # contiguous prefix is appended, so the ordinary resume path remains valid.
        with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab" if partial.exists() else "xb") as stream:
            for batch in range(offset, expected, workers*chunk_bytes):
                ranges = [(start, min(start+chunk_bytes, expected)-1)
                          for start in range(batch, min(batch+workers*chunk_bytes, expected), chunk_bytes)]
                for block in pool.map(fetch_range, ranges):
                    stream.write(block)
                stream.flush()
                print(f"{target.name}: {stream.tell()}/{expected} bytes", flush=True)
    elif offset < expected:
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            if offset and (response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{expected-1}/{expected}"):
                raise ValueError("server did not honor the resume range; partial file retained unchanged")
            with partial.open("ab" if partial.exists() else "xb") as stream:
                last = time.monotonic()
                for block in response.iter_content(1024*1024):
                    stream.write(block)
                    if time.monotonic()-last >= 30:
                        print(f"{target.name}: {stream.tell()}/{expected} bytes", flush=True)
                        last = time.monotonic()
    if partial.stat().st_size != expected:
        raise ValueError(f"incomplete download retained: {partial}")
    partial.rename(target)
    print(f"Complete: {target} ({expected} bytes)", flush=True)


def download_url(url, target, workers=1):
    """Read the size of a versioned public URL, then use the same checked resume path."""
    response = requests.head(url, headers={"Accept-Encoding": "identity"}, allow_redirects=True, timeout=(15, 60))
    response.raise_for_status()
    try:
        expected = int(response.headers["Content-Length"])
    except (KeyError, ValueError) as exc:
        raise ValueError("server must provide a valid Content-Length before downloading") from exc
    download(url, target, expected, workers=workers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("STalign_Vizgen", "mHypothalamus", "AllenMERFISH",
                                                       "Zhuang-ABCA-1", "Zhuang-ABCA-2", "Zhuang-ABCA-3", "Zhuang-ABCA-4"))
    p.add_argument("--data-root", type=Path, required=True, help="work root containing data/ and results/")
    p.add_argument("--workers", type=int, default=1, help="bounded parallel byte-range requests per file")
    args = p.parse_args(argv)
    for name, url, size in sources(args.dataset):
        download(url, args.data_root / "data" / args.dataset / "raw" / name, size, workers=args.workers)


if __name__ == "__main__":
    main()
