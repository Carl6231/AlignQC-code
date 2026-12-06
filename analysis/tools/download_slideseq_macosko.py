"""Download the 101 per-puck H5AD files of the Slide-seq adult mouse brain (Langlieb et al., Nature 2023).

Source: the authors' public Google Drive folder linked from https://docs.braincelldata.org/downloads/
("Slide-seq Data (3D aligned, processed)" -> All_Pucks_h5ad). Files are listed from the public folder page, fetched
sequentially, checked to be readable HDF5 with the documented columns, and never replaced once complete.
The data are not redistributed with this repository.

    python analysis/tools/download_slideseq_macosko.py --output D:/lizhenhan/AlignQC/data/slideseq_macosko/raw
"""
import argparse
import re
import time
from pathlib import Path

import h5py
import pandas as pd
import requests

FOLDER = "1ajep-hCLW1BJ-ljS_3ApjgpVV4uELpFg"
REQUIRED = {"Raw_Slideseq_X", "Raw_Slideseq_Y", "CCF_X", "CCF_Y", "CCF_Z", "IsOutsideCCF"}


def listing():
    html = requests.get(f"https://drive.google.com/embeddedfolderview?id={FOLDER}", timeout=60).text
    found = re.findall(r'<a href="https://drive.google.com/file/d/([^/]+)/view[^"]*"[^>]*>.*?flip-entry-title">(Puck_Num_\d+\.h5ad)<', html)
    files = {name: file_id for file_id, name in found}
    if len(files) != 101:
        raise ValueError(f"expected 101 puck files, found {len(files)}")
    return files


def valid(path):
    try:
        with h5py.File(path, "r") as f:
            return REQUIRED.issubset(set(f["obs"].keys())) and "X" in f
    except OSError:
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    files, rows = listing(), []
    for k, (name, file_id) in enumerate(sorted(files.items())):
        path = args.output / name
        if not (path.exists() and valid(path)):
            for attempt in range(6):
                part = path.with_suffix(".part")
                try:
                    with requests.get("https://drive.usercontent.google.com/download", stream=True, timeout=(30, 120),
                                      params=dict(id=file_id, export="download", confirm="t")) as response:
                        response.raise_for_status()
                        with part.open("wb") as stream:
                            for chunk in response.iter_content(4 << 20):
                                stream.write(chunk)
                    if valid(part):
                        part.replace(path)
                        break
                    print(f"{name}: not a valid puck file (attempt {attempt+1})", flush=True)
                except requests.RequestException as error:
                    print(f"{name}: {error} (attempt {attempt+1})", flush=True)
                time.sleep(60 * (attempt + 1))
            else:
                raise RuntimeError(f"could not download {name}")
        rows.append(dict(file=name, drive_file_id=file_id, bytes=path.stat().st_size))
        pd.DataFrame(rows).to_csv(args.output / "download_manifest.csv", index=False)
        print(f"{k+1}/101 {name} {path.stat().st_size/1e6:.0f} MB", flush=True)
    print("All 101 puck files present and readable.", flush=True)


if __name__ == "__main__":
    main()
