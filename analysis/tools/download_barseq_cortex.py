"""Download the BARseq whole-cortex data of Chen et al. (Nature 2024) from Mendeley Data (CC BY 4.0).

  10.17632/8bhhk7c5n9.1  pilot brain: one hemisphere, 40 hemi-coronal sections, cells with CCF coordinates
  10.17632/5xfzcb4kn8.1  eight brains with or without enucleation (Data.zip)

Files are checked against the SHA-256 hashes published by the repository. The data are not redistributed with AlignQC.

python analysis/tools/download_barseq_cortex.py --output data/barseq_cortex/raw
"""
import argparse
import hashlib
import subprocess
from pathlib import Path

BASE = "https://data.mendeley.com/public-files/datasets/{}/files/{}/file_downloaded"
FILES = (("8bhhk7c5n9", "2acb6643-d0b5-4270-82d9-701a3fac5dbd", "pilot/wholecortexBARseq_filt_neurons_fixedbent_CCF.mat",
          "e54935dc1d25314c84c60be899b0781fe9160b5b8bb449a2877d6663184b8a0f"),
         ("8bhhk7c5n9", "22175819-b327-4e04-9f01-406914efec8c", "pilot/variables.docx",
          "c908d82e2e2801207ece98d95dd4b5931c43e4155a2e955ab721c71117f6de76"),
         ("5xfzcb4kn8", "98e14d9c-4fa0-42a4-9723-bf70ee9e5a08", "perturbation/README_github.md",
          "2385ded59dd67d4e00df1cf13150141b2819fe98723e0facc334dbe681855607"),
         ("5xfzcb4kn8", "25a04ee7-8a57-48a9-86db-422f371f6075", "perturbation/Analysis code.zip",
          "d67d80e23fbecb81b4fa9d76e80e49e5f2ef1440a0571b47ca4c965aa07f0eb6"),
         ("5xfzcb4kn8", "408ed68f-1182-47fa-8d78-016c9171ea49", "perturbation/Data.zip",
          "559a2c93571763a08455917208a5c1bd6d30a2e1af1994cf6e4099bf5470c4e8"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for dataset, file_id, name, digest in FILES:
        target = args.output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not (target.exists() and sha256(target) == digest):
            partial = target.with_name(target.name + ".part")
            # the repository refuses Python's default client; curl (shipped with Windows 10+, macOS and Linux) is accepted
            subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "5", "-C", "-", "-o", str(partial), BASE.format(dataset, file_id)], check=True)
            if sha256(partial) != digest:
                raise SystemExit(f"checksum mismatch: {name}")
            partial.replace(target)
        print(f"ok {name} {target.stat().st_size:,} bytes", flush=True)
    print("DOWNLOAD DONE", flush=True)


if __name__ == "__main__":
    main()
