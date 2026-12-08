# PoiseST

**PoiseST** (*Pose Inspection and Selective Editing for Spatial Transcriptomics*) audits a submitted alignment of two spatial transcriptomics sections using their expression profiles and coordinates. It compares alternative rotations, translations and reflections. The report distinguishes automatic corrections, suggested moves and cases that cannot be assessed. The optional same-side mounting assumption is off by default.

## Installation and example

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install -e '.[plot]'
python examples/quickstart.py
```

The example generates a pair of synthetic sections and audits three placements. It writes `quickstart.png`. `poisest.check_pair` is the entry point for a submitted pair. Install the `anndata` extra to work with AnnData inputs.

## Reproducing the analyses

`analysis/` contains the data preparation, alignment, audit and evaluation scripts. Data preparation and analysis settings are recorded in the scripts and `env/`. See `docs/PLAN_barseq_locked_test.md` and `docs/PLAN_hold_rule_locked_test.md` for the two prespecified analysis plans (archived under the project's pre-release working name). Run a script with `--help` to inspect its inputs and options when it has a command-line interface.

The scripts use publicly distributed datasets from spatialLIBD, the Allen Brain Cell Atlas, the STalign archive, Slide-seq, Flysta3D, Open-ST and BARseq. Obtain the inputs from their original providers under their respective terms. Several evaluation and figure scripts expect upstream coordinates, edge tables or results under `data/` and `results/`. The figure scripts are under `manuscript/`.

```sh
python -m pip install -e '.[test]'
python -m pytest
```

## Version and license

Use release `v0.6.1` for the PoiseST package described in the study (renamed from the pre-submission release `v0.6.0` with the frozen v0.6 decision rules and numerical implementation unchanged). The tagged release records the package version used for citation. PoiseST is distributed under the [MIT License](LICENSE).
