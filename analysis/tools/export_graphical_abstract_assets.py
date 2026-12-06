"""Export Allen section placements (before / after expression correction / reference) with CCF division labels
per 100-um bin, for the graphical abstract. No new alignment or QC is run.

    python analysis/tools/export_graphical_abstract_assets.py --data-root <work-root>
"""
import argparse, importlib.util
from pathlib import Path
import h5py, numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-root", type=Path, required=True, help="root holding data/AllenMERFISH")
parser.add_argument("--output", type=Path, default=REPO / "results/48_graphical_abstract_assets/allen_sections.npz")
args = parser.parse_args()
DATA = args.data_root
spec = importlib.util.spec_from_file_location("s46", REPO / "analysis/46_slice_stacks.py")
s46 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s46)
d = s46.brain_data("AllenMERFISH", DATA)
print("sections", len(d["sections"]), list(d["variants"]))
raw = DATA / "data/AllenMERFISH/raw"
terms = pd.read_csv(raw / "parcellation_to_parcellation_term_membership_acronym.csv").set_index("parcellation_index")
meta = pd.read_csv(raw / "cell_metadata.csv", usecols=["cell_label", "brain_section_label", "x", "y"], dtype={"cell_label": str})
meta = meta[meta.brain_section_label.isin(d["sections"])].set_index("cell_label")
ref = pd.read_csv(raw / "reconstructed_coordinates.csv", usecols=["cell_label", "parcellation_index"], dtype={"cell_label": str}).set_index("cell_label")
cells = meta.join(ref, how="inner")
cells["bin_key"] = (cells.brain_section_label + "|" + np.floor(cells.x * 1000 / 100).astype(int).astype(str)
                    + "|" + np.floor(cells.y * 1000 / 100).astype(int).astype(str))
out = {}
for level in ("division", "structure"):
    cells[level] = cells.parcellation_index.map(terms[level]).fillna("unassigned").astype(str)
    c = cells.groupby(["bin_key", level], sort=False, observed=True).size().reset_index(name="n")
    out[level] = c.sort_values("n", ascending=False, kind="stable").drop_duplicates("bin_key").set_index("bin_key")[level]
save = {"z_mm": d["z"], "sections": np.array(d["sections"])}
dev = []
for i, name in enumerate(d["sections"]):
    with h5py.File(DATA / "data/AllenMERFISH/bins100" / f"{name}.h5ad") as f:
        idx = f["obs"][f["obs"].attrs["_index"]][()].astype(str)
    for level in ("division", "structure"):
        lab = out[level].reindex(idx)
        assert not lab.isna().any()
        save[f"{level}_{i:02d}"] = lab.to_numpy().astype(str)
    for key, short in (("raw_uniform", "before"), ("expression_uniform", "after"), ("registered", "ref")):
        xy = d["variants"][key][i]
        assert len(xy) == len(idx)
        save[f"{short}_{i:02d}"] = xy.astype(np.float32)
    dev.append((np.median(np.linalg.norm(d["variants"]["raw_uniform"][i] - d["variants"]["registered"][i], axis=1)),
                np.median(np.linalg.norm(d["variants"]["expression_uniform"][i] - d["variants"]["registered"][i], axis=1))))
print(np.round(np.array(dev) * 1000).astype(int).tolist())
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.output, **save)
print("saved", args.output)
