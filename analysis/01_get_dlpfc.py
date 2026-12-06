"""Step 01: download and load the human DLPFC Visium dataset.

Source: Maynard, Collado-Torres et al. 2021, Nat Neurosci 24:425-436 (LIBD HumanPilot).
  - count matrices / images : https://spatial-dlpfc.s3.us-east-2.amazonaws.com
  - spot positions, scale   : github.com/LieberInstitute/HumanPilot/tree/master/10X/<sample>
  - manual layer labels     : HumanPilot/Analysis/Layer_Guesses/rda/layer_guess_tab.Rdata
    (processed exactly as spatialLIBD does: 'Layer 2/3' -> 'Layer3', spaces removed)

Outputs (relative to the project folder):
  data/DLPFC/raw/<sample>/...           downloaded files
  data/DLPFC/manifest.csv               url, size and sha256 of every downloaded file
  data/DLPFC/h5ad/<sample>.h5ad         raw counts + spatial coords + layer labels
  results/01_data/dlpfc_summary.csv     per-sample checks
  results/01_data/dlpfc_layers.png      layer labels of all 12 sections
"""
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    import pyreadr
except ModuleNotFoundError as exc:
    if exc.name != "pyreadr":
        raise
    pyreadr = None
import requests
import scanpy as sc

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "DLPFC" / "raw"
H5AD = ROOT / "data" / "DLPFC" / "h5ad"
OUT = ROOT / "results" / "01_data"
LOGS = ROOT / "logs"
for d in (RAW, H5AD, OUT, LOGS):
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(LOGS / "01_get_dlpfc.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger()

S3 = "https://spatial-dlpfc.s3.us-east-2.amazonaws.com"
GH = "https://raw.githubusercontent.com/LieberInstitute/HumanPilot/master"

# sample -> (donor, position in the 4-section series). Sections 1-2 and 3-4 are 10 um apart,
# sections 2-3 are 300 um apart (Maynard et al. 2021).
SAMPLES = {
    "151507": ("Br5292", 1), "151508": ("Br5292", 2), "151509": ("Br5292", 3), "151510": ("Br5292", 4),
    "151669": ("Br5595", 1), "151670": ("Br5595", 2), "151671": ("Br5595", 3), "151672": ("Br5595", 4),
    "151673": ("Br8100", 1), "151674": ("Br8100", 2), "151675": ("Br8100", 3), "151676": ("Br8100", 4),
}
# In-tissue spot counts of the published spatialLIBD object (sum = 47,681).
EXPECTED_SPOTS = {
    "151507": 4226, "151508": 4384, "151509": 4789, "151510": 4634,
    "151669": 3661, "151670": 3498, "151671": 4110, "151672": 4015,
    "151673": 3639, "151674": 3673, "151675": 3592, "151676": 3460,
}
LAYERS = ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"]
LAYER_COLORS = dict(zip(LAYERS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#7f7f7f"]))

manifest = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.exists() and dest.stat().st_size > 0):
        tmp = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(1, tries + 1):
            try:
                with requests.get(url, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                tmp.replace(dest)
                break
            except Exception as e:  # network hiccup: retry
                log.warning("download failed (%s/%s) %s: %s", attempt, tries, url, e)
                if attempt == tries:
                    raise
                time.sleep(5 * attempt)
        log.info("downloaded %s (%.1f MB)", dest.relative_to(ROOT), dest.stat().st_size / 1e6)
    manifest.append({"file": str(dest.relative_to(ROOT)), "url": url,
                     "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    return dest


# ---------------------------------------------------------------- 1. download
for s in SAMPLES:
    d = RAW / s
    download(f"{S3}/h5/{s}_filtered_feature_bc_matrix.h5", d / "filtered_feature_bc_matrix.h5")
    download(f"{S3}/images/{s}_tissue_lowres_image.png", d / "spatial" / "tissue_lowres_image.png")
    download(f"{GH}/10X/{s}/tissue_positions_list.txt", d / "spatial" / "tissue_positions_list.csv")
    download(f"{GH}/10X/{s}/scalefactors_json.json", d / "spatial" / "scalefactors_json.json")
rda = download(f"{GH}/Analysis/Layer_Guesses/rda/layer_guess_tab.Rdata", RAW / "layer_guess_tab.Rdata")
pd.DataFrame(manifest).to_csv(ROOT / "data" / "DLPFC" / "manifest.csv", index=False)

# ---------------------------------------------------------------- 2. layer labels
if pyreadr is not None:
    objs = pyreadr.read_r(str(rda))
else:
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("reading the published Rdata requires pyreadr or an existing Rscript")
    log.info("reading the published layer table with existing base R")
    with tempfile.TemporaryDirectory() as temporary:
        table_path = Path(temporary) / "layer_table.csv"
        r_code = '''args <- commandArgs(trailingOnly=TRUE); env <- new.env()
for (name in load(args[1], envir=env)) {
  x <- get(name, envir=env)
  if (is.data.frame(x) && any(grepl("layer", names(x), ignore.case=TRUE))) {
    write.csv(x, args[2], row.names=FALSE, na=""); quit(status=0)
  }
}
stop("no layer data frame in the published Rdata")'''
        subprocess.run([rscript, "--vanilla", "-e", r_code, str(rda), str(table_path)], check=True)
        objs = {"layer_table": pd.read_csv(table_path)}
for name, df in objs.items():
    log.info("Rdata object '%s': shape=%s columns=%s", name, df.shape, list(df.columns))
    log.info("head:\n%s", df.head(3).to_string())
tab = next(df for df in objs.values() if any("layer" in c.lower() for c in df.columns))
lower = {c.lower(): c for c in tab.columns}
layer_col = lower.get("layer") or next(c for c in tab.columns if "layer" in c.lower())

if {"sample_name", "spot_name"} <= set(tab.columns):  # layout of layer_guess_tab.Rdata
    keys = tab["sample_name"].astype(str) + "|" + tab["spot_name"].astype(str)
elif {"sample_name", "barcode"} <= set(tab.columns):
    keys = tab["sample_name"].astype(str) + "|" + tab["barcode"].astype(str)
else:
    key_col = next(c for c in tab.columns if tab[c].astype(str).str.contains(r"[ACGT]{16}-1").all())
    raw_keys = tab[key_col].astype(str)
    smp = raw_keys.str.extract(r"(1515\d\d|1516\d\d)")[0]
    bc = raw_keys.str.extract(r"([ACGT]{16}-1)")[0]
    keys = smp + "|" + bc
if keys.isna().any() or not keys.str.match(r"^15\d{4}\|[ACGT]{16}-1$").all():
    sys.exit(f"could not build sample|barcode keys from columns {list(tab.columns)}")
labels = tab[layer_col].astype(str)
n23 = int((labels == "Layer 2/3").sum())
labels = labels.replace({"Layer 2/3": "Layer 3"}).str.replace(" ", "", regex=False)
layer_map = pd.Series(labels.values, index=keys.values)
dup = layer_map.index.duplicated(keep="first")  # spatialLIBD uses R match(): first occurrence wins
conflict = layer_map[layer_map.index.isin(layer_map.index[dup])].groupby(level=0).nunique().gt(1).sum()
layer_map = layer_map[~dup]
log.info("layer table: %d labelled spots (%d duplicate rows dropped, %d with conflicting labels); "
         "%d 'Layer 2/3' spots relabelled Layer3; values=%s",
         len(layer_map), int(dup.sum()), int(conflict), n23, sorted(layer_map.unique()))

# ---------------------------------------------------------------- 3. build AnnData
rows, problems = [], []
adatas = {}
for s, (donor, pos) in SAMPLES.items():
    d = RAW / s
    a = sc.read_10x_h5(d / "filtered_feature_bc_matrix.h5")
    a.var["gene_symbol"] = a.var_names.astype(str)
    a.var_names = a.var["gene_ids"].astype(str).values  # Ensembl IDs: unique and shared across sections
    tp = pd.read_csv(d / "spatial" / "tissue_positions_list.csv", header=None,
                     names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]).set_index("barcode")
    tp = tp[tp["in_tissue"] == 1]
    missing = a.obs_names.difference(tp.index)
    common = a.obs_names.intersection(tp.index)
    a = a[common].copy()
    tp = tp.loc[a.obs_names]
    sf = json.loads((d / "spatial" / "scalefactors_json.json").read_text())

    a.obs["sample"] = s
    a.obs["donor"] = donor
    a.obs["section_pos"] = pos
    a.obs["array_row"] = tp["array_row"].values
    a.obs["array_col"] = tp["array_col"].values
    a.obsm["spatial"] = tp[["pxl_col", "pxl_row"]].to_numpy(dtype=float)  # (x, y) in full-res pixels
    lab = layer_map.reindex([f"{s}|{b}" for b in a.obs_names]).values
    a.obs["layer"] = pd.Categorical(lab, categories=LAYERS)
    a.obs["total_counts"] = np.asarray(a.X.sum(axis=1)).ravel()
    a.obs_names = [f"{s}_{b}" for b in a.obs_names]
    um_per_px = 55.0 / sf["spot_diameter_fullres"]  # Visium spots are 55 um wide
    img = plt.imread(d / "spatial" / "tissue_lowres_image.png")
    a.uns["spatial"] = {s: {"images": {"lowres": img}, "scalefactors": sf}}
    a.uns["microns_per_pixel"] = um_per_px
    a.uns["source"] = "LIBD HumanPilot, Maynard et al. 2021 Nat Neurosci"
    a.write_h5ad(H5AD / f"{s}.h5ad", compression="gzip")
    adatas[s] = a

    n_lab = int(a.obs["layer"].notna().sum())
    row = {"sample": s, "donor": donor, "section_pos": pos, "n_spots": a.n_obs,
           "expected_spots": EXPECTED_SPOTS[s], "barcodes_without_position": len(missing),
           "n_genes": a.n_vars, "median_umi": float(np.median(a.obs["total_counts"])),
           "n_labelled": n_lab, "frac_labelled": round(n_lab / a.n_obs, 4),
           "um_per_px": round(um_per_px, 4)}
    row.update(a.obs["layer"].value_counts().reindex(LAYERS).fillna(0).astype(int).to_dict())
    rows.append(row)
    log.info("%s %s pos%d: %d spots (expected %d), %d genes, %d labelled",
             s, donor, pos, a.n_obs, EXPECTED_SPOTS[s], a.n_vars, n_lab)
    if a.n_obs != EXPECTED_SPOTS[s]:
        problems.append(f"{s}: {a.n_obs} spots, expected {EXPECTED_SPOTS[s]}")
    if n_lab / a.n_obs < 0.95:
        problems.append(f"{s}: only {n_lab}/{a.n_obs} spots have a layer label")

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "dlpfc_summary.csv", index=False)
log.info("summary:\n%s", summary.to_string(index=False))
if len({tuple(a.var_names) for a in adatas.values()}) != 1:
    problems.append("gene lists differ between sections")

# ---------------------------------------------------------------- 4. figure
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for ax, (s, a) in zip(axes.ravel(), adatas.items()):
    xy = a.obsm["spatial"]
    cols = a.obs["layer"].map(LAYER_COLORS).astype(object).fillna("#dddddd").values
    ax.scatter(xy[:, 0], xy[:, 1], c=cols, s=3, linewidths=0)
    ax.set_title(f"{s}  {a.obs['donor'].iloc[0]}  section {a.obs['section_pos'].iloc[0]}", fontsize=10)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in LAYER_COLORS.items()]
handles.append(plt.Line2D([], [], marker="o", ls="", color="#dddddd", label="unlabelled"))
fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "dlpfc_layers.png", dpi=150)

if problems:
    log.error("CHECKS FAILED:\n  " + "\n  ".join(problems))
    sys.exit(1)
log.info("ALL CHECKS PASSED: 12 sections, %d spots in total", int(summary["n_spots"].sum()))
