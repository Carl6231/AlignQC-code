"""Input and resumable-result checks shared by the main evaluation scripts."""
from pathlib import Path

import pandas as pd

from poisest import __version__


SCHEMA = "v0.6-evaluation-1"


def require_files(paths):
    missing = [str(p) for p in dict.fromkeys(map(Path, paths)) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} required input files missing; no analysis started:\n"
                                + "\n".join(missing[:12]))


def pair_catalog(path):
    require_files([path])
    d = pd.read_csv(path, dtype={"A": str, "B": str})
    if not {"A", "B"} <= set(d) or d.empty or d[["A", "B"]].isna().any().any() or d.duplicated(["A", "B"]).any():
        raise ValueError(f"nonempty, unique A/B pairs required: {path}")
    if "status" in d and not d.status.eq("success").all():
        raise ValueError(f"failed alignments in catalogue: {path}")
    return d


def settings(root, **extra):
    return dict(version=__version__, result_schema=SCHEMA, source_root=str(Path(root).resolve()), **extra)


def read_cache(path, keys, expected, required, run_settings, complete=False):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    d = pd.read_csv(path, dtype={"A": str, "B": str})
    needed = set(keys) | set(required) | set(run_settings)
    if d.empty or not needed <= set(d):
        raise ValueError(f"incomplete or legacy cache; use a new output directory: {path}")
    if any(not d[key].eq(value).all() for key, value in run_settings.items()):
        raise ValueError(f"cache version, inputs or policy differ; use a new output directory: {path}")
    ids = list(d[list(keys)].itertuples(index=False, name=None))
    if len(set(ids)) != len(ids) or not set(ids) <= set(expected) or (complete and set(ids) != set(expected)):
        raise ValueError(f"cache rows do not match the requested alignments: {path}")
    for key in ("assessable", "automatic_correction", "mounting_prior_applied", "pose_mirror"):
        if key in d and not d[key].isin([True, False]).all():
            raise ValueError(f"missing or invalid {key} in cache: {path}")
    if {"assessable", "automatic_correction"} <= set(d) and (d.automatic_correction & ~d.assessable).any():
        raise ValueError(f"unassessable rows cannot trigger automatic corrections: {path}")
    if "reason" in d:
        d["reason"] = d.reason.fillna("")
    return d


def write_csv(d, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    d.to_csv(temporary, index=False)
    temporary.replace(path)
