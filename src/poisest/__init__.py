"""PoiseST (Pose Inspection and Selective Editing for Spatial Transcriptomics):
label-free, aligner-agnostic evidence about multi-slice spatial transcriptomics alignments,
with pose-ambiguity detection and conditional correction.

Quick start::

    import poisest
    report = poisest.check_pair(A, B, xa, xb)   # A, B: AnnData; xa, xb: your aligner's coordinates
    print(report)                               # pair score, decision, handedness, suggested change
    if report.automatic_correction:
        xb = report.corrected_xb
"""
from . import graph
from .api import PairReport, check_pair, check_series, spacing
from .core import (__version__, _handed, audit, place_pose, pose_audit, shared_embedding, spot_confidence)

__all__ = ["check_pair", "check_series", "PairReport", "spacing", "shared_embedding", "spot_confidence",
           "pose_audit", "audit", "place_pose", "graph", "__version__"]
