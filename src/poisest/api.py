"""High-level interface: one call to check one aligned section pair."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .core import audit, shared_embedding, spot_confidence
from .posesets import pose_candidates, pose_set as _pose_set, q_for_symmetry


def spacing(xy):
    """Median distance from each spot to its nearest neighbour."""
    d = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return float(np.median(d))


@dataclass
class PairReport:
    """Result of check_pair. Coordinates are in the units you passed in."""
    pair_score: float           # mean of global confidence and local rank; 0.5 = chance. A high score is not proof of
                                # correct orientation (e.g. a mirrored symmetric section can score high)
    verdict: str                # 'no better pose found' | 'better pose found' | 'mounting prior correction' | 'not assessable'
    change: str                 # 'none' | 'fine' | 'gross' | 'gross_uncertain'
    chirality: str              # 'as aligned' | 'mirrored fits better' | 'unverifiable'
    automatic_correction: bool  # True when the expression rule or an explicit mounting prior permits a move
    correction_source: str      # 'expression' | 'mounting_prior' | 'none'
    assessable: bool            # False: too little overlap / expression support to judge the pose
    reason: str                 # why the pose is not assessable; empty when assessable
    mounting_prior_applied: bool
    suggested_xb: np.ndarray    # selected candidate, including fine / gross_uncertain suggestions
    corrected_xb: np.ndarray    # automatic result only; equals input xb when no automatic move is allowed
    spots: pd.DataFrame         # per-spot confidence, local rank, suggested local offset
    details: dict = field(repr=False, default_factory=dict)
    pose_set: list = None       # exploratory candidate set; does not override the v0.6 correction policy
    pose_set_decision: str = None  # 'keep' | 'correct' | 'ambiguous' | 'not_assessable'

    @property
    def apply_correction(self):
        """Compatibility alias for automatic_correction."""
        return self.automatic_correction

    def summary(self):
        score = f"{self.pair_score:.3f}" if np.isfinite(self.pair_score) else "not available"
        conf = self.spots["confidence"].dropna()
        low = (f"{(conf < 0.5).mean():.0%} of spots on reference tissue" if len(conf)
               else "not available (no spots on reference tissue)")
        lines = [f"pair score        {score}  (mean global/local ranks; not a correctness probability)",
                 f"decision          {self.verdict}" + ("" if self.assessable else f" ({self.reason})"),
                 f"suggested change  {self.change}" + (f"  -> apply ({self.correction_source})" if self.automatic_correction else ""),
                 f"handedness        {self.chirality}",
                 f"low-confidence spots (< 0.5): {low}; {(~self.spots['has_overlap']).mean():.0%} of spots off it"]
        if self.mounting_prior_applied:
            lines.append("note: reflection removed under the supplied same-side mounting prior; expression cannot resolve handedness")
        if self.change in ("fine", "gross_uncertain"):
            lines.append("note: candidate in suggested_xb for inspection; corrected_xb keeps the input coordinates")
        if self.pose_set is not None:
            lines.append(f"pose set          {len(self.pose_set)} plausible pose(s) -> {self.pose_set_decision}")
        if self.verdict == "no better pose found":
            lines.append("note: no better pose found is not proof that the placement is correct")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def check_pair(A, B, xa, xb, native_a=None, native_b=None, spatial_key="spatial", unit_spacing=None,
               mounting_prior=False, seed=0, pose_sets=False, **kw):
    """Check how far an alignment of section B onto section A can be trusted, without labels.

    A, B        AnnData (expression in .X, slide coordinates in .obsm[spatial_key]), or count matrices /
                DataFrames with the same genes (then pass native_a / native_b)
    xa, xb      coordinates returned by the aligner for A's and B's spots (same units as each other)
    native_a/b  slide coordinates before alignment (default: .obsm[spatial_key])
    unit_spacing  nearest-neighbour spot spacing in your units; estimated when None. PoiseST's length
                parameters (100 um kernel, 250 um radius, ...) are defined for a spacing of 100 units, so all
                coordinates are rescaled internally and results are returned in your units.
    mounting_prior  False by default. Set True only when the sections are known to be mounted the same
                side up; this external assumption can trigger a move when expression cannot resolve handedness.
    The selected candidate is returned as suggested_xb. corrected_xb changes only when automatic_correction
    is True. 'No better pose found' is not proof of correctness; an unassessable pair includes a reason.
    pose_sets   also report an exploratory candidate set (thresholds per tissue-symmetry bin from 1,317
                development outputs, analysis step 39). 'correct' denotes a non-current singleton candidate,
                not permission to move or proof of correctness. Neither pose sets nor CRC margins replace
                the v0.6 policy for corrected_xb. Unassessable inputs do not receive a candidate set.
    Extra keyword arguments go to spot_confidence / audit (e.g. n_null=300).
    """
    if native_a is None:
        native_a = np.asarray(A.obsm[spatial_key], float)
    if native_b is None:
        native_b = np.asarray(B.obsm[spatial_key], float)
    native_a, native_b = np.asarray(native_a, float), np.asarray(native_b, float)
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    if len(xa) != len(native_a) or len(xb) != len(native_b):
        raise ValueError("xa / xb must have one row per spot of A / B")
    s = spacing(native_b) if unit_spacing is None else float(unit_spacing)
    if not np.isfinite(s) or s <= 0:
        raise ValueError("unit_spacing must be positive and finite; supply it if native spot spacing cannot be estimated")
    k = 100.0 / s
    na, nb, ya, yb = native_a * k, native_b * k, xa * k, xb * k
    za, zb = shared_embedding(A, B, na, nb, seed=seed)
    conf_kw = {key: kw[key] for key in ("sigma", "radius", "n_null", "patch_um", "smooth_um", "radii", "n_dir",
                                       "min_local_um") if key in kw}
    aud_kw = {key: kw[key] for key in ("sigma", "radius", "n_null", "angles", "n_starts", "steps", "margin",
                                      "chirality_margin", "gross_margin", "self_symmetry", "block_um", "n_boot",
                                      "min_pose_score", "min_overlap") if key in kw}
    unknown = kw.keys() - (conf_kw.keys() | aud_kw.keys())
    if unknown:
        raise TypeError(f"unsupported check_pair arguments: {', '.join(sorted(unknown))}")
    a = audit(za, zb, ya, yb, nb, mounting_prior=mounting_prior, native_a=na, seed=seed, **aud_kw)
    r = spot_confidence(za, zb, ya, yb, nb, seed=seed, **conf_kw)
    spots = pd.DataFrame({"confidence": r["confidence"], "confidence_smoothed": r["confidence_sm"],
                          "local_rank": r["local_rank"], "shift_gain": r["shift_gain"],
                          "suggested_dx": r["best_offset"][:, 0] / k, "suggested_dy": r["best_offset"][:, 1] / k,
                          "has_overlap": r["has_overlap"]},
                         index=getattr(B, "obs_names", None))
    apply = bool(a["automatic_correction"])
    suggested = a["best_pose_xb"] / k
    pset = pdec = None
    if pose_sets and not a["assessable"]:
        pset, pdec = [], "not_assessable"
    elif pose_sets:
        cands = pose_candidates(za, zb, ya, yb, seed=seed)
        members, pdec = _pose_set(cands, q_for_symmetry(a.get("self_symmetry")))
        pset = [{"mirror": bool(m["pose"][0]), "rotation_deg": m["pose"][1], "dx": m["pose"][2] / k,
                 "dy": m["pose"][3] / k, "score": m["score"], "is_current": bool(m["is_current"])} for m in members]
    return PairReport(pair_score=float((spots["confidence"].mean() + spots["local_rank"].mean()) / 2),
                      verdict=a["verdict"], change=a["change"], chirality=a["chirality"], automatic_correction=apply,
                      correction_source=a["correction_source"], assessable=bool(a["assessable"]), reason=a["reason"],
                      mounting_prior_applied=bool(a["mounting_prior_applied"]), suggested_xb=suggested,
                      corrected_xb=suggested.copy() if apply else xb.copy(), spots=spots,
                      details={kk: v for kk, v in a.items() if kk != "best_pose_xb"}, pose_set=pset,
                      pose_set_decision=pdec)


def check_series(sections, positions, **kw):
    """Check consecutive pairs of a serial-section stack.

    sections   list of AnnData (or matrices), in cutting order
    positions  list of aligned coordinates, one array per section, all in one common frame
    Returns a DataFrame with one row per consecutive pair and the PairReports. Decisions, abstention reasons
    and correction sources are preserved. Coordinates are not changed or propagated to later pairs.
    """
    if len(sections) != len(positions):
        raise ValueError("positions must have one coordinate array per section")
    rows, reports = [], []
    for i in range(len(sections) - 1):
        rep = check_pair(sections[i], sections[i + 1], positions[i], positions[i + 1], **kw)
        reports.append(rep)
        rows.append({"A": i, "B": i + 1, "pair_score": rep.pair_score, "verdict": rep.verdict, "change": rep.change,
                     "chirality": rep.chirality, "apply_correction": rep.apply_correction,
                     "automatic_correction": rep.automatic_correction, "correction_source": rep.correction_source,
                     "assessable": rep.assessable, "reason": rep.reason,
                     "mounting_prior_applied": rep.mounting_prior_applied})
    return pd.DataFrame(rows, columns=["A", "B", "pair_score", "verdict", "change", "chirality", "apply_correction",
                                       "automatic_correction", "correction_source", "assessable", "reason",
                                       "mounting_prior_applied"]), reports
