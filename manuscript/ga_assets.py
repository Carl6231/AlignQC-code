"""Shared drawing helpers for the graphical abstract: real Allen sections coloured by CCF division."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIBRE, VENT, NONE = "#C4CAD3", "#DCE2E9", "#E3E6EA"
COLOURS = {"Isocortex": "#45B5A4", "OLF": "#8ED1BF", "HPF": "#F0BE4A", "CTXsp": "#BFDF9F", "STR": "#6CA6DE", "PAL": "#3A68AE",
           "TH": "#E8704F", "HY": "#D2475A", "MB": "#AE78A2", "P": "#F3A05C", "MY": "#F6B5A0", "CB": "#E6D29A"}
for k in ("lfbs", "cm", "cbf", "mfbs", "scwm", "eps", "fiber tracts-unassigned"):
    COLOURS[k] = FIBRE
for k in ("VL", "V3", "V4", "AQ"):
    COLOURS[k] = VENT
for k in ("unassigned", "brain-unassigned"):
    COLOURS[k] = NONE


class Brain:
    def __init__(self):
        z = np.load(ROOT / "results/48_graphical_abstract_assets/allen_sections.npz")
        self.depth = z["z_mm"]
        self.n = len(self.depth)
        self.xy = {k: [z[f"{k}_{i:02d}"].astype(float) for i in range(self.n)] for k in ("before", "after", "ref")}
        self.colour = [np.array([COLOURS[v] for v in z[f"division_{i:02d}"]]) for i in range(self.n)]
        centre = np.vstack(self.xy["ref"]).mean(0)
        for k in self.xy:                                   # centre on the brain; image y points down
            self.xy[k] = [(p - centre) * [1, -1] for p in self.xy[k]]

    def section(self, ax, variant, i, s=3.0, alpha=1.0, shift=(0, 0), colour=None, zorder=2):
        p = self.xy[variant][i] + shift
        ax.scatter(p[:, 0], p[:, 1], s=s, c=self.colour[i] if colour is None else colour, alpha=alpha, lw=0,
                   marker="s", rasterized=True, zorder=zorder)

    def stack(self, ax, variant, s=1.1, squash=.36, rise=.20, step=1.0, clip=7.5, every=1, fade=None):
        """Oblique view: sections are plates seen from the front-left, depth runs to the right."""
        for i in range(self.n - 1, -1, -1)[::every] if False else range(0, self.n, every):
            p = self.xy[variant][i]
            keep = np.abs(p).max(1) < clip * 3
            X = self.depth[i] * step + p[keep, 0] * squash
            Y = p[keep, 1] + p[keep, 0] * rise
            a = 1.0 if fade is None else fade[i]
            ax.scatter(X, Y, s=s, c=self.colour[i][keep], lw=0, marker="s", rasterized=True, zorder=2 + i * .01, alpha=a)


def deck(brain, ax, variant, indices, origin=(0, 0), gap=2.6, squash=.42, rise=.22, s=1.6, alpha=1.0, clip=None,
         shadow=True, scale=1.0, lift=0.0):
    """Exploded stack: selected sections drawn as tilted plates, back to front."""
    for k, i in enumerate(indices):
        p = brain.xy[variant][i] * scale
        cx = origin[0] + k * gap
        X, Y = cx + p[:, 0] * squash, origin[1] + p[:, 1] + p[:, 0] * rise
        layers = []
        if shadow:
            layers.append(ax.scatter(X + .16, Y - .16, s=s * 2.4, c="#1F3F63", lw=0, marker="s", rasterized=True,
                                     zorder=lift + 3 + k * .01, alpha=.10 * alpha))
            layers.append(ax.scatter(X, Y, s=s * 3.2, c="white", lw=0, marker="s", rasterized=True, zorder=lift + 3.002 + k * .01,
                                     alpha=alpha))
        layers.append(ax.scatter(X, Y, s=s, c=brain.colour[i], lw=0, marker="s", rasterized=True, zorder=lift + 3.004 + k * .01,
                                 alpha=alpha))
        if clip is not None:
            for layer in layers:
                layer.set_clip_path(clip)


def flat_section(ax, xy, colours, centre, scale, s=1.0, alpha=1.0, zorder=3.0, halo=True):
    """One section seen face-on at `centre`, `scale` axis units per mm."""
    p = np.asarray(xy) * scale
    X, Y = centre[0] + p[:, 0], centre[1] + p[:, 1]
    if halo:
        ax.scatter(X, Y, s=s * 3.0, c="white", lw=0, marker="s", rasterized=True, zorder=zorder, alpha=alpha)
    ax.scatter(X, Y, s=s, c=colours, lw=0, marker="s", rasterized=True, zorder=zorder + .002, alpha=alpha)


def tilted_deck(ax, brain, variant, indices, origin, gap, scale, s, squash=.46, rise=.20, alpha=1.0, zorder=3.0):
    """Selected sections as tilted plates, `scale` axis units per mm."""
    for k, i in enumerate(indices):
        p = brain.xy[variant][i] * scale
        X, Y = origin[0] + k * gap + p[:, 0] * squash, origin[1] + p[:, 1] + p[:, 0] * rise
        z = zorder + k * .01
        ax.scatter(X + .11 * scale, Y - .11 * scale, s=s * 2.4, c="#1F3F63", lw=0, marker="s", rasterized=True, zorder=z, alpha=.10 * alpha)
        ax.scatter(X, Y, s=s * 3.0, c="white", lw=0, marker="s", rasterized=True, zorder=z + .002, alpha=alpha)
        ax.scatter(X, Y, s=s, c=brain.colour[i], lw=0, marker="s", rasterized=True, zorder=z + .004, alpha=alpha)


def rotate(xy, degrees, mirror=False):
    t = np.deg2rad(degrees)
    out = np.asarray(xy) * ([-1, 1] if mirror else [1, 1])
    return out @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T


def region_calls(brain, variant, i, radius=.15):
    """Colour each bin of section i by the atlas region found at its reconstructed position (grey if none within 150 um)."""
    from scipy.spatial import cKDTree
    distance, index = cKDTree(brain.xy["ref"][i]).query(brain.xy[variant][i], distance_upper_bound=radius)
    colours = np.full(len(distance), "#D9DDE2", dtype=object)
    found = np.isfinite(distance)
    colours[found] = brain.colour[i][index[found]]
    return colours, float(np.mean(found & (colours == brain.colour[i])))
