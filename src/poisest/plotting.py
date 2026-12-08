"""Optional plots (requires matplotlib)."""
import numpy as np


def plot_pair(report, xa, xb, ax=None, title=None):
    """Reference A in grey, B's spots at their aligned positions coloured by confidence (0.5 = chance)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("conf", ["#c0302f", "#f3b3a6", "#f0efec", "#9ec5f4", "#184f95"])
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(xa[:, 0], xa[:, 1], s=4, color="#d6d5cf", lw=0)
    c = report.spots["confidence"].to_numpy()
    m = np.isfinite(c)
    ax.scatter(xb[~m, 0], xb[~m, 1], s=4, color="#898781", lw=0, marker="x")
    sc = ax.scatter(xb[m, 0], xb[m, 1], s=5, c=c[m], cmap=cmap, vmin=0, vmax=1, lw=0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"pair score {report.pair_score:.2f} | {report.verdict}", fontsize=8)
    return sc
