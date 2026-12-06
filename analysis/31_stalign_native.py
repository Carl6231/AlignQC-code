"""Run pinned STalign and retain its native matching posterior for comparison.

Use e/stalign_external/bin/python. Eight fixed initial rotations (0:45:315),
centroid-matched translations, 50-um density images, and 1000 iterations with
sigmaM=0.2 are fixed before evaluation. No expression or landmarks fit STalign.
The default preserves raw raster density as in the authors' input. The earlier
unit-max normalization inherited from the project worker is a sensitivity setting.
The posterior describes the matched image component, not positional correctness.
Models are run sequentially on two CPU threads. Source landmarks are transformed
only after all eight fits; target landmark positions are never read here.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "149037e8eec881bcaaf88254846bbfd6f4215a8c"


def sample_posterior(y, x, posterior, xy):
    """Native posterior is defined on target pixels; outside its domain is missing."""
    return RegularGridInterpolator((y, x), posterior, bounds_error=False, fill_value=np.nan)(xy[:, ::-1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/STalign_Vizgen/raw")
    parser.add_argument("--data", type=Path, default=ROOT / "data/STalign_Vizgen/bins100")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-scaling", choices=("raw_density", "unit_max"), default="raw_density")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite native STalign runs: {out}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from STalign import STalign as st
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    np.random.seed(0)
    torch.manual_seed(0)
    A, B = [ad.read_h5ad(args.data / f"{sample}.h5ad") for sample in ("S2R2", "S2R3")]
    ca = pd.read_csv(args.raw / "STalign_S2R2.csv.gz", usecols=["x", "y"]).to_numpy()
    cb = pd.read_csv(args.raw / "STalign_S2R3_to_S2R2.csv.gz", usecols=["center_x", "center_y"]).to_numpy()
    na, nb = A.obsm["spatial"], B.obsm["spatial"]
    xj, yj, target = st.rasterize(ca[:, 0], ca[:, 1], dx=50., draw=0)[:3]
    xi, yi, source = st.rasterize(cb[:, 0], cb[:, 1], dx=50., draw=0)[:3]
    source_max, target_max = float(source.max()), float(target.max())
    if args.image_scaling == "unit_max":
        source, target = source/source_max, target/target_max
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for deg in range(0, 360, 45):
        import time
        start = time.monotonic()
        angle = np.deg2rad(deg)
        Rxy = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        txy = ca.mean(0)-Rxy@cb.mean(0)
        # STalign uses y,x order internally; both axes of the linear map change order.
        L, T = Rxy[::-1, ::-1].copy(), txy[::-1].copy()
        print(f"Starting STalign initial angle {deg}; no landmark initialization", flush=True)
        model = st.LDDMM([yi, xi], source, [yj, xj], target, L=L, T=T,
                         niter=1000, sigmaM=0.2, device="cpu")
        mapped = st.transform_points_source_to_target(model["xv"], model["v"], model["A"], nb[:, ::-1].copy())
        xb = mapped.detach().cpu().numpy()[:, ::-1]
        WM = model["WM"].detach().cpu().numpy()
        if not np.isfinite(xb).all() or not np.isfinite(WM).all() or np.any((WM<0)|(WM>1)):
            raise ValueError(f"nonfinite positions or invalid native posterior at angle {deg}")
        posterior = sample_posterior(yj, xj, WM, xb)
        np.savez_compressed(out / f"angle_{deg:03d}.npz", native_a=na, native_b=nb, aligned_b=xb,
                            matching_probability=posterior, source_commit=SOURCE_COMMIT,
                            image_scaling=args.image_scaling,
                            A=model["A"].detach().cpu().numpy(), v=model["v"].detach().cpu().numpy(),
                            xv0=model["xv"][0].detach().cpu().numpy(), xv1=model["xv"][1].detach().cpu().numpy(),
                            WM=WM, target_y=yj, target_x=xj)
        rows.append(dict(initial_angle_deg=deg, source_commit=SOURCE_COMMIT, niter=1000,
                         sigmaM=0.2, raster_um=50, status="success", runtime_s=time.monotonic()-start,
                         image_scaling=args.image_scaling, source_density_max=source_max, target_density_max=target_max,
                         posterior_domain_fraction=float(np.isfinite(posterior).mean()),
                         mean_matching_probability=(float(posterior[np.isfinite(posterior)].mean())
                                                    if np.isfinite(posterior).any() else np.nan)))
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        plt.close("all")
        print(f"Completed angle {deg} in {rows[-1]['runtime_s']:.1f}s", flush=True)
    # Inference-only mapping of source query points after every model is frozen.
    points = np.asarray(np.load(args.raw / "Merfish_S2_R3_points.npy", allow_pickle=True).item()["all"], float)
    for deg in range(0, 360, 45):
        file = out / f"angle_{deg:03d}.npz"
        with np.load(file) as z:
            values = {k: z[k] for k in z.files}
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
        mapped = st.transform_points_source_to_target([tensor(values["xv0"]), tensor(values["xv1"])],
                                                      tensor(values["v"]), tensor(values["A"]), points[:, ::-1].copy())
        xy = mapped.detach().cpu().numpy()[:, ::-1]
        values.update(landmark_source=points, landmark_positions=xy,
                      landmark_matching_probability=sample_posterior(values["target_y"], values["target_x"], values["WM"], xy))
        np.savez_compressed(file, **values)
    print("Completed eight native STalign fits; no target-landmark error was used or evaluated here.", flush=True)


if __name__ == "__main__":
    main()
