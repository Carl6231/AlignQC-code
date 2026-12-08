"""Step 50: the step-49 landmark test repeated on every section pair that the public copies allow.

Step 49 used one pair per tissue. Here every unordered pair of sections inside each collection is evaluated with
the same v0.6 defaults, the same gene rule and the same six input placements; nothing is tuned.

  mob_st1k      mouse olfactory bulb, ST1K (200-um pitch): Rep1_MOB ... Rep12_MOB, 66 pairs.
                The mapping of the twelve sections to animals is not given in the sources used here, so the
                collection is treated as ONE biological unit and no animal-level claim is made.
  heart_visium  human developing heart, Visium (100-um pitch): V10F24-105_A1 ... D1, 6 pairs, one donor
                (Eggplant individual 0). The three sections of the second donor are not part of the public
                H5AD copy and are therefore not analysed.

In each pair the lower-numbered section is the reference and the other one moves. Landmarks shared by both
sections are used (at least eight are required). As in step 49, landmarks build the landmark_rigid_* INPUTS and
score the outputs; AlignQC never sees them. Every decision is written before any landmark error is computed.
Pairs share sections and are therefore not independent; counts are descriptive, not a population estimate.

Pre-specified summaries (repository conventions): a gross error is a median landmark error above 500 um; a
placement is called improved / worsened when the median landmark error changes by more than one spot pitch.

    python analysis/50_external_landmarks_all_pairs.py --data-root <root> --output results/50_external_landmarks_all_pairs_v0.6
"""
import argparse
import importlib.util
import itertools
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
import common3d as c3
from poisest import __version__, audit, shared_embedding, spot_confidence

spec = importlib.util.spec_from_file_location("step49", ROOT / "analysis/49_external_landmarks.py")
s49 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s49)

EGGPLANT_COMMIT = "69f8796f7384d2a321177db52db13ad89327095e"
ANNOTATIONS = f"https://raw.githubusercontent.com/almaan/eggplant/{EGGPLANT_COMMIT}/data"
# name -> (Figshare file id, bytes); Figshare articles 22825535 (MOB) and 22909964 (heart).
FILES = {
    "mob_st1k": ("mob", 200.0, {f"Rep{k}_MOB": v for k, v in zip(range(1, 13), [
        (40581404, 31285410), (40581407, 31435088), (40581410, 30723848), (40581413, 30379728), (40581416, 29833606),
        (40581419, 29250313), (40581422, 28971720), (40581425, 27759716), (40581428, 27957732), (40581431, 32008547),
        (40581434, 30528616), (40581437, 31612800)])}),
    "heart_visium": ("human-developmental-heart", 100.0, {
        "V10F24-105_A1": (40645037, 101362276), "V10F24-105_B1": (40645043, 102263920),
        "V10F24-105_C1": (40645046, 104361312), "V10F24-105_D1": (40645049, 108538628)}),
}
GROSS_UM, MIN_LANDMARKS = 500.0, 8


def fetch(url, path, expected=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        print(f"Downloading {path.name}", flush=True)
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with part.open("wb") as stream:
                for chunk in response.iter_content(1 << 20):
                    stream.write(chunk)
        if expected is not None and part.stat().st_size != expected:
            raise ValueError(f"incomplete download: {part}")
        part.replace(path)
    if expected is not None and path.stat().st_size != expected:
        raise ValueError(f"unexpected size: {path}")


def prepare(base):
    """Download missing sections and check that the H5AD landmarks equal the Eggplant authors' pinned TSV files."""
    for dataset, (source, _, samples) in FILES.items():
        for sample, (file_id, size) in samples.items():
            h5, tsv = base / dataset / f"{sample}.h5ad", base / dataset / f"{sample}.tsv"
            fetch(f"https://ndownloader.figshare.com/files/{file_id}", h5, size)
            fetch(f"{ANNOTATIONS}/{source}/landmarks/{sample}.tsv", tsv)
            labels = pd.read_csv(tsv, sep="\t", index_col=0)
            with h5py.File(h5, "r") as f:
                curated = f["uns/curated_landmarks"]
                assert curated["_index"].asstr()[()].tolist() == labels.index.tolist(), sample
                saved = np.column_stack([curated["xcoord"][()], curated["ycoord"][()]])
            np.testing.assert_allclose(labels[["xcoord", "ycoord"]].to_numpy(float), saved, rtol=0, atol=1e-9)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f"refusing to overwrite an external test: {out}")
    base = args.data_root.resolve() / "data/external_landmarks/eggplant"
    prepare(base)
    (out / "placements").mkdir(parents=True)
    rows, stored, inputs = [], {}, []
    for dataset, (_, pitch, samples) in FILES.items():
        names = list(samples)
        for sa, sb in itertools.combinations(names, 2):
            pair = f"{sa}<-{sb}"
            (A, ka), (B, kb) = s49.load(base / dataset / f"{sa}.h5ad", pitch), s49.load(base / dataset / f"{sb}.h5ad", pitch)
            A, B, n_shared, n_detected = s49.select_genes(A, B)
            na, nb = A.obsm["spatial"], B.obsm["spatial"]
            la, lb = [pd.read_csv(base / dataset / f"{s}.tsv", sep="\t", index_col=0) for s in (sa, sb)]
            common = la.index.intersection(lb.index)
            if len(common) < MIN_LANDMARKS:
                raise ValueError(f"{pair}: only {len(common)} shared landmarks")
            pa = la.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * ka
            pb = lb.loc[common, ["xcoord", "ycoord"]].to_numpy(float) * kb
            inputs.append(dict(dataset=dataset, pair=pair, reference=sa, moving=sb, spot_pitch_um=pitch,
                               n_reference_spots=A.n_obs, n_moving_spots=B.n_obs, n_shared_genes=n_shared,
                               n_detected_genes=n_detected, n_genes=A.n_vars, n_landmarks=len(common)))
            za, zb = shared_embedding(A, B, na, nb)
            cases = []
            for name, reflection in (("fgw_so2", False), ("fgw_o2", True)):
                _, aligned = c3.run_fgw(A, B, allow_reflection=reflection)
                cases.append(dict(name=name, base=name, transform=c3.fit_rigid(nb, aligned, True)))
            G = c3.fit_rigid(pb, pa, False)
            placed = c3.apply(G, nb)
            for label, pose in s49.PERTURBATIONS.items():
                cases.append(dict(name=f"landmark_rigid_{label}", base="landmark_rigid",
                                  transform=c3.compose(s49.pose_transform(placed, pose), G)))
            for case in cases:
                start = time.monotonic()
                xb = c3.apply(case["transform"], nb)
                p = audit(za, zb, na, xb, nb, native_a=na)
                conf = spot_confidence(za, zb, na, xb, nb)
                identity = (np.eye(2), np.zeros(2))
                expression = s49.pose_transform(xb, p["expression_pose"]) if p["expression_change"] == "gross" else identity
                conditional = s49.pose_transform(xb, p["best_pose"]) if p["automatic_correction"] else identity
                g, l = s49.finite_mean(conf["confidence"]), s49.finite_mean(conf["local_rank"])
                rows.append(dict(dataset=dataset, pair=pair, reference=sa, moving=sb, case=case["name"], base=case["base"],
                                 version=__version__, n_genes=A.n_vars, automatic_expression=p["expression_change"] == "gross",
                                 automatic_conditional_prior=p["automatic_correction"], mean_global_percentile=g,
                                 mean_local_rank=l, pair_score=(g + l) / 2,
                                 mean_expression_cosine=s49.finite_mean(conf["similarity"]), runtime_qc_s=time.monotonic() - start,
                                 **{k: p[k] for k in ("verdict", "change", "assessable", "reason", "chirality", "chirality_gap",
                                                      "self_symmetry", "reflected_input", "mounting_prior_applied",
                                                      "correction_source", "expression_change", "expression_score",
                                                      "current_score", "selected_score", "current_overlap", "selected_overlap")}))
                stored[(dataset, pair, case["name"])] = dict(transform=case["transform"], expression=expression,
                                                              conditional=conditional, pa=pa, pb=pb)
                np.savez_compressed(out / "placements" / f"{dataset}__{sa}__{sb}__{case['name']}.npz",
                                    R_before=case["transform"][0], t_before=case["transform"][1], R_expression=expression[0],
                                    t_expression=expression[1], R_conditional=conditional[0], t_conditional=conditional[1])
            pd.DataFrame(rows).to_csv(out / "decisions.csv", index=False)
            print(f"{dataset} {pair}: " + "; ".join(f"{r['case'].replace('landmark_rigid_', '')}={r['expression_change']}"
                                                    for r in rows[-len(cases):]), flush=True)
    pd.DataFrame(inputs).to_csv(out / "inputs.csv", index=False)

    # Evaluation starts only after every decision above has been saved.
    pitch_of = {d: v[1] for d, v in FILES.items()}
    points, summaries = [], []
    for row in rows:
        obj = stored[(row["dataset"], row["pair"], row["case"])]
        before = c3.apply(obj["transform"], obj["pb"])
        positions = dict(before=before, expression=c3.apply(obj["expression"], before),
                         conditional_prior=c3.apply(obj["conditional"], before))
        distances = {k: np.linalg.norm(v - obj["pa"], axis=1) for k, v in positions.items()}
        summaries.append({**row, "n_landmarks": len(obj["pa"]),
                          **{f"median_tre_{k}_um": float(np.median(v)) for k, v in distances.items()}})
        for k in range(len(obj["pa"])):
            points.append(dict(dataset=row["dataset"], pair=row["pair"], case=row["case"], point=k,
                               **{f"tre_{key}_um": v[k] for key, v in distances.items()}))
    pd.DataFrame(points).to_csv(out / "landmark_errors.csv", index=False)
    S = pd.DataFrame(summaries)
    S["spot_pitch_um"] = S.dataset.map(pitch_of)
    for policy in ("expression", "conditional_prior"):
        delta = S[f"median_tre_{policy}_um"] - S.median_tre_before_um
        S[f"improved_{policy}"] = delta < -S.spot_pitch_um
        S[f"worsened_{policy}"] = delta > S.spot_pitch_um
    S.to_csv(out / "summary.csv", index=False)
    table = []
    for (dataset, case), g in S.groupby(["dataset", "case"], sort=False):
        row = dict(dataset=dataset, case=case, n_pairs=len(g), gross_before=int((g.median_tre_before_um > GROSS_UM).sum()),
                   median_before_um=g.median_tre_before_um.median())
        for policy, moved in (("expression", g.automatic_expression), ("conditional_prior", g.automatic_conditional_prior)):
            row.update({f"moved_{policy}": int(moved.sum()), f"improved_{policy}": int(g[f"improved_{policy}"].sum()),
                        f"worsened_{policy}": int(g[f"worsened_{policy}"].sum()),
                        f"gross_after_{policy}": int((g[f"median_tre_{policy}_um"] > GROSS_UM).sum()),
                        f"median_after_{policy}_um": g[f"median_tre_{policy}_um"].median()})
        table.append(row)
    T = pd.DataFrame(table)
    T.to_csv(out / "case_summary.csv", index=False)
    # Leave-one-section-out range of the remaining gross errors, because pairs share sections.
    loso = []
    for dataset, (_, _, samples) in FILES.items():
        g = S[S.dataset == dataset]
        for policy in ("before", "expression", "conditional_prior"):
            rates = [float((h[f"median_tre_{policy}_um"] > GROSS_UM).mean())
                     for s in samples for h in [g[(g.reference != s) & (g.moving != s)]]]
            loso.append(dict(dataset=dataset, policy=policy, gross_fraction_all=float((g[f"median_tre_{policy}_um"] > GROSS_UM).mean()),
                             gross_fraction_min_without_one_section=min(rates), gross_fraction_max_without_one_section=max(rates)))
    L = pd.DataFrame(loso)
    L.to_csv(out / "leave_one_section_out.csv", index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    text = "\n".join([f"AlignQC {__version__}: fixed rules on every section pair of two landmark collections.",
                      "Pairs share sections (not independent). MOB animal mapping unresolved: one biological unit. Heart: one donor.",
                      "landmark_rigid_* inputs are built from the landmarks; decisions never use landmarks.",
                      f"gross error: median landmark error > {GROSS_UM:.0f} um; improved/worsened: change larger than one spot pitch.", "",
                      T.round(1).to_string(index=False), "", L.round(3).to_string(index=False)])
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
