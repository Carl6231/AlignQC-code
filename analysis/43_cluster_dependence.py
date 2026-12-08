"""Subject-aware uncertainty and influence analyses of retained development outputs.

Full analysis: 1,317 outputs in four non-overlapping subject-connected blocks.
Within-subject sensitivity: 1,299 outputs in six donor/animal clusters, excluding
the 18 cross-donor outputs. Enumerate the exact cluster-bootstrap distribution
instead of adding Monte Carlo error to a small-cluster analysis. Each resample
retains paired methods and all within-cluster records. Re-rank cosine gains to
match the number of AlignQC interventions within that resample, without outcomes.

Also delete each subject and every incident cross-subject output, and refit the
existing conformal helpers in six strictly subject-disjoint folds of the within-
subject set. These are retrospective sensitivities, not new external cohorts,
an independent-row analysis, or population-level risk guarantees. No aligner,
embedding, pose search or production decision rule is changed.
"""
import argparse
import importlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from poisest.posesets import conformal_threshold, risk_controlled_margin

KEY = ["dataset","aligner","A","B"]
SCORES = ["alignqc","expr_sim","gene_corr","overlap","outline","consensus"]
ANIMALS = {"Allen pairs":"Allen-C57BL6J-638850", "AllenMERFISH":"Allen-C57BL6J-638850",
           "Zhuang-ABCA-1":"Zhuang-ABCA-1", "Zhuang-ABCA-3":"Zhuang-ABCA-3"}


def assign_subjects(data, donor_map):
    result = data.copy()
    for end in ("A","B"):
        result[f"subject_{end.lower()}"] = ["DLPFC-"+donor_map[str(s)] if ds=="DLPFC" else ANIMALS[ds]
                                           for ds,s in zip(result.dataset,result[end])]
    subjects = sorted(set(result.subject_a)|set(result.subject_b))
    parent = dict(zip(subjects,subjects))
    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a,b in zip(result.subject_a,result.subject_b):
        parent[find(b)] = find(a)
    components = {s:" + ".join(t for t in subjects if find(t)==find(s)) for s in subjects}
    result["block"] = result.subject_a.map(components)
    assert np.array_equal(result.block,result.subject_b.map(components))
    result["within_subject"] = result.subject_a.eq(result.subject_b)
    return result


def compositions(total, length):
    if length==1:
        yield (total,)
    else:
        for first in range(total+1):
            for tail in compositions(total-first,length-1):
                yield (first,)+tail


def cluster_draws(k):
    for counts in compositions(k,k):
        probability = math.factorial(k)/math.prod(math.factorial(n) for n in counts)/k**k
        yield np.asarray(counts,dtype=int),probability


def weighted_quantile(values, probabilities, q):
    values, probabilities = np.asarray(values,float),np.asarray(probabilities,float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.nan
    order = np.argsort(values[finite],kind="stable")
    x,p = values[finite][order],probabilities[finite][order]
    cdf = np.cumsum(p)/p.sum()
    return float(x[min(np.searchsorted(cdf,q,side="left"),len(x)-1)])


def matched_cosine_counts(data, weights, budget):
    weights = np.asarray(weights,dtype=int)
    ordered = data[data.gain.gt(1e-9)].sort_values(["gain"]+KEY,ascending=[False]+[True]*4).index.to_numpy()
    if budget > weights[ordered].sum():
        raise ValueError("not enough positive-gain candidates to match interventions")
    cumulative = np.cumsum(weights[ordered])-weights[ordered]
    chosen = np.zeros(len(data),dtype=int)
    chosen[ordered] = np.clip(budget-cumulative,0,weights[ordered])
    assert chosen.sum()==budget and np.all(chosen<=weights)
    return chosen


def statistics(data, weights=None):
    d = data.reset_index(drop=True)
    w = np.ones(len(d),dtype=int) if weights is None else np.asarray(weights,dtype=int)
    if len(w)!=len(d) or np.any(w<0) or w.sum()==0:
        raise ValueError("nonnegative cluster multiplicities with positive total are required")
    n = int(w.sum())
    qc = d.change.eq("gross").to_numpy()
    moves = int(w@qc)
    cosine = matched_cosine_counts(d,w,moves)
    hi = d.truth_higher_is_better.to_numpy(bool)
    before = d.truth_before.to_numpy(float)
    tolerance = np.where(hi,.02,50.)
    out = dict(n_outputs=n,accepted_each=moves)
    for name,after,counts in (("alignqc",d.truth_after.to_numpy(float),w*qc),
                               ("cosine",d.naive_truth.to_numpy(float),cosine)):
        improvement = np.where(hi,after-before,before-after)
        good = int(counts@(improvement>tolerance))
        bad = int(counts@(improvement < -tolerance))
        after_failed = np.where(hi,after<d.fail_thr,after>d.fail_thr)
        failures = int((w-counts)@d.failed_before.to_numpy(bool)+counts@after_failed)
        out.update({f"improved_{name}":good,f"worsened_{name}":bad,
                    f"improvement_rate_{name}":good/n,f"harm_rate_{name}":bad/n,
                    f"conditional_harm_{name}":bad/moves if moves else np.nan,
                    f"net_benefit_{name}":(good-bad)/n,f"failure_rate_{name}":failures/n})
    out["harm_reduction_per_output"] = out["harm_rate_cosine"]-out["harm_rate_alignqc"]
    out["harm_reduction_per_accepted"] = out["conditional_harm_cosine"]-out["conditional_harm_alignqc"]
    out["improvement_gain_per_output"] = out["improvement_rate_alignqc"]-out["improvement_rate_cosine"]
    out["net_benefit_gain_per_output"] = out["net_benefit_alignqc"]-out["net_benefit_cosine"]
    selected = w>0
    y = d.failed_before.to_numpy(bool)
    for score in SCORES:
        out[f"auroc_{score}"] = (roc_auc_score(y[selected],-d[score].to_numpy()[selected],sample_weight=w[selected])
                                  if len(np.unique(y[selected]))==2 else np.nan)
    out["auroc_delta"] = out["auroc_alignqc"]-out["auroc_expr_sim"]
    return out


def bootstrap(data, group_col, scheme):
    groups = sorted(data[group_col].unique())
    codes = pd.Categorical(data[group_col],categories=groups).codes
    point = statistics(data)
    rows = []
    for draw,(counts,p) in enumerate(cluster_draws(len(groups))):
        rows.append(dict(scheme=scheme,draw=draw,probability=p,
                         multiplicities="|".join(map(str,counts)),n_distinct_clusters=int(np.count_nonzero(counts)),
                         **statistics(data,counts[codes])))
    draws = pd.DataFrame(rows)
    assert np.isclose(draws.probability.sum(),1.)
    metrics = [k for k in point if not k.startswith(("n_","accepted_","improved_","worsened_"))]
    intervals = []
    for metric in metrics:
        values = draws[metric].to_numpy(float)
        valid_mass = float(draws.loc[np.isfinite(values),"probability"].sum())
        intervals.append(dict(scheme=scheme,n_outputs=len(data),n_clusters=len(groups),metric=metric,
                              estimate=point[metric],lower=weighted_quantile(values,draws.probability,.025),
                              upper=weighted_quantile(values,draws.probability,.975),valid_bootstrap_probability=valid_mass,
                              distinct_compositions=len(draws),ordered_draws=len(groups)**len(groups)))
    group_rows = []
    for group,subset in data.groupby(group_col):
        group_rows.append(dict(scheme=scheme,group=group,
                               n_subjects=len(set(subset.subject_a)|set(subset.subject_b)),**statistics(subset)))
    return draws,pd.DataFrame(intervals),pd.DataFrame(group_rows)


def delete_subject(data, subject):
    return data[data.subject_a.ne(subject)&data.subject_b.ne(subject)].copy()


def subject_calibration(assignments, out):
    extension = importlib.import_module("39_conformal_pose_sets")
    candidates = pd.read_csv(ROOT/"results/39_conformal/candidates.csv",dtype={"A":str,"B":str})
    candidates = candidates[candidates.dataset.ne("mHypothalamus")]
    per_pair = extension.per_alignment(candidates).merge(assignments,on=KEY,validate="many_to_one")
    audits = pd.read_csv(ROOT/"results/v0.5_legacy/18_calibration_v0.5/audits.csv",dtype={"A":str,"B":str})
    per_pair = per_pair.merge(audits[KEY+["self_symmetry"]],on=KEY,validate="many_to_one")
    assert len(per_pair)==2634 and np.isfinite(per_pair.self_symmetry).all()
    per_pair = per_pair[per_pair.within_subject].copy()
    per_pair["symmetry_bin"] = pd.cut(per_pair.self_symmetry,[-np.inf,.8,.9,np.inf],
                                      labels=["<0.8","0.8-0.9",">=0.9"],right=False)
    risk_rows,pose_rows,bin_rows = [],[],[]
    for scorer,table in per_pair.groupby("scorer"):
        assert len(table)==1299 and table.subject_a.nunique()==6
        for subject,test in table.groupby("subject_a"):
            calibration = table[table.subject_a.ne(subject)]
            assert subject not in set(calibration.subject_a)|set(calibration.subject_b)
            common = dict(scorer=scorer,held_out=subject,n_calibration=len(calibration),n_training_subjects=5)
            margin = risk_controlled_margin(calibration.gain,calibration.harmful,.01)
            row = extension.crc_eval(test,margin)
            row["harm_among_moves"] = row["worsened"]/row["moves"] if row["moves"] else np.nan
            risk_rows.append(dict(**common,alpha=.01,**row))
            q = conformal_threshold(calibration.nc,.1)
            pose_rows.append(dict(**common,alpha=.1,policy="pooled",q=q,**extension.summarise(extension.evaluate(test,q))))
            if scorer=="reference":
                parts = []
                for name,subset in test.groupby("symmetry_bin",observed=True):
                    cal = calibration[calibration.symmetry_bin.eq(name)]
                    threshold = conformal_threshold(cal.nc,.1)
                    bin_rows.append(dict(held_out=subject,symmetry_bin=str(name),n_calibration=len(cal),
                                         n_test=len(subset),q=threshold,empty_calibration=len(cal)==0))
                    parts.append(extension.evaluate(subset,threshold))
                pose_rows.append(dict(**common,alpha=.1,policy="symmetry bins",q=np.nan,
                                      **extension.summarise(pd.concat(parts,ignore_index=True))))
    for name,rows in (("loso_risk",risk_rows),("loso_pose_sets",pose_rows),("loso_bins",bin_rows)):
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/43_cluster_dependence")
    args = p.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        p.error("use a new output directory; existing results are preserved")
    data = pd.read_csv(ROOT/"results/34_baselines/naive/naive.csv",dtype={"A":str,"B":str})
    data = data[data.dataset.ne("mHypothalamus")].copy()
    scores = pd.read_csv(ROOT/"results/34_baselines/scores.csv",dtype={"A":str,"B":str})
    data = data.merge(scores[KEY+SCORES],on=KEY,validate="one_to_one")
    assert len(data)==1317 and not data.duplicated(KEY).any()
    assert np.isfinite(data[SCORES+["gain","truth_before","truth_after","naive_truth"]]).all().all()
    metadata = pd.read_csv(ROOT/"results/v0.5_legacy/01_data/dlpfc_summary.csv",dtype={"sample":str})
    data = assign_subjects(data,metadata.set_index("sample").donor.to_dict())
    assert data.block.nunique()==4 and (~data.within_subject).sum()==18
    within = data[data.within_subject].copy()
    assert len(within)==1299 and within.subject_a.nunique()==6
    full = statistics(data)
    assert tuple(full[k] for k in ["accepted_each","improved_alignqc","worsened_alignqc","improved_cosine","worsened_cosine"])==(207,204,2,138,54)
    out.mkdir(parents=True,exist_ok=True)
    assignments = data[KEY+["subject_a","subject_b","block","within_subject"]]
    assignments.to_csv(out/"assignments.csv",index=False)
    draws,intervals,groups,points = [],[],[],[]
    for subset,col,scheme in ((data,"block","full_connected_blocks"),(within,"subject_a","within_subject_clusters")):
        b,ci,g = bootstrap(subset,col,scheme)
        draws.append(b);intervals.append(ci);groups.append(g)
        points.append(dict(scheme=scheme,**statistics(subset)))
    pd.concat(draws,ignore_index=True).to_csv(out/"bootstrap_distribution.csv",index=False)
    summary = pd.concat(intervals,ignore_index=True)
    summary.to_csv(out/"intervals.csv",index=False)
    pd.concat(groups,ignore_index=True).to_csv(out/"groups.csv",index=False)
    pd.DataFrame(points).to_csv(out/"estimates.csv",index=False)
    deletion = []
    for subject in sorted(set(data.subject_a)|set(data.subject_b)):
        subset = delete_subject(data,subject)
        deletion.append(dict(omitted_subject=subject,n_removed=len(data)-len(subset),**statistics(subset)))
    pd.DataFrame(deletion).to_csv(out/"subject_deletion.csv",index=False)
    subject_calibration(assignments,out)
    display = summary[summary.metric.isin(["auroc_delta","harm_reduction_per_accepted","net_benefit_gain_per_output"])]
    print(display.to_string(index=False),flush=True)
    print(pd.DataFrame(deletion).to_string(index=False),flush=True)
    print("Exact percentile bootstrap intervals reflect few heterogeneous biological blocks, not guaranteed population coverage.",flush=True)


if __name__=="__main__":
    main()
