import pandas as pd
d = pd.read_csv(r"D:\lizhenhan\results\18_calibration_v0.4\audits.csv")
pd.set_option("display.width", 250)
called = d.chirality != "unverifiable"
w = d[called & ((d.chirality == "as aligned") == d.mirrored)]
print("wrong chirality call:\n", w[["dataset", "aligner", "A", "B", "chirality_gap", "chirality_p", "self_symmetry", "mirrored",
                                    "truth_before", "truth_after"]].to_string())
g = d[d.change == "gross"].copy()
hb = g.truth_higher_is_better
g["worse"] = (hb & (g.truth_after < g.truth_before - 0.02)) | (~hb & (g.truth_after > g.truth_before + 50))
g["better"] = (hb & (g.truth_after > g.truth_before + 0.02)) | (~hb & (g.truth_after < g.truth_before - 50))
print("\ngross by dataset:\n", g.groupby("dataset")[["better", "worse"]].sum())
print("\nworse gross:\n", g[g.worse][["dataset", "aligner", "A", "B", "improvement", "truth_before", "truth_after", "chirality"]].round(3).to_string())
for m in (0.02, 0.05, 0.1):
    s = g[g.improvement >= m]
    print(f"gross & improvement >= {m}: n {len(s)}, better {int(s.better.sum())}, worse {int(s.worse.sum())}; "
          f"by dataset better/worse: " + "; ".join(f"{k} {int(v.better.sum())}/{int(v.worse.sum())}" for k, v in s.groupby('dataset')))
fixable = ~(g.mirrored & (g.chirality == "unverifiable"))
s = g[(g.improvement >= 0.1) & fixable]
print(f"gross & improvement >= 0.1, excluding mirrored-and-unverifiable (needs mounting prior): n {len(s)}, "
      f"better {int(s.better.sum())}, worse {int(s.worse.sum())}; by dataset: "
      + "; ".join(f"{k} {int(v.better.sum())}/{int(v.worse.sum())}" for k, v in s.groupby('dataset')))
m = g[(g.improvement >= 0.1) & ~fixable]
print(f"mirrored-and-unverifiable among them: n {len(m)}, better {int(m.better.sum())}, worse {int(m.worse.sum())}")
