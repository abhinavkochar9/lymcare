"""POST HOC checks on the KDI of the scoring run (RERUN_PROTOCOL.md, amendment 7; asked by Dr. Lee
on 18 Dec after she saw the results). The full-sample analysis of rerun_score.py stays primary.
Nothing is rescored: this reads the trial values the scoring run wrote.

1. Median KDI per exercise and group, all scored recordings.
2. A rank-based comparison between the groups (Mann-Whitney, two-sided) per exercise; Holm
   across the three pumping exercises (Overhead, Pushdown, Horizontal). All six are shown.
3. Overhead Pumping without the survivor recordings whose KDI is above 5: the paper's contrast
   again (mixed_model.fit_outcome, same seed), and the rank-based test again.
4. The share of the summed survivor KDI for Overhead Pumping that those recordings carry.

    /opt/conda/bin/python rerun_posthoc_outliers.py   -> out/posthoc_outliers/
"""
import importlib.util, os, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
LF = os.path.join(HOME, "research/projects/lymphfit/LF_Prototype")
DATA = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18")
spec = importlib.util.spec_from_file_location("mixed_model", os.path.join(LF, "revision/results_revision/01_kdi_cohort/mixed_model.py"))
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)
SEED, LIMIT, PUMPING = 20260817, 5.0, ["OverheadPumping", "PushdownPumping", "HorizontalPumping"]
OUTD = os.path.join(HERE, "out", "posthoc_outliers"); os.makedirs(OUTD, exist_ok=True)
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


df = pd.read_csv(os.path.join(DATA, "out_private", "main", "trials.csv")).dropna(subset=["kdi"])
say("POST HOC checks on the KDI of the scoring run (amendment 7). The full-sample analysis stays primary.")
say(f"scored recordings: survivors {int((df.cohort == 'survivor').sum())}, healthy {int((df.cohort == 'healthy').sum())}")

rows = []
for ex in mm.EX_ORDER:
    s = df[(df.cohort == "survivor") & (df.exercise == ex)].kdi; h = df[(df.cohort == "healthy") & (df.exercise == ex)].kdi
    u = stats.mannwhitneyu(s, h, alternative="two-sided")
    rows.append(dict(exercise=mm.EX_PRETTY[ex], key=ex, n_survivors=len(s), n_healthy=len(h), survivor_median=round(float(s.median()), 2), healthy_median=round(float(h.median()), 2),
                     survivor_mean=round(float(s.mean()), 2), healthy_mean=round(float(h.mean()), 2), survivors_above_5=int((s > LIMIT).sum()), healthy_above_5=int((h > LIMIT).sum()),
                     mann_whitney_U=float(u.statistic), mann_whitney_p=float(u.pvalue)))
T = pd.DataFrame(rows)
T["mann_whitney_p_holm_3_pumping"] = np.nan
m = T.key.isin(PUMPING)
T.loc[m, "mann_whitney_p_holm_3_pumping"] = mm.holm(T.loc[m, "mann_whitney_p"].values)
T["mann_whitney_p_holm_all_6"] = mm.holm(T["mann_whitney_p"].values)
say("\n1 and 2. Medians and the rank-based comparison (Mann-Whitney, two-sided)")
for r in T.itertuples():
    say(f"   {r.exercise:18s} n {r.n_survivors:2d}/{r.n_healthy:2d}  median {r.survivor_median:5.2f} vs {r.healthy_median:5.2f}  (mean {r.survivor_mean:5.2f} vs {r.healthy_mean:5.2f})  "
        f"p {r.mann_whitney_p:.4f}" + (f", Holm over the three pumping exercises {r.mann_whitney_p_holm_3_pumping:.4f}" if r.key in PUMPING else "") + f", Holm over all six {r.mann_whitney_p_holm_all_6:.4f}"
        f"  | above 5: survivors {r.survivors_above_5}, healthy {r.healthy_above_5}")

ov = df[(df.cohort == "survivor") & (df.exercise == "OverheadPumping")]
hi = ov[ov.kdi > LIMIT]
share = float(hi.kdi.sum() / ov.kdi.sum())
say(f"\n3 and 4. Overhead Pumping: survivor recordings with KDI above 5: {len(hi)} of {len(ov)}; they carry {100 * share:.0f}% of the summed survivor KDI for the exercise "
    f"({hi.kdi.sum():.1f} of {ov.kdi.sum():.1f}); their values run from {hi.kdi.min():.1f} to {hi.kdi.max():.1f}")
res = []
for label, d in (("all scored recordings (primary)", df), (f"without the {len(hi)} Overhead Pumping survivor recordings above 5 (post hoc)", df.drop(hi.index))):
    mm.RNG = np.random.default_rng(SEED)
    _, tab, _ = mm.fit_outcome(d, "kdi")
    t = tab[tab.exercise == "OverheadPumping"].iloc[0]
    s = d[(d.cohort == "survivor") & (d.exercise == "OverheadPumping")].kdi; h = d[(d.cohort == "healthy") & (d.exercise == "OverheadPumping")].kdi
    u = stats.mannwhitneyu(s, h, alternative="two-sided")
    res.append(dict(analysis=label, n_survivors=int(t.n_survivor), n_healthy=int(t.n_healthy), survivor_mean=round(t.survivor_mean, 2), healthy_mean=round(t.healthy_mean, 2),
                    difference=round(t.adj_difference, 2), ci_lo=round(t.ci_lo, 2), ci_hi=round(t.ci_hi, 2), effect_size_d=round(t.effect_size_d, 2), p=float(t.p), p_holm_six=float(t.p_holm),
                    survivor_median=round(float(s.median()), 2), healthy_median=round(float(h.median()), 2), mann_whitney_p=float(u.pvalue)))
    say(f"   {label}: n {int(t.n_survivor)}/{int(t.n_healthy)}  {t.survivor_mean:.2f} vs {t.healthy_mean:.2f}  diff {t.adj_difference:+.2f} ({t.ci_lo:+.2f} to {t.ci_hi:+.2f})  d {t.effect_size_d:.2f}  "
        f"p {t.p:.4f}, Holm over six {t.p_holm:.4f}  | medians {s.median():.2f} vs {h.median():.2f}, rank test p {u.pvalue:.4f}")
T.drop(columns="key").to_csv(os.path.join(OUTD, "Posthoc_Medians_Rank_Tests.csv"), index=False)
R = pd.DataFrame(res); R["share_of_summed_survivor_KDI_in_the_excluded"] = [np.nan, round(share, 3)]
R.to_csv(os.path.join(OUTD, "Posthoc_Overhead_Without_Outliers.csv"), index=False)
open(os.path.join(OUTD, "posthoc_outliers_summary.txt"), "w").write("\n".join(lines) + "\n")
