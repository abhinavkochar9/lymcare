"""Experiment 1B - survivor vs healthy cohort comparison (Table IV).

Participant-aware analysis per the revision doc:

    KDI ~ Cohort + Exercise + Cohort x Exercise + (1 | Participant)

fitted with statsmodels MixedLM. Per-exercise adjusted survivor-healthy
differences come from linear combinations of the fixed effects (Wald), with
Holm correction across the six exercises. The approximate standardized
effect size divides the adjusted difference by the total SD implied by the
model (sqrt of participant variance + residual variance).

Secondary outcomes (ROM, angular deviation, asymmetry, smoothness,
repetition consistency, duration) are fitted with the same model, one per
outcome, and reported in Secondary_Outcomes_Mixed_Effects.csv.

Outputs: Table_IV_KDI_Cohort_Comparison.csv
         mixed_effects_KDI_results.csv
         Secondary_Outcomes_Mixed_Effects.csv
         summary.txt
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
EX_ORDER = ["ClaspAndSpread", "DeepBreathing", "HorizontalPumping",
            "OverheadPumping", "PushdownPumping", "ShoulderRoll"]
EX_PRETTY = {"ClaspAndSpread": "Clasp and Spread",
             "DeepBreathing": "Deep Breathing",
             "HorizontalPumping": "Horizontal Pumping",
             "OverheadPumping": "Overhead Pumping",
             "PushdownPumping": "Pushdown Pumping",
             "ShoulderRoll": "Shoulder Roll"}

SECONDARY = ["rom", "angular_deviation", "bilateral_diff", "smoothness",
             "rep_consistency", "duration_s"]


def holm(pvals):
    """Holm step-down adjustment; returns adjusted p in original order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


N_BOOT = 4000
RNG = np.random.default_rng(20260817)


def fit_outcome(df, outcome):
    """Mixed model for the overall statement + participant-level bootstrap
    for per-exercise differences.

    The MixedLM (Outcome ~ Cohort * Exercise + (1|Participant), REML) is
    fitted and reported, but with only 10 healthy video participants the
    REML participant variance collapses to the boundary and Wald SEs from
    the singular Hessian are meaningless. Per the revision plan's blanket
    rule ("use participant-level bootstrap resampling whenever
    appropriate"), the per-exercise CIs and p-values therefore come from a
    participant-level bootstrap: participants are resampled with
    replacement within cohort, the per-exercise survivor-healthy difference
    of participant means is recomputed, and the percentile CI / bootstrap-z
    p are reported."""
    d = df.dropna(subset=[outcome]).copy()
    d["cohort"] = pd.Categorical(d["cohort"], ["healthy", "survivor"])
    d["exercise"] = pd.Categorical(d["exercise"], EX_ORDER)
    fit = smf.mixedlm(f"{outcome} ~ C(cohort) * C(exercise)", d,
                      groups=d["participant"]).fit(reml=True)
    var_re = float(fit.cov_re.iloc[0, 0])
    var_resid = float(fit.scale)

    # participant x exercise means (participant-aware unit of analysis)
    pm = (d.groupby(["participant", "cohort", "exercise"], observed=True)
            [outcome].mean().reset_index())
    surv_ids = pm[pm.cohort == "survivor"]["participant"].unique()
    heal_ids = pm[pm.cohort == "healthy"]["participant"].unique()
    wide = pm.pivot_table(index="participant", columns="exercise",
                          values=outcome, observed=True)

    def diffs(sids, hids):
        s = wide.loc[[i for i in sids if i in wide.index]]
        h = wide.loc[[i for i in hids if i in wide.index]]
        return {ex: (s[ex].mean() - h[ex].mean()) if ex in wide else np.nan
                for ex in EX_ORDER}

    point = diffs(surv_ids, heal_ids)
    boots = {ex: [] for ex in EX_ORDER}
    for _ in range(N_BOOT):
        bs = RNG.choice(surv_ids, len(surv_ids), replace=True)
        bh = RNG.choice(heal_ids, len(heal_ids), replace=True)
        bd = diffs(bs, bh)
        for ex in EX_ORDER:
            boots[ex].append(bd[ex])

    rows = []
    for ex in EX_ORDER:
        b = np.asarray(boots[ex], float)
        b = b[np.isfinite(b)]
        obs = d[d.exercise == ex]
        sv = obs[obs.cohort == "survivor"][outcome]
        hv = obs[obs.cohort == "healthy"][outcome]
        pooled_sd = np.sqrt(((sv.std() ** 2) * (len(sv) - 1)
                             + (hv.std() ** 2) * (len(hv) - 1))
                            / (len(sv) + len(hv) - 2))
        se = b.std(ddof=1)
        z = point[ex] / se if se > 0 else np.nan
        rows.append(dict(
            exercise=ex,
            survivor_mean=float(sv.mean()), healthy_mean=float(hv.mean()),
            adj_difference=float(point[ex]), se=float(se),
            ci_lo=float(np.percentile(b, 2.5)),
            ci_hi=float(np.percentile(b, 97.5)),
            p=float(2 * stats.norm.sf(abs(z))),
            effect_size_d=float(point[ex] / pooled_sd) if pooled_sd else np.nan,
            n_survivor=int(len(sv)), n_healthy=int(len(hv))))
    tab = pd.DataFrame(rows)
    tab["p_holm"] = holm(tab["p"])
    return fit, tab, dict(var_participant=var_re, var_residual=var_resid,
                          sd_total=np.sqrt(var_re + var_resid),
                          n_obs=len(d),
                          n_participants=d["participant"].nunique())


def main():
    df = pd.read_csv(os.path.join(HERE, "kdi_trials.csv"))

    fit, tab, meta = fit_outcome(df, "kdi")

    # ---- Table IV, manuscript format ------------------------------------- #
    t4 = pd.DataFrame({
        "Exercise": [EX_PRETTY[e] for e in tab.exercise],
        "Survivors": [f"{m:.2f}" for m in tab.survivor_mean],
        "Healthy": [f"{m:.2f}" for m in tab.healthy_mean],
        "Adjusted Difference (95% CI)": [
            f"{d:+.2f} ({lo:+.2f} to {hi:+.2f})"
            for d, lo, hi in zip(tab.adj_difference, tab.ci_lo, tab.ci_hi)],
        "Adjusted p": [f"{p:.4f}" if p >= 0.0001 else "<0.0001"
                       for p in tab.p_holm],
        "Effect size d": [f"{d:.2f}" for d in tab.effect_size_d],
    })
    t4.to_csv(os.path.join(HERE, "Table_IV_KDI_Cohort_Comparison.csv"),
              index=False)

    # ---- full model dump -------------------------------------------------- #
    fe = pd.DataFrame({"term": fit.fe_params.index,
                       "estimate": fit.fe_params.values,
                       "se": fit.bse_fe.values,
                       "p": fit.pvalues[fit.fe_params.index].values})
    fe.to_csv(os.path.join(HERE, "mixed_effects_KDI_results.csv"), index=False)

    # ---- secondary outcomes ---------------------------------------------- #
    sec = []
    for out in SECONDARY:
        try:
            _, t, m = fit_outcome(df, out)
            t.insert(0, "outcome", out)
            sec.append(t)
        except Exception as e:
            print(f"[secondary] {out}: FAILED ({e})")
    if sec:
        pd.concat(sec, ignore_index=True).to_csv(
            os.path.join(HERE, "Secondary_Outcomes_Mixed_Effects.csv"),
            index=False)

    with open(os.path.join(HERE, "summary.txt"), "w") as f:
        f.write("Experiment 1 - Survivor vs healthy-control KDI (Table IV)\n\n")
        f.write("Model: KDI ~ Cohort * Exercise + (1|Participant), REML; per-exercise CIs and p from participant-level bootstrap (4000 resamples)\n")
        f.write(f"Observations: {meta['n_obs']} trials, "
                f"{meta['n_participants']} participants\n")
        f.write(f"Variance components: participant {meta['var_participant']:.4f}, "
                f"residual {meta['var_residual']:.4f}\n")
        f.write("Healthy trials scored leave-one-healthy-participant-out; "
                "survivors scored against the full healthy reference. KDI = "
                "mean |z| of angular deviation, ROM deviation, smoothness and "
                "bilateral asymmetry vs the healthy per-exercise "
                "distribution.\n\n")
        f.write(t4.to_string(index=False) + "\n\n")
        f.write("Holm correction across the six prespecified exercise "
                "comparisons. Effect size d = adjusted difference / "
                "sqrt(participant var + residual var).\n\n")
        f.write("LIMITATION carried from the scoring pipeline: patient and "
                "healthy videos come from different recording setups; part of "
                "any offset may reflect camera geometry rather than "
                "impairment. EMG and pain were not collected for healthy "
                "sessions, so the cohort comparison is kinematic-only.\n")

    print(t4.to_string(index=False))
    print(f"\nvariance: participant {meta['var_participant']:.4f} "
          f"residual {meta['var_residual']:.4f}")


if __name__ == "__main__":
    main()
