"""Features, KDI and every comparison of RERUN_PROTOCOL.md section 8, run once.

Scoring follows the paper's code (results_revision/01_kdi_cohort/healthy_loho_scoring.py)
with the approved changes: the signal of rerun_common.py (pixel units, every frame at its
own time, low-pass, 10 Hz) and one rule for both groups (an arm enters only with a
repetition). The cohort model and its participant-level bootstrap are the paper's own
(results_revision/01_kdi_cohort/mixed_model.fit_outcome, imported; its seed is reset
before every comparison so each is reproducible on its own).

Comparisons (protocol section 8):
  main         all included survivors vs the 10 healthy stand-alone recordings, 3 Hz
  cutoff_2hz   main at 2 Hz            cutoff_4hz   main at 4 Hz
  no_marked    main without real-speed-marked takes and the two fallback pairs
  limit_0p6    main with participants 1-5 assigned by the first version of the rule (classifier
               confidence 0.6 or more; protocol amendment 4)
  ref25        main against the 25 healthy participants' videos recorded during the capture
  format_matched  survivors 6-30 vs the 10 healthy participants' 480x640, 25 frames/s copies
  survivors_1to5  participants 1-5 vs the 10 healthy stand-alone recordings, summarized (no p)
  reviewed     KDI of the 16 reviewed files (kept on the research machine for the evaluator analysis)
  format shift per exercise (healthy only) printed next to every contrast

Committed outputs (out/): aggregate tables, counts, the KDI violin figure. Per-trial
values stay on the research machine (DATA/out_private).

    /opt/conda/bin/python rerun_score.py            (needs assignment_1to5.csv, confirmed)
    /opt/conda/bin/python rerun_score.py --selftest (healthy data only: small copies stand in for survivors)
"""
import collections, importlib.util, os, sys
import numpy as np
import pandas as pd
from rerun_common import (ASSIGN_1TO5, DATA, EXERCISES, FEATURES, LF, MANIFEST, OUT, SECONDARY, arms, read_csv)

SELFTEST = "--selftest" in sys.argv
OUTD = os.path.join(OUT, "selftest") if SELFTEST else OUT
PRIV = os.path.join(DATA, "out_private", "selftest" if SELFTEST else "")
OLD = os.path.join(LF, "revision/results_revision/01_kdi_cohort")
spec = importlib.util.spec_from_file_location("mixed_model", os.path.join(OLD, "mixed_model.py"))
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)          # the paper's model, unchanged
SEED = 20260817                                                                   # mixed_model's own seed
PRETTY = mm.EX_PRETTY
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


# ------------------------------------------------------------------ which files
man = read_csv(MANIFEST)


def rows_of(role):
    return [dict(participant=r["participant"], exercise=r["exercise"], sha=r["sha256"], marks=r["marks"], rule=r["rule"])
            for r in man if r["role"] == role]


if SELFTEST:
    surv_all = [dict(r, participant="S" + r["participant"]) for r in rows_of("healthy_small")]
    surv_limit = surv_all
else:
    a = read_csv(ASSIGN_1TO5)
    if not a or not a[0].get("confirmed_by"):
        sys.exit("assignment_1to5.csv is not confirmed: participants 1-5 cannot be scored (protocol section 2)")
    surv_all = rows_of("survivor_take") + [
        dict(participant=r["participant"], exercise=r["assigned_exercise"], sha=r["sha256"], marks="",
             rule=r["chosen_take"]) for r in a if r["chosen_take"]]
    surv_limit = rows_of("survivor_take") + [
        dict(participant=r["participant"], exercise=r["assigned_exercise"], sha=r["sha256"], marks="",
             rule=r["chosen_take_with_limit"]) for r in a if r.get("chosen_take_with_limit")]
HEALTHY = {"main": rows_of("healthy_main"), "small": rows_of("healthy_small"), "capture25": rows_of("healthy_capture25")}


def survivor_number(p):
    d = "".join(ch for ch in p if ch.isdigit())
    return int(d) if d else 0


# ------------------------------------------------------------------ per-arm measures, cached per cutoff
_cache = {}


def cells(rows, fc):
    """-> {(participant, exercise): (sides, n arms with a signal but no repetition)}"""
    out = {}
    for r in rows:
        k = (r["sha"], fc)
        if k not in _cache:
            _cache[k] = arms(r["sha"], fc)
        out[(r["participant"], r["exercise"])] = _cache[k]
    return out


def side_features(m, refs):
    M = np.vstack([o["curve"] for o in refs])
    return dict(rom=m["rom"], angular_deviation=float(np.sqrt(((m["curve"] - np.median(M, 0)) ** 2).mean())),
                rom_deviation=float(abs(m["rom"] - np.median([o["rom"] for o in refs]))), smoothness=m["smoothness"],
                rep_consistency=m["rep_consistency"], duration_s=m["duration_s"])


def trial(pt, ex, cohort, sides, ref_cells, exclude=None):
    """One trial scored against the reference cells (excluding one participant for leave-one-out)."""
    per = {}
    for side, m in sides.items():
        refs = [c[0][side] for (p2, e2), c in ref_cells.items() if e2 == ex and p2 != exclude and c[0] and side in c[0]]
        if len(refs) >= 5:                                   # the paper's minimum reference size
            per[side] = side_features(m, refs)
    if not per:
        return None
    row = dict(participant=pt, exercise=ex, cohort=cohort, n_arms=len(per))
    for k in ("rom", "angular_deviation", "rom_deviation", "smoothness", "rep_consistency", "duration_s"):
        row[k] = float(np.nanmean([v[k] for v in per.values()]))
    row["bilateral_diff"] = abs(per["R"]["rom"] - per["L"]["rom"]) if len(per) == 2 else np.nan
    return row


def add_kdi(df, pool_df=None, own_out=True):
    """KDI = mean |z| over the four features; z against the healthy trials of that exercise
    (a healthy participant's own trial left out). pool_df: the healthy trials that form the pool."""
    pool_df = df[df.cohort == "healthy"] if pool_df is None else pool_df
    df = df.copy(); df["kdi"] = np.nan
    for f in FEATURES:
        df["z_" + f] = np.nan
    for idx, row in df.iterrows():
        h = pool_df[pool_df.exercise == row["exercise"]]
        if own_out and row["cohort"] == "healthy":
            h = h[h.participant != row["participant"]]
        zs = []
        for f in FEATURES:
            pool = h[f].dropna()
            x = row[f]
            if len(pool) < 5 or not np.isfinite(x):
                continue
            sd = pool.std()
            if not sd or not np.isfinite(sd):
                continue
            z = (x - pool.mean()) / sd
            df.loc[idx, "z_" + f] = z; zs.append(abs(z))
        df.loc[idx, "kdi"] = np.mean(zs) if zs else np.nan
    return df


def score(surv_rows, healthy_rows, fc):
    """-> (trials DataFrame, counts) for one comparison."""
    H = cells(healthy_rows, fc); S = cells(surv_rows, fc)
    out, counts = [], collections.Counter()
    for (pt, ex), (sides, norep) in H.items():
        counts[("healthy", ex, "files")] += 1
        counts[("healthy", ex, f"arms with a repetition: {len(sides or {})}")] += 1
        r = trial(pt, ex, "healthy", sides or {}, H, exclude=pt)
        if r:
            out.append(r)
    for (pt, ex), (sides, norep) in S.items():
        counts[("survivor", ex, "files")] += 1
        counts[("survivor", ex, f"arms with a repetition: {len(sides or {})}")] += 1
        r = trial(pt, ex, "survivor", sides or {}, H)
        if r:
            out.append(r)
    df = add_kdi(pd.DataFrame(out))
    return df, counts


def format_shift(fc):
    """Healthy only: KDI of each small copy minus KDI as recorded, both against the other nine as recorded."""
    H = cells(HEALTHY["main"], fc); Sm = cells(HEALTHY["small"], fc)
    asrec = add_kdi(pd.DataFrame([r for (pt, ex), (sd, _) in H.items() for r in [trial(pt, ex, "healthy", sd or {}, H, exclude=pt)] if r]))
    small = pd.DataFrame([r for (pt, ex), (sd, _) in Sm.items() for r in [trial(pt, ex, "small", sd or {}, H, exclude=pt)] if r])
    small = add_kdi(small.assign(cohort="healthy"), pool_df=asrec)        # own trial left out of the pool
    m = asrec.merge(small, on=["participant", "exercise"], suffixes=("_a", "_s"))
    return {ex: (float((g.kdi_s - g.kdi_a).mean()), len(g)) for ex, g in m.groupby("exercise")}


def cohort(df, label, shift, old=None):
    mm.RNG = np.random.default_rng(SEED)
    fit, tab, meta = mm.fit_outcome(df, "kdi")
    say(f"\n{label}")
    say(f"   trials {meta['n_obs']}, participants {meta['n_participants']} "
        f"(survivors {df[df.cohort == 'survivor'].participant.nunique()}, healthy {df[df.cohort == 'healthy'].participant.nunique()}); "
        f"variance: participant {meta['var_participant']:.3f}, residual {meta['var_residual']:.3f}")
    rows = []
    for _, t in tab.iterrows():
        ex = t.exercise
        r = {"Exercise": PRETTY[ex], "n survivors": t.n_survivor, "n healthy": t.n_healthy,
             "Survivors": f"{t.survivor_mean:.2f}", "Healthy": f"{t.healthy_mean:.2f}",
             "Adjusted Difference (95% CI)": f"{t.adj_difference:+.2f} ({t.ci_lo:+.2f} to {t.ci_hi:+.2f})",
             "Adjusted p (Holm)": f"{t.p_holm:.4f}" if t.p_holm >= 0.0001 else "<0.0001",
             "Effect size d": f"{t.effect_size_d:.2f}",
             "Format shift, healthy only (KDI, small copy minus as recorded)": f"{shift[ex][0]:+.2f} (n {shift[ex][1]})" if ex in shift else ""}
        if old is not None and PRETTY[ex] in old.index:
            o = old.loc[PRETTY[ex]]
            r.update({"OLD Survivors": o["Survivors"], "OLD Healthy": o["Healthy"],
                      "OLD Adjusted Difference (95% CI)": o["Adjusted Difference (95% CI)"], "OLD Adjusted p": o["Adjusted p"],
                      "OLD Effect size d": o["Effect size d"]})
        rows.append(r)
        say(f"   {PRETTY[ex]:18s} n {t.n_survivor:3d}/{t.n_healthy:2d}  survivors {t.survivor_mean:5.2f}  healthy {t.healthy_mean:5.2f}  "
            f"diff {t.adj_difference:+.2f} ({t.ci_lo:+.2f} to {t.ci_hi:+.2f})  Holm p {r['Adjusted p (Holm)']:>8s}  d {t.effect_size_d:5.2f}"
            + (f"  | format shift {shift[ex][0]:+.2f}" if ex in shift else "")
            + (f"  | OLD diff {o['Adjusted Difference (95% CI)']}" if old is not None and PRETTY[ex] in old.index else ""))
    return pd.DataFrame(rows), tab, meta


def secondary(df, label):
    out = []
    for o in SECONDARY:
        mm.RNG = np.random.default_rng(SEED)
        try:
            _, t, _ = mm.fit_outcome(df, o)
            t.insert(0, "outcome", o); out.append(t)
        except Exception as e:
            say(f"   [secondary] {o}: could not be fitted ({type(e).__name__})")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def feature_table(df):
    s = df[df.cohort == "survivor"]; h = df[df.cohort == "healthy"]
    rows = []
    for ex in EXERCISES:
        r = {"Exercise": PRETTY[ex], "survivor trials": int((s.exercise == ex).sum()), "survivor KDI": round(s[s.exercise == ex].kdi.mean(), 2)}
        for f in FEATURES:
            r[f"mean |z| {f}, survivors"] = round(s[s.exercise == ex]["z_" + f].abs().mean(), 2)
            r[f"mean |z| {f}, healthy"] = round(h[h.exercise == ex]["z_" + f].abs().mean(), 2)
            r[f"share of survivor KDI, {f}"] = round(s[s.exercise == ex]["z_" + f].abs().sum() / max(1e-9, s[s.exercise == ex][[ "z_" + g for g in FEATURES]].abs().sum().sum()), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def counts_table(counts):
    rows = []
    for (coh, ex, what), n in sorted(counts.items()):
        rows.append(dict(cohort=coh, exercise=ex, what=what, n=n))
    return pd.DataFrame(rows)


def violin(df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = mm.EX_ORDER
    fig, ax = plt.subplots(figsize=(7.16, 3.2))
    pos = np.arange(len(order))
    for k, (coh, col, dx) in enumerate([("survivor", "#b5452b", 0.18), ("healthy", "#2f6f8f", -0.18)]):
        data = [df[(df.cohort == coh) & (df.exercise == ex)].kdi.dropna().values for ex in order]
        ok = [i for i, d in enumerate(data) if len(d) >= 2]
        vp = ax.violinplot([data[i] for i in ok], positions=pos[ok] + dx, widths=0.34, showmedians=True, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(col); b.set_edgecolor(col); b.set_alpha(0.35)
        vp["cmedians"].set_color(col)
        rng = np.random.default_rng(k)
        for i in ok:
            ax.scatter(pos[i] + dx + rng.uniform(-0.05, 0.05, len(data[i])), data[i], s=5, color=col, alpha=0.7, linewidths=0)
        ax.plot([], [], color=col, lw=6, alpha=0.5, label="Survivors" if coh == "survivor" else "Healthy")
    ax.set_xticks(pos); ax.set_xticklabels([PRETTY[e] for e in order], fontsize=7)
    ax.set_ylabel("KDI (mean |z|)", fontsize=8); ax.tick_params(axis="y", labelsize=7)
    ax.set_title(title, fontsize=8); ax.legend(fontsize=7, frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200); plt.close(fig)


def save(name, **frames):
    d = os.path.join(OUTD, name); os.makedirs(d, exist_ok=True)
    for k, v in frames.items():
        v.to_csv(os.path.join(d, k + ".csv"), index=False)


def save_private(name, df):
    d = os.path.join(PRIV, name); os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, "trials.csv"), index=False)


# ------------------------------------------------------------------ run
os.makedirs(OUTD, exist_ok=True)
old4 = pd.read_csv(os.path.join(OLD, "Table_IV_KDI_Cohort_Comparison.csv")).set_index("Exercise")
say("Survivor pose rerun: features, KDI and the comparisons of the frozen protocol (section 8)"
    + ("  [SELFTEST: healthy small copies stand in for survivors; no survivor file is read]" if SELFTEST else ""))
say(f"survivor files in the manifest: {len(surv_all)}; healthy main {len(HEALTHY['main'])}, small copies {len(HEALTHY['small'])}, "
    f"recorded during the capture {len(HEALTHY['capture25'])}")
shift = {fc: format_shift(fc) for fc in (3.0, 2.0, 4.0)}
say("format shift, healthy only, KDI small copy minus as recorded, by exercise: "
    + "; ".join(f"{fc:g} Hz: " + ", ".join(f"{PRETTY[e]} {v[0]:+.2f}" for e, v in sorted(shift[fc].items())) for fc in shift))

results = {}
plan = [("main", surv_all, "main", 3.0, "MAIN: all included survivors vs 10 healthy (stand-alone), 3 Hz"),
        ("cutoff_2hz", surv_all, "main", 2.0, "SENSITIVITY: cutoff 2 Hz"),
        ("cutoff_4hz", surv_all, "main", 4.0, "SENSITIVITY: cutoff 4 Hz"),
        ("no_marked", [r for r in surv_all if "real_speed_fail" not in r["marks"] and r["rule"] != "fallback_longest"], "main", 3.0,
         "SENSITIVITY: without the real-speed-marked takes and the fallback pairs"),
        ("limit_0p6", surv_limit, "main", 3.0,
         "SENSITIVITY: participants 1-5 assigned by the first version of the rule (classifier confidence 0.6 or more)"),
        ("ref25", surv_all, "capture25", 3.0, "SENSITIVITY: 25 healthy participants, videos recorded during the motion capture"),
        ("format_matched", [r for r in surv_all if SELFTEST or survivor_number(r["participant"]) >= 6], "small", 3.0,
         "FORMAT-MATCHED: survivors 6-30 vs the healthy 480x640, 25 frames/s copies")]
for name, surv, href, fc, label in plan:
    df, counts = score(surv, HEALTHY[href], fc)
    t4, tab, meta = cohort(df, label, shift[fc] if href != "small" else {}, old4 if name == "main" else None)
    save(name, Table_IV=t4, Table_IV_model=tab, counts=counts_table(counts), features=feature_table(df))
    save_private(name, df)
    results[name] = df
    if name == "main":
        sec = secondary(df, label)
        oldsec = pd.read_csv(os.path.join(OLD, "Secondary_Outcomes_Mixed_Effects.csv"))
        sec = sec.merge(oldsec[["outcome", "exercise", "survivor_mean", "healthy_mean", "adj_difference", "ci_lo", "ci_hi", "p_holm"]]
                        .rename(columns=lambda c: c if c in ("outcome", "exercise") else "OLD_" + c), on=["outcome", "exercise"], how="left")
        save(name, Secondary_Outcomes=sec)
        violin(df, os.path.join(OUTD, name, "KDI_violin"), "KDI by exercise, rerun (pixel units, every frame, 3 Hz)")
        say("   trials by number of arms with a repetition: " + "; ".join(
            f"{coh} {dict(collections.Counter(df[df.cohort == coh].n_arms))}" for coh in ("survivor", "healthy")))
        nscored = collections.Counter(df.cohort)
        nfiles = collections.Counter(k[0] for k in counts.elements() if k[2] == "files")
        say(f"   files scored / files in the comparison: survivors {nscored['survivor']} / {nfiles['survivor']}, healthy {nscored['healthy']} / {nfiles['healthy']}")

# participants 1 to 5, summarized separately (no p)
m = results["main"]
s15 = m[(m.cohort == "survivor") & m.participant.map(lambda p: SELFTEST or survivor_number(p) <= 5)]
if SELFTEST:
    s15 = s15[s15.participant.isin(sorted(s15.participant.unique())[:5])]
say("\nSURVIVORS 1-5, summarized separately (same phone format as the healthy group); difference with a participant bootstrap interval, no p")
rng = np.random.default_rng(SEED); rows = []
h = m[m.cohort == "healthy"]
for ex in mm.EX_ORDER:
    a = s15[s15.exercise == ex].groupby("participant").kdi.mean(); b = h[h.exercise == ex].groupby("participant").kdi.mean()
    if len(a) == 0:
        continue
    boots = [rng.choice(a.values, len(a)).mean() - rng.choice(b.values, len(b)).mean() for _ in range(4000)]
    rows.append({"Exercise": PRETTY[ex], "n survivors 1-5": len(a), "Survivors 1-5": round(a.mean(), 2), "Healthy": round(b.mean(), 2),
                 "Difference (95% bootstrap interval)": f"{a.mean() - b.mean():+.2f} ({np.percentile(boots, 2.5):+.2f} to {np.percentile(boots, 97.5):+.2f})",
                 "Format shift, healthy only": f"{shift[3.0][ex][0]:+.2f}" if ex in shift[3.0] else ""})
    say(f"   {PRETTY[ex]:18s} n {len(a)}  {rows[-1]['Survivors 1-5']:5.2f} vs {rows[-1]['Healthy']:5.2f}  {rows[-1]['Difference (95% bootstrap interval)']}")
save("survivors_1to5", Summary=pd.DataFrame(rows))

# the 16 reviewed files: KDI against the main reference, kept on the research machine
if not SELFTEST:
    rev = rows_of("survivor_reviewed")
    H = cells(HEALTHY["main"], 3.0); R = cells(rev, 3.0)
    hd = results["main"][results["main"].cohort == "healthy"]
    rr = [trial(pt, ex, "survivor", sd or {}, H) for (pt, ex), (sd, _) in R.items()]
    rv = add_kdi(pd.DataFrame([r for r in rr if r]), pool_df=hd)
    rv = rv.merge(pd.DataFrame(rev).rename(columns={"sha": "sha256"})[["participant", "exercise", "sha256"]], on=["participant", "exercise"])
    save_private("reviewed", rv)
    say(f"\nREVIEWED FILES: {len(rv)} of {len(rev)} scored against the main reference (values kept on the research machine for the evaluator analysis)")

open(os.path.join(OUTD, "rerun_summary.txt"), "w").write("\n".join(lines) + "\n")
say(f"\nwritten: {OUTD}")
