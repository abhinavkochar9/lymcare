"""EMG recompute (RERUN_PROTOCOL.md section 10). Survivor EMG only; no pose is read.

Each channel of each recording (the lab's files, data/EMG_Dataset_TOLF-B, with the lab's
side labels): the channel mean removed, then
  screening on that signal  flat (no variation); saturated (over 1% of samples at the
                            channel's largest absolute value); mains (over 20% of the power
                            within 2 Hz of 60 Hz); movement (over 50% of the power under
                            20 Hz). A channel that fails a rule is left out of that recording.
  band-pass                 zero-phase Butterworth 20-450 Hz, fourth order overall.
  RMS envelope              100 ms (200 samples at 2000 Hz).
Then the features the paper used, unchanged in definition:
  feature-matrix block      per channel RMS, MAV, max, SD and median frequency (fraction of
                            Nyquist, Welch), and the affected/non-affected RMS ratio per muscle
                            (build_feature_matrix.py), on the filtered signal
  relative activation       mean and peak of the envelope as % of the participant's own
                            reference for that channel over the session: session peak (primary),
                            95th percentile, session mean (task7_emg/normalize.py)
  within-trial change       median-frequency slope over 10 equal windows (fraction of Nyquist per
                            window, as reported), and RMS drift = mean envelope of the last third
                            over the first third (the Methods' definition); each averaged over the
                            three affected-side channels. The old windowed drift (last 3 of 10
                            windows over first 3) is computed as well, to separate the change of
                            definition from the change of processing.
Within-trial tests as in results_revision/05_order_fatigue: outcome ~ 1 + (1 | participant),
against 0 (slope) and 1.0 (drift), REML. Main: all recordings with the lab's labels.
Sensitivity: without SURV-G, SURV-L, SURV-D and SURV-I. Old values next to new.

Committed (out/emg/): screening counts, the within-trial table, summary. Per-recording values
stay on the research machine (DATA/out_private/emg/) for the cross-modal and ablation tables.

    /opt/conda/bin/python rerun_emg.py
    /opt/conda/bin/python rerun_emg.py --selftest   (synthetic signals only: checks every rule fires)
"""
import collections, glob, os, sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.signal import butter, sosfiltfilt, welch
from rerun_common import DATA, LF, OUT

SELFTEST = "--selftest" in sys.argv
FS = 2000.0
CH = ["DELTOID_Affected", "DELTOID_NonAffected", "BICEPS_Affected", "BICEPS_NonAffected", "FOREARM_Affected", "FOREARM_NonAffected"]
AFF = [c for c in CH if c.endswith("_Affected")]
MUSCLES = ["DELTOID", "BICEPS", "FOREARM"]
EXCLUDE = {"SURV-A"}                                   # no EMG recording of its own (files copy SURV-H's)
NO_SIDE_RECORD = {"SURV-G", "SURV-L", "SURV-D", "SURV-I"}
METHODS = ["session_peak", "robust_p95", "within_mean"]
ENV_W = int(0.100 * FS)
SOS = butter(2, [20 / (FS / 2), 450 / (FS / 2)], btype="band", output="sos")
EMG = os.path.join(DATA, "selftest_emg") if SELFTEST else os.path.join(LF, "data/EMG_Dataset_TOLF-B")
OUTD = os.path.join(OUT, "emg", "selftest" if SELFTEST else ""); os.makedirs(OUTD, exist_ok=True)
PRIV = os.path.join(DATA, "out_private", "emg", "selftest" if SELFTEST else ""); os.makedirs(PRIV, exist_ok=True)
OLD = os.path.join(LF, "revision/results_revision/05_order_fatigue/Exercise_Order_Fatigue_Sensitivity.csv")
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def screen(x):
    """-> name of the first rule the channel fails, or ''. x: raw, mean removed."""
    if not np.isfinite(x).any() or np.nanstd(x) == 0:
        return "flat"
    x = np.nan_to_num(x)
    m = np.abs(x).max()
    if np.mean(np.abs(x) >= m * 0.999) > 0.01:
        return "saturated"
    f, p = welch(x, fs=FS, nperseg=min(2048, len(x)))
    tot = p.sum()
    if tot <= 0:
        return "flat"
    if p[(f >= 58) & (f <= 62)].sum() / tot > 0.20:
        return "mains"
    if p[f < 20].sum() / tot > 0.50:
        return "movement"
    return ""


def envelope(y):
    return np.sqrt(np.convolve(y ** 2, np.ones(ENV_W) / ENV_W, mode="same"))


def mdf_frac(y, nperseg):
    f, p = welch(y, fs=FS, nperseg=min(nperseg, len(y)))
    c = np.cumsum(p)
    return float(f[np.searchsorted(c, c[-1] / 2.0)] / (FS / 2.0)) if c[-1] > 0 else np.nan


def channel(y, e):
    """Features of one filtered channel y with envelope e."""
    out = dict(rms=float(np.sqrt(np.mean(y ** 2))), mav=float(np.mean(np.abs(y))), mx=float(np.max(np.abs(y))),
               std=float(np.std(y)), mdf=mdf_frac(y, 1024), env_mean=float(e.mean()), env_peak=float(e.max()))
    w = np.array_split(y, 10)
    v = np.array([mdf_frac(s, 512) if len(s) >= 64 else np.nan for s in w])
    ok = np.isfinite(v)
    out["mdf_slope"] = float(np.polyfit(np.arange(10)[ok], v[ok], 1)[0]) if ok.sum() > 2 else np.nan
    t3 = len(e) // 3
    out["rms_drift"] = float(e[-t3:].mean() / e[:t3].mean()) if t3 and e[:t3].mean() > 0 else np.nan
    r = np.array([np.sqrt(np.mean(s ** 2)) for s in w])
    out["rms_drift_old_def"] = float(r[-3:].mean() / r[:3].mean()) if r[:3].mean() > 0 else np.nan
    return out


def selftest_data():
    """Synthetic recordings: noise bursts at 2000 Hz; one planted fault per rule."""
    rng = np.random.default_rng(0)
    t = np.arange(int(30 * FS)) / FS
    for pi in range(1, 4):
        for ex in ("DeepBreathing", "OverheadPumping", "PushdownPumping", "HorizontalPumping", "ShoulderRoll", "ClaspAndSpread"):
            d = {"Time_Index": np.arange(1, len(t) + 1)}
            for c in CH:
                d[c] = 1e-5 * rng.standard_normal(len(t)) * (1 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
            if pi == 1 and ex == "DeepBreathing":
                d["DELTOID_Affected"] = np.zeros(len(t))                                   # flat
                d["BICEPS_Affected"] = np.clip(d["BICEPS_Affected"] * 50, -1e-4, 1e-4)     # saturated
                d["FOREARM_Affected"] = d["FOREARM_Affected"] + 1e-4 * np.sin(2 * np.pi * 60 * t)   # mains
                d["DELTOID_NonAffected"] = d["DELTOID_NonAffected"] + 1e-3 * np.sin(2 * np.pi * 1 * t)  # movement
            p = os.path.join(EMG, f"TOLFB9{pi}"); os.makedirs(p, exist_ok=True)
            pd.DataFrame(d).to_csv(os.path.join(p, ex + ".csv"), index=False)


if SELFTEST:
    selftest_data()

# ------------------------------------------------------------------ per recording
rows, screened = [], []
for pdir in sorted(glob.glob(os.path.join(EMG, "TOLFB*"))):
    pt = os.path.basename(pdir)
    if pt in EXCLUDE:
        continue
    sess = {}
    for f in sorted(glob.glob(os.path.join(pdir, "*.csv"))):
        d = pd.read_csv(f)
        sess[os.path.splitext(os.path.basename(f))[0]] = d
    feats, envs = {}, collections.defaultdict(list)
    for ex, d in sess.items():
        feats[ex] = {}
        for c in CH:
            if c not in d.columns:
                screened.append(dict(participant=pt, exercise=ex, channel=c, rule="channel missing")); continue
            x = d[c].values.astype(float); x = x - np.nanmean(x)
            rule = screen(x)
            screened.append(dict(participant=pt, exercise=ex, channel=c, rule=rule or "kept"))
            if rule:
                continue
            y = sosfiltfilt(SOS, np.nan_to_num(x)); e = envelope(y)
            feats[ex][c] = channel(y, e); envs[c].append(e)
    ref = {m: {} for m in METHODS}
    for c, es in envs.items():
        pooled = np.concatenate(es)
        ref["session_peak"][c], ref["robust_p95"][c], ref["within_mean"][c] = pooled.max(), np.percentile(pooled, 95), pooled.mean()
    for ex, fc in feats.items():
        r = dict(participant=pt, exercise=ex, n_samples=len(sess[ex]), duration_s=round(len(sess[ex]) / FS, 2), n_channels=len(fc))
        for c, v in fc.items():
            for k in ("rms", "mav", "mx", "std", "mdf"):
                r[f"emg__{c}__{k}"] = v[k]                                   # feature-matrix names
            for k in ("mdf_slope", "rms_drift", "rms_drift_old_def"):
                r[f"{c}__{k}"] = v[k]
            for m in METHODS:
                r[f"{m}__{c}__act"] = 100 * v["env_mean"] / ref[m][c]
                r[f"{m}__{c}__peak"] = 100 * v["env_peak"] / ref[m][c]
        for mu in MUSCLES:
            a, n = fc.get(f"{mu}_Affected"), fc.get(f"{mu}_NonAffected")
            r[f"emg__{mu}__asym_ratio"] = a["rms"] / n["rms"] if a and n and n["rms"] > 0 else np.nan
        for k in ("mdf_slope", "rms_drift", "rms_drift_old_def"):
            vals = [fc[c][k] for c in AFF if c in fc and np.isfinite(fc[c][k])]
            r[f"mean__{k}"] = float(np.mean(vals)) if vals else np.nan
        rows.append(r)
T = pd.DataFrame(rows); S = pd.DataFrame(screened)
T.to_csv(os.path.join(PRIV, "emg_trials.csv"), index=False)

say("EMG recompute (protocol section 10): 2000 Hz, band-pass 20-450 Hz, screening, SURV-A out, SURV-H in"
    + ("  [SELFTEST: synthetic signals]" if SELFTEST else ""))
say(f"participants {T.participant.nunique()}, recordings {len(T)}, channels screened {len(S)}")
cnt = S.groupby(["channel", "rule"]).size().unstack(fill_value=0)
cnt.loc["all channels"] = cnt.sum()
cnt.to_csv(os.path.join(OUTD, "screening_counts_by_channel.csv"))
S.groupby(["exercise", "rule"]).size().unstack(fill_value=0).to_csv(os.path.join(OUTD, "screening_counts_by_exercise.csv"))
say("channels by screening result: " + ", ".join(f"{k} {v}" for k, v in S.rule.value_counts().items()))
if SELFTEST:
    got = {(r.participant, r.exercise, r.channel): r.rule for r in S.itertuples()}
    want = {"DELTOID_Affected": "flat", "BICEPS_Affected": "saturated", "FOREARM_Affected": "mains", "DELTOID_NonAffected": "movement"}
    bad = [(c, got[("TOLFB91", "DeepBreathing", c)]) for c, w in want.items() if got[("TOLFB91", "DeepBreathing", c)] != w]
    clean = sum(1 for k, v in got.items() if v != "kept" and not (k[0] == "TOLFB91" and k[1] == "DeepBreathing"))
    say(f"SELFTEST planted faults caught: {len(want) - len(bad)}/{len(want)} {bad or ''}; clean channels wrongly screened: {clean}")


# ------------------------------------------------------------------ within-trial tests
def test(df, col, null):
    d = df.dropna(subset=[col])
    m = smf.mixedlm(f"{col} ~ 1", d, groups=d["participant"]).fit(reml=True)
    est, se = float(m.fe_params["Intercept"]), float(m.bse_fe["Intercept"])
    p = 2 * stats.norm.sf(abs((est - null) / se))
    return dict(effect=est - null, ci_lo=est - null - 1.96 * se, ci_hi=est - null + 1.96 * se, p=p, n=len(d), n_participants=d.participant.nunique())


old = pd.read_csv(OLD) if os.path.exists(OLD) else pd.DataFrame(columns=["outcome", "effect", "ci_lo", "ci_hi", "p", "n"])
OLDNAME = {"mean__mdf_slope": "EMG median-frequency slope", "mean__rms_drift": "EMG RMS drift (late/early)", "mean__rms_drift_old_def": "EMG RMS drift (late/early)"}
out = []
for label, sub in (("main: all recordings, lab's side labels", T),
                   ("sensitivity: without SURV-G, SURV-L, SURV-D, SURV-I", T[~T.participant.isin(NO_SIDE_RECORD)])):
    for col, null, what in (("mean__mdf_slope", 0.0, "median-frequency slope (fraction of Nyquist per window)"),
                            ("mean__rms_drift", 1.0, "RMS drift, last third over first third of the envelope (Methods definition)"),
                            ("mean__rms_drift_old_def", 1.0, "RMS drift, last 3 of 10 windows over first 3 (old code's definition)")):
        try:
            r = test(sub, col, null)
        except Exception as e:
            say(f"   {label} / {what}: not fitted ({type(e).__name__})"); continue
        o = old[old.outcome == OLDNAME[col]].iloc[0] if (old.outcome == OLDNAME[col]).any() else None
        out.append(dict(analysis=label, outcome=what, **{k: r[k] for k in ("effect", "ci_lo", "ci_hi", "p", "n", "n_participants")},
                        OLD_effect=o.effect if o is not None else np.nan, OLD_ci_lo=o.ci_lo if o is not None else np.nan,
                        OLD_ci_hi=o.ci_hi if o is not None else np.nan, OLD_p=o.p if o is not None else np.nan, OLD_n=o.n if o is not None else np.nan))
        say(f"   {label[:11]:11s} {what[:44]:44s} {r['effect']:+.4f} ({r['ci_lo']:+.4f} to {r['ci_hi']:+.4f}), p {r['p']:.2g}, n {r['n']} / {r['n_participants']} participants"
            + (f"   | OLD {o.effect:+.4f} ({o.ci_lo:+.4f} to {o.ci_hi:+.4f}), p {o.p:.2g}, n {int(o.n)}" if o is not None else ""))
pd.DataFrame(out).to_csv(os.path.join(OUTD, "Within_Trial_EMG.csv"), index=False)
say("OLD values: 1690 Hz assumed (1580 Hz in the feature-matrix script), no band-pass, no screening, SURV-H out, SURV-A in.")
say("Median frequency as a fraction of Nyquist does not depend on the assumed rate; window lengths in seconds and the band edges do.")
open(os.path.join(OUTD, "emg_summary.txt"), "w").write("\n".join(lines) + "\n")
say(f"written: {OUTD}; per-recording values: {PRIV}")
