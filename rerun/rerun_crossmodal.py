"""Cross-modal and ablation tables on the rerun values (RERUN_PROTOCOL.md section 11, amendments 1 and 3). Run once.

Reads, on the research machine only:
  DATA/out_private/main/trials.csv       rerun KDI and features of the chosen takes   (rerun_score.py)
  DATA/out_private/reviewed/trials.csv   the same for the 16 reviewed files           (rerun_score.py)
  DATA/out_private/emg/emg_trials.csv    recomputed EMG                               (rerun_emg.py)
  the pain survey, the locked consensus of the original panel, the case list, the private manifest

Table VI    KDI against seven EMG measures at trial level, as results_revision/06 did it
            (exercise-adjusted Spearman, participant bootstrap, Holm), and the pain rows at
            participant level (one report per survivor), under three pain rules
Table VII   seven-way ablation over the 16 cases, as results_revision/03 did it (leave-one-
            participant-out ridge, inner alpha choice, weighted kappa, MAE, participant bootstrap,
            paired differences); once more with unanswered pain as zero
Normalization  the stability check of results_revision/07 on the recomputed EMG
Position    the descriptive per-position rows of results_revision/05
Old values are placed next to new in every table.

Committed (out/crossmodal/): aggregate tables and the summary. Per-case and per-participant
values stay on the research machine (DATA/out_private/crossmodal).

    /opt/conda/bin/python rerun_crossmodal.py              (after rerun_score.py and rerun_emg.py)
    /opt/conda/bin/python rerun_crossmodal.py --selftest   (made-up data; no participant-level file is opened)
"""
import collections, glob, itertools, json, os, re, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SELFTEST = "--selftest" in sys.argv
HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
LF = os.path.join(HOME, "research/projects/lymphfit/LF_Prototype")
DATA = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18")
OLD = os.path.join(LF, "revision/results_revision")
OUTD = os.path.join(HERE, "out", "crossmodal", "selftest") if SELFTEST else os.path.join(HERE, "out", "crossmodal")
PRIV = os.path.join(DATA, "out_private", "crossmodal_selftest" if SELFTEST else "crossmodal")

EXERCISES = ["DeepBreathing", "OverheadPumping", "PushdownPumping", "HorizontalPumping", "ShoulderRoll", "ClaspAndSpread"]
MUSCLES = ["DELTOID", "BICEPS", "FOREARM"]
CH = [f"{m}_{s}" for m in MUSCLES for s in ("Affected", "NonAffected")]
METHODS = ["session_peak", "robust_p95", "within_mean"]
EMG_VARS = ["emg_mean_rms", "emg_peak_rms", "emg_coactivation", "emg_bilateral_asym", "emg_mdf_mean", "mean__mdf_slope", "mean__rms_drift"]
KIN = ["z_angular_deviation", "z_rom_deviation", "z_smoothness", "z_bilateral_diff", "kdi", "rom", "rep_consistency", "duration_s"]
PAINV = ["pain__ache_severity", "pain__swelling", "pain__general", "pain__n_regions"]
PAIN_MAP = {"none": 0, "very mild": 1, "mild": 2, "moderate": 3, "severe": 4, "very severe": 5}
PAIN_RULES = [("missing", "MAIN: no area marked, or item unanswered = missing"),
              ("zero", "SENSITIVITY: no area marked, or item unanswered = zero (the old code's rule)"),
              ("written_none_zero", "OTHER READING: the word 'none' written on the diagram = zero, blank diagram = missing")]
ALPHAS = [0.1, 1.0, 10.0, 100.0]
N_BOOT_ASSOC, N_BOOT_ABL = 3000, 4000
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


# ------------------------------------------------------------------ statistics, as in the paper's code
def holm(p):
    p = np.asarray(p, float); adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    run = 0.0
    for r_, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - r_) * p[i]); adj[i] = min(1.0, run)
    return adj


def xadj_spearman(df, a, b, rng, n_boot=N_BOOT_ASSOC):
    """Exercise-adjusted Spearman (ranks within exercise), participant bootstrap interval. As results_revision/06."""
    sub = df.dropna(subset=[a, b])
    if len(sub) < 8 or sub[a].nunique() < 3 or sub[b].nunique() < 3:
        return dict(var_a=a, var_b=b, n=len(sub), n_participants=sub.participant.nunique(), rho=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    rho, p = stats.spearmanr(sub.groupby("exercise")[a].rank(), sub.groupby("exercise")[b].rank())
    groups = {k: g for k, g in sub.groupby("participant")}
    parts = np.array(sorted(groups)); bs = []
    for _ in range(n_boot):
        bd = pd.concat([groups[s] for s in rng.choice(parts, len(parts), replace=True)])
        ra, rb = bd.groupby("exercise")[a].rank(), bd.groupby("exercise")[b].rank()
        if ra.nunique() > 1 and rb.nunique() > 1:
            bs.append(stats.spearmanr(ra, rb)[0])
    return dict(var_a=a, var_b=b, n=len(sub), n_participants=len(parts), rho=float(rho),
                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)), p=float(p))


def wkappa(a, b):
    a = np.clip(np.round(a), 1, 5).astype(int); b = np.clip(np.round(b), 1, 5).astype(int)
    W = 1 - (np.arange(1, 6)[:, None] - np.arange(1, 6)[None, :]) ** 2 / 16
    O = np.zeros((5, 5))
    for x, yy in zip(a, b):
        O[x - 1, yy - 1] += 1
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    po, pe = (W * O).sum(), (W * E).sum()
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


# ------------------------------------------------------------------ pain (one report per survivor)
def read_pain_survey(path):
    raw = pd.read_excel(path, header=0).iloc[2:].copy()
    raw["participant"] = raw["QID2"].astype(str).str.strip().str.replace("-", "", regex=False)
    raw = raw[raw["participant"].str.match(r"TOLFB\d+", na=False)]

    def severity(v):                       # unanswered -> missing here; the rule decides later
        return float(PAIN_MAP[str(v).strip().lower()]) if str(v).strip().lower() in PAIN_MAP else np.nan

    def diagram(v):
        s = str(v).strip().lower()
        if s in ("nan", ""):
            return "blank", np.nan
        if s == "none":
            return "written none", np.nan
        n = len([t for t in re.split(r"[,\s]+", s) if t.isdigit()])
        return ("marked", float(n)) if n else ("unreadable", np.nan)

    dg = raw["pain4"].map(diagram)
    return pd.DataFrame({"participant": raw["participant"].values,
                         "pain__ache_severity": raw["pain1_1"].map(severity).values, "pain__swelling": raw["pain2_1"].map(severity).values,
                         "pain__general": raw["pain3_1"].map(severity).values,
                         "diagram": [d[0] for d in dg], "pain__n_regions": [d[1] for d in dg]})


def pain_under(praw, rule):
    p = praw.copy()
    if rule == "zero":
        p.loc[p.diagram.isin(["blank", "written none"]), "pain__n_regions"] = 0.0
        for c in PAINV[:3]:
            p[c] = p[c].fillna(0.0)
    elif rule == "written_none_zero":
        p.loc[p.diagram == "written none", "pain__n_regions"] = 0.0
    return p[["participant"] + PAINV]


# ------------------------------------------------------------------ EMG measures per recording (kept channels only)
def emg_measures(E):
    d = E[["participant", "exercise", "mean__mdf_slope", "mean__rms_drift"]].copy()
    rms = E[[f"emg__{c}__rms" for c in CH]].to_numpy(float)
    aff = E[[f"emg__{m}_Affected__rms" for m in MUSCLES]].to_numpy(float)
    non = E[[f"emg__{m}_NonAffected__rms" for m in MUSCLES]].to_numpy(float)
    mdf = E[[f"emg__{c}__mdf" for c in CH]].to_numpy(float)
    with np.errstate(all="ignore"):
        d["emg_mean_rms"] = np.nanmean(rms, 1)
        d["emg_peak_rms"] = np.where(np.isfinite(rms).any(1), np.nanmax(np.where(np.isfinite(rms), rms, -np.inf), 1), np.nan)
        k = np.isfinite(aff).sum(1)                                           # co-activation needs two kept affected-side channels
        lo = np.nanmin(np.where(np.isfinite(aff), aff, np.inf), 1); hi = np.nanmax(np.where(np.isfinite(aff), aff, -np.inf), 1)
        d["emg_coactivation"] = np.where(k >= 2, lo / np.maximum(hi, 1e-9), np.nan)
        d["emg_bilateral_asym"] = np.nanmean(np.abs(aff - non) / np.maximum(aff + non, 1e-9), 1)   # muscles with both sides kept
        d["emg_mdf_mean"] = np.nanmean(mdf, 1)
        for m in METHODS:
            d[f"rel_act__{m}"] = np.nanmean(E[[f"{m}__{c}__act" for c in CH]].to_numpy(float), 1)
    return d


# ------------------------------------------------------------------ Table VI
def table_vi_emg(kdi, em, rng):
    d = kdi[["participant", "exercise", "kdi"]].merge(em, on=["participant", "exercise"], how="inner")
    t = pd.DataFrame([xadj_spearman(d, "kdi", v, rng) for v in EMG_VARS])
    t["p_holm"] = holm(t["p"])
    try:
        o = pd.read_csv(os.path.join(OLD, "06_multimodal_associations/KDI_EMG_Associations.csv"))
        t = t.merge(o[["var_b", "n", "rho", "ci_lo", "ci_hi", "p_holm"]].rename(columns=lambda c: c if c == "var_b" else "OLD_" + c), on="var_b", how="left")
    except Exception as e:
        say(f"   [old KDI-EMG table not read: {type(e).__name__}]")
    return t, d


def centred_by_participant(df, cols):
    """Value minus the survivors' mean for that exercise, then the participant's mean over her exercises."""
    c = df[["participant", "exercise"] + cols].copy()
    for col in cols:
        c[col] = c[col] - c.groupby("exercise")[col].transform("mean")
    return c.groupby("participant")[cols].mean()


def spearman_boot(x, y, rng, n_boot=N_BOOT_ASSOC):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 6 or len(np.unique(x)) < 3 or len(np.unique(y)) < 3:
        return np.nan, np.nan, np.nan, np.nan
    rho, p = stats.spearmanr(x, y); bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            bs.append(stats.spearmanr(x[i], y[i])[0])
    return float(rho), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(p)


def table_vi_pain(kdi, em, pain, rng, rule, label):
    K = centred_by_participant(kdi, ["kdi"]); Em = centred_by_participant(em, ["emg_mean_rms", "emg_bilateral_asym"])
    P = pain.set_index("participant")["pain__n_regions"]
    rows = []

    def assoc(name, series):
        j = pd.concat([series, P], axis=1, join="inner").dropna()
        rho, lo, hi, p = spearman_boot(j.iloc[:, 0].values, j.iloc[:, 1].values, rng)
        rows.append(dict(pain_rule=rule, analysis=name, statistic="Spearman rho across participants", effect=rho, ci_lo=lo, ci_hi=hi, p=p,
                         n_participants=len(j), note="" if np.isfinite(rho) else "not estimable"))

    assoc("KDI vs pain burden", K["kdi"])
    j = pd.concat([K["kdi"], P], axis=1, join="inner").dropna()
    a, b = j[j.iloc[:, 1] > 0].iloc[:, 0].values, j[j.iloc[:, 1] == 0].iloc[:, 0].values
    if min(len(a), len(b)) >= 3:
        diff = a.mean() - b.mean(); allv = np.concatenate([a, b])
        perm = [abs(x[:len(a)].mean() - x[len(a):].mean()) for x in (rng.permutation(allv) for _ in range(10000))]
        boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT_ASSOC)]
        rows.append(dict(pain_rule=rule, analysis="KDI: any pain vs none", statistic="difference of participant means (permutation p)", effect=float(diff),
                         ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)), p=float((np.sum(np.array(perm) >= abs(diff)) + 1) / 10001),
                         n_participants=len(j), note=f"any pain {len(a)}, none {len(b)}"))
    else:
        rows.append(dict(pain_rule=rule, analysis="KDI: any pain vs none", statistic="difference of participant means", effect=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                         p=np.nan, n_participants=len(j), note=f"not estimable: any pain {len(a)}, none {len(b)} (each group needs 3)"))
    assoc("EMG mean RMS vs pain burden", Em["emg_mean_rms"])
    assoc("EMG bilateral asymmetry vs pain burden", Em["emg_bilateral_asym"])
    t = pd.DataFrame(rows); t["p_holm"] = holm(t["p"])
    say(f"\n   {label}")
    for r in t.itertuples():
        say(f"      {r.analysis:40s} " + (f"{r.effect:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}), p {r.p:.3g}, Holm {r.p_holm:.3g}, " if np.isfinite(r.effect) else "")
            + f"participants {r.n_participants}" + (f"  [{r.note}]" if r.note else ""))
    return t, pd.concat([K, Em, P], axis=1)


# ------------------------------------------------------------------ Table VII
def fit_predict(tr, te, cols, alpha):
    med = tr[cols].median()                                   # missing values: the training fold's median (protocol section 11)
    Xtr, Xte = tr[cols].fillna(med).fillna(0.0), te[cols].fillna(med).fillna(0.0)
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=alpha).fit(sc.transform(Xtr), tr["target_cont"]).predict(sc.transform(Xte))


def lopo(df, cols, fixed_alpha=None):
    pred = pd.Series(index=df.index, dtype=float)
    for hold in sorted(df["participant"].unique()):
        tr, te = df[df.participant != hold], df[df.participant == hold]
        best_a = fixed_alpha
        if best_a is None:
            best_mae = np.inf
            for a in ALPHAS:                                   # inner leave-one-participant-out on the training fold only
                errs = [np.abs(fit_predict(tr[tr.participant != q], tr[tr.participant == q], cols, a) - tr[tr.participant == q]["target_cont"]).mean()
                        for q in tr["participant"].unique()]
                if np.mean(errs) < best_mae:
                    best_mae, best_a = np.mean(errs), a
        pred.loc[te.index] = fit_predict(tr, te, cols, best_a)
    return pred


def ablation(df, blocks, label):
    rng = np.random.default_rng(20260818)                      # the seed of results_revision/03
    configs = {"Kinematics": ["kin"], "EMG": ["emg"], "Pain": ["pain"], "Kinematics + EMG": ["kin", "emg"], "Kinematics + Pain": ["kin", "pain"],
               "EMG + Pain": ["emg", "pain"], "Kinematics + EMG + Pain": ["kin", "emg", "pain"]}
    oof = {n: lopo(df, sum((blocks[b] for b in bl), [])) for n, bl in configs.items()}
    parts = sorted(df["participant"].unique())
    boot_sets = [rng.choice(parts, len(parts), replace=True) for _ in range(N_BOOT_ABL)]
    idxs = [np.concatenate([df.index[df.participant == s] for s in bs]) for bs in boot_sets]

    def met(pred, idx=None):
        d, p = (df, pred) if idx is None else (df.loc[idx], pred.loc[idx])
        return wkappa(p.values, d["target_int"].values), float(np.abs(p.values - d["target_cont"].values).mean())

    rows = []
    for n in configs:
        k, m = met(oof[n]); bk = np.array([met(oof[n], i) for i in idxs], float)
        ks = bk[:, 0][np.isfinite(bk[:, 0])]
        rows.append(dict(analysis=label, Modality=n, n_cases=len(df), n_participants=len(parts), weighted_kappa=round(k, 3),
                         kappa_CI=f"[{np.percentile(ks, 2.5):.3f}, {np.percentile(ks, 97.5):.3f}]", MAE=round(m, 3),
                         MAE_CI=f"[{np.percentile(bk[:, 1], 2.5):.3f}, {np.percentile(bk[:, 1], 97.5):.3f}]",
                         spearman_rho=round(float(pd.Series(oof[n]).corr(df["target_cont"], method="spearman")), 3),
                         acc_within_1=round(float((np.abs(np.clip(np.round(oof[n]), 1, 5) - df["target_int"]) <= 1).mean()), 3)))
    tab = pd.DataFrame(rows)
    best_reduced = max((n for n in configs if n != "Kinematics + EMG + Pain"), key=lambda n: met(oof[n])[0])
    prs = []
    for a, b in [("Kinematics + EMG", "Kinematics"), ("Kinematics + Pain", "Kinematics"), ("Kinematics + EMG + Pain", "Kinematics"),
                 ("Kinematics + EMG + Pain", best_reduced)]:
        diffs = [met(oof[a], i)[0] - met(oof[b], i)[0] for i in idxs]
        diffs = np.array([x for x in diffs if np.isfinite(x)])
        prs.append(dict(analysis=label, comparison=f"{a} vs {b}", delta_kappa=round(met(oof[a])[0] - met(oof[b])[0], 3),
                        ci_lo=round(float(np.percentile(diffs, 2.5)), 3), ci_hi=round(float(np.percentile(diffs, 97.5)), 3)))
    out = df[["record_id", "participant", "exercise", "target_int", "target_cont"]].copy()
    for n in configs:
        out[f"pred__{n}"] = oof[n]
    say(f"\n   {label}: {len(df)} cases, {len(parts)} participants")
    for r in tab.itertuples():
        say(f"      {r.Modality:26s} kappa {r.weighted_kappa:+.3f} {r.kappa_CI:18s} MAE {r.MAE:.3f} {r.MAE_CI}")
    say(f"      strongest reduced model: {best_reduced}")
    return tab, pd.DataFrame(prs), out


def case_table(y, rev, E, pain):
    d = y.merge(rev[["participant", "exercise"] + KIN], on=["participant", "exercise"], how="left")
    emg_cols = [c for c in E.columns if c.startswith("emg__")]
    act = {m: [f"{m}__{c}__act" for c in CH] + [f"{m}__{c}__peak" for c in CH] for m in METHODS}
    d = d.merge(E[["participant", "exercise"] + emg_cols + sum(act.values(), [])], on=["participant", "exercise"], how="left")
    d = d.merge(pain, on="participant", how="left").reset_index(drop=True)
    return d, {"kin": KIN, "emg": emg_cols, "pain": PAINV}, act


# ------------------------------------------------------------------ normalization stability (results_revision/07)
def normalization(kdi, em, E, cases, act):
    rows = []
    d = kdi[["participant", "exercise", "kdi"]].merge(em, on=["participant", "exercise"], how="inner")
    r1 = {}
    for m in METHODS:
        sub = d.dropna(subset=["kdi", f"rel_act__{m}"])
        r1[m] = stats.spearmanr(sub.groupby("exercise")["kdi"].rank(), sub.groupby("exercise")[f"rel_act__{m}"].rank()) if len(sub) > 8 else (np.nan, np.nan)
    rows.append(dict(Analysis="KDI vs mean relative activation (exercise-adjusted Spearman)", **{m: f"rho={r1[m][0]:.3f} (p={r1[m][1]:.3f})" for m in METHODS},
                     n=int(d[["kdi", "rel_act__session_peak"]].dropna().shape[0])))
    r3 = {}
    for m in METHODS:
        cols = KIN + PAINV + act[m] + [f"emg__{c}__mdf" for c in CH]
        pred = lopo(cases, cols, fixed_alpha=10.0)
        r3[m] = (wkappa(pred.values, cases["target_int"].values), float(np.abs(pred.values - cases["target_cont"].values).mean()))
    rows.append(dict(Analysis="Ablation, all three modalities, EMG block per normalization (weighted kappa; fixed alpha 10)",
                     **{m: f"k={r3[m][0]:.3f} (MAE {r3[m][1]:.3f})" for m in METHODS}, n=len(cases)))
    rk = {}
    for alt in METHODS[1:]:
        rhos = [stats.spearmanr(E[f"session_peak__{c}__act"], E[f"{alt}__{c}__act"], nan_policy="omit")[0] for c in CH]
        rk[alt] = float(np.nanmean(rhos))
    rows.append(dict(Analysis="Rank correlation of relative activation with the session-peak version (mean over channels)", session_peak="1.000",
                     **{alt: f"{rk[alt]:.3f}" for alt in METHODS[1:]}, n=len(E)))
    t = pd.DataFrame(rows)
    try:
        o = pd.read_csv(os.path.join(OLD, "07_emg_sensitivity/EMG_Normalization_Sensitivity.csv"))
        t["OLD_session_peak"] = [o.Primary_session_peak.iloc[0], o.Primary_session_peak.iloc[2] if len(o) > 2 else "", ""]
        t["OLD_robust_p95"] = [o.Alt_robust_p95.iloc[0], o.Alt_robust_p95.iloc[2] if len(o) > 2 else "", ""]
        t["OLD_within_mean"] = [o.Alt_within_mean.iloc[0], o.Alt_within_mean.iloc[2] if len(o) > 2 else "", ""]
    except Exception as e:
        say(f"   [old normalization table not read: {type(e).__name__}]")
    return t


# ------------------------------------------------------------------ positions (results_revision/05)
TS = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def positions_from_manifest():
    """Rank of each exercise's first recording time within the participant, from the time in the file names
    of the rerun's source folders (participants whose files carry a time)."""
    first = {}
    for r in pd.read_csv(os.path.join(DATA, "manifest_private.csv")).itertuples():
        if r.role != "survivor_take":
            continue
        base = os.path.basename(r.path); m = TS.search(base)
        if not m:
            continue
        times = ["".join(m.groups())]
        pattern = os.path.join(glob.escape(os.path.dirname(os.path.dirname(r.path))), "Video*", glob.escape(base[:m.start()]) + "*")
        for f in glob.glob(pattern):
            mm = TS.search(os.path.basename(f))
            if mm:
                times.append("".join(mm.groups()))
        first[(r.participant, r.exercise)] = min(times)
    return first


def position_table(first):
    by = collections.defaultdict(dict)
    for (p, ex), t in first.items():
        by[p][ex] = t
    prec = collections.Counter()
    for p, d in by.items():
        for a, b in itertools.combinations(sorted(d), 2):
            prec[(a, b) if d[a] < d[b] else (b, a)] += 1
    reversals = sum(1 for (a, b) in prec if prec.get((b, a), 0) > 0) // 2
    rows = [dict(participant=p, exercise=ex, position=rank) for p, d in by.items() if len(d) >= 2
            for rank, (ex, _) in enumerate(sorted(d.items(), key=lambda kv: kv[1]), start=1)]
    return pd.DataFrame(rows), sum(1 for d in by.values() if len(d) >= 2), reversals


def position_models(pos, kdi, em):
    sub = pos.merge(kdi[["participant", "exercise", "kdi", "smoothness"]], on=["participant", "exercise"], how="left") \
             .merge(em[["participant", "exercise", "mean__mdf_slope", "mean__rms_drift"]], on=["participant", "exercise"], how="left")
    rows = []
    for out, label, oldname in [("kdi", "KDI per position (descriptive)", "KDI composite (descriptive)"), ("smoothness", "Smoothness per position (descriptive)", "Smoothness (descriptive)"),
                                ("mean__mdf_slope", "Median-frequency slope per position (descriptive)", "MDF slope (descriptive)"),
                                ("mean__rms_drift", "RMS drift per position (descriptive)", "RMS drift (descriptive)")]:
        d = sub.dropna(subset=[out]); r = dict(outcome=label, effect=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, n=len(d), n_participants=d.participant.nunique(), note="", _old=oldname)
        if d["participant"].nunique() < 5 or len(d) < 12:
            r["note"] = "too few recordings with an observed position"
        else:
            try:
                m = smf.mixedlm(f"{out} ~ position", d, groups=d["participant"]).fit(reml=True)
                est, se = float(m.fe_params["position"]), float(m.bse_fe["position"])
                r.update(effect=est, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se, p=float(m.pvalues["position"]),
                         note="change per position; order and exercise are confounded: descriptive only")
            except Exception as e:
                r["note"] = f"could not be fitted ({type(e).__name__})"
        rows.append(r)
    t = pd.DataFrame(rows)
    try:
        o = pd.read_csv(os.path.join(OLD, "05_order_fatigue/Exercise_Order_Fatigue_Sensitivity.csv"))
        o = o[o.analysis == "observed-position"].set_index("outcome")
        for c in ("effect", "ci_lo", "ci_hi", "p", "n"):
            t["OLD_" + c] = [o.loc[k, c] if k in o.index else np.nan for k in t["_old"]]
    except Exception as e:
        say(f"   [old position table not read: {type(e).__name__}]")
    return t.drop(columns="_old")


# ------------------------------------------------------------------ inputs
def load_real():
    kdi = pd.read_csv(os.path.join(DATA, "out_private/main/trials.csv")); kdi = kdi[kdi.cohort == "survivor"].copy()
    rev = pd.read_csv(os.path.join(DATA, "out_private/reviewed/trials.csv"))
    E = pd.read_csv(os.path.join(DATA, "out_private/emg/emg_trials.csv"))
    praw = read_pain_survey(os.path.join(LF, "assets/Pain_mapping/FFE_survey_patient.xlsx"))
    cons = pd.read_csv(os.path.join(OLD, "02_clinician_validation/Clinician_Consensus.csv"))
    cases = {c["case_id"]: c for c in json.load(open(os.path.join(LF, "revision/survey_app/cases.json")))["cases"]}
    y = cons[(cons.stage == "exercise") & (cons.question_id == "q_overall_quality")].copy()
    y["participant"] = y["record_id"].map(lambda c: cases[c]["patient_INTERNAL"]); y["exercise"] = y["record_id"].map(lambda c: cases[c]["exercise_key"])
    return kdi, rev, E, praw, y, positions_from_manifest()


def synthetic(seed=11):
    """Made-up data with planted links: a participant trait raises KDI, EMG amplitude and pain burden; the
    reviewers' rating falls with the reviewed file's KDI; KDI rises with position."""
    g = np.random.default_rng(seed)
    P = [f"TOLFB{n}" for n in range(71, 85)]                     # 14 made-up participants; numbers the study does not use
    trait = dict(zip(P, g.normal(0, 1, len(P))))
    first, krows, erows = {}, [], []
    for p in P:
        order = g.permutation(len(EXERCISES))
        for ei, ex in enumerate(EXERCISES):
            posn = int(np.where(order == ei)[0][0]) + 1
            if p in P[:10]:
                first[(p, ex)] = f"2020-01-01{posn:02d}0000"
            kd = 1.5 + 0.1 * ei + 0.8 * trait[p] + 0.3 * posn + g.normal(0, 0.35)
            krows.append(dict(participant=p, exercise=ex, cohort="survivor", kdi=kd, smoothness=10 + 2 * trait[p] + g.normal(0, 1),
                              rom=90 - 8 * kd + g.normal(0, 5), rep_consistency=g.normal(10, 2) if g.random() > 0.4 else np.nan, duration_s=g.normal(12, 2),
                              **{z: g.normal(0, 1) + kd for z in KIN[:4]}))
            r = dict(participant=p, exercise=ex, mean__mdf_slope=g.normal(-0.002, 0.001), mean__rms_drift=g.normal(1.15, 0.1))
            for ci, c in enumerate(CH):
                rms = np.exp(0.6 * trait[p] + g.normal(0, 0.2)) * 1e-5 * (1 + 0.1 * ci)
                if c == "BICEPS_Affected" and g.random() < 0.15:
                    rms = np.nan                                       # a screened channel
                r.update({f"emg__{c}__rms": rms, f"emg__{c}__mav": rms * 0.8, f"emg__{c}__mx": rms * 6, f"emg__{c}__std": rms,
                          f"emg__{c}__mdf": (0.1 + g.normal(0, 0.01)) if np.isfinite(rms) else np.nan})
                for m in METHODS:
                    r[f"{m}__{c}__act"] = (20 + 5 * trait[p] + g.normal(0, 3)) if np.isfinite(rms) else np.nan
                    r[f"{m}__{c}__peak"] = (60 + g.normal(0, 8)) if np.isfinite(rms) else np.nan
            for mu in MUSCLES:
                a, n = r[f"emg__{mu}_Affected__rms"], r[f"emg__{mu}_NonAffected__rms"]
                r[f"emg__{mu}__asym_ratio"] = a / n if np.isfinite(a) and np.isfinite(n) else np.nan
            erows.append(r)
    kdi, E = pd.DataFrame(krows), pd.DataFrame(erows)
    praw = pd.DataFrame({"participant": P, "pain__ache_severity": [float(np.clip(round(2 + trait[p]), 0, 5)) for p in P],
                         "pain__swelling": [float(g.integers(0, 4)) for _ in P], "pain__general": [float(g.integers(0, 4)) for _ in P],
                         "diagram": "marked", "pain__n_regions": [float(np.clip(round(6 + 3 * trait[p] + g.normal(0, 1)), 1, 25)) for p in P]})
    praw.loc[0, "diagram"] = "blank"; praw.loc[1, "diagram"] = "written none"
    praw.loc[[0, 1], "pain__n_regions"] = np.nan
    praw.loc[2, "pain__ache_severity"] = np.nan
    cases = kdi[kdi.participant.isin(P[2:10]) & kdi.exercise.isin(EXERCISES[1:3])].copy()
    rev = cases.copy(); rev.loc[rev.index[0], KIN] = np.nan                       # one reviewed file that could not be scored
    y = cases[["participant", "exercise"]].copy(); y["record_id"] = [f"CASE-{i + 1:02d}" for i in range(len(y))]
    z = (cases.kdi - cases.kdi.mean()) / cases.kdi.std()
    y["consensus"] = np.clip(np.round((3 - 1.2 * z + g.normal(0, 0.3, len(z))) * 2) / 2, 1, 5).values
    return kdi, rev, E, praw, y, first


# ------------------------------------------------------------------ run
os.makedirs(OUTD, exist_ok=True); os.makedirs(PRIV, exist_ok=True)
say("Cross-modal and ablation tables on the rerun values (protocol section 11)" + ("  [SELFTEST: made-up data]" if SELFTEST else ""))
kdi, rev, E, praw, y, first = synthetic() if SELFTEST else load_real()
y["target_cont"] = y["consensus"]; y["target_int"] = np.floor(y["consensus"] + 0.5).clip(1, 5).astype(int)
em = emg_measures(E)
say(f"survivor recordings with a rerun KDI: {len(kdi)} from {kdi.participant.nunique()} participants; EMG recordings: {len(E)} from {E.participant.nunique()}; "
    f"both: {len(kdi.merge(E, on=['participant', 'exercise']))} from {len(set(kdi.participant) & set(E.participant))}")
say("pain reports: " + str(len(praw)) + "; body diagram: " + ", ".join(f"{k} {v}" for k, v in praw.diagram.value_counts().items())
    + "; severity items unanswered: " + ", ".join(str(int(praw[c].isna().sum())) for c in PAINV[:3]))

say("\nTABLE VI, KDI against the EMG measures, trial level (exercise-adjusted Spearman, participant bootstrap, Holm)")
rng = np.random.default_rng(20260818)                          # the seed of results_revision/06
t6, d6 = table_vi_emg(kdi, em, rng)
for r in t6.itertuples():
    say(f"   {r.var_b:20s} rho {r.rho:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}), Holm p {r.p_holm:.3g}, n {r.n} / {r.n_participants} participants"
        + (f"   | OLD rho {r.OLD_rho:+.3f} ({r.OLD_ci_lo:+.3f} to {r.OLD_ci_hi:+.3f}), n {r.OLD_n:.0f}" if hasattr(r, "OLD_rho") and np.isfinite(r.OLD_rho) else ""))
say("   (mean and peak RMS, co-activation and asymmetry use the amplitude columns, as the old code did; the session-relative version is in the normalization table)")
t6.to_csv(os.path.join(OUTD, "Table_VI_KDI_EMG.csv"), index=False)

say("\nTABLE VI, pain rows, participant level (values centred within exercise, averaged per participant)")
pt, plev = [], None
for rule, label in PAIN_RULES:
    t, pl = table_vi_pain(kdi, em, pain_under(praw, rule), rng, rule, label)
    pt.append(t); plev = pl if rule == "missing" else plev
tp = pd.concat(pt, ignore_index=True)
try:
    o = pd.read_csv(os.path.join(OLD, "06_multimodal_associations/Pain_KDI_Associations.csv"))
    for c in ("effect", "ci_lo", "ci_hi", "p_holm", "n"):
        tp["OLD_trial_level_" + c] = [o[c].iloc[i % 4] if len(o) >= 4 else np.nan for i in range(len(tp))]
except Exception as e:
    say(f"   [old pain table not read: {type(e).__name__}]")
tp.to_csv(os.path.join(OUTD, "Table_VI_Pain.csv"), index=False)
plev.to_csv(os.path.join(PRIV, "participant_level_values.csv"))

say("\nTABLE VII, ablation over the reviewed cases (leave-one-participant-out ridge; target: the original panel's consensus on overall quality)")
tabs, prs = [], []
for rule, label in PAIN_RULES[:2]:
    cases, blocks, act = case_table(y, rev, E, pain_under(praw, rule))
    if rule == "missing":
        say(f"   cases {len(cases)}; without a kinematic row {int(cases['kdi'].isna().sum())}; without repetition consistency {int(cases['rep_consistency'].isna().sum())}; "
            f"without any EMG {int(cases[blocks['emg']].isna().all(axis=1).sum())}; without a pain burden {int(cases['pain__n_regions'].isna().sum())}")
        main_cases, main_act = cases, act
    tab, pr, oof = ablation(cases, blocks, "main" if rule == "missing" else "pain unanswered = zero")
    tabs.append(tab); prs.append(pr)
    oof.to_csv(os.path.join(PRIV, f"Ablation_OOF_Predictions_{rule}.csv"), index=False)
t7 = pd.concat(tabs, ignore_index=True)
try:
    o = pd.read_csv(os.path.join(OLD, "03_modality_ablation/Table_V_Modality_Ablation.csv")).set_index("Modality")
    for c in ("weighted_kappa", "kappa_CI", "MAE", "MAE_CI"):
        t7["OLD_14_cases_" + c] = [o.loc[m, c] if m in o.index else np.nan for m in t7.Modality]
except Exception as e:
    say(f"   [old ablation table not read: {type(e).__name__}]")
t7.to_csv(os.path.join(OUTD, "Table_VII_Ablation.csv"), index=False)
pd.concat(prs, ignore_index=True).to_csv(os.path.join(OUTD, "Table_VII_Paired_Differences.csv"), index=False)

say("\nEMG NORMALIZATION STABILITY (session peak, 95th percentile, session mean)")
tn = normalization(kdi, em, E, main_cases, main_act)
for r in tn.itertuples():
    say(f"   {r.Analysis}: " + "; ".join(f"{m} {getattr(r, m)}" for m in METHODS))
tn.to_csv(os.path.join(OUTD, "EMG_Normalization_Stability.csv"), index=False)

say("\nPOSITION IN THE SESSION (descriptive)")
pos, n_pos, reversals = position_table(first)
say(f"   participants with two or more timed exercises: {n_pos}; exercise pairs seen in both orders: {reversals}")
tpos = position_models(pos, kdi, em)
for r in tpos.itertuples():
    say(f"   {r.outcome:48s} " + (f"{r.effect:+.4f} ({r.ci_lo:+.4f} to {r.ci_hi:+.4f}), p {r.p:.3g}, " if np.isfinite(r.effect) else "") + f"n {r.n} / {r.n_participants} participants  [{r.note}]")
tpos.to_csv(os.path.join(OUTD, "Position_Descriptive.csv"), index=False)

if SELFTEST:
    main_p = tp[tp.pain_rule == "missing"].set_index("analysis"); zero_p = tp[tp.pain_rule == "zero"].set_index("analysis")
    t7m = t7[t7.analysis == "main"].set_index("Modality")
    checks = [("planted KDI-EMG link found (mean RMS, rho > 0.3, Holm p < 0.05)", t6.set_index("var_b").loc["emg_mean_rms", "rho"] > 0.3 and t6.set_index("var_b").loc["emg_mean_rms", "p_holm"] < 0.05),
              ("screened channels do not blank the EMG measures", int(em[["emg_mean_rms", "emg_peak_rms", "emg_bilateral_asym", "emg_mdf_mean"]].isna().sum().sum()) == 0 and E["emg__BICEPS_Affected__rms"].isna().sum() > 0),
              ("planted KDI-pain link found at participant level (rho > 0.3)", main_p.loc["KDI vs pain burden", "effect"] > 0.3),
              ("main rule: the two participants with no area marked are missing (12 of 14)", int(main_p.loc["KDI vs pain burden", "n_participants"]) == 12),
              ("zero rule: all 14 participants enter", int(zero_p.loc["KDI vs pain burden", "n_participants"]) == 14),
              ("other reading: 13 participants enter", int(tp[tp.pain_rule == "written_none_zero"].set_index("analysis").loc["KDI vs pain burden", "n_participants"]) == 13),
              ("any pain vs none is reported as not estimable when a group is under 3", bool(np.isnan(main_p.loc["KDI: any pain vs none", "effect"])) and "not estimable" in main_p.loc["KDI: any pain vs none", "note"]
               and bool(np.isnan(zero_p.loc["KDI: any pain vs none", "effect"]))),
              ("Holm skips the row that is not estimable", bool(np.isnan(main_p.loc["KDI: any pain vs none", "p_holm"])) and bool(np.isfinite(main_p.loc["KDI vs pain burden", "p_holm"]))),
              ("ablation: all seven configurations on the same 16 cases", len(t7m) == 7 and set(t7m.n_cases) == {16}),
              ("ablation: the case without a kinematic row is kept", int(main_cases["kdi"].isna().sum()) == 1),
              ("ablation: planted kinematic link found (kappa > 0.3) and beats pain", t7m.loc["Kinematics", "weighted_kappa"] > 0.3 and t7m.loc["Kinematics", "weighted_kappa"] > t7m.loc["Pain", "weighted_kappa"]),
              ("normalization table has its three rows", len(tn) == 3),
              ("positions: 10 participants, planted rise of KDI with position found", n_pos == 10 and tpos.set_index("outcome").loc["KDI per position (descriptive)", "effect"] > 0.1
               and tpos.set_index("outcome").loc["KDI per position (descriptive)", "p"] < 0.05)]
    say("")
    for name, ok in checks:
        say(f"   {'ok  ' if ok else 'FAIL'}  {name}")
    say(f"\nSELFTEST: {sum(bool(ok) for _, ok in checks)} of {len(checks)} checks passed (made-up data only)")

open(os.path.join(OUTD, "crossmodal_summary.txt"), "w").write("\n".join(lines) + "\n")
print(f"\nwritten: {OUTD}")
if SELFTEST and not all(ok for _, ok in checks):
    sys.exit(1)
