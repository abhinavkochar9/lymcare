"""Vicon range of motion, survivors against healthy (RERUN_PROTOCOL.md, amendment 6, 18 Dec 2026). Run once.

Files     one motion-capture file per participant and exercise (exercise from the file name);
          survivors: the lab's data folder on the research machine, then the Box copy of 3 Dec;
          healthy: the folder the Vicon validation used. (The listing of the 16 Dec check.)
Usable    for both arms the shoulder marker, the elbow marker, CLAV and STRN are all present in
          90% or more of the frames (the rule of the 16 Dec check).
ROM       as in the Vicon validation (rerun_vicon.py): shoulder elevation from the paper's
          vicon.trial_angles (unchanged) at every frame, unfiltered; per arm the 95th minus the
          5th percentile over the frames in which the angle is defined; the recording's value is
          the mean of the two arms.
Left out  of the main analysis: healthy files whose subject name inside the file does not match
          their folder (six files, one folder). One sensitivity run includes them.
Compare   the paper's cohort method, unchanged (mixed_model.fit_outcome): difference of group
          means per exercise, participant bootstrap (4000, seed 20260817), Holm across the six
          exercises, effect size = difference / pooled SD within the exercise.
Next to it: medians and a Mann-Whitney test (Holm across the six), and the video ROM difference
          of the rerun.

Committed (out/vicon_groups/): aggregate tables and the summary. Per-recording values stay on
the research machine (DATA/out_private/vicon_groups).

    /opt/conda/bin/python rerun_vicon_rom_groups.py              (opens survivor files; run once)
    /opt/conda/bin/python rerun_vicon_rom_groups.py --selftest   (healthy files only: healthy participants
                                                                  with odd numbers stand in for survivors)
"""
import collections, glob, importlib.util, os, re, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
SELFTEST = "--selftest" in sys.argv
HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.abspath(__file__))
LF = os.path.join(HOME, "research/projects/lymphfit/LF_Prototype")
DATA = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18")
sys.path.insert(0, os.path.join(LF, "revision/scripts/task3_healthy_reference"))
from vicon import read_vicon, trial_angles  # noqa: E402  (unchanged)

spec = importlib.util.spec_from_file_location("mixed_model", os.path.join(LF, "revision/results_revision/01_kdi_cohort/mixed_model.py"))
mm = importlib.util.module_from_spec(spec); spec.loader.exec_module(mm)          # the paper's model, unchanged
SEED = 20260817

SURV = os.path.join(HOME, "research/projects/lymphfit/Lymphfit_all/Lympfit_Class_Models/Breast Cancer Patient Data")
BOX_S = os.path.join(HOME, "research/datasets/lymphfit_box_2026-12/Breast Cancer Patient Data")
HEAL = os.path.join(HOME, "research/datasets/lymphfit_healthy/motion")
OUTD = os.path.join(HERE, "out", "vicon_groups", "selftest") if SELFTEST else os.path.join(HERE, "out", "vicon_groups")
PRIV = os.path.join(DATA, "out_private", "vicon_groups_selftest" if SELFTEST else "vicon_groups")
EX = {e.lower(): e for e in mm.EX_ORDER}
NEED = {"R": ["RSHO", "RELB", "CLAV", "STRN"], "L": ["LSHO", "LELB", "CLAV", "STRN"]}
USABLE = 0.90
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def list_healthy():
    out = []
    for d in sorted(glob.glob(os.path.join(HEAL, "TOLF-H*"))):
        for p in sorted(glob.glob(os.path.join(d, "**", "*.csv"), recursive=True)):
            out.append((os.path.basename(d), norm(os.path.splitext(os.path.basename(p))[0]), p))
    return out


def list_survivors():
    seen = {}
    for root in (SURV, BOX_S):                                   # this machine first, then the Box copy
        for d in sorted(glob.glob(os.path.join(root, "TOLF*B*"))):
            pid = "B" + re.sub(r"\D", "", os.path.basename(d)).zfill(2)
            for p in sorted(glob.glob(os.path.join(d, "Motion*", "*.csv")) + glob.glob(os.path.join(d, "motion*", "*.csv"))):
                seen.setdefault((pid, norm(os.path.splitext(os.path.basename(p))[0])), (pid, norm(os.path.splitext(os.path.basename(p))[0]), p))
    return list(seen.values())


def name_matches_folder(path, pid, healthy):
    """The 16 Dec check: the subject name in the file's marker row names this folder's participant."""
    with open(path, "rb") as f:
        head = f.read(4000).decode("utf-8-sig", errors="replace").splitlines()
    names = {c.split(":")[0].strip() for c in (head[2].split(",") if len(head) > 2 else []) if ":" in c}
    if not names:
        return None
    digits = {re.sub(r"\D", "", n).lstrip("0") for n in names}
    return digits == {re.sub(r"\D", "", pid).lstrip("0")} and all(("H" in n.upper()) == healthy for n in names)


def read_one(path):
    """-> (usable for both arms, ROM of the recording in degrees or nan, share of frames present per arm)."""
    mk, fps = read_vicon(path)
    share = {}
    for s, need in NEED.items():
        share[s] = float(np.all([np.isfinite(mk[m]).all(axis=1) for m in need], axis=0).mean()) if all(m in mk for m in need) else 0.0
    usable = min(share.values()) >= USABLE
    if not usable:
        return False, np.nan, share
    ang = trial_angles(mk); roms = []
    for s in ("R", "L"):
        a = np.asarray(ang.get(f"{s}_shoulder_elevation"), float); a = a[np.isfinite(a)]
        if len(a) < 10:
            return False, np.nan, share
        roms.append(float(np.percentile(a, 95) - np.percentile(a, 5)))
    return True, float(np.mean(roms)), share


def table(df, label, counts):
    mm.RNG = np.random.default_rng(SEED)
    fit, tab, meta = mm.fit_outcome(df, "rom")
    rows = []
    for _, t in tab.iterrows():
        ex = t.exercise
        s = df[(df.cohort == "survivor") & (df.exercise == ex)].rom; h = df[(df.cohort == "healthy") & (df.exercise == ex)].rom
        u = stats.mannwhitneyu(s, h, alternative="two-sided") if len(s) > 1 and len(h) > 1 else None
        rows.append({"analysis": label, "exercise": mm.EX_PRETTY[ex],
                     "survivor files on record": counts[("survivor", ex, "on record")], "survivor usable": counts[("survivor", ex, "usable")], "survivors in the analysis": int(t.n_survivor),
                     "healthy files on record": counts[("healthy", ex, "on record")], "healthy usable": counts[("healthy", ex, "usable")], "healthy in the analysis": int(t.n_healthy),
                     "survivor mean (deg)": round(t.survivor_mean, 1), "healthy mean (deg)": round(t.healthy_mean, 1),
                     "difference (deg)": round(t.adj_difference, 1), "ci_lo": round(t.ci_lo, 1), "ci_hi": round(t.ci_hi, 1),
                     "effect size d": round(t.effect_size_d, 2), "p": t.p, "p_holm": t.p_holm,
                     "survivor median (deg)": round(float(s.median()), 1), "healthy median (deg)": round(float(h.median()), 1),
                     "mann_whitney_p": float(u.pvalue) if u else np.nan})
    out = pd.DataFrame(rows); out["mann_whitney_p_holm"] = mm.holm(out["mann_whitney_p"].fillna(1.0))
    say(f"\n{label}")
    say(f"   recordings {meta['n_obs']}, participants {meta['n_participants']} (survivors {df[df.cohort == 'survivor'].participant.nunique()}, "
        f"healthy {df[df.cohort == 'healthy'].participant.nunique()})")
    for r in out.to_dict("records"):
        say(f"   {r['exercise']:18s} n {r['survivors in the analysis']:2d}/{r['healthy in the analysis']:2d}  survivors {r['survivor mean (deg)']:6.1f}  healthy {r['healthy mean (deg)']:6.1f}  "
            f"diff {r['difference (deg)']:+6.1f} ({r['ci_lo']:+.1f} to {r['ci_hi']:+.1f})  d {r['effect size d']:+.2f}  Holm p {r['p_holm']:.4f}  | medians {r['survivor median (deg)']:.1f} / {r['healthy median (deg)']:.1f}, "
            f"rank test Holm p {r['mann_whitney_p_holm']:.4f}")
    return out


# ------------------------------------------------------------------ files
os.makedirs(OUTD, exist_ok=True); os.makedirs(PRIV, exist_ok=True)
say("Vicon range of motion, survivors against healthy (protocol amendment 6)"
    + ("  [SELFTEST: healthy files only; healthy participants with odd numbers stand in for survivors; no survivor file is opened]" if SELFTEST else ""))
heal = list_healthy()
if SELFTEST:
    odd = lambda pid: int(re.sub(r"\D", "", pid)) % 2 == 1
    files = [("survivor", pid, ex, p, True) for pid, ex, p in heal if odd(pid)] + [("healthy", pid, ex, p, True) for pid, ex, p in heal if not odd(pid)]
else:
    files = [("survivor", pid, ex, p, False) for pid, ex, p in list_survivors()] + [("healthy", pid, ex, p, True) for pid, ex, p in heal]

rows, counts, unknown = [], collections.Counter(), collections.Counter()
for cohort, pid, exn, path, is_healthy_file in files:
    if exn not in EX:
        unknown[(cohort, exn)] += 1; continue
    ex = EX[exn]
    counts[(cohort, ex, "on record")] += 1
    usable, rom, share = read_one(path)
    counts[(cohort, ex, "usable")] += int(usable)
    match = name_matches_folder(path, pid, is_healthy_file)
    rows.append(dict(cohort=cohort, participant=pid, exercise=ex, usable=usable, rom=rom, name_matches_folder=match,
                     present_R=share["R"], present_L=share["L"]))
R = pd.DataFrame(rows)
R.to_csv(os.path.join(PRIV, "rom.csv"), index=False)
for coh in ("survivor", "healthy"):
    g = R[R.cohort == coh]
    say(f"{coh}: files on record {len(g)} from {g.participant.nunique()} participants; usable {int(g.usable.sum())}; "
        f"subject name does not match the folder: {int((g.name_matches_folder == False).sum())} files in {g[g.name_matches_folder == False].participant.nunique()} folder(s)"   # noqa: E712
        + (f"; no subject name: {int(g.name_matches_folder.isna().sum())}" if g.name_matches_folder.isna().any() else ""))
if unknown:
    say(f"files whose name is not one of the six exercises (left out): {dict(unknown)}")

U = R[R.usable]
mismatch = (U.cohort == "healthy") & (U.name_matches_folder == False)                # noqa: E712
main = table(U[~mismatch], "MAIN: usable recordings; healthy files whose subject name does not match their folder left out", counts)
sens = table(U, "SENSITIVITY: the same, with those healthy files included under their folder's participant", counts)

# the video range of motion of the rerun, next to it (other recordings, image-plane angle)
try:
    v = pd.read_csv(os.path.join(HERE, "out", "main", "Secondary_Outcomes.csv")); v = v[v.outcome == "rom"].set_index("exercise")
    for t in (main, sens):
        key = t["exercise"].map({p: e for e, p in mm.EX_PRETTY.items()})
        t["VIDEO rerun difference (deg)"] = [round(v.loc[e, "adj_difference"], 1) if e in v.index else np.nan for e in key]
        t["VIDEO rerun ci_lo"] = [round(v.loc[e, "ci_lo"], 1) if e in v.index else np.nan for e in key]
        t["VIDEO rerun ci_hi"] = [round(v.loc[e, "ci_hi"], 1) if e in v.index else np.nan for e in key]
        t["VIDEO rerun p_holm"] = [v.loc[e, "p_holm"] if e in v.index else np.nan for e in key]
    say("\nvideo range of motion of the rerun (difference, Holm p), for comparison: "
        + "; ".join(f"{r['exercise']} {r['VIDEO rerun difference (deg)']:+.1f} ({r['VIDEO rerun p_holm']:.3g})" for r in main.to_dict("records")))
except Exception as e:
    say(f"[video table not read: {type(e).__name__}]")
pd.concat([main, sens], ignore_index=True).to_csv(os.path.join(OUTD, "Vicon_ROM_Groups.csv"), index=False)

if SELFTEST:
    g = R[R.cohort.isin(["survivor", "healthy"])]
    checks = [("six exercises in each table", len(main) == 6 and len(sens) == 6),
              ("180 healthy files read, 174 usable (the 16 Dec count)", len(R) == 180 and int(R.usable.sum()) == 174),
              ("six files do not match their folder, all in one folder (the 16 Dec count)", int((R.name_matches_folder == False).sum()) == 6 and R[R.name_matches_folder == False].participant.nunique() == 1),   # noqa: E712
              ("main leaves those six out, the sensitivity run includes them", int(main["survivors in the analysis"].sum() + main["healthy in the analysis"].sum()) == 168
               and int(sens["survivors in the analysis"].sum() + sens["healthy in the analysis"].sum()) == 174),
              ("every range of motion is between 0 and 180 degrees", bool(((U.rom >= 0) & (U.rom <= 180)).all())),
              ("intervals contain the differences", bool(((main.ci_lo <= main["difference (deg)"]) & (main["difference (deg)"] <= main.ci_hi)).all())),
              ("Holm p is not below the unadjusted p", bool((main.p_holm >= main.p - 1e-12).all()))]
    say("")
    for name, ok in checks:
        say(f"   {'ok  ' if ok else 'FAIL'}  {name}")
    say(f"\nSELFTEST: {sum(bool(ok) for _, ok in checks)} of {len(checks)} checks passed (healthy files only)")
open(os.path.join(OUTD, "vicon_rom_groups_summary.txt"), "w").write("\n".join(lines) + "\n")
print(f"\nwritten: out/vicon_groups{'/selftest' if SELFTEST else ''}")
if SELFTEST and not all(ok for _, ok in checks):
    sys.exit(1)
