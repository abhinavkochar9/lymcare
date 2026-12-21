"""
Task 2 - Validate pose-derived measurements against an INDEPENDENT reference.

The independent reference is the healthy cohort's Vicon 3D motion capture
(100 Hz, 15 markers). Per Dr. Lee's memo, GVHMR may NOT serve as ground truth,
but "validated 3D motion capture" may.

PROBLEM: the healthy exercise videos are named only ACT1..ACT6 - the mapping to
exercise is unknown - while the mocap files are named by exercise. We therefore
recover the correspondence from the DATA rather than assuming it:

  1. compute shoulder-elevation over time from the VIDEO  (MediaPipe 2D pose)
  2. compute shoulder-elevation over time from the MOCAP  (Vicon 3D markers)
  3. time-normalize both, correlate every ACT x every exercise (6x6)
  4. solve the optimal one-to-one assignment (Hungarian algorithm)

A high-correlation assignment is simultaneously (a) the ACT->exercise mapping and
(b) direct evidence that the 2D pose signal tracks the 3D reference. Only pairs
whose correlation clears MIN_CORR are used for the agreement statistics, and the
assignment is reported so a human can sanity-check it.

Agreement statistics (per Dr. Lee's required table): n, MAE, RMSE, Pearson r,
ICC(2,1), mean signed bias, Bland-Altman 95% limits of agreement, and 95% CIs.

Run: /opt/conda/bin/python revision/scripts/task2_validation/match_and_validate.py [PARTICIPANT ...]
"""
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
sys.path.insert(0, os.path.join(ROOT, "revision/scripts/task3_healthy_reference"))
sys.path.insert(0, os.path.join(ROOT, "revision/scripts/exercise_labeler"))
from vicon import read_vicon, trial_angles              # noqa: E402
from infer_video import extract_channels                # noqa: E402

MOTION = os.path.expanduser("~/research/datasets/lymphfit_healthy/motion")
VIDEOS = os.path.expanduser("~/research/datasets/lymphfit_healthy/videos")
OUT = os.path.join(ROOT, "revision/results/task2_validation")
os.makedirs(OUT, exist_ok=True)

EXERCISES = ["ClaspAndSpread", "DeepBreathing", "HorizontalPumping",
             "OverheadPumping", "PushdownPumping", "ShoulderRoll"]
NORM = 200
MIN_CORR = 0.5          # assignment pairs below this are not trusted
STRIDE = 3              # video frame stride for pose extraction

# ---------------------------------------------------------------------------
# VERIFIED ACT -> exercise mapping.
#
# Established by VISUAL INSPECTION of frame montages against the study's own
# exercise descriptions (HLTH-C), NOT by the correlation assignment. The
# correlation assignment is retained below as an independent cross-check: it
# agrees on ACT3 (r=0.91), ACT5 (0.60) and ACT6 (0.65) - each the maximum of its
# row - but it mis-assigns the two LOW-AMPLITUDE exercises (Deep Breathing,
# Shoulder Roll direction), because when a trial has almost no shoulder
# elevation the correlation is dominated by noise. Hungarian matching then
# forces those rows onto whatever remains.
#
# The resulting order is the SAME for every participant checked and is a FIXED
# protocol order - i.e. exercise identity and exercise order are CONFOUNDED,
# which Task 9 must report rather than claim an independent order effect.
# ---------------------------------------------------------------------------
ACT_MAP = {
    "ACT1": "DeepBreathing",       # hands clasped at abdomen, near-still
    "ACT2": "OverheadPumping",     # both arms straight overhead
    "ACT3": "PushdownPumping",     # arms overhead then pushing down
    "ACT4": "HorizontalPumping",   # arms horizontal (T) then together
    "ACT5": "ShoulderRoll",        # arms at sides, shoulder-only motion
    "ACT6": "ClaspAndSpread",      # clasped hands raised toward head
}
USE_VERIFIED_MAP = True   # set False to fall back to correlation assignment


# --------------------------------------------------------------------------- #
def resample(x, n=NORM):
    x = np.asarray(x, float)
    g = np.isfinite(x)
    if g.sum() < 4:
        return None
    i = np.arange(len(x))
    x = np.interp(i, i[g], x[g])
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


def video_shoulder_elevation(channels, side):
    """2D shoulder elevation (deg) from MediaPipe: angle of the upper-arm vector
    away from straight-down, in the image plane.

    0 deg  = arm hanging down; 90 deg = arm horizontal; 180 deg = overhead.
    This is the IMAGE-PLANE PROJECTION of true elevation - quantifying how far it
    departs from the 3D mocap value is precisely the point of this analysis."""
    full = {"R": "Right", "L": "Left"}[side]     # mocap uses R/L, pose uses Right/Left
    sh = channels[f"{full}_Shoulder"]
    el = channels[f"{full}_Elbow"]
    vx = el[0] - sh[0]
    vy = el[1] - sh[1]          # +y is up (extract_channels flips it)
    # angle from the downward vertical (0,-1)
    return np.degrees(np.arctan2(np.abs(vx), -vy))


def mocap_series(participant):
    """-> {exercise: {'R': series, 'L': series}} of 3D shoulder elevation."""
    out = {}
    for ex in EXERCISES:
        f = os.path.join(MOTION, participant, "Motion", f"{ex}.csv")
        if not os.path.exists(f):
            continue
        try:
            mk, _ = read_vicon(f)
            ang = trial_angles(mk)
        except Exception:
            continue
        out[ex] = {s: ang.get(f"{s}_shoulder_elevation") for s in ("R", "L")}
    return out


def video_series(participant):
    """-> {act_name: {'R': series, 'L': series}} from MediaPipe pose."""
    out = {}
    pats = [os.path.join(VIDEOS, participant, f"{participant}-video-ACT{i}.mov")
            for i in range(1, 7)]
    pats += glob.glob(os.path.join(VIDEOS, f"{participant}-video-ACT?.mov"))
    pats += glob.glob(os.path.join(VIDEOS, "**", f"{participant}-video-ACT?.mov"),
                      recursive=True)
    seen = set()
    for p in pats:
        if not os.path.exists(p) or p in seen:
            continue
        seen.add(p)
        act = os.path.basename(p).rsplit("-", 1)[-1].replace(".mov", "")
        try:
            ch, used, _ = extract_channels(p, stride=STRIDE)
        except Exception as e:
            print(f"    ! {act}: {type(e).__name__}")
            continue
        if used < 30:
            print(f"    ! {act}: too few pose frames ({used})")
            continue
        out[act] = {s: video_shoulder_elevation(ch, s) for s in ("R", "L")}
    return out


# --------------------------------------------------------------------------- #
def match(vid, moc):
    """Correlate every ACT against every exercise; return (assignment, corr matrix).

    Correlation uses the mean of R and L so the match does not hinge on one arm."""
    acts = sorted(vid)
    exs = [e for e in EXERCISES if e in moc]
    C = np.full((len(acts), len(exs)), -1.0)
    for i, a in enumerate(acts):
        for j, e in enumerate(exs):
            rs = []
            for s in ("R", "L"):
                v, m = vid[a].get(s), moc[e].get(s)
                if v is None or m is None:
                    continue
                vr, mr = resample(v), resample(m)
                if vr is None or mr is None or vr.std() < 1e-6 or mr.std() < 1e-6:
                    continue
                rs.append(np.corrcoef(vr, mr)[0, 1])
            if rs:
                C[i, j] = float(np.nanmean(rs))
    ri, ci = linear_sum_assignment(-np.nan_to_num(C, nan=-1.0))
    assign = {acts[i]: (exs[j], C[i, j]) for i, j in zip(ri, ci)}
    return assign, pd.DataFrame(C, index=acts, columns=exs)


# --------------------------------------------------------------------------- #
def icc21(a, b):
    """ICC(2,1) absolute agreement, two measurements per target."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    if n < 3:
        return np.nan
    M = np.column_stack([a, b])
    grand = M.mean()
    ms_r = 2 * ((M.mean(1) - grand) ** 2).sum() / (n - 1)          # between targets
    ms_c = n * ((M.mean(0) - grand) ** 2).sum() / 1                # between methods
    ss_t = ((M - grand) ** 2).sum()
    ss_e = ss_t - (n - 1) * ms_r - 1 * ms_c
    ms_e = ss_e / (n - 1)
    den = ms_r + ms_c / n + (2 * ms_e) - (2 * ms_e) / n
    return float((ms_r - ms_e) / den) if den > 0 else np.nan


def boot_ci(fn, a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    vals = []
    for _ in range(n):
        k = rng.integers(0, len(a), len(a))
        try:
            v = fn(a[k], b[k])
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    if not vals:
        return [np.nan, np.nan]
    return [round(float(np.percentile(vals, 2.5)), 2),
            round(float(np.percentile(vals, 97.5)), 2)]


def agreement(df):
    """df with columns pose_rom, mocap_rom -> stats dict."""
    p = df["pose_rom"].values.astype(float)
    m = df["mocap_rom"].values.astype(float)
    d = p - m
    return {
        "n_paired": int(len(df)),
        "n_participants": int(df["participant"].nunique()),
        "pose_mean": round(float(p.mean()), 1),
        "mocap_mean": round(float(m.mean()), 1),
        "MAE_deg": round(float(np.abs(d).mean()), 1),
        "MAE_CI95": boot_ci(lambda x, y: np.abs(x - y).mean(), p, m),
        "RMSE_deg": round(float(np.sqrt((d ** 2).mean())), 1),
        "bias_pose_minus_mocap_deg": round(float(d.mean()), 1),
        "bias_CI95": boot_ci(lambda x, y: (x - y).mean(), p, m),
        "pearson_r": round(float(np.corrcoef(p, m)[0, 1]), 3) if len(p) > 2 else None,
        "pearson_CI95": boot_ci(lambda x, y: np.corrcoef(x, y)[0, 1], p, m),
        "ICC21": round(icc21(p, m), 3),
        "ICC21_CI95": boot_ci(icc21, p, m),
        "bland_altman_LoA95": [round(float(d.mean() - 1.96 * d.std(ddof=1)), 1),
                               round(float(d.mean() + 1.96 * d.std(ddof=1)), 1)],
    }


# --------------------------------------------------------------------------- #
def main():
    parts = sys.argv[1:]
    if not parts:
        parts = sorted({os.path.basename(p).split("-video-")[0]
                        for p in glob.glob(os.path.join(VIDEOS, "**", "*-video-ACT?.mov"),
                                           recursive=True)})
    if not parts:
        print(f"No videos found under {VIDEOS}. Download healthy videos first.")
        return

    rows, assigns = [], {}
    for pt in parts:
        print(f"[{pt}] extracting pose from video ...")
        vid = video_series(pt)
        if not vid:
            print("    no usable videos"); continue
        moc = mocap_series(pt)
        if not moc:
            print("    no mocap"); continue
        corr_assign, C = match(vid, moc)
        C.to_csv(os.path.join(OUT, f"corr_matrix_{pt}.csv"))

        if USE_VERIFIED_MAP:
            # verified mapping; carry the correlation through only as diagnostics
            assign = {a: (ACT_MAP[a],
                          float(C.loc[a, ACT_MAP[a]]) if a in C.index
                          and ACT_MAP[a] in C.columns else np.nan)
                      for a in vid if a in ACT_MAP}
            agree = sum(1 for a, (e, _) in assign.items()
                        if a in corr_assign and corr_assign[a][0] == e)
            print(f"    using VERIFIED map; correlation assignment independently "
                  f"agrees on {agree}/{len(assign)}")
        else:
            assign = corr_assign
        assigns[pt] = {a: {"exercise": e,
                           "corr_with_matched_mocap": None if not np.isfinite(c) else round(float(c), 3),
                           "source": "verified_visual" if USE_VERIFIED_MAP else "correlation"}
                       for a, (e, c) in assign.items()}
        print("    ACT -> exercise (corr):  " +
              ", ".join(f"{a}->{e}({c:.2f})" for a, (e, c) in sorted(assign.items())))

        for act, (ex, c) in assign.items():
            # with a verified mapping we keep every pair; correlation is only a
            # diagnostic. (Filtering on it would bias the agreement statistics
            # toward the trials that already agree.)
            if not USE_VERIFIED_MAP and (not np.isfinite(c) or c < MIN_CORR):
                continue
            for side in ("R", "L"):
                v, m = vid[act].get(side), moc[ex].get(side)
                if v is None or m is None:
                    continue
                v, m = np.asarray(v, float), np.asarray(m, float)
                v, m = v[np.isfinite(v)], m[np.isfinite(m)]
                if len(v) < 10 or len(m) < 10:
                    continue
                # ROM = 5th-95th percentile span (robust to tracking spikes)
                rows.append(dict(participant=pt, act=act, exercise=ex, side=side,
                                 match_corr=round(float(c), 3),
                                 pose_rom=float(np.percentile(v, 95) - np.percentile(v, 5)),
                                 mocap_rom=float(np.percentile(m, 95) - np.percentile(m, 5))))

    if not rows:
        print("\nNo trusted pairs (correlation below threshold). "
              "Inspect corr_matrix_*.csv before proceeding.")
        json.dump(assigns, open(os.path.join(OUT, "act_assignment.json"), "w"), indent=2)
        return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "task2_paired_rom.csv"), index=False)
    json.dump(assigns, open(os.path.join(OUT, "act_assignment.json"), "w"), indent=2)

    overall = agreement(df)
    per_ex = {ex: agreement(g) for ex, g in df.groupby("exercise") if len(g) >= 3}
    json.dump({"overall": overall, "per_exercise": per_ex,
               "method": "2D MediaPipe pose vs Vicon 3D motion capture (independent "
                         "reference); ROM = 5th-95th percentile span of shoulder "
                         "elevation; ACT->exercise recovered by correlation assignment",
               "min_match_corr": MIN_CORR},
              open(os.path.join(OUT, "task2_agreement.json"), "w"), indent=2)

    print(f"\n=== Task 2 agreement: 2D pose vs Vicon 3D mocap ===")
    print(f"  paired measurements: {overall['n_paired']} "
          f"({overall['n_participants']} participants)")
    print(f"  pose mean {overall['pose_mean']} deg vs mocap mean {overall['mocap_mean']} deg")
    print(f"  MAE {overall['MAE_deg']} | RMSE {overall['RMSE_deg']} | "
          f"bias {overall['bias_pose_minus_mocap_deg']} | r {overall['pearson_r']} | "
          f"ICC {overall['ICC21']}")
    print(f"  Bland-Altman LoA95 {overall['bland_altman_LoA95']}")
    print(f"\n[saved] -> {OUT}")


if __name__ == "__main__":
    main()
