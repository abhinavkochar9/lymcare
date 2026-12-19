"""The Vicon comparison in pixel units (RERUN_PROTOCOL.md section 9). Healthy data only.

1. Which video was recorded during the capture: for each of the 10 participants and
   each exercise, the stand-alone video and the video named "motion" are each compared
   with the capture: elevation from the video by the rerun signal (pixel units, 3 Hz,
   10 Hz), elevation from the markers (vicon.trial_angles, unchanged) resampled to
   10 Hz, Pearson r at the best time shift (overlap at least 10 s), averaged over the
   arms whose markers move 5 degrees or more. A candidate is the video recorded during
   the capture for a participant if its median r over the usable exercises is 0.8 or
   more and it beats the other candidate in all but at most one of them; else neither.
2. The comparison: the matching video per participant (the stand-alone video where
   neither matches, described as separate performances). ROM (5th-95th percentile)
   from video in pixel units against ROM from the markers (as the paper took it),
   per exercise and overall: n, MAE, RMSE, bias, Bland-Altman limits, Pearson r,
   ICC(2,1) (Shrout and Fleiss 1979; McGraw and Wong ICC(A,1)), with the paper's
   bootstrap intervals (match_and_validate.boot_ci, pairs resampled, seed 0).
3. Old values next to new: the locked table, and the locked 118 pairs with the
   standard ICC (the locked 0.701 used a different denominator).

    /opt/conda/bin/python rerun_vicon.py   -> out/vicon/
"""
import json, os, sys
import numpy as np
import pandas as pd
from rerun_common import ACT, HOME, LF, MANIFEST, OUT, load_pose, read_csv, signal

sys.path.insert(0, os.path.join(LF, "revision/scripts/task3_healthy_reference"))
sys.path.insert(0, os.path.join(LF, "revision/scripts/task2_validation"))
from vicon import read_vicon, trial_angles          # noqa: E402  (unchanged)
from match_and_validate import boot_ci              # noqa: E402  (unchanged)

MOTION = os.path.join(HOME, "research/datasets/lymphfit_healthy/motion")
T2 = os.path.join(LF, "revision/results/task2_validation")
D = os.path.join(OUT, "vicon"); os.makedirs(D, exist_ok=True)
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def icc21(x, y):
    """ICC(2,1), Shrout and Fleiss (1979): two-way random effects, absolute agreement, single measurement."""
    Y = np.column_stack([x, y]).astype(float); n, k = Y.shape
    if n < 3:
        return np.nan
    gm = Y.mean(); rm = Y.mean(1); cm = Y.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((Y - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def agreement(df):
    p = df.pose_rom.values.astype(float); m = df.mocap_rom.values.astype(float); d = p - m
    return dict(n=len(df), n_participants=df.participant.nunique(), pose_mean=round(p.mean(), 1), mocap_mean=round(m.mean(), 1),
                MAE=round(np.abs(d).mean(), 1), MAE_CI=boot_ci(lambda x, y: np.abs(x - y).mean(), p, m),
                RMSE=round(np.sqrt((d ** 2).mean()), 1), bias=round(d.mean(), 1), bias_CI=boot_ci(lambda x, y: (x - y).mean(), p, m),
                pearson_r=round(np.corrcoef(p, m)[0, 1], 3) if len(p) > 2 else np.nan,
                r_CI=boot_ci(lambda x, y: np.corrcoef(x, y)[0, 1], p, m),
                ICC21=round(icc21(p, m), 3), ICC21_CI=boot_ci(icc21, p, m),
                LoA=[round(d.mean() - 1.96 * d.std(ddof=1), 1), round(d.mean() + 1.96 * d.std(ddof=1), 1)])


def mocap(pt):
    out = {}
    for ex in ACT.values():
        f = os.path.join(MOTION, pt, "Motion", f"{ex}.csv")
        if os.path.exists(f):
            try:
                mk, fps = read_vicon(f); ang = trial_angles(mk)
                out[ex] = ({s: np.asarray(ang.get(f"{s}_shoulder_elevation"), float) for s in ("R", "L")}, fps)
            except Exception:
                pass
    return out


def to10(x, fps):
    x = np.asarray(x, float); t = np.arange(len(x)) / fps; ok = np.isfinite(x)
    if ok.sum() < 20:
        return None
    g = np.arange(t[ok][0], t[ok][-1], 0.1)
    return np.interp(g, t[ok], x[ok])


def best_shift_r(v, m, min_overlap=100):
    best = -1.0
    for lag in range(-(len(v) - min_overlap), len(m) - min_overlap + 1):
        a0, b0 = max(0, -lag), max(0, lag)
        n = min(len(v) - a0, len(m) - b0)
        if n < min_overlap:
            continue
        a, b = v[a0:a0 + n], m[b0:b0 + n]
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        best = max(best, float(np.corrcoef(a, b)[0, 1]))
    return best


man = read_csv(MANIFEST)
cand = {}
for r in man:
    if r["role"] in ("healthy_main", "healthy_capture25") and r["participant"] in {f"TOLF-H{i:02d}" for i in range(1, 11)}:
        cand[(r["participant"], r["exercise"], "stand-alone" if r["role"] == "healthy_main" else "motion")] = r["sha256"]
pts = sorted({k[0] for k in cand})
say("Vicon comparison in pixel units (protocol section 9), healthy only")

# ---------------------------------------------------------------- 1. which video was recorded during the capture
rows, choice = [], {}
for pt in pts:
    moc = mocap(pt)
    per = []
    for ex, (ang, fps) in moc.items():
        mm_ = {s: to10(ang[s], fps) for s in ("R", "L")}
        moving = [s for s in ("R", "L") if mm_[s] is not None and np.percentile(ang[s][np.isfinite(ang[s])], 95) - np.percentile(ang[s][np.isfinite(ang[s])], 5) >= 5]
        if not moving:
            continue
        rr = {}
        for kind in ("stand-alone", "motion"):
            sha = cand.get((pt, ex, kind)); z = load_pose(sha) if sha else None
            if z is None:
                continue
            rs = [best_shift_r(signal(z, s), mm_[s]) for s in moving if signal(z, s) is not None]
            rr[kind] = float(np.mean(rs)) if rs else np.nan
        per.append((ex, rr))
        rows.append(dict(participant=pt, exercise=ex, r_stand_alone=rr.get("stand-alone", np.nan), r_motion=rr.get("motion", np.nan)))
    pick = "neither"
    for kind, other in (("motion", "stand-alone"), ("stand-alone", "motion")):
        mine = [rr.get(kind, np.nan) for _, rr in per]; theirs = [rr.get(other, np.nan) for _, rr in per]
        ok = [i for i in range(len(per)) if np.isfinite(mine[i])]
        if not ok:
            continue
        wins = sum(1 for i in ok if not np.isfinite(theirs[i]) or mine[i] > theirs[i])
        if np.median([mine[i] for i in ok]) >= 0.8 and wins >= len(ok) - 1:
            pick = kind; break
    choice[pt] = pick
    say(f"   participant {pts.index(pt) + 1:2d}: usable exercises {len(per)}; median r stand-alone "
        f"{np.nanmedian([rr.get('stand-alone', np.nan) for _, rr in per]):.2f}, motion {np.nanmedian([rr.get('motion', np.nan) for _, rr in per]):.2f} -> {pick}")
pd.DataFrame(rows).groupby("exercise")[["r_stand_alone", "r_motion"]].median().round(3).reset_index().to_csv(os.path.join(D, "waveform_match_by_exercise.csv"), index=False)
say(f"   decision: {dict(pd.Series(choice).value_counts())}")

# ---------------------------------------------------------------- 2. the comparison
pairs = []
for variant in ("matched", "stand-alone"):
    for pt in pts:
        kind = choice[pt] if variant == "matched" and choice[pt] != "neither" else "stand-alone"
        for ex, (ang, fps) in mocap(pt).items():
            sha = cand.get((pt, ex, kind)); z = load_pose(sha) if sha else None
            if z is None:
                continue
            for s in ("R", "L"):
                v = signal(z, s); m = ang[s][np.isfinite(ang[s])]
                if v is None or len(v) < 10 or len(m) < 10:
                    continue
                pairs.append(dict(variant=variant, participant=pt, exercise=ex, side=s, video=kind,
                                  pose_rom=float(np.percentile(v, 95) - np.percentile(v, 5)),
                                  mocap_rom=float(np.percentile(m, 95) - np.percentile(m, 5))))
P = pd.DataFrame(pairs)
out = []
for variant, g in P.groupby("variant"):
    out.append(dict(variant=variant, exercise="overall", **agreement(g)))
    for ex, ge in g.groupby("exercise"):
        out.append(dict(variant=variant, exercise=ex, **agreement(ge)))
locked = pd.read_csv(os.path.join(T2, "task2_paired_rom.csv"))
L = json.load(open(os.path.join(T2, "task2_agreement.json")))
lo = L["overall"] if isinstance(L["overall"], dict) else eval(L["overall"])
out.append(dict(variant="OLD locked (0..1 units, every third frame, stand-alone video)", exercise="overall",
                n=lo["n_paired"], MAE=lo["MAE_deg"], RMSE=lo["RMSE_deg"], bias=lo.get("bias_pose_minus_mocap_deg"),
                pearson_r=lo.get("pearson_r"), ICC21=lo.get("ICC21"), LoA=lo.get("bland_altman_LoA95")))
out.append(dict(variant="OLD locked pairs, standard ICC(2,1)", exercise="overall", n=len(locked),
                ICC21=round(icc21(locked.pose_rom, locked.mocap_rom), 3)))
pd.DataFrame(out).to_csv(os.path.join(D, "Vicon_Agreement.csv"), index=False)
for r in out:
    if r["exercise"] == "overall":
        say(f"   {r['variant']}: n {r.get('n')}, MAE {r.get('MAE')}, bias {r.get('bias')}, r {r.get('pearson_r')}, ICC(2,1) {r.get('ICC21')}, LoA {r.get('LoA')}")
say("   videos used (matched variant): " + str(dict(P[P.variant == "matched"].groupby("video").participant.nunique())))
open(os.path.join(D, "vicon_summary.txt"), "w").write("\n".join(lines) + "\n")
