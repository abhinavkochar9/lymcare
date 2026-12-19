"""Format test on healthy videos only (Dr. Lee, 16 Dec 2026), and the low-pass cutoff.

DRAFT, not part of the frozen protocol. It touches no survivor recording.

Each of the 60 healthy recordings exists twice: as recorded (1080x1920, 30
frames/s) and as a 480x640, 25 frames/s copy (centre crop to 3:4, no
stretching; format_test_make_videos.sh). Pose is extracted from every frame of
both (rerun_extract_pose.py). This script computes the four KDI features from
both versions under two pipelines and reports how much each feature moves:

  old  the paper's processing: MediaPipe 0..1 coordinates, every third frame,
       frame times taken as evenly spaced, no filter;
  new  decisions A and B: angle in pixel units, every frame at its own time,
       the same zero-phase low-pass for both versions, then 10 Hz.

Recordings are attributed to a participant by the folder they are in (one
recording in HLTH-D's folder carries HLTH-C's code in its file name).

In both, every participant is scored against the other nine participants'
AS-RECORDED videos, which is how a survivor in the small format would be
scored against the healthy reference.

Part 1 proposes the cutoff from the as-recorded healthy videos alone.

    python format_test_healthy.py [cutoff in Hz]
Output: format_test_Healthy.txt, format_test_Healthy_per_feature.csv
"""
import collections, glob, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, periodogram

HOME = os.path.expanduser("~")
sys.path.insert(0, os.path.join(HOME, "research/projects/lymphfit/LF_Prototype/revision/scripts/task3_healthy_reference"))
from build_reference import segment_cycles, interp_nan  # noqa: E402  (the paper's own repetition finder)

D = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/healthy_format_test")
HERE = os.path.dirname(os.path.abspath(__file__))
ACT = {"ACT1": "DeepBreathing", "ACT2": "OverheadPumping", "ACT3": "PushdownPumping",
       "ACT4": "HorizontalPumping", "ACT5": "ShoulderRoll", "ACT6": "ClaspAndSpread"}
J = {"L": (0, 2), "R": (1, 3)}        # (shoulder, elbow) columns in xy
MIN_VIS, OUT_RATE, NORM_LEN = 0.3, 10.0, 101
FEATURES = ["angular_deviation", "rom_deviation", "smoothness", "bilateral_difference"]
lines = []


def say(s=""):
    print(s); lines.append(s)


def load(folder, name):
    p = os.path.join(D, folder, name + ".npz")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def elevation(z, side, pixel):
    sh, el = J[side]
    xy = z["xy"].astype(float).copy(); vis = z["vis"]
    w, h = (float(z["width"]), float(z["height"])) if pixel else (1.0, 1.0)
    vx = (xy[:, el, 0] - xy[:, sh, 0]) * w
    vy = (xy[:, el, 1] - xy[:, sh, 1]) * h          # y runs down the image: positive = elbow below shoulder
    e = np.degrees(np.arctan2(np.abs(vx), vy))
    e[(vis[:, sh] < MIN_VIS) | (vis[:, el] < MIN_VIS)] = np.nan
    return e


def lowpass(x, rate, fc):
    sos = butter(2, fc / (rate / 2.0), output="sos")      # second order, run both ways: fourth order, zero phase
    return sosfiltfilt(sos, x)


def signal_new(z, side, fc):
    """Angle in pixel units, every frame at its own time, low-pass, 10 Hz."""
    e = elevation(z, side, True); t = z["t"].astype(float); rate = float(z["rate"])
    ok = np.isfinite(e) & np.isfinite(t)
    if ok.sum() < 30:
        return None, None
    grid = np.arange(t[ok][0], t[ok][-1], 1.0 / rate)          # even grid at the file's own rate
    u = np.interp(grid, t[ok], e[ok])
    if fc:
        u = lowpass(u, rate, fc)
    g10 = np.arange(grid[0], grid[-1], 1.0 / OUT_RATE)
    return np.interp(g10, grid, u), OUT_RATE


def signal_old(z, side):
    """The paper's processing: 0..1 coordinates, every third frame, even spacing assumed."""
    e = elevation(z, side, False)[::3]
    return e, float(z["rate"]) / 3.0


def measures(sig, rate):
    good = sig[np.isfinite(sig)]
    if len(good) < 20:
        return None
    cyc = []
    for a, b in segment_cycles(sig, rate):
        seg = interp_nan(np.asarray(sig, float)[a:b])
        if len(seg) >= 4:
            cyc.append(np.interp(np.linspace(0, 1, NORM_LEN), np.linspace(0, 1, len(seg)), seg))
    if not cyc:
        return None
    s = interp_nan(np.asarray(sig, float))
    amp = np.percentile(s, 95) - np.percentile(s, 5)
    jerk = np.diff(s, 3) * rate ** 3
    return dict(curve=np.median(np.vstack(cyc), 0), rom=float(np.percentile(good, 95) - np.percentile(good, 5)),
                smooth=float(np.sqrt((jerk ** 2).mean()) / (amp + 1e-6)), reps=len(cyc))


def trials():
    out = []
    for p in sorted(glob.glob(os.path.join(D, "pose_original", "*.npz"))):
        name = os.path.basename(p)[:-4]
        pt, act = name.split("-video-")
        if act in ACT:
            out.append((name, pt, ACT[act]))
    return out


def per_trial(kind, fc):
    """-> {version: {(pt, ex): {side: measures}}}"""
    out = {"asrec": {}, "small": {}}
    for name, pt, ex in trials():
        for ver, folder in (("asrec", "pose_original"), ("small", "pose_480x640_25")):
            z = load(folder, name)
            if z is None:
                continue
            m = {}
            for side in ("R", "L"):
                sig, rate = signal_new(z, side, fc) if kind == "new" else signal_old(z, side)
                if sig is not None:
                    mm = measures(sig, rate)
                    if mm:
                        m[side] = mm
            if len(m) == 2:
                out[ver][(pt, ex)] = m
    return out


def four(m, ref_others):
    """The four KDI features of one trial against the as-recorded trials of the other participants."""
    f = {}
    ang, romd, sm = [], [], []
    for side in ("R", "L"):
        M = np.vstack([o[side]["curve"] for o in ref_others])
        ang.append(float(np.sqrt(((m[side]["curve"] - np.median(M, 0)) ** 2).mean())))
        romd.append(abs(m[side]["rom"] - float(np.median([o[side]["rom"] for o in ref_others]))))
        sm.append(m[side]["smooth"])
    f["angular_deviation"], f["rom_deviation"], f["smoothness"] = np.mean(ang), np.mean(romd), np.mean(sm)
    f["bilateral_difference"] = abs(m["R"]["rom"] - m["L"]["rom"])
    return f


def compare(kind, fc):
    pt_all = per_trial(kind, fc)
    rows = []
    for ex in sorted(set(ACT.values())):
        ref = {pt: m for (pt, e), m in pt_all["asrec"].items() if e == ex}
        feats = {}
        for pt in ref:
            others = [m for p2, m in ref.items() if p2 != pt]
            if len(others) < 5 or (pt, ex) not in pt_all["small"]:
                continue
            feats[pt] = (four(ref[pt], others), four(pt_all["small"][(pt, ex)], others),
                         ref[pt], pt_all["small"][(pt, ex)])
        for pt, (a, s, ma, ms) in feats.items():
            z = {}
            for k in FEATURES:
                vals = [feats[p2][0][k] for p2 in feats if p2 != pt]
                mu, sd = np.mean(vals), np.std(vals, ddof=1)
                z[k] = ((a[k] - mu) / sd, (s[k] - mu) / sd, sd)
            rows.append(dict(ex=ex, pt=pt, a=a, s=s, z=z,
                             rom_a=np.mean([ma["R"]["rom"], ma["L"]["rom"]]), rom_s=np.mean([ms["R"]["rom"], ms["L"]["rom"]]),
                             kdi_a=np.mean([abs(z[k][0]) for k in FEATURES]), kdi_s=np.mean([abs(z[k][1]) for k in FEATURES])))
    return rows, pt_all


def report(rows, title):
    say(f"\n{title}")
    say(f"   trials with both versions scored: {len(rows)} of 60")
    say("   feature                 as recorded   small copy   mean change   mean |change|   |change| in healthy SDs   r")
    out = []
    for k in FEATURES:
        a = np.array([r["a"][k] for r in rows]); s = np.array([r["s"][k] for r in rows])
        zsd = np.array([abs(r["z"][k][1] - r["z"][k][0]) for r in rows])
        say(f"   {k:22s} {a.mean():11.2f} {s.mean():12.2f} {np.mean(s - a):13.2f} {np.mean(np.abs(s - a)):15.2f} {np.mean(zsd):25.2f} {np.corrcoef(a, s)[0, 1]:6.2f}")
        out.append((title, k, a.mean(), s.mean(), np.mean(s - a), np.mean(np.abs(s - a)), np.mean(zsd), np.corrcoef(a, s)[0, 1]))
    ra = np.array([r["rom_a"] for r in rows]); rs = np.array([r["rom_s"] for r in rows])
    say(f"   {'ROM itself (deg)':22s} {ra.mean():11.2f} {rs.mean():12.2f} {np.mean(rs - ra):13.2f} {np.mean(np.abs(rs - ra)):15.2f} {'':25s} {np.corrcoef(ra, rs)[0, 1]:6.2f}")
    ka = np.array([r["kdi_a"] for r in rows]); ks = np.array([r["kdi_s"] for r in rows])
    say(f"   KDI (mean |z| of the four): as recorded {ka.mean():.3f}, small copy {ks.mean():.3f}, mean change {np.mean(ks - ka):+.3f}, mean |change| {np.mean(np.abs(ks - ka)):.3f}")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["ex"]].append(r["kdi_s"] - r["kdi_a"])
    say("   KDI change by exercise: " + ", ".join(f"{e} {np.mean(v):+.2f}" for e, v in sorted(by.items())))
    return out


# ------------------------------------------------------------------ part 1: the cutoff
say("Format test on healthy videos only, and the low-pass cutoff. Healthy recordings only; no survivor file is read.")
say("\nPART 1. Where the movement's power lies, from the healthy videos as recorded (pixel units, every frame)")
f95, f99, f999, keep = [], [], [], collections.defaultdict(list)
CAND = [2.0, 3.0, 4.0, 5.0, 6.0]
rms_removed = collections.defaultdict(list)
for name, pt, ex in trials():
    z = load("pose_original", name)
    for side in ("R", "L"):
        e = elevation(z, side, True); t = z["t"].astype(float); rate = float(z["rate"])
        ok = np.isfinite(e) & np.isfinite(t)
        if ok.sum() < 60:
            continue
        grid = np.arange(t[ok][0], t[ok][-1], 1.0 / rate); u = np.interp(grid, t[ok], e[ok])
        if np.percentile(u, 95) - np.percentile(u, 5) < 5:
            continue                                   # the paper's rule: under 5 degrees of amplitude is not a movement
        fr, pw = periodogram(u - u.mean(), fs=rate, window="hann")
        c = np.cumsum(pw) / pw.sum()
        f95.append(fr[np.searchsorted(c, .95)]); f99.append(fr[np.searchsorted(c, .99)]); f999.append(fr[np.searchsorted(c, .999)])
        for fc in CAND:
            keep[fc].append(pw[fr <= fc].sum() / pw.sum())
            rms_removed[fc].append(float(np.sqrt(np.mean((u - lowpass(u, rate, fc)) ** 2))))
q = lambda v, p: float(np.percentile(v, p))
say(f"   signals (trial x arm) with a movement: {len(f99)}")
say(f"   frequency below which 95% of the power lies (Hz): median {q(f95, 50):.2f}, 90th percentile {q(f95, 90):.2f}, highest {max(f95):.2f}")
say(f"   frequency below which 99% of the power lies (Hz): median {q(f99, 50):.2f}, 90th percentile {q(f99, 90):.2f}, highest {max(f99):.2f}")
say(f"   frequency below which 99.9% of the power lies (Hz): median {q(f999, 50):.2f}, 90th percentile {q(f999, 90):.2f}, highest {max(f999):.2f}")
say("   cutoff (Hz)   power kept: median, lowest      what the filter removes (deg RMS): median, 90th percentile")
for fc in CAND:
    say(f"   {fc:10.1f}   {100 * q(keep[fc], 50):8.3f}%, {100 * min(keep[fc]):7.3f}%      {q(rms_removed[fc], 50):10.2f}, {q(rms_removed[fc], 90):6.2f}")
say("   (10 Hz output can carry nothing above 5 Hz, so the cutoff has to be under 5 Hz)")

# ------------------------------------------------------------------ part 2: the format test
say("\nPART 2. The same healthy participant in the two formats, scored against the other nine as recorded")
table = []
table += report(compare("old", None)[0], "OLD processing (0..1 coordinates, every third frame, no filter)")
fcs = [float(sys.argv[1])] if len(sys.argv) > 1 else [None, 2.0, 3.0, 4.0]
for fc in fcs:
    rows, _ = compare("new", fc)
    table += report(rows, f"NEW processing (pixel units, every frame at its own time, low-pass {'none' if not fc else f'{fc:g} Hz'}, 10 Hz)")
say("\n'|change| in healthy SDs' is the change in that feature's z-score, which is what enters KDI.")

# ------------------------------------------------------------------ part 3: what the crop cut off
say("\nPART 3. Did the 3:4 crop cut the arms off? (from the as-recorded pose)")
cut = []
for name, pt, ex in trials():
    z = load("pose_original", name)
    y = z["xy"][:, :, 1]                                  # 0..1 down the 1920-high frame; the crop keeps 0.125 to 0.875
    out = (y < 0.125) | (y > 0.875)
    cut.append((ex, float(np.nanmean(out[:, 4:6])), float(np.nanmean(out[:, 2:4]))))
for ex in sorted(set(ACT.values())):
    w = [c[1] for c in cut if c[0] == ex]; e = [c[2] for c in cut if c[0] == ex]
    say(f"   {ex:18s} wrist outside the cropped frame: {100 * np.mean(w):5.1f}% of frames; elbow: {100 * np.mean(e):5.1f}%")

# ------------------------------------------------------------------ part 4: the stretch check, tried on healthy
say("\nPART 4. The stretch check of the protocol, tried on the healthy videos")
say("   ratio of shoulder width to shoulder-to-hip length, in pixel units, per video (median over frames)")


def body_ratio(z):
    xy, ex = z["xy"].astype(float), z["extra"].astype(float)
    w, h = float(z["width"]), float(z["height"])
    ok = (z["vis"][:, 0] >= MIN_VIS) & (z["vis"][:, 1] >= MIN_VIS) & (ex[:, 1, 2] >= MIN_VIS) & (ex[:, 2, 2] >= MIN_VIS)
    if ok.sum() < 10:
        return np.nan
    sw = np.hypot((xy[:, 0, 0] - xy[:, 1, 0]) * w, (xy[:, 0, 1] - xy[:, 1, 1]) * h)
    ms = (xy[:, 0, :] + xy[:, 1, :]) / 2; mh = (ex[:, 1, :2] + ex[:, 2, :2]) / 2
    trunk = np.hypot((ms[:, 0] - mh[:, 0]) * w, (ms[:, 1] - mh[:, 1]) * h)
    return float(np.nanmedian(sw[ok] / trunk[ok]))


ra, rs, who = [], [], []
for name, pt, ex in trials():
    za, zs = load("pose_original", name), load("pose_480x640_25", name)
    if za is None or zs is None:
        continue
    a_, s_ = body_ratio(za), body_ratio(zs)
    if np.isfinite(a_) and np.isfinite(s_):
        ra.append(a_); rs.append(s_); who.append(pt)
ra, rs = np.array(ra), np.array(rs)
say(f"   videos with hips and shoulders found in both versions: {len(ra)} of 60")
if len(ra):
    say(f"   as recorded: median {np.median(ra):.3f} (lowest {ra.min():.3f}, highest {ra.max():.3f}); small copy: median {np.median(rs):.3f}")
    say(f"   small copy / as recorded, per video: median {np.median(rs / ra):.3f}, lowest {np.min(rs / ra):.3f}, highest {np.max(rs / ra):.3f}")
    per = collections.defaultdict(list)
    for p_, v in zip(who, ra):
        per[p_].append(v)
    pm = np.array([np.median(v) for v in per.values()])
    say(f"   between participants (as recorded): median {np.median(pm):.3f}, lowest {pm.min():.3f}, highest {pm.max():.3f}, SD {pm.std(ddof=1):.3f} ({100 * pm.std(ddof=1) / pm.mean():.0f}% of the mean)")
    say("   a 9:16 picture squeezed into 3:4 would multiply this ratio by 1.33")
open(os.path.join(HERE, "format_test_Healthy.txt"), "w").write("\n".join(lines) + "\n")
import csv
with open(os.path.join(HERE, "format_test_Healthy_per_feature.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pipeline", "feature", "mean_as_recorded", "mean_small_copy", "mean_change", "mean_abs_change", "mean_abs_change_in_healthy_sd", "r"])
    for r in table:
        w.writerow([r[0], r[1]] + [f"{x:.4f}" for x in r[2:]])
