"""Shared pieces of the survivor pose rerun (RERUN_PROTOCOL.md, version 3, 18 Dec 2026).

Signal (protocol section 3): shoulder elevation in pixel units from every frame
at its own time, even grid at the file's own rate, one zero-phase Butterworth
low-pass (second order run both ways), then 10 Hz.
Measures (section 4): the paper's own repetition finder (build_reference.segment_cycles,
imported unchanged), curve, ROM, smoothness, repetition consistency and duration.
"""
import csv, os, sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

HOME = os.path.expanduser("~")
LF = os.path.join(HOME, "research/projects/lymphfit/LF_Prototype")
sys.path.insert(0, os.path.join(LF, "revision/scripts/task3_healthy_reference"))
from build_reference import segment_cycles, interp_nan  # noqa: E402  (unchanged)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18")   # stays on the research machine
POSE = os.path.join(DATA, "pose")                    # one .npz per file, named by SHA-256
PRIVATE_MANIFEST = os.path.join(DATA, "manifest_private.csv")   # with paths: never committed
MANIFEST = os.path.join(HERE, "manifest.csv")                   # checksums only: committed
ASSIGN_1TO5 = os.path.join(HERE, "assignment_1to5.csv")         # committed after A. Kochar confirms
OUT = os.path.join(HERE, "out")

EXERCISES = ["DeepBreathing", "OverheadPumping", "PushdownPumping", "HorizontalPumping", "ShoulderRoll", "ClaspAndSpread"]
ACT = {f"ACT{i + 1}": e for i, e in enumerate(EXERCISES)}          # fixed protocol order, as in match_and_validate.ACT_MAP
J = {"L": (0, 2), "R": (1, 3)}       # (shoulder, elbow) columns of xy, see rerun_extract_pose.JOINTS
MIN_VIS, OUT_RATE, NORM_LEN, CUTOFF = 0.3, 10.0, 101, 3.0
FEATURES = ["angular_deviation", "rom_deviation", "smoothness", "bilateral_diff"]
SECONDARY = ["rom", "angular_deviation", "bilateral_diff", "smoothness", "rep_consistency", "duration_s"]


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, cols=None):
    cols = cols or (list(rows[0].keys()) if rows else [])
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_pose(sha):
    p = os.path.join(POSE, sha + ".npz")
    return np.load(p, allow_pickle=True) if os.path.exists(p) else None


def elevation(z, side):
    """Image-plane angle of the upper arm from straight down, in pixel units (degrees)."""
    sh, el = J[side]
    xy = z["xy"].astype(float); vis = z["vis"].astype(float)
    w, h = float(z["width"]), float(z["height"])
    vx = (xy[:, el, 0] - xy[:, sh, 0]) * w
    vy = (xy[:, el, 1] - xy[:, sh, 1]) * h          # image y runs down: positive = elbow below shoulder
    e = np.degrees(np.arctan2(np.abs(vx), vy))
    e[(vis[:, sh] < MIN_VIS) | (vis[:, el] < MIN_VIS)] = np.nan
    return e


def lowpass(x, rate, fc):
    sos = butter(2, fc / (rate / 2.0), output="sos")   # second order, forwards and backwards: fourth order, zero phase
    return sosfiltfilt(sos, x)


def signal(z, side, fc=CUTOFF):
    """-> angle at 10 Hz (low-passed at fc Hz), or None."""
    e = elevation(z, side); t = z["t"].astype(float); rate = float(z["rate"])
    ok = np.isfinite(e) & np.isfinite(t)
    if ok.sum() < 30 or rate <= 0:
        return None
    grid = np.arange(t[ok][0], t[ok][-1], 1.0 / rate)
    if len(grid) < 30:
        return None
    u = np.interp(grid, t[ok], e[ok])
    if fc:
        u = lowpass(u, rate, fc)
    g10 = np.arange(grid[0], grid[-1], 1.0 / OUT_RATE)
    return np.interp(g10, grid, u)


def measures(sig, rate=OUT_RATE):
    """Per arm: None if fewer than 20 samples or no repetition (one rule for both groups)."""
    if sig is None:
        return None
    sig = np.asarray(sig, float)
    good = sig[np.isfinite(sig)]
    if len(good) < 20:
        return None
    segs = segment_cycles(sig, rate)
    cyc = []
    for a, b in segs:
        seg = interp_nan(sig[a:b])
        if len(seg) >= 4:
            cyc.append(np.interp(np.linspace(0, 1, NORM_LEN), np.linspace(0, 1, len(seg)), seg))
    if not cyc:
        return None
    s = interp_nan(sig)
    amp = np.percentile(s, 95) - np.percentile(s, 5)
    jerk = np.diff(s, 3) * rate ** 3
    M = np.vstack(cyc)
    cons = (float(np.mean([np.sqrt(((M[i] - M[j]) ** 2).mean()) for i in range(len(M)) for j in range(i + 1, len(M))]))
            if len(M) >= 2 else np.nan)
    return dict(curve=np.median(M, 0), rom=float(np.percentile(good, 95) - np.percentile(good, 5)),
                smoothness=float(np.sqrt((jerk ** 2).mean()) / (amp + 1e-6)), rep_consistency=cons,
                duration_s=float(np.median([(b - a) / rate for a, b in segs])), n_reps=len(cyc))


def arms(sha, fc=CUTOFF):
    """-> ({side: measures} for arms with a repetition, number of arms with a signal but no repetition) or (None, 0)."""
    z = load_pose(sha)
    if z is None:
        return None, 0
    out, norep = {}, 0
    for side in ("R", "L"):
        sig = signal(z, side, fc)
        m = measures(sig)
        if m:
            out[side] = m
        elif sig is not None:
            norep += 1
    return out, norep
