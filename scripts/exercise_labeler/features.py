"""
Pose-only feature extraction for exercise classification.

CRITICAL DESIGN CONSTRAINT: the healthy participant data is RAW VIDEO, so the
classifier must use ONLY pose-derived features (joint positions/angles that
MediaPipe can produce). We deliberately IGNORE the EMG columns present in the
labeled patient CSVs, because video has no EMG - a model that leaned on EMG
would not transfer to the healthy videos.

The same `trial_features()` runs on:
  * labeled patient CSVs (training)  -> channels from Patient_Temporal joint CSVs
  * healthy MediaPipe output (inference) -> channels from pose landmarks
so the feature space is identical on both sides.

A "trial" is represented as a dict:
    {"Left_Shoulder": (x[T], y[T]), "Right_Shoulder": (...), ...}
for the 6 upper-limb joints. Coordinates may be in any pixel/normalized space;
normalize_channels() makes them translation- and scale-invariant (center on the
shoulder midpoint, scale by mean shoulder width) so patient CSVs and MediaPipe
video land in the same space.
"""
import numpy as np

JOINTS = ["Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow",
          "Left_Wrist", "Right_Wrist"]
RESAMPLE_LEN = 128


# --------------------------------------------------------------------------- #
# cleaning / normalization
# --------------------------------------------------------------------------- #
def _clean(a):
    """1D array: linear-interpolate NaNs, edge-fill, return float array."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    if n == 0:
        return a
    idx = np.arange(n)
    good = np.isfinite(a)
    if good.sum() == 0:
        return np.zeros(n)
    if good.sum() < n:
        a = np.interp(idx, idx[good], a[good])
    return a


def _resample(a, L=RESAMPLE_LEN):
    a = np.asarray(a, dtype=float)
    if len(a) == L:
        return a
    xp = np.linspace(0, 1, len(a))
    x = np.linspace(0, 1, L)
    return np.interp(x, xp, a)


def normalize_channels(ch):
    """Translation+scale invariant: center on mean shoulder midpoint, scale by
    mean L-R shoulder distance. Returns cleaned+normalized channel dict."""
    c = {j: (_clean(ch[j][0]), _clean(ch[j][1])) for j in ch}
    ls, rs = c["Left_Shoulder"], c["Right_Shoulder"]
    cx = (ls[0].mean() + rs[0].mean()) / 2.0
    cy = (ls[1].mean() + rs[1].mean()) / 2.0
    width = np.mean(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
    scale = width if width > 1e-6 else 1.0
    return {j: ((c[j][0] - cx) / scale, (c[j][1] - cy) / scale) for j in c}


# --------------------------------------------------------------------------- #
# per-channel descriptors
# --------------------------------------------------------------------------- #
def _dom_freq(a):
    """Dominant frequency (cycles over the whole trial) of a detrended signal."""
    a = a - a.mean()
    if a.std() < 1e-9:
        return 0.0
    f = np.abs(np.fft.rfft(a * np.hanning(len(a))))
    f[0] = 0.0
    return float(np.argmax(f))


def _angle(a, b, c):
    """Angle (deg) at joint b formed by a-b-c, per frame. a,b,c are (x,y) tuples."""
    v1 = np.stack([a[0] - b[0], a[1] - b[1]], 1)
    v2 = np.stack([c[0] - b[0], c[1] - b[1]], 1)
    num = (v1 * v2).sum(1)
    den = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9
    return np.degrees(np.arccos(np.clip(num / den, -1, 1)))


def _elevation(sh, el):
    """Upper-arm elevation vs vertical (deg): angle of shoulder->elbow vs +y axis."""
    vx, vy = el[0] - sh[0], el[1] - sh[1]
    return np.degrees(np.arctan2(np.abs(vx), np.abs(vy) + 1e-9))


# --------------------------------------------------------------------------- #
# main feature vector
# --------------------------------------------------------------------------- #
def trial_features(ch):
    """channels dict -> (feature_vector, feature_names)."""
    c = normalize_channels(ch)
    feats, names = [], []

    def add(v, n):
        feats.append(float(v)); names.append(n)

    # per-joint kinematics
    for j in JOINTS:
        x, y = c[j]
        add(np.ptp(x), f"{j}_ROMx")                       # horizontal excursion
        add(np.ptp(y), f"{j}_ROMy")                       # vertical excursion
        add(x.std(), f"{j}_stdx")
        add(y.std(), f"{j}_stdy")
        # motion anisotropy: vertical vs horizontal energy
        ex, ey = np.var(np.diff(x)), np.var(np.diff(y))
        add(ey / (ex + ey + 1e-9), f"{j}_vert_frac")
        # path length (total motion)
        add(np.sum(np.hypot(np.diff(x), np.diff(y))), f"{j}_pathlen")
        add(_dom_freq(y), f"{j}_domfreq_y")               # rep rate proxy

    # elbow flexion ROM (both arms)
    for side in ("Left", "Right"):
        ang = _angle(c[f"{side}_Shoulder"], c[f"{side}_Elbow"], c[f"{side}_Wrist"])
        add(np.ptp(ang), f"{side}_elbow_ROM")
        add(ang.mean(), f"{side}_elbow_mean")
        elev = _elevation(c[f"{side}_Shoulder"], c[f"{side}_Elbow"])
        add(np.ptp(elev), f"{side}_arm_elev_ROM")
        add(elev.mean(), f"{side}_arm_elev_mean")

    # bilateral symmetry: L vs R wrist trajectory correlation (resampled)
    lw, rw = c["Left_Wrist"], c["Right_Wrist"]
    for comp, nm in ((0, "x"), (1, "y")):
        a, b = _resample(lw[comp]), _resample(rw[comp])
        cc = np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else 0.0
        add(0.0 if not np.isfinite(cc) else cc, f"wrist_LR_corr_{nm}")

    # wrist-vs-shoulder vertical coupling (overhead vs pushdown character)
    for side in ("Left", "Right"):
        wy = _resample(c[f"{side}_Wrist"][1])
        sy = _resample(c[f"{side}_Shoulder"][1])
        add(np.mean(wy - sy), f"{side}_wrist_above_shoulder")

    return np.array(feats, dtype=float), names
