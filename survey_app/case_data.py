"""
Prepare the synchronized multi-modal payload for one evaluation case.

Streams available per (patient, exercise):
  * patient exercise video                 (mp4, ~25-30 fps)
  * expert demonstration video             (data/ground_truth/*.mp4)
  * patient 2D pose                        (Patient_Temporal/<pt>/<ex>/<joint>.csv)
  * expert 2D pose                         (Expert_Temporal/<pt>/<ex>/<joint>.csv)
  * surface EMG, 6 channels                (EMG_Dataset_TOLF-B/<pt>/<ex>.csv)
  * post-trial pain map                    (assets/Pain_mapping/pain_reports)

TIME ALIGNMENT — important, and weaker than it first appeared.
There is no shared clock across these files. The EMG index is a bare sample
counter (1..N) with no absolute timestamps, the pose CSVs have no timestamps at
all, and the video carries its own fps.

An earlier version of this module assumed the streams covered the same span,
citing ~1690 Hz implied by EMG sample count over video duration for one case.
Task 7 checked that across 20 trials and it does not hold: the implied rate
ranges 1311-4618 Hz (median 1741). Since a sampling rate cannot plausibly vary
threefold within one study, the likelier explanation is that VIDEO AND EMG DO
NOT COVER THE SAME WINDOW - some videos appear trimmed to the movement while the
EMG runs across a longer block. For one recording the video is 15.5 s
against roughly 41 s of EMG at the median rate.

Every stream is still mapped to FRACTIONAL TRIAL TIME (0..1) with the video
driving the playhead, because that is the only alignment the data supports. But
where the spans genuinely differ this MISALIGNS the streams rather than merely
blurring them. The display is for gestalt comparison of a whole trial. No
per-phase, per-repetition, or per-frame EMG-to-movement claim can be drawn from
it, and the viewer says so on screen.

EMG is shown as a moving-RMS envelope (raw 1.7 kHz signal is neither plottable
nor readable), and as RELATIVE activation only - MVIC was not collected.
"""
import os
import base64
import numpy as np
import pandas as pd

ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
PT_DIR = os.path.join(ROOT, "data/Patient_Temporal")
EX_DIR = os.path.join(ROOT, "data/Expert_Temporal")
EMG_DIR = os.path.join(ROOT, "data/EMG_Dataset_TOLF-B")
GT_DIR = os.path.join(ROOT, "data/ground_truth")

JOINTS = ["Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow",
          "Left_Wrist", "Right_Wrist"]
EMG_CH = ["DELTOID_Affected", "DELTOID_NonAffected", "BICEPS_Affected",
          "BICEPS_NonAffected", "FOREARM_Affected", "FOREARM_NonAffected"]
N_POINTS = 400          # resampled points per curve for the browser

EXPERT_VIDEO = {
    "ClaspAndSpread": "ClaspandSpread_keypoints.mp4",
    "DeepBreathing": "DeepBreathing_keypoints_processed.mp4",
    "HorizontalPumping": "HorizontalPumping_keypoints_processed (1).mp4",
    "OverheadPumping": "OverheadPumping_keypoints_processed.mp4",
    "PushdownPumping": "PushdownPumping_keypoints_processed.mp4",
    "ShoulderRoll": "ShoulderRolls_keypoints_processed.mp4",
}


# --------------------------------------------------------------------------- #
def _clean(a):
    a = np.asarray(a, float)
    g = np.isfinite(a)
    if g.sum() < 2:
        return np.zeros(len(a))
    i = np.arange(len(a))
    return np.interp(i, i[g], a[g])


def _rs(a, n=N_POINTS):
    a = np.asarray(a, float)
    if len(a) < 2:
        return np.zeros(n)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)


def _load_pose(base, patient, exercise):
    d = os.path.join(base, patient, exercise)
    if not os.path.isdir(d):
        return None
    out = {}
    for j in JOINTS:
        f = os.path.join(d, f"{j}.csv")
        if not os.path.exists(f):
            return None
        df = pd.read_csv(f)
        out[j] = (_clean(df.iloc[:, 0].values), -_clean(df.iloc[:, 1].values))  # y-up
    return out


def _shoulder_elev(ch, side):
    sh, el = ch[f"{side}_Shoulder"], ch[f"{side}_Elbow"]
    return np.degrees(np.arctan2(np.abs(el[0] - sh[0]), -(el[1] - sh[1])))


def _elbow_flex(ch, side):
    sh, el, wr = ch[f"{side}_Shoulder"], ch[f"{side}_Elbow"], ch[f"{side}_Wrist"]
    v1 = np.stack([el[0] - sh[0], el[1] - sh[1]], 1)
    v2 = np.stack([wr[0] - el[0], wr[1] - el[1]], 1)
    num = (v1 * v2).sum(1)
    den = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9
    return np.degrees(np.arccos(np.clip(num / den, -1, 1)))


def _angles(ch):
    if ch is None:
        return None
    return {
        "R_shoulder": _rs(_shoulder_elev(ch, "Right")).round(1).tolist(),
        "L_shoulder": _rs(_shoulder_elev(ch, "Left")).round(1).tolist(),
        "R_elbow": _rs(_elbow_flex(ch, "Right")).round(1).tolist(),
        "L_elbow": _rs(_elbow_flex(ch, "Left")).round(1).tolist(),
    }


def _wrist_path(ch):
    """Normalized wrist trajectory (shoulder-centred, shoulder-width scaled)."""
    if ch is None:
        return None
    ls, rs = ch["Left_Shoulder"], ch["Right_Shoulder"]
    cx = (ls[0].mean() + rs[0].mean()) / 2
    cy = (ls[1].mean() + rs[1].mean()) / 2
    w = np.mean(np.hypot(ls[0] - rs[0], ls[1] - rs[1])) or 1.0
    out = {}
    for side in ("Right", "Left"):
        x, y = ch[f"{side}_Wrist"]
        out[side[0]] = {"x": _rs((x - cx) / w).round(3).tolist(),
                        "y": _rs((y - cy) / w).round(3).tolist()}
    return out


def _emg(patient, exercise):
    f = os.path.join(EMG_DIR, patient, f"{exercise}.csv")
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    out = {}
    for c in EMG_CH:
        if c not in df.columns:
            continue
        v = _clean(df[c].values)
        w = max(64, len(v) // 400)                       # ~40 ms window
        env = np.sqrt(np.convolve(v ** 2, np.ones(w) / w, mode="same"))
        out[c] = _rs(env)
    if not out:
        return None
    peak = max(float(np.max(a)) for a in out.values()) or 1.0   # session-peak norm
    return {c: (a / peak * 100).round(1).tolist() for c, a in out.items()}


def _b64_video(path, cap_mb=12):
    if not path or not os.path.exists(path):
        return None
    if os.path.getsize(path) > cap_mb * 1024 * 1024:
        return None
    ext = "mp4" if path.lower().endswith(".mp4") else "quicktime"
    with open(path, "rb") as fh:
        return f"data:video/{ext};base64," + base64.b64encode(fh.read()).decode()


def _b64_img(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


# --------------------------------------------------------------------------- #
def build_payload(case):
    """case dict (from cases.json) -> payload for the synchronized viewer."""
    patient = case["patient_INTERNAL"]
    ex = case["exercise_key"]

    p_ch = _load_pose(PT_DIR, patient, ex)
    e_ch = _load_pose(EX_DIR, patient, ex)
    expert_vid = os.path.join(GT_DIR, EXPERT_VIDEO.get(ex, ""))

    return {
        "exercise": case["exercise"],
        "case_id": case["case_id"],
        "patient_video": _b64_video(case.get("video")),
        "expert_video": _b64_video(expert_vid),
        "painmap": _b64_img(case.get("painmap")),
        "angles_patient": _angles(p_ch),
        "angles_expert": _angles(e_ch),
        "wrist_patient": _wrist_path(p_ch),
        "wrist_expert": _wrist_path(e_ch),
        "emg": _emg(patient, ex),
        "n_points": N_POINTS,
    }
