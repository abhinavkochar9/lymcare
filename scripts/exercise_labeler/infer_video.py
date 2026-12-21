"""
Video -> exercise label, using MediaPipe Pose + the trained pose-only classifier.

This is the exact path the healthy raw videos will take:
  video frames -> MediaPipe Pose landmarks -> 6 upper-limb joints (X,Y) ->
  trial_features() -> exercise_classifier.joblib -> (label, confidence).

Also exposes extract_channels() (per-frame joint stream) which the segmenter
uses for consolidated multi-exercise videos.

Usage:
  from infer_video import classify_video
  label, conf, proba = classify_video("/path/clip.mov")
"""
import os
import sys
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import trial_features, JOINTS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
MODEL_PATH = os.path.join(ROOT, "revision/results/exercise_labeler/exercise_classifier.joblib")
POSE_TASK = os.path.join(HERE, "assets/pose_landmarker.task")

# MediaPipe Pose landmark indices for our 6 joints
LM = {"Left_Shoulder": 11, "Right_Shoulder": 12, "Left_Elbow": 13,
      "Right_Elbow": 14, "Left_Wrist": 15, "Right_Wrist": 16}


def _make_landmarker():
    base = mp_python.BaseOptions(model_asset_path=POSE_TASK)
    opts = vision.PoseLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.VIDEO,
        num_poses=1, min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
    return vision.PoseLandmarker.create_from_options(opts)

_bundle = None


def _load_model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def extract_channels(video_path, stride=1, min_vis=0.3):
    """Run MediaPipe Pose over the video -> {joint: (x[T], y[T])}.

    Coordinates are MediaPipe-normalized (0..1, image space). Y is flipped so up
    is positive, matching the convention used for the training joint CSVs.
    Low-visibility landmarks are set NaN and later interpolated in features.py.
    Returns (channels, n_frames_used, fps)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    series = {j: [] for j in JOINTS}
    landmarker = _make_landmarker()
    fi, used = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % stride != 0:
                fi += 1
                continue
            ts = int((fi / fps) * 1000)
            fi += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, ts)
            if not res.pose_landmarks:
                for j in JOINTS:
                    series[j].append((np.nan, np.nan))
                continue
            used += 1
            lms = res.pose_landmarks[0]
            for j in JOINTS:
                p = lms[LM[j]]
                vis = getattr(p, "visibility", 1.0)
                if vis is not None and vis < min_vis:
                    series[j].append((np.nan, np.nan))
                else:
                    series[j].append((p.x, 1.0 - p.y))   # flip Y: up positive
    finally:
        cap.release(); landmarker.close()

    channels = {j: (np.array([p[0] for p in series[j]]),
                    np.array([p[1] for p in series[j]])) for j in JOINTS}
    return channels, used, fps


def classify_channels(channels):
    b = _load_model()
    fv, _ = trial_features(channels)
    fv = np.nan_to_num(fv).reshape(1, -1)
    proba = b["model"].predict_proba(fv)[0]
    classes = b["model"].classes_
    k = int(np.argmax(proba))
    return classes[k], float(proba[k]), dict(zip(classes, proba.round(3)))


def classify_video(video_path, stride=1):
    channels, used, fps = extract_channels(video_path, stride=stride)
    if used < 10:
        return None, 0.0, {}
    return classify_channels(channels)


if __name__ == "__main__":
    # sanity test on the labeled expert reference videos
    REF = os.path.join(ROOT, "..", "reference_videos")
    truth = {"OverheadPumping": "OverheadPumping", "HorizontalPumping": "HorizontalPumping",
             "PushdownPumping": "PushdownPumping", "DeepBreathing": "DeepBreathing",
             "ClaspandSpread": "ClaspAndSpread", "ShoulderRoll": "ShoulderRoll"}
    if not os.path.exists(MODEL_PATH):
        print("model not found - run train_classifier.py first"); sys.exit(1)
    print(f"{'file':<22}{'predicted':<20}{'conf':<7}{'true':<18}ok")
    n_ok = 0
    for stem, true_lab in truth.items():
        for ext in (".mov", ".mp4"):
            vp = os.path.join(REF, stem + ext)
            if os.path.exists(vp):
                lab, conf, _ = classify_video(vp, stride=2)
                ok = (lab == true_lab)
                n_ok += ok
                print(f"{stem:<22}{str(lab):<20}{conf:<7.2f}{true_lab:<18}{'YES' if ok else 'NO'}")
                break
    print(f"\nvideo-pipeline sanity: {n_ok}/{len(truth)} correct")
