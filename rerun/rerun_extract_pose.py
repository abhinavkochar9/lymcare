"""Pose from every file in the manifest (RERUN_PROTOCOL.md sections 3 and 13).

Kept from the paper: MediaPipe Pose Landmarker, the same model file and options
(scripts/exercise_labeler/infer_video._make_landmarker: video mode, one person,
confidence 0.5). Changed: every frame is used, and each frame carries its own
presentation time read from the file; the frame size is stored so the angle can
be computed in pixel units. Output: one .npz per file, named by its SHA-256:
  t (s), xy (frames x 6 joints x 2, MediaPipe 0..1, y down), vis (frames x 6),
  extra (nose and hips, for the stretch check only), width, height, rate, n_read, n_times.
No frame is shown or saved. The log holds no file or participant name.

    /opt/conda/bin/python rerun_extract_pose.py [workers] [roles, comma-separated; default all]
Healthy roles were extracted first, before the commit, to test the code on healthy
data only; no survivor pose is extracted before the protocol, code and manifest are committed.
"""
import json, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
from rerun_common import HOME, LF, POSE, PRIVATE_MANIFEST, read_csv

sys.path.insert(0, os.path.join(LF, "revision/scripts/exercise_labeler"))
FFPROBE = os.path.join(HOME, "miniconda3/envs/smolvla/bin/ffprobe")
JOINTS = ["Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist"]
LM = {"Left_Shoulder": 11, "Right_Shoulder": 12, "Left_Elbow": 13, "Right_Elbow": 14, "Left_Wrist": 15, "Right_Wrist": 16}
EXTRA = {"Nose": 0, "Left_Hip": 23, "Right_Hip": 24}


def frame_times(path):
    j = json.loads(subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-print_format", "json",
                                   "-show_entries", "packet=pts_time", "-show_streams", path],
                                  capture_output=True, text=True, timeout=600).stdout)
    t = sorted(float(p["pts_time"]) for p in j.get("packets", []) if "pts_time" in p)
    s = j["streams"][0]; num, den = s.get("avg_frame_rate", "0/1").split("/")
    return np.array(t) - (t[0] if t else 0.0), (float(num) / float(den) if float(den) else 0.0)


def one(job):
    sha, path = job
    out = os.path.join(POSE, sha + ".npz")
    if os.path.exists(out):
        return "kept"
    import cv2, mediapipe as mp
    import infer_video
    try:
        t, rate = frame_times(path)
        cap = cv2.VideoCapture(path)            # OpenCV applies the file's rotation, as the paper's extraction did
        lm = infer_video._make_landmarker()
        xy, vis, extra = [], [], []
        last_ms = -1; h = w = 0; i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            ms = int(round(1000 * (t[i] if i < len(t) else (i / rate if rate else i / 30.0))))
            ms = max(ms, last_ms + 1); last_ms = ms
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ms)
            if res.pose_landmarks:
                p = res.pose_landmarks[0]
                xy.append([(p[LM[j]].x, p[LM[j]].y) for j in JOINTS])
                vis.append([getattr(p[LM[j]], "visibility", 1.0) or 0.0 for j in JOINTS])
                extra.append([(p[k].x, p[k].y, getattr(p[k], "visibility", 1.0) or 0.0) for k in EXTRA.values()])
            else:
                xy.append([(np.nan, np.nan)] * 6); vis.append([0.0] * 6); extra.append([(np.nan, np.nan, 0.0)] * 3)
            i += 1
        cap.release(); lm.close()
        tt = t[:i] if len(t) >= i else np.concatenate([t, np.full(i - len(t), np.nan)])
        tmp = out + ".tmp.npz"
        np.savez_compressed(tmp, t=tt, xy=np.array(xy, float), vis=np.array(vis, float), extra=np.array(extra, float),
                            width=w, height=h, rate=rate, n_read=i, n_times=len(t),
                            joints=np.array(JOINTS), extra_names=np.array(list(EXTRA)))
        os.replace(tmp, out)
        return f"ok {i} frames {w}x{h} times {len(t)}"
    except Exception as e:
        return f"FAILED {type(e).__name__}"


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    os.makedirs(POSE, exist_ok=True)
    roles = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    jobs = {}
    for r in read_csv(PRIVATE_MANIFEST):
        if roles is None or r["role"] in roles:
            jobs.setdefault(r["sha256"], r["path"])
    jobs = sorted(jobs.items(), key=lambda kv: -os.path.getsize(kv[1]))      # largest first
    print(f"files to extract: {len(jobs)}", flush=True)
    with Pool(workers, maxtasksperchild=4) as pool:
        for k, msg in enumerate(pool.imap_unordered(one, jobs), 1):
            print(f"{k}/{len(jobs)} {msg}", flush=True)
