"""Does the exercise classifier recognise recordings whose exercise is known? Healthy recordings only.

Written on 18 Dec after rerun_assign_1to5.py assigned 28 of the 98 candidate files of
participants 1 to 5. It feeds the classifier exactly as rerun_assign_1to5.py does
(same conversion of the pose, same unchanged classifier) and counts, for the healthy
recordings (the exercise is in the file name), how often the label is right and how
often the confidence reaches the 0.6 the protocol asks for. No outcome feature is
computed and no survivor file is read.

    /opt/conda/bin/python rerun_classifier_check.py   -> out/classifier_check_healthy.txt
"""
import collections, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from rerun_common import EXERCISES, LF, MIN_VIS, OUT, PRIVATE_MANIFEST, load_pose, read_csv

sys.path.insert(0, os.path.join(LF, "revision/scripts/exercise_labeler"))
from infer_video import classify_channels  # noqa: E402  (unchanged)

JOINTS = ["Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist"]
LIMIT = 0.6
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def channels(z):                                         # as in rerun_assign_1to5.py
    xy, vis = z["xy"].astype(float), z["vis"].astype(float)
    ch = {}
    for k, j in enumerate(JOINTS):
        x, y = xy[:, k, 0].copy(), 1.0 - xy[:, k, 1]
        bad = vis[:, k] < MIN_VIS
        x[bad] = np.nan; y[bad] = np.nan
        ch[j] = (x, y)
    return ch


man = read_csv(PRIVATE_MANIFEST)
say("Exercise classifier on healthy recordings of known exercise (fed as rerun_assign_1to5.py feeds it)")
say(f"'would be assigned' = label right and confidence >= {LIMIT}, the protocol's rule for participants 1 to 5")
NAMES = {"healthy_main": "healthy stand-alone recordings, as recorded (the phone format of participants 1 to 5)",
         "healthy_small": "the same recordings as 480x640, 25 frames/s copies",
         "healthy_capture25": "healthy videos recorded during the motion capture (25 participants)"}
for role in ("healthy_main", "healthy_small", "healthy_capture25"):
    rows = [r for r in man if r["role"] == role]
    per = collections.defaultdict(lambda: [0, 0, 0, 0]); confs = []; wrong = collections.Counter()
    for r in rows:
        z = load_pose(r["sha256"])
        lab, conf = "", 0.0
        if z is not None and np.isfinite(z["xy"][:, 0, 0]).sum() >= 10:
            lab, conf, _ = classify_channels(channels(z))
        e = r["exercise"]; p = per[e]
        p[0] += 1; p[1] += lab == e; p[2] += conf >= LIMIT; p[3] += (lab == e and conf >= LIMIT)
        confs.append(float(conf))
        if lab != e:
            wrong[(e, str(lab))] += 1
    tot = np.sum(list(per.values()), 0)
    say(f"\n{NAMES[role]}: {tot[0]} files")
    say(f"   label right {tot[1]} ({100 * tot[1] / tot[0]:.0f}%); confidence >= {LIMIT}: {tot[2]} ({100 * tot[2] / tot[0]:.0f}%); "
        f"would be assigned {tot[3]} ({100 * tot[3] / tot[0]:.0f}%); median confidence {np.median(confs):.2f}")
    for e in EXERCISES:
        p = per[e]
        w = ", ".join(f"{l} {n}" for (ee, l), n in sorted(wrong.items()) if ee == e)
        say(f"   {e:18s} files {p[0]:3d}  label right {p[1]:3d}  confidence >= {LIMIT} {p[2]:3d}  would be assigned {p[3]:3d}"
            + (f"   mistaken for: {w}" if w else ""))
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "classifier_check_healthy.txt"), "w").write("\n".join(lines) + "\n")
