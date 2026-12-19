"""Participants 1 to 5: which file is which exercise (RERUN_PROTOCOL.md section 2).

By recording order, checked by the exercise classifier already in the repository
(scripts/exercise_labeler: classify_channels and its model, unchanged), confirmed
by A. Kochar before any feature of these participants is computed. No KDI feature
is computed here.

1. Each candidate file gets the classifier's label and confidence from its pose
   (rerun_extract_pose output, converted to the classifier's input: MediaPipe 0..1,
   y flipped so up is positive, joints under visibility 0.3 set missing).
2. Files are put in recording order (creation time in the file, then camera number).
3. The order-implied exercise of each file: the labelling of the ordered files that
   follows the fixed exercise order (ACT1..ACT6) pass by pass and disagrees least
   with the classifier (each disagreement costs 1, each exercise skipped within a
   pass costs 1, each new pass costs 0.5; a retake of the same exercise costs 0).
   For SURV-G the order-implied exercise is the one in the file name.
4. A file is ASSIGNED when the order-implied exercise equals the classifier's label;
   otherwise it is LEFT OUT. (Protocol amendment 4, 18 Dec: the first version also asked
   for a confidence of 0.6 or more. On healthy recordings of known exercise the label is
   right nine times in ten, but that confidence is never reached for three of the six
   exercises; see rerun_classifier_check.py.)
5. The chosen take per participant and exercise: the earliest assigned file of 20 s
   or more, else the longest assigned file. The take the first version of the rule would
   have chosen is kept in a second column (chosen_take_with_limit) for one sensitivity run.

    /opt/conda/bin/python rerun_assign_1to5.py
Writes  assignment_1to5_PROPOSED.csv  (checksums, no file names) for A. Kochar to confirm,
        and the same with file names in the research machine's data folder.
After confirmation the file is renamed assignment_1to5.csv, the confirmation line
is filled, and it is committed before rerun_score.py runs.
"""
import collections, os, re, sys
import numpy as np
from rerun_common import DATA, EXERCISES, HERE, LF, PRIVATE_MANIFEST, MIN_VIS, load_pose, read_csv, write_csv

sys.path.insert(0, os.path.join(LF, "revision/scripts/exercise_labeler"))
from infer_video import classify_channels  # noqa: E402  (unchanged)

JOINTS = ["Left_Shoulder", "Right_Shoulder", "Left_Elbow", "Right_Elbow", "Left_Wrist", "Right_Wrist"]


def channels(z):
    xy, vis = z["xy"].astype(float), z["vis"].astype(float)
    ch = {}
    for k, j in enumerate(JOINTS):
        x, y = xy[:, k, 0].copy(), 1.0 - xy[:, k, 1]
        bad = vis[:, k] < MIN_VIS
        x[bad] = np.nan; y[bad] = np.nan
        ch[j] = (x, y)
    return ch


def order_labels(labels):
    """Dynamic programme over the ordered files: states = exercise index 0..5."""
    n, K = len(labels), 6
    INF = 1e9
    cost = np.full((n, K), INF); back = np.zeros((n, K), int)
    for k in range(K):
        cost[0, k] = (labels[0] != k) + k            # starting late in the order skips exercises
    for i in range(1, n):
        for k in range(K):
            best, arg = INF, 0
            for j in range(K):
                if k >= j:
                    step = max(0, k - j - 1)              # same exercise (retake) or forward, skips cost
                else:
                    step = 0.5 + k                        # back to an earlier exercise: a new pass, starting at k
                c = cost[i - 1, j] + step
                if c < best:
                    best, arg = c, j
            cost[i, k] = best + (labels[i] != k); back[i, k] = arg
    k = int(np.argmin(cost[-1])); out = [k]
    for i in range(n - 1, 0, -1):
        k = back[i, k]; out.append(k)
    return out[::-1]


rows = [r for r in read_csv(PRIVATE_MANIFEST) if r["role"] == "candidate_1to5"]
by = collections.defaultdict(list)
for r in rows:
    z = load_pose(r["sha256"])
    lab, conf = ("", 0.0)
    if z is not None and np.isfinite(z["xy"][:, 0, 0]).sum() >= 10:
        lab, conf, _ = classify_channels(channels(z))
    num = re.findall(r"\d+", os.path.basename(r["path"]))
    r.update(classifier_label=lab, classifier_conf=round(float(conf), 3),
             _key=(r.get("created", ""), int(num[-1]) if num else 0, os.path.basename(r["path"])))
    by[r["participant"]].append(r)

out = []
for pid, v in sorted(by.items()):
    v.sort(key=lambda r: r["_key"])
    if any(r["pass_in_name"] or r["exercise"] for r in v):            # SURV-G: exercise in the name
        implied = [r["exercise"] for r in v]
    else:
        idx = order_labels([EXERCISES.index(r["classifier_label"]) if r["classifier_label"] in EXERCISES else -1 for r in v])
        implied = [EXERCISES[k] for k in idx]
    for i, (r, e) in enumerate(zip(v, implied), 1):
        ok = bool(e) and e == r["classifier_label"]                      # amendment 4: no confidence limit
        why = "assigned" if ok else "no exercise in the name" if not e else "classifier disagrees with order"
        out.append(dict(participant=pid, order=i, sha256=r["sha256"], length_s=r["length_s"], pass_in_name=r["pass_in_name"],
                        order_label=e, classifier_label=r["classifier_label"], classifier_conf=r["classifier_conf"],
                        assigned_exercise=e if ok else "", status=why, chosen_take="",
                        meets_first_rule="yes" if ok and r["classifier_conf"] >= 0.6 else "", chosen_take_with_limit="", path=r["path"]))
    for ex in EXERCISES:
        cand = [o for o in out if o["participant"] == pid and o["assigned_exercise"] == ex]
        if not cand:
            continue
        long_enough = [o for o in cand if float(o["length_s"]) >= 20]
        pick, rule = (long_enough[0], "first_20s") if long_enough else (max(cand, key=lambda o: float(o["length_s"])), "fallback_longest")
        pick["chosen_take"] = rule
        cand = [o for o in cand if o["meets_first_rule"]]             # the first version of the rule, for the sensitivity run
        if cand:
            long_enough = [o for o in cand if float(o["length_s"]) >= 20]
            pick, rule = (long_enough[0], "first_20s") if long_enough else (max(cand, key=lambda o: float(o["length_s"])), "fallback_longest")
            pick["chosen_take_with_limit"] = rule

cols = ["participant", "order", "sha256", "length_s", "pass_in_name", "order_label", "classifier_label", "classifier_conf",
        "assigned_exercise", "status", "chosen_take", "meets_first_rule", "chosen_take_with_limit"]
write_csv(os.path.join(DATA, "assignment_1to5_with_names.csv"), out, cols + ["path"])
write_csv(os.path.join(HERE, "assignment_1to5_PROPOSED.csv"), out, cols)
print("files:", len(out), "| assigned:", sum(1 for o in out if o["assigned_exercise"]), "| left out:", sum(1 for o in out if not o["assigned_exercise"]))
print("status:", dict(collections.Counter(o["status"] for o in out)))
for pid in sorted(by):
    got = {o["assigned_exercise"]: o["chosen_take"] for o in out if o["participant"] == pid and o["chosen_take"]}
    lim = sum(1 for o in out if o["participant"] == pid and o["chosen_take_with_limit"])
    print(f"  {pid}: exercises with a chosen take {len(got)} of 6; missing: {[e for e in EXERCISES if e not in got]}; under the first version of the rule: {lim} of 6")
