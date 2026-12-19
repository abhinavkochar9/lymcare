"""Descriptive check added AFTER the scoring run (protocol amendment 5): why some recordings
have no arm with a repetition and so could not be scored.

It changes no result and fits no model. For every recording of the main comparison
(the survivors' chosen takes and the 10 healthy stand-alone recordings) and every arm it
re-reads the pose with the committed functions of rerun_common and reports, in aggregate:
  - no signal: fewer than 30 frames with shoulder and elbow visible (rerun_common.signal)
  - signal, no repetition: the paper's repetition finder returns no cycle (rerun_common.measures)
  - repetition found
and, for the arms with a signal, the length of the signal and its angle range
(95th minus 5th percentile, degrees), next to the same for the scored recordings.

Aggregate output only: out/scoreability_check.txt

    /opt/conda/bin/python rerun_scoreability_check.py
"""
import collections, os
import numpy as np
import rerun_common as rc
from rerun_common import ASSIGN_1TO5, EXERCISES, MANIFEST, OUT, read_csv

lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def number(p):
    d = "".join(ch for ch in p if ch.isdigit())
    return int(d) if d else 0


man = read_csv(MANIFEST)
files = [dict(group="survivors 6-30", exercise=r["exercise"], sha=r["sha256"], marks=r["marks"], rule=r["rule"]) for r in man if r["role"] == "survivor_take"]
files += [dict(group="survivors 1-5", exercise=r["assigned_exercise"], sha=r["sha256"], marks="", rule=r["chosen_take"]) for r in read_csv(ASSIGN_1TO5) if r["chosen_take"]]
files += [dict(group="healthy", exercise=r["exercise"], sha=r["sha256"], marks=r["marks"], rule=r["rule"]) for r in man if r["role"] == "healthy_main"]

rows = []
for f in files:
    z = rc.load_pose(f["sha"]); arms = []
    for side in ("R", "L"):
        sig = rc.signal(z, side, rc.CUTOFF) if z is not None else None
        if sig is None:
            arms.append(dict(state="no signal", length=np.nan, rng=np.nan, vis=np.nan)); continue
        m = rc.measures(sig)
        good = sig[np.isfinite(sig)]
        sh, el = rc.J[side]; vis = z["vis"].astype(float)
        arms.append(dict(state="repetition" if m else "signal, no repetition", length=len(sig) / rc.OUT_RATE,
                         rng=float(np.percentile(good, 95) - np.percentile(good, 5)) if len(good) else np.nan,
                         vis=float(((vis[:, sh] >= rc.MIN_VIS) & (vis[:, el] >= rc.MIN_VIS)).mean())))
    scored = any(a["state"] == "repetition" for a in arms)
    why = "scored" if scored else "no signal in either arm" if all(a["state"] == "no signal" for a in arms) else "signal, but no repetition found"
    rows.append(dict(f, arms=arms, scored=scored, why=why))


def med(v):
    v = [x for x in v if np.isfinite(x)]
    return f"{np.median(v):.0f}" if v else "-"


say("Scoreability of the recordings of the main comparison (descriptive; added after the scoring run, protocol amendment 5)")
say("an arm is scored when it has a signal (30 or more frames with shoulder and elbow visible) and the repetition finder returns a cycle")
for g in ("survivors 6-30", "survivors 1-5", "healthy"):
    R = [r for r in rows if r["group"] == g]
    say(f"\n{g}: recordings {len(R)}, scored {sum(r['scored'] for r in R)}, not scored {sum(not r['scored'] for r in R)}  "
        f"({dict(collections.Counter(r['why'] for r in R if not r['scored']))})")
    say("   exercise            files  not scored | no signal | signal, no repetition || signal length s (not scored / scored) | angle range deg (not scored / scored) | frames with the arm visible (not scored / scored)")
    for ex in EXERCISES:
        E = [r for r in R if r["exercise"] == ex]; U = [r for r in E if not r["scored"]]; S = [r for r in E if r["scored"]]
        ua = [a for r in U for a in r["arms"] if a["state"] != "no signal"]; sa = [a for r in S for a in r["arms"] if a["state"] == "repetition"]
        vis_u = [a["vis"] for a in ua]; vis_s = [a["vis"] for a in sa]
        say(f"   {ex:18s} {len(E):5d} {len(U):10d} | {sum(r['why'] == 'no signal in either arm' for r in U):9d} | {sum(r['why'] == 'signal, but no repetition found' for r in U):21d} || "
            f"{med([a['length'] for a in ua]):>6s} / {med([a['length'] for a in sa]):<6s}               | {med([a['rng'] for a in ua]):>6s} / {med([a['rng'] for a in sa]):<6s}              | "
            f"{(f'{np.median(vis_u):.2f}' if vis_u else '-'):>6s} / {(f'{np.median(vis_s):.2f}' if vis_s else '-'):<6s}")
S630 = [r for r in rows if r["group"] == "survivors 6-30"]
say("\nsurvivors 6-30, not scored, by the take's marks: "
    + str(dict(collections.Counter(("real-speed mark" if "real_speed_fail" in r["marks"] else "fallback take" if r["rule"] == "fallback_longest" else "no mark") for r in S630 if not r["scored"])))
    + " | all takes: " + str(dict(collections.Counter(("real-speed mark" if "real_speed_fail" in r["marks"] else "fallback take" if r["rule"] == "fallback_longest" else "no mark") for r in S630))))
U = [r for r in rows if r["group"].startswith("survivors") and not r["scored"]]
rng_u = [a["rng"] for r in U for a in r["arms"] if a["state"] != "no signal"]
say(f"not-scored survivor arms with a signal: {len(rng_u)}; angle range under 10 degrees: {sum(x < 10 for x in rng_u)}, 10 to 30: {sum(10 <= x < 30 for x in rng_u)}, 30 or more: {sum(x >= 30 for x in rng_u)}")
open(os.path.join(OUT, "scoreability_check.txt"), "w").write("\n".join(lines) + "\n")
