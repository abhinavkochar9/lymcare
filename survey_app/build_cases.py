"""
Build cases.json for the evaluation app.

Source of truth: revision/results/task3_healthy_reference/selected_cases.csv,
produced by deviation_scoring.py and fetch_case_videos.py. It lists 20
candidate cases (10 patients x {best, worst}). Eight of the ten pairs are
served to the evaluators: 16 cases from eight survivors, as the paper
reports. The two pairs left out for exercise balance (see N_KEEP and
BALANCE_DROP below) stay in cases.json, marked as excluded, so that the
selection can be audited.

Blinding rules enforced here:
  * the LYMCARE best/worst label is stored ONLY under a key the UI never renders
  * the A/B arm within each patient pair is assigned by a deterministic hash of
    the patient id, so "best" is NOT systematically Exercise A - otherwise a
    clinician could infer the answer from position alone
  * patient identifiers are kept out of every field the UI displays

Stage 1 shows: exercise video + post-trial pain map + standardized instruction.
Stage 2 adds: GVHMR renders where available, plus the healthy-reference /
angular / trajectory / EMG panels as those pipelines land.

Run: /opt/conda/bin/python revision/survey_app/build_cases.py
"""
import os
import json
import glob
import hashlib
import pandas as pd

ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
SEL = os.path.join(ROOT, "revision/results/task3_healthy_reference/selected_cases.csv")
# The DE-IDENTIFIED set: faces pixelated, audio stripped (Dr. Lee, 2026-08-12;
# see revision/scripts/blur_faces.py). The app must never serve an original.
PVID = os.path.expanduser("~/research/datasets/lymphfit_patient_videos_blurred")
BATCH = os.path.expanduser("~/research/experiments/lymphfit_gvhmr_revision/batch")

# Dr. Lee, 2026-08-12 13:01: reduce 10 cases to 8.
# Dr. Lee, 2026-08-13: balance the rated exercises across the 8 - her target is
# 2/2/1/1/1/1 over the six exercises (Horizontal, Overhead, ShoulderRoll,
# ClaspAndSpread, Pushdown, DeepBreathing), with contrasting performers for the
# repeated two. That exact target is NOT achievable from this pool, for the
# "specific scientific reason" her memo allows:
#   * Pushdown exists for exactly one patient (SURV-G), whose videos are not
#     usable (fetch found none) - so no Pushdown case can be served at all;
#   * ClaspAndSpread is never the FIRST-recorded arm of any usable pair, and the
#     rated exercise must be the first-recorded one (the improvement question
#     presumes Exercise 2 came after Exercise 1). Clasp still appears in three
#     patients' side-by-side comparisons, so evaluators do see it.
# Achievable optimum, applied here: rated exercises Horizontal 2 / Overhead 2 /
# ShoulderRoll 1 / DeepBreathing 3, reached by dropping the two SMALLEST-spread
# Overhead-rated pairs (her explicit complaint was Overhead appearing 3x). The
# two kept Overhead cases are contrasting performers (one rated arm is that
# patient's LYMCARE-best, the other patient's is their LYMCARE-worst), exactly
# as she asked for the repeated exercises. All 10 pairs stay in cases.json for
# auditability; the app serves only pairs not listed in excluded_pairs.
N_KEEP = 8
BALANCE_DROP = {"OverheadPumping": 2}   # rated-exercise -> how many pairs to cut

# Dr. Lee, 2026-08-14 ("the actions have not selected properly"): cover as many
# of the six exercises as the data allows. The rated exercise defaults to the
# FIRST-recorded arm; these two patients are flipped to their SECOND-recorded
# arm, which brings Clasp & Spread into the rated set and rebalances Deep
# Breathing, giving rated coverage Horizontal 2 / Overhead 2 / Deep 2 /
# Clasp 1 / ShoulderRoll 1 across the 8 served (5 of 6 exercises - Pushdown
# remains impossible: its only patient, SURV-G, has no usable video). These
# two flips are chosen because they cancel on the hidden label,
# so the rated-arm label balance stays exactly 4/8.
RATED_OVERRIDE = {"SURV-F": "ClaspAndSpread", "SURV-C": "HorizontalPumping"}
PAINDIR = os.path.join(ROOT, "assets/Pain_mapping/pain_reports")
DESCDIR = os.path.join(ROOT, "assets/Exercise_Descriptions")
OUT = os.path.join(ROOT, "revision/survey_app/cases.json")

DESC_FILE = {"ClaspAndSpread": "Clasp_and_Spread.txt", "DeepBreathing": "Deep_Breathing.txt",
             "HorizontalPumping": "Horizontal_Pumping.txt", "OverheadPumping": "Overhead_Pumping.txt",
             "PushdownPumping": "Push_Down_Pumping.txt", "ShoulderRoll": "Shoulder_Roll.txt"}
PRETTY = {"ClaspAndSpread": "Clasp and Spread", "DeepBreathing": "Deep Breathing",
          "HorizontalPumping": "Horizontal Pumping", "OverheadPumping": "Overhead Pumping",
          "PushdownPumping": "Pushdown Pumping", "ShoulderRoll": "Shoulder Roll"}


def desc(ex):
    p = os.path.join(DESCDIR, DESC_FILE[ex])
    return open(p).read().strip() if os.path.exists(p) else PRETTY[ex]


def painmap(patient):
    p = os.path.join(PAINDIR, f"{patient.replace('TOLFB', 'TOLF-B')}_painmap.png")
    return p if os.path.exists(p) else None


def gvhmr(patient, exercise):
    """GVHMR renders exist only for the 5-patient subset."""
    d = os.path.join(BATCH, f"{patient}__{exercise}")

    def g(name):
        hits = glob.glob(os.path.join(d, "**", name), recursive=True)
        return hits[0] if hits else None
    return {"gvhmr_incam": g("1_incam.mp4"), "gvhmr_global": g("2_global.mp4")}


def best_is_A(patient):
    """Deterministic but non-obvious A/B assignment, stable across rebuilds."""
    return int(hashlib.md5(patient.encode()).hexdigest(), 16) % 2 == 0


def main():
    sel = pd.read_csv(SEL)
    cases, cid = [], 0
    for pi, (patient, grp) in enumerate(sel.groupby("patient", sort=True), start=1):
        pair_id = f"P{pi:02d}"
        flip = best_is_A(patient)
        for _, r in grp.iterrows():
            vpath = os.path.join(PVID, patient, r.exercise, str(r.video))
            if not os.path.exists(vpath):
                cand = glob.glob(os.path.join(PVID, patient, r.exercise, "*"))
                vpath = cand[0] if cand else None
            arm = ("A" if r.label == "best" else "B") if flip else \
                  ("B" if r.label == "best" else "A")
            cid += 1
            cases.append({
                "case_id": f"CASE-{cid:02d}",
                "pair_id": pair_id,
                "arm": arm,
                "lymcare_label_HIDDEN": r.label,
                "patient_INTERNAL": patient,
                "composite_INTERNAL": float(r.composite),
                "exercise": PRETTY[r.exercise],
                "exercise_key": r.exercise,
                "instruction": desc(r.exercise),
                "video": vpath,
                "painmap": painmap(patient),
                "stage2": {**gvhmr(patient, r.exercise),
                           "angular": None, "trajectory": None,
                           "healthy_ref": None, "emg": None, "kdi": None},
            })

    cases.sort(key=lambda c: c["case_id"])

    import re as _re
    _ts = _re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")

    def rec_ts(c):
        m = _ts.search(os.path.basename(c.get("video") or ""))
        return "".join(m.groups()) if m else ""

    spread, rated_ex = {}, {}
    for pid in {c["pair_id"] for c in cases}:
        arms = sorted([c for c in cases if c["pair_id"] == pid],
                      key=lambda c: (rec_ts(c), c["arm"]))
        comps = [c["composite_INTERNAL"] for c in arms]
        spread[pid] = max(comps) - min(comps)
        want = RATED_OVERRIDE.get(arms[0]["patient_INTERNAL"])
        rated = (next((c for c in arms if c["exercise_key"] == want), arms[0])
                 if want else arms[0])
        for c in arms:
            c["rated"] = c is rated
        rated_ex[pid] = rated["exercise_key"]

    excluded = []
    for ex, k in BALANCE_DROP.items():
        pool = sorted((p for p in spread if rated_ex[p] == ex),
                      key=spread.get)
        excluded += pool[:k]
    excluded = sorted(excluded)
    if len(excluded) != len(spread) - N_KEEP:
        raise SystemExit(f"BALANCE_DROP excludes {len(excluded)} pairs but "
                         f"{len(spread) - N_KEEP} must go - fix the rule.")

    json.dump({"cases": cases,
               "excluded_pairs": excluded,
               "excluded_rule": f"Dr. Lee 2026-08-12: reduce to {N_KEEP} cases; "
                                "Dr. Lee 2026-08-13/14: balance rated exercises. "
                                "Excluded = the two smallest-spread pairs whose "
                                "rated exercise is Overhead Pumping, the "
                                "over-represented one. Rated arm = first-"
                                "recorded except two label-cancelling flips "
                                "(see 'rated' flags) that bring Clasp into the "
                                "rated set: coverage H2/O2/D2/C1/S1. Pushdown "
                                "is unachievable - its only patient has no "
                                "usable video.",
               "n_patients": int(sel.patient.nunique()),
               "selection_rule": "Within each patient, exercises ranked by a composite of "
                                 "z-scored (within-exercise) angular deviation, ROM deviation, "
                                 "smoothness and bilateral asymmetry, measured against a "
                                 "same-modality 2D healthy-pose reference. Lowest = best, "
                                 "highest = worst. The 10 patients with the largest best-worst "
                                 "spread AND exercise-identifiable videos were selected. "
                                 "This is a targeted best-versus-worst challenge set, NOT a "
                                 "random sample.",
               "note": "A/B arm assignment is hashed per patient so 'best' is not "
                       "systematically Exercise A."},
              open(OUT, "w"), indent=2)

    nv = sum(bool(c["video"]) for c in cases)
    npm = sum(bool(c["painmap"]) for c in cases)
    ng = sum(bool(c["stage2"]["gvhmr_incam"]) for c in cases)
    print(f"wrote {len(cases)} cases ({sel.patient.nunique()} patients) -> {OUT}")
    print(f"  excluded pairs (exercise balance): {excluded} "
          f"-> {len(spread) - len(excluded)} served")
    from collections import Counter
    dist = Counter(rated_ex[p] for p in spread if p not in excluded)
    print(f"  rated-exercise distribution: {dict(dist)}")
    unblurred = [c["case_id"] for c in cases
                 if c["video"] and PVID not in c["video"]]
    if unblurred:
        raise SystemExit(f"REFUSING: cases outside the de-identified video set: "
                         f"{unblurred}")
    print(f"  video: {nv}/{len(cases)} | pain map: {npm}/{len(cases)} | GVHMR: {ng}/{len(cases)}")
    a = sum(1 for c in cases if c["arm"] == "A" and c["lymcare_label_HIDDEN"] == "best")
    print(f"  blinding check: 'best' is arm A in {a}/{sel.patient.nunique()} pairs "
          f"(≈half expected)")
    rb = sum(1 for c in cases if c.get("rated")
             and c["pair_id"] not in excluded
             and c["lymcare_label_HIDDEN"] == "best")
    print(f"  rated-arm label balance: rated is LYMCARE-best in "
          f"{rb}/{len(spread) - len(excluded)} served pairs")


if __name__ == "__main__":
    main()
