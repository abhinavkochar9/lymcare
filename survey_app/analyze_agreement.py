"""
Compute the study's primary outcome from the collected responses.

Reports how often the evaluators identify the same worse-performing exercise as the
ordering used when the cases were selected, as X/10 with confidence intervals, next to
the individual ratings for ROM, trajectory, compensation, smoothness, pain, and
rehabilitation concern. (First-revision analysis; not used in the current paper.)

    python analyze_agreement.py                 # to stdout
    python analyze_agreement.py --csv out/      # also writes tidy CSVs

WHY THE UNBLINDING HAPPENS HERE AND NOWHERE ELSE
lymcare_label_HIDDEN lives only in cases.json and is never loaded by the app.
This script is the single place the reviewer's answer is joined to it, which is
what keeps the app itself incapable of leaking the label.

HOW "AGREEMENT" IS COUNTED
The reviewer picks which exercise is the POORER performance; LYMCARE's 'worst'
arm is the comparison. "Approximately the same" and "Unable to determine" are
not agreement and not disagreement - they are reported as their own category and
the headline rate is given BOTH ways (counted as non-agreement, and excluded),
because with n=10 the choice moves the number a lot and hiding it would be
misleading.

Confidence intervals are Wilson score intervals: at n=10 a normal-approximation
interval is not usable and would run outside [0,1].
"""
import os
import sys
import json
import math
import argparse
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import db                                                     # noqa: E402
import evaluators as roster                                   # noqa: E402

SUPPORTING = [
    ("q_rom", "ROM limitation"),
    ("q_movement_pattern", "Movement pattern vs reference"),
    ("q_compensation", "Compensation / asymmetry"),
    ("q_smoothness", "Smoothness / control"),
    ("q_pain_concern", "Pain concern"),
    ("q_overall_concern", "Overall rehabilitation concern"),
]
# Higher = worse for all but smoothness, which Dr. Lee specified as 1 poor -> 5
# good. It is flipped here so every supporting item points the same way.
REVERSED = {"q_smoothness"}


def wilson(k, n, z=1.96):
    """Wilson score interval. Returns (lo, hi) as proportions."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def likert(value):
    """'3 = Moderate' -> 3.0 ; returns None if not a scored item."""
    try:
        return float(str(value).split("=")[0].strip())
    except (ValueError, AttributeError):
        return None


def load_cases():
    """Returns (all cases by id, the SERVED subset by id).

    Lookups (joining an answer to its hidden label) use the full map, so pilot
    rows recorded before the 2026-08-13 cut to 8 cases still resolve.
    Denominators, the order balance and the name-only baseline use the served
    subset - the excluded pairs are not part of the study."""
    d = json.load(open(os.path.join(HERE, "cases.json")))
    excluded = set(d.get("excluded_pairs", []))
    cases = {c["case_id"]: c for c in d["cases"]}
    served = {cid: c for cid, c in cases.items()
              if c["pair_id"] not in excluded}
    return cases, served


def collect():
    CASE, SERVED = load_cases()
    rows = db.all_responses()
    compare, exercise = {}, {}
    for r in rows:
        payload = json.loads(r["payload"])
        # 'patient' is the 2026-08-15 patient-level stage; its q_compare is
        # the successor of the retired 'compare' stage's q_improvement.
        if r["stage"] in ("compare", "patient"):
            compare[(r["evaluator"], r["case_id"])] = payload
        elif r["stage"] == "exercise":
            exercise[(r["evaluator"], r["case_id"])] = payload
    return CASE, SERVED, compare, exercise


def agreement(CASE, compare):
    """Per evaluator: agreed / disagreed / tied-or-unsure, and the patients."""
    out = defaultdict(lambda: {"agree": [], "disagree": [], "abstain": []})
    for (ev, pair_id), p in sorted(compare.items()):
        c1 = p.get("presented_exercise_1", {}).get("value")
        c2 = p.get("presented_exercise_2", {}).get("value")
        if not (c1 and c2):
            continue                       # pre-2026-08-11 row; not analysable

        # 2026-08-15 rubric: q_compare asks for relative performance, each
        # exercise against its own reference (1-2 = Exercise 2 poorer,
        # 4-5 = Exercise 1 poorer, 3 / N-A = abstain). The retired
        # q_improvement scale maps identically; likert() returns None for
        # "N/A — unable to compare", which lands in abstain as it should.
        impr = str(p.get("q_compare", p.get("q_improvement", {}))
                   .get("value", "") or "")
        if impr:
            n = likert(impr)
            if n is None or n == 3:
                out[ev]["abstain"].append((pair_id, impr or "no answer"))
                continue
            chosen = c2 if n < 3 else c1
        else:
            ans = str(p.get("q_poorer", {}).get("value", ""))   # retired rubric
            if ans.startswith("Exercise 1"):
                chosen = c1
            elif ans.startswith("Exercise 2"):
                chosen = c2
            else:
                out[ev]["abstain"].append((pair_id, ans))
                continue
        label = CASE.get(chosen, {}).get("lymcare_label_HIDDEN")
        bucket = "agree" if label == "worst" else "disagree"
        out[ev][bucket].append((pair_id, chosen, label))
    return out


def supporting(CASE, exercise):
    """Mean rating on each supporting item, split by the LYMCARE label. This is
    the 'supported by the individual ratings' half of her request.

    Since 2026-08-13 only ONE exercise per patient is rated, so this split is
    BETWEEN patients (the rated arm is LYMCARE-best for some patients and
    LYMCARE-worst for others), no longer within-patient. It is correspondingly
    noisier; the comparison question is the primary outcome."""
    acc = defaultdict(lambda: defaultdict(list))
    for (ev, case_id), p in exercise.items():
        lab = CASE.get(case_id, {}).get("lymcare_label_HIDDEN")
        if lab not in ("best", "worst"):
            continue
        for key, _ in SUPPORTING:
            v = likert(p.get(key, {}).get("value"))
            if v is None:
                continue
            if key in REVERSED:
                v = 6 - v
            acc[key][lab].append(v)
    return acc


import re as _re
_TS = _re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def _recorded(case):
    m = _TS.search(os.path.basename(case.get("video") or ""))
    return "".join(m.groups()) if m else ""


def name_only_baseline(CASE):
    """The score obtainable WITHOUT WATCHING ANYTHING, from exercise names alone.

    This is the number that decides whether the headline means anything. Each
    patient's two arms are different exercise types, and type is correlated with
    the LYMCARE label across the 10 selected patients, so a reviewer applying a
    fixed prior about which movement is harder already scores well above chance.
    Reporting X/10 against a 50% chance line would overstate the result badly;
    the honest comparison is against this ceiling.

    Returns (best_fixed_rule_score, n_pairs, per_pair_detail).
    """
    import itertools
    keys = sorted({c["exercise_key"] for c in CASE.values()})
    pairs = sorted({c["pair_id"] for c in CASE.values()})
    arms = {p: [c for c in CASE.values() if c["pair_id"] == p] for p in pairs}
    best, best_order = 0, None
    for perm in itertools.permutations(keys):
        r = {k: i for i, k in enumerate(perm)}
        s = sum(min(arms[p], key=lambda c: r[c["exercise_key"]])
                ["lymcare_label_HIDDEN"] == "worst" for p in pairs)
        if s > best:
            best, best_order = s, perm
    return best, len(pairs), best_order


def group_of(ev):
    if ev.startswith("clinician"):
        return "clinician"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", metavar="DIR", help="also write tidy CSVs here")
    a = ap.parse_args()

    db.init()
    CASE, SERVED, compare, exercise = collect()
    if not compare:
        print("No comparison responses yet — nothing to score.")
        print(f"(database: {db.stats()['db_path']})")
        return

    res = agreement(CASE, compare)
    n_patients = len({c["pair_id"] for c in SERVED.values()})

    print("=" * 74)
    print("PRIMARY OUTCOME — reviewer picks the same poorer exercise as LYMCARE")
    print("=" * 74)
    print(f"{'evaluator':<16}{'group':<11}{'agree':>7}{'disagr':>8}{'tie/uns':>9}"
          f"{'  rate (95% Wilson CI)'}")
    per_group = defaultdict(lambda: [0, 0])
    for ev in sorted(res):
        r = res[ev]
        na, nd, nx = len(r["agree"]), len(r["disagree"]), len(r["abstain"])
        decided = na + nd
        answered = decided + nx
        lo, hi = wilson(na, answered)                 # ties count as non-agreement
        lo2, hi2 = wilson(na, decided)                # ties excluded
        g = group_of(ev)
        per_group[g][0] += na
        per_group[g][1] += answered
        print(f"{roster.display_name(ev) or ev:<16}{g:<11}{na:>7}{nd:>8}{nx:>9}"
              f"   {na}/{answered} = {na/answered:.0%} "
              f"[{lo:.0%}–{hi:.0%}]" if answered else "")
        if nx:
            print(f"{'':<16}{'':<11}{'':>7}{'':>8}{'':>9}"
                  f"   excluding ties: {na}/{decided} = "
                  f"{(na/decided if decided else float('nan')):.0%} "
                  f"[{lo2:.0%}–{hi2:.0%}]")
        if answered < n_patients:
            print(f"{'':<16}INCOMPLETE — {answered} of {n_patients} patients done")

    print("-" * 74)
    for g, (k, n) in sorted(per_group.items()):
        lo, hi = wilson(k, n)
        print(f"  {g:<10} pooled {k}/{n} = {k/n:.0%}  [{lo:.0%}–{hi:.0%}]")
    print("  Pooling assumes reviewers are exchangeable and ignores the repeated")
    print("  patients; report per-reviewer rates as the headline.")

    # Presentation order is recorded time, not the counterbalanced arm letter,
    # because the improvement question presumes Exercise 2 came second. Which
    # arm is RATED comes from cases.json's `rated` flag (since 2026-08-14 it is
    # first-recorded except two exercise-coverage flips), so the rated-arm and
    # first-presented balances are reported separately.
    firsts, rateds = [], []
    for pid in sorted({c["pair_id"] for c in SERVED.values()}):
        arms = sorted([c for c in SERVED.values() if c["pair_id"] == pid],
                      key=lambda c: _recorded(c))
        firsts.append(arms[0].get("lymcare_label_HIDDEN"))
        rated = next((c for c in arms if c.get("rated")), arms[0])
        rateds.append(rated.get("lymcare_label_HIDDEN"))
    print()
    print(f"  RATED arm is the LYMCARE-best one in "
          f"{rateds.count('best')} of {len(rateds)} served patients;")
    print(f"  the FIRST-PRESENTED (Exercise 1) arm is LYMCARE-best in "
          f"{firsts.count('best')} of {len(firsts)}.")
    print("  Report both as the order/label balance; neither is formally")
    print("  counterbalanced, because presentation follows recording order and")
    print("  the rated arm follows the exercise-coverage rule.")

    b, n, order = name_only_baseline(SERVED)
    print()
    print("!" * 74)
    print(f"  BASELINE WITHOUT WATCHING ANYTHING: {b}/{n} = {b/n:.0%}")
    print(f"  Best fixed 'which movement is harder' rule: "
          f"{' > '.join(order or [])}")
    print("  Each patient's two arms are different exercise TYPES, and type")
    print("  correlates with the LYMCARE label in this sample. A reviewer who")
    print("  never opens a video scores this much from the names alone.")
    print(f"  Interpret every rate above against {b/n:.0%}, NOT against 50%.")
    print("!" * 74)

    acc = supporting(CASE, exercise)
    if any(acc[k] for k, _ in SUPPORTING):
        print()
        print("=" * 74)
        print("SUPPORTING RATINGS — mean by LYMCARE label (higher = worse for all")
        print("items; smoothness reversed so it points the same way)")
        print("=" * 74)
        print(f"{'item':<34}{'LYMCARE best':>14}{'LYMCARE worst':>15}{'diff':>8}")
        for key, name in SUPPORTING:
            b, w = acc[key].get("best", []), acc[key].get("worst", [])
            if not (b and w):
                continue
            mb, mw = sum(b) / len(b), sum(w) / len(w)
            print(f"{name:<34}{mb:>14.2f}{mw:>15.2f}{mw - mb:>+8.2f}")
        print("  A positive diff means reviewers rated the LYMCARE-worst arm as")
        print("  worse on that item, i.e. the direction LYMCARE predicted.")

    if a.csv:
        os.makedirs(a.csv, exist_ok=True)
        import csv
        p1 = os.path.join(a.csv, "agreement_per_patient.csv")
        with open(p1, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["evaluator", "group", "pair_id", "chosen_case",
                        "lymcare_label_of_chosen", "outcome"])
            for ev in sorted(res):
                for pid, cid, lab in res[ev]["agree"]:
                    w.writerow([ev, group_of(ev), pid, cid, lab, "agree"])
                for pid, cid, lab in res[ev]["disagree"]:
                    w.writerow([ev, group_of(ev), pid, cid, lab, "disagree"])
                for pid, ans in res[ev]["abstain"]:
                    w.writerow([ev, group_of(ev), pid, "", "", ans])
        p2 = os.path.join(a.csv, "responses_long.csv")
        rows = db.export_long()
        with open(p2, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nwrote {p1}\nwrote {p2}")


if __name__ == "__main__":
    main()
