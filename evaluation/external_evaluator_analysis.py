"""Outside (external) evaluators and the August internal panel: two panels, reported separately.

VERSION 2, 18 Dec 2026, rewritten to the design Dr. Lee agreed on 18 Dec 2026 and
committed before it is run. Version 1 (15 Dec) was never run on the real ratings
beyond its dry run (who would be included); it is in the repository history.
Without --agreed this script only lists who would be included and computes
nothing from the outside ratings. Every output carries this file's checksum.

    python external_evaluator_analysis.py                                   dry run
    python external_evaluator_analysis.py --agreed "Dr. Lee, 18 Dec 2026"
    python external_evaluator_analysis.py --agreed "..." --measures         adds part C, after the rerun

WHAT IS COMPARED (agreed 18 Dec 2026)
  outside    the two outside evaluators who made a FINAL submission on the
             evaluators' site (private/evaluation/ratings.db, read-only). Codes
             without a final submission and the team's "check" code are left
             out. The script stops unless exactly --expect (2) are included.
             The latest saved version of each page is the answer.
  internal   the three August reviewers of the locked analysis
             (02_clinician_validation, Clinician_Raw_Ratings.csv).
  Both panels saw the same 16 exercise videos of 8 survivors (the same files),
  the same 11 questions, and the August joint-angle and wrist-path panels from
  the old processing; the summary checks and states this.
  The original LYMCARE best / worst labels are NOT read and nothing is compared
  with them.

WHAT IS REPORTED, AND NOTHING ELSE
  A  Who is included, how complete each set is, what each evaluator was shown.
  B  Per question and pooled over the case-rating items, with bootstrap
     intervals over the 8 participants:
       - agreement within the internal panel (Krippendorff's alpha, interval;
         mean pairwise quadratic-weighted kappa), as computed in August;
       - agreement within the outside panel (the same two statistics);
       - consensus against consensus on the same items: median of the outside
         panel minus median of the internal panel (mean difference, mean
         absolute difference, share within one point, weighted kappa on the
         half-up rounded consensus values).
     The two panels are never pooled: no alpha is computed over internal and
     outside raters together.
  C  (only with --measures, after the rerun) each panel's consensus against
     the rerun KDI and features of the reviewed files, the recomputed EMG and
     the pain burden (unmarked diagram = missing): the twelve pairs of the
     locked August table, Spearman, participant bootstrap, Holm within panel.

FIXED CHOICES
  - kripp_alpha, wkappa and holm are taken verbatim from the locked August
    analysis.py, so the numbers are computed the same way.
  - The six restored EMG-pattern answers on CASE-09 and CASE-10 are IN (agreed
    18 Dec 2026). The check that the internal panel alone reproduces the locked
    pooled alpha (0.542) uses the August rule (answers out) and only confirms
    that the ratings are read correctly; --august-emg-rule leaves them out.
  - N/A answers are missing values, never a score.
  - Intervals: bootstrap over the 8 participants (not over ratings), 4000
    draws, fixed seed. With 8 participants they are wide.

Outputs go to results_revision_r2/external_evaluation/ (readable by the owner
only). No participant code is written; cases appear as CASE-xx / Pxx.
"""
import argparse
import ast
import hashlib
import itertools
import json
import math
import os
import re
import sqlite3
import sys
import types
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
AUG = os.path.join(REV, "results_revision", "02_clinician_validation")
HOME = os.path.expanduser("~")
RERUN_PRIVATE = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/rerun_2026-12-18/out_private")
PAIN_MAP = {"none": 0, "very mild": 1, "mild": 2, "moderate": 3, "severe": 4, "very severe": 5}

LOCKED_ROSTER = ["rev_26f53564ca", "rev_9a499c7a6b", "rev_7e24e55ec4"]
LOCKED_ALPHA = 0.542099                    # item11_Alpha_Recomputed.csv, "all items (as locked)"
TAINTED = {"CASE-09", "CASE-10"}           # EMG question left out of the locked August analysis
CONFIDENCE = "q_confidence"                # the rater's confidence, not a rating of the case
MEASURE_TESTS = [("q_overall_quality", "kdi"), ("q_overall_quality", "rom"),
                 ("q_overall_quality", "angular_deviation"),
                 ("q_overall_quality", "smoothness"),
                 ("q_overall_quality", "emg_mean_rms"),
                 ("q_overall_concern", "kdi"),
                 ("q_overall_concern", "pain__n_regions"),
                 ("q_rom", "rom"), ("q_rom", "angular_deviation"),
                 ("q_smoothness", "smoothness"),
                 ("q_compensation", "bilateral_diff"),
                 ("q_emg_pattern", "emg_mean_rms")]
SEED = 20261215
NAN = float("nan")

warnings.filterwarnings("ignore", message="All-NaN slice encountered")
warnings.filterwarnings("ignore", message="Mean of empty slice")


# ---- the August functions, verbatim ---------------------------------------- #
def august_functions():
    src = open(os.path.join(AUG, "analysis.py")).read()
    want = ("kripp_alpha", "wkappa", "holm")
    fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want]
    if len(fns) != len(want):
        sys.exit("the August analysis.py no longer defines kripp_alpha, wkappa and holm")
    ns = {"np": np, "itertools": itertools}
    exec(compile(ast.Module(fns, []), "august_analysis", "exec"), ns)
    return [ns[w] for w in want]


kripp_alpha, wkappa, holm = august_functions()


def alpha(M):
    return kripp_alpha(types.SimpleNamespace(values=M)) if M.size else NAN


def mean_finite(values):
    v = [x for x in values if np.isfinite(x)]
    return float(np.mean(v)) if v else NAN


def pair_kappa(I):
    return mean_finite([wkappa(I[:, a], I[:, b]) for a, b in itertools.combinations(range(I.shape[1]), 2)])


def likert(value):
    """'3 = Moderate' -> 3.0 ; 'N/A ...' -> nan."""
    try:
        return float(str(value).split("=")[0].strip())
    except ValueError:
        return NAN


def wilson(k, n, z=1.96):
    if n == 0:
        return NAN, NAN
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def minutes(a, b):
    try:
        return round((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60, 1)
    except (TypeError, ValueError):
        return NAN


# ---- reading ---------------------------------------------------------------- #
def read_outside(db, back):
    """Per evaluator code: the latest saved version of every page, keyed by the August id."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    people = {}
    try:
        rows = con.execute("select evaluator, case_id, answer, at_utc, panels, app_version from answers order by id").fetchall()
    finally:
        con.close()
    for who, case, answer, at, panels, version in rows:
        p = people.setdefault(who, dict(code=who, first=at, pages={}, special={}, saves=0))
        p["last"] = at
        p["saves"] += 1
        rec = dict(answer=json.loads(answer), at=at, panels=panels, version=version)
        if case in back:
            p["pages"][back[case]] = rec
        else:
            p["special"][case] = rec
    for p in people.values():
        final = p["special"].get("_final", {})
        p["final"] = bool(final.get("answer", {}).get("submitted"))
        p["final_at"] = final.get("at", "")
        p["profile"] = p["special"].get("_profile", {}).get("answer", {})
    return people


def outside_rows(p):
    rows = []
    for rec_id, rec in p["pages"].items():
        a = rec["answer"]
        for q, item in (a.get("payload") or {}).items():
            if q.startswith("q_") and isinstance(item, dict) and item.get("value"):
                v = str(item["value"])
                rows.append(dict(evaluator="ext_" + p["code"], evaluator_name="", evaluator_role="outside evaluator",
                                 source="lymphfit_site_final", app_version=rec["version"], record_id=rec_id,
                                 stage=a.get("stage"), question_id=q, answer=v, answer_numeric=likert(v),
                                 is_na=v.startswith("N/A"), ts_utc=rec["at"]))
    return rows


def read_pain(path):
    """One report per survivor. Unanswered item or unmarked diagram = missing (main rule, 18 Dec 2026)."""
    raw = pd.read_excel(path, header=0).iloc[2:].copy()
    raw["participant"] = raw["QID2"].astype(str).str.strip().str.replace("-", "", regex=False)

    def ordinal(v):
        return float(PAIN_MAP.get(str(v).strip().lower(), NAN))

    def regions(v):
        s = str(v).strip().lower()
        if s in ("nan", "", "none"):          # no area marked (blank, or the word "none"): missing, protocol amendment 1
            return NAN
        return float(len([t for t in re.split(r"[,\s]+", s) if t.isdigit()]))

    out = pd.DataFrame({"participant": raw["participant"], "pain__ache_severity": raw["pain1_1"].map(ordinal),
                        "pain__swelling": raw["pain2_1"].map(ordinal), "pain__general": raw["pain3_1"].map(ordinal),
                        "pain__n_regions": raw["pain4"].map(regions)})
    return out[out["participant"].str.match(r"TOLFB\d+", na=False)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description="Outside evaluators and the August internal panel, reported separately.")
    ap.add_argument("--agreed", metavar="WHO, DATE", help="who agreed to this analysis and when; without it nothing is computed")
    ap.add_argument("--site", default=os.path.join(HOME, "lymphfit-site"))
    ap.add_argument("--ratings-db", help="default: <site>/private/evaluation/ratings.db")
    ap.add_argument("--evaluators", help="outside codes to include, comma-separated (default: every code with a final submission)")
    ap.add_argument("--expect", type=int, default=2, help="number of outside evaluators agreed on (Dr. Lee, 18 Dec 2026: two); stop if different")
    ap.add_argument("--august-roster", default=",".join(LOCKED_ROSTER), help="internal reviewers (default: the locked three)")
    ap.add_argument("--cases", default=os.path.join(REV, "survey_app", "cases.json"))
    ap.add_argument("--august-emg-rule", action="store_true",
                    help="leave out the six restored EMG answers on CASE-09 / CASE-10 (the locked August rule); default: restored, as agreed")
    ap.add_argument("--measures", action="store_true", help="add part C (ratings against the rerun KDI and the other measures)")
    ap.add_argument("--kdi", default=os.path.join(RERUN_PRIVATE, "reviewed", "trials.csv"),
                    help="rerun KDI and features of the reviewed files (rerun_score.py)")
    ap.add_argument("--emg", default=os.path.join(RERUN_PRIVATE, "emg", "emg_trials.csv"), help="recomputed EMG (rerun_emg.py)")
    ap.add_argument("--pain", default=os.path.join(REV, "..", "assets", "Pain_mapping", "FFE_survey_patient.xlsx"))
    ap.add_argument("--out", default=os.path.join(HERE, "external_evaluation"))
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    os.umask(0o077)
    rng = np.random.default_rng(SEED)
    db = a.ratings_db or os.path.join(a.site, "private", "evaluation", "ratings.db")
    key = json.load(open(os.path.join(a.site, "private", "survey_key.json")))      # August id -> site id
    back = {v: k for k, v in key.items()}
    roster = [r for r in a.august_roster.split(",") if r]

    cases = json.load(open(a.cases))
    cm = {c["case_id"]: c for c in cases["cases"]}             # the label field is never read
    pair_pt = {c["pair_id"]: c["patient_INTERNAL"] for c in cases["cases"]}

    def participant(rec):
        return cm[rec]["patient_INTERNAL"] if rec in cm else pair_pt[rec]

    # ---- internal panel, and the check that it reproduces the locked number
    aug = pd.read_csv(os.path.join(AUG, "Clinician_Raw_Ratings.csv"))
    aug = aug[aug.evaluator.isin(roster) & aug.record_id.isin(key)]
    missing = [r for r in roster if r not in set(aug.evaluator)]
    if missing:
        sys.exit(f"internal reviewers not in Clinician_Raw_Ratings.csv: {missing}")

    def without_emg(d):
        return d[~(d.record_id.isin(TAINTED) & (d.question_id == "q_emg_pattern"))]

    W0 = without_emg(aug).set_index(["record_id", "question_id", "evaluator"]).answer_numeric.unstack("evaluator")
    a0 = alpha(W0[roster].to_numpy(float))
    if roster == LOCKED_ROSTER and abs(a0 - LOCKED_ALPHA) > 1e-4:
        sys.exit(f"STOP: the internal panel gives a pooled alpha of {a0:.4f}, not the locked {LOCKED_ALPHA:.4f}")
    clean = without_emg if a.august_emg_rule else (lambda d: d)       # the check above always uses the August rule
    aug = clean(aug)
    n_emg_restored = int((aug.record_id.isin(TAINTED) & (aug.question_id == "q_emg_pattern") & aug.answer_numeric.notna()).sum())

    # ---- outside evaluators: who is included
    people = read_outside(db, back)
    asked = [c for c in (a.evaluators or "").split(",") if c]
    included, listing = [], []
    for code in sorted(people):
        p = people[code]
        why = ("the team's check code" if code.startswith("check") else
               "no final submission" if not p["final"] else
               "not named in --evaluators" if asked and code not in asked else "")
        listing.append(dict(code=code, final_submission=p["final"], final_at_utc=p["final_at"], pages_saved=len(p["pages"]),
                            included=not why, reason_left_out=why))
        if not why:
            included.append(p)
    listing = pd.DataFrame(listing)
    head = [f"script   external_evaluator_analysis.py  sha256 {sha(os.path.abspath(__file__))}",
            f"ratings  {db}  sha256 {sha(db)}",
            f"run      {datetime.now(timezone.utc).isoformat(timespec='seconds')}  agreed: {a.agreed or 'NOT YET (dry run)'}",
            f"internal panel: {len(roster)} reviewers; pooled alpha under the August EMG rule {a0:.4f}"
            + (" = the locked August number (reading checked)" if roster == LOCKED_ROSTER else " (NOT the locked roster)"),
            "EMG question on CASE-09 / CASE-10: " + (f"left out (August rule, --august-emg-rule)" if a.august_emg_rule
                                                    else f"restored ({n_emg_restored} internal answers back in), as agreed 18 Dec 2026"),
            f"outside evaluators agreed on: {a.expect}",
            "", "Outside codes with saved pages:", listing.to_string(index=False)]
    if not a.agreed:
        print("\n".join(head))
        print("\nDRY RUN: nothing was computed from the outside ratings. Run again with --agreed \"who, date\".")
        return
    if len(included) != a.expect:
        sys.exit(f"STOP: {len(included)} outside evaluators have a final submission, not the {a.expect} agreed on")

    out_rows = pd.DataFrame([r for p in included for r in outside_rows(p)])
    aq, oq = set(aug.question_id), set(out_rows.question_id)
    if not oq <= aq:
        sys.exit(f"questions that were not asked in August: {sorted(oq - aq)}")
    bad = out_rows[~out_rows.is_na & ~out_rows.answer_numeric.isin([1, 2, 3, 4, 5])]
    if len(bad):
        sys.exit(f"{len(bad)} outside answers are neither 1-5 nor N/A")
    os.makedirs(a.out, exist_ok=True)
    out_rows.to_csv(os.path.join(a.out, "External_Raw_Ratings.csv"), index=False)

    # ---- A. completeness, and what each evaluator was shown
    comp, comments = [], []
    for p in included:
        mine = out_rows[out_rows.evaluator == "ext_" + p["code"]]
        na = mine[mine.is_na].question_id.value_counts().to_dict()
        for rec_id, rec in sorted(p["pages"].items()):
            if rec["answer"].get("note"):
                comments.append(f"  ext_{p['code']} on {rec_id}: {rec['answer']['note']}")
        comp.append(dict(evaluator="ext_" + p["code"], credentials=p["profile"].get("credentials", ""),
                         affiliation=p["profile"].get("affiliation", ""), final_at_utc=p["final_at"],
                         exercise_pages=mine[mine.stage == "exercise"].record_id.nunique(),
                         patient_pages=mine[mine.stage == "patient"].record_id.nunique(),
                         answers=len(mine), n_a=int(mine.is_na.sum()),
                         n_a_by_question="; ".join(f"{q} {n}" for q, n in sorted(na.items())),
                         minutes_first_to_last_save=minutes(p["first"], p["last"]),
                         panels_shown="/".join(sorted({str(r["panels"]) for r in p["pages"].values()})),
                         exercise_2_copied_pages=sum(1 for r in p["pages"].values() if r["answer"].get("prefilled_from")),
                         written_comments=sum(1 for r in p["pages"].values() if r["answer"].get("note"))))
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(a.out, "External_Completeness.csv"), index=False)
    shown = set("/".join(comp.panels_shown).split("/"))
    same_material = shown <= {"august"} and (comp.exercise_pages == 16).all()

    # ---- B. the two panels, each on its own, and consensus against consensus (never pooled)
    raw = clean(pd.concat([aug.assign(group="internal"), out_rows.assign(group="outside")], ignore_index=True))   # the same rule for both panels
    W = raw.set_index(["record_id", "question_id", "evaluator"]).answer_numeric.unstack("evaluator")
    XN = ["ext_" + p["code"] for p in included]
    W = W.reindex(columns=roster + XN)
    stage_of = dict(zip(raw.question_id, raw.stage))
    QS = sorted(aq)
    CASE_QS = [q for q in QS if q != CONFIDENCE]
    ITEM_SETS = {"case-rating items (q_confidence left out)": CASE_QS,
                 "exercise-level case-rating items": [q for q in CASE_QS if stage_of[q] == "exercise"],
                 "all items (with q_confidence)": QS}
    G = W.to_numpy(float)
    gq = np.array([QS.index(q) for q in W.index.get_level_values("question_id")])
    PT = sorted({participant(r) for r in W.index.get_level_values("record_id")})
    gp = np.array([PT.index(participant(r)) for r in W.index.get_level_values("record_id")])
    rows_of = [np.flatnonzero(gp == i) for i in range(len(PT))]
    IC = list(range(len(roster)))
    XC = list(range(len(roster), len(roster) + len(XN)))
    SCOPES = [(q, [q]) for q in QS] + list(ITEM_SETS.items())

    def block(M):
        I, X_ = M[:, IC], M[:, XC]
        ci_, co = np.nanmedian(I, axis=1), np.nanmedian(X_, axis=1)
        ok = np.isfinite(ci_) & np.isfinite(co)
        d = co[ok] - ci_[ok]
        return dict(n_items=int(len(M)), n_both=int(ok.sum()),
                    internal_alpha=alpha(I), internal_kappa=pair_kappa(I),
                    outside_alpha=alpha(X_), outside_kappa=pair_kappa(X_),
                    consensus_mean_diff=float(d.mean()) if len(d) else NAN,
                    consensus_mean_abs_diff=float(np.abs(d).mean()) if len(d) else NAN,
                    consensus_within_1=float((np.abs(d) <= 1).mean()) if len(d) else NAN,
                    consensus_kappa=float(wkappa(np.floor(co[ok] + 0.5), np.floor(ci_[ok] + 0.5))) if ok.sum() > 1 else NAN)

    def all_stats(idx):
        M, q = G[idx], gq[idx]
        return {name: block(M[np.isin(q, [QS.index(x) for x in qset])]) for name, qset in SCOPES}

    point = all_stats(np.arange(len(G)))
    METRICS = [m for m in next(iter(point.values())) if m not in ("n_items", "n_both")]
    draws = {(s, m): [] for s in point for m in METRICS}
    for _ in range(a.boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(PT), len(PT))])
        s = all_stats(idx)
        for (sc, m) in draws:
            draws[sc, m].append(s[sc][m])

    def ci(k):
        v = np.asarray(draws[k], float)
        v = v[np.isfinite(v)]
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) >= max(20, a.boot // 4) else (NAN, NAN)

    agree = []
    for sc, _ in SCOPES:
        row = dict(scope=sc, stage=stage_of.get(sc, "item set"), **{k: point[sc][k] for k in ("n_items", "n_both")})
        for m in METRICS:
            row[m] = point[sc][m]
            row[m + "_lo"], row[m + "_hi"] = ci((sc, m))
        agree.append(row)
    agree = pd.DataFrame(agree)
    agree.to_csv(os.path.join(a.out, "Panel_Agreement.csv"), index=False)

    # ---- C. (only with --measures, after the rerun) each panel's consensus against the measures
    assoc = None
    if a.measures:
        for f in (a.kdi, a.emg, a.pain):
            if not os.path.exists(f):
                sys.exit(f"STOP: {f} does not exist; part C runs only after the rerun")
        kdi = pd.read_csv(a.kdi)
        emg = pd.read_csv(a.emg)
        emg["emg_mean_rms"] = emg[[c for c in emg.columns if c.startswith("emg__") and c.endswith("__rms")]].mean(axis=1)
        pain = read_pain(a.pain)
        V = {"internal consensus (median)": W[roster].median(axis=1), "outside consensus (median)": W[XN].median(axis=1)}
        assoc = []
        for view, series in V.items():
            wide = series.unstack("question_id")
            wide = wide[wide.index.isin(cm)].reset_index()
            wide["participant"] = wide.record_id.map(lambda r: cm[r]["patient_INTERNAL"])
            wide["exercise"] = wide.record_id.map(lambda r: cm[r]["exercise_key"])
            wide = wide.merge(kdi[["participant", "exercise", "kdi", "rom", "angular_deviation", "smoothness", "bilateral_diff"]],
                              on=["participant", "exercise"], how="left") \
                       .merge(emg[["participant", "exercise", "emg_mean_rms"]], on=["participant", "exercise"], how="left") \
                       .merge(pain, on="participant", how="left")
            rows = []
            for qcol, mcol in MEASURE_TESTS:
                if qcol not in wide or mcol not in wide:
                    continue
                d = wide.dropna(subset=[qcol, mcol])
                row = dict(panel=view, rating=qcol, measure=mcol, n=len(d), spearman_rho=NAN, ci_lo=NAN, ci_hi=NAN, p=NAN, note="")
                if len(d) < 6 or d[qcol].nunique() < 2 or d[mcol].nunique() < 2:
                    row["note"] = "too few cases or no variation"
                else:
                    rho, pval = stats.spearmanr(d[qcol], d[mcol])
                    parts = d["participant"].unique()
                    bs = []
                    for _ in range(min(a.boot, 2000)):
                        bd = pd.concat([d[d.participant == s_] for s_ in rng.choice(parts, len(parts), replace=True)])
                        if bd[qcol].nunique() > 1 and bd[mcol].nunique() > 1:
                            bs.append(stats.spearmanr(bd[qcol], bd[mcol])[0])
                    row.update(spearman_rho=float(rho), p=float(pval),
                               ci_lo=float(np.percentile(bs, 2.5)) if len(bs) > 20 else NAN,
                               ci_hi=float(np.percentile(bs, 97.5)) if len(bs) > 20 else NAN)
                rows.append(row)
            ps = np.array([r["p"] for r in rows], float)
            ok = np.isfinite(ps)
            adj = np.full(len(ps), NAN)
            if ok.any():
                adj[ok] = holm(ps[ok])
            for r, h in zip(rows, adj):
                r["p_holm"] = float(h)
            assoc += rows
        assoc = pd.DataFrame(assoc)
        assoc.to_csv(os.path.join(a.out, "Panels_vs_Rerun_Measures.csv"), index=False)

    # ---- summary
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    L = ["Outside evaluators and the August internal panel: two panels, reported separately, never pooled", ""] + head + [
        "", f"Included: {', '.join(XN)}.  {len(PT)} participants, {W.index.get_level_values('record_id').nunique()} records, "
            f"{len(G)} items (record x question).",
        ("Both panels rated the same 16 exercise videos of 8 survivors (the same files), with the same 11 questions, and both "
         "were shown the August joint-angle and wrist-path panels from the old processing." if same_material else
         "WARNING: the outside evaluators were not all shown the August panels on all 16 exercise pages; see panels_shown."),
        "No comparison with the original LYMCARE labels is made (Dr. Lee, 18 Dec 2026).",
        "", "A  COMPLETENESS", comp.to_string(index=False)]
    if comments:
        L += ["", "Written comments (as typed):"] + comments
    L += ["", "B  AGREEMENT (intervals: bootstrap over the 8 participants)",
          "   internal_*: the August internal panel alone; outside_*: the outside panel alone;",
          "   consensus_*: median of the outside panel minus median of the internal panel on the same items",
          "   (kappa on the half-up rounded consensus values). Krippendorff's alpha (interval) and kappa as in August.",
          agree.round(3).to_string(index=False)]
    if assoc is not None:
        L += ["", "C  EACH PANEL'S CONSENSUS AGAINST THE RERUN MEASURES (Spearman; Holm within each panel)",
              f"   rerun KDI of the reviewed files {a.kdi}  sha256 {sha(a.kdi)}",
              f"   recomputed EMG {a.emg}  sha256 {sha(a.emg)}",
              f"   pain survey {a.pain}  sha256 {sha(a.pain)}  (unmarked diagram = missing)",
              assoc.round(3).to_string(index=False)]
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
