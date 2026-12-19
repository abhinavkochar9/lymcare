"""Self-test of external_evaluator_analysis.py (version 2) on MADE-UP outside ratings.

    python external_evaluator_selftest.py            (research machine only)
    python external_evaluator_selftest.py --keep     keeps the made-up output folder and prints where it is

It never opens the real private/evaluation/ratings.db, the rerun outputs or the pain
survey. It builds a throw-away ratings file with four made-up evaluators whose right
answers are known, plus made-up measures files:

    T1     an exact copy of internal reviewer A, saved twice per page (the first
           save is junk and must be ignored), one written comment
    T2     an exact copy of internal reviewer B, except "N/A" on q_pain_consistency
           on all 8 patient pages
    T3     saved pages but no final submission                   -> left out
    check  the team's test code, with a final submission         -> left out

and checks the output against values computed here separately.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import external_evaluator_analysis as X                      # noqa: E402

SITE = os.path.join(X.HOME, "lymphfit-site")
SCRIPT = os.path.join(HERE, "external_evaluator_analysis.py")
A, B, C = X.LOCKED_ROSTER[2], X.LOCKED_ROSTER[0], X.LOCKED_ROSTER[1]
passed = []


def check(name, ok, detail=""):
    if not ok:
        sys.exit(f"FAILED: {name} {detail}")
    passed.append(name)
    print(f"  ok  {name}")


key = json.load(open(os.path.join(SITE, "private", "survey_key.json")))
site = json.load(open(os.path.join(SITE, "survey", "cases.json")))
back = {v: k for k, v in key.items()}
cases = [c for c in json.load(open(os.path.join(X.REV, "survey_app", "cases.json")))["cases"] if c["case_id"] in key]
aug = pd.read_csv(os.path.join(X.AUG, "Clinician_Raw_Ratings.csv"))
aug = aug[aug.evaluator.isin(X.LOCKED_ROSTER) & aug.record_id.isin(key)]
shown = {back[p["id"]]: [e["id"] for e in p["exercises"]] for p in site["patients"]}

tmp = tempfile.mkdtemp(prefix="ext_eval_selftest_")
try:
    db = os.path.join(tmp, "ratings.db")
    con = sqlite3.connect(db)
    con.execute("create table answers (id integer primary key, at_utc text, evaluator text, test integer, case_id text, "
                "answer text, panels text, app_version text)")
    clock = [0]

    def save(who, case, answer):
        clock[0] += 1
        at = f"2026-01-01T00:{clock[0] // 60:02d}:{clock[0] % 60:02d}+00:00"
        con.execute("insert into answers (at_utc, evaluator, test, case_id, answer, panels, app_version) values (?,?,?,?,?,?,?)",
                    (at, who, 0, case, json.dumps(answer), "august", "selftest"))

    def page(rec, values, **extra):
        stage = "patient" if rec in shown else "exercise"
        d = dict(stage=stage, payload={q: {"label": q, "value": v} for q, v in values.items()}, note="")
        if stage == "patient":
            d["presented"] = shown[rec]
        d.update(extra)
        return d

    for who in ("T1", "T2", "T3", "check"):
        save(who, "_profile", dict(name="Made-up " + who, credentials="TEST", affiliation="made-up"))
    for rec, g in aug[aug.evaluator == A].groupby("record_id"):
        save("T1", key[rec], page(rec, {q: "1 = junk first save" for q in g.question_id}))
    for rec, g in aug[aug.evaluator == A].groupby("record_id"):
        save("T1", key[rec], page(rec, dict(zip(g.question_id, g.answer)), note="a made-up comment" if rec == "CASE-01" else ""))
    for n, (rec, g) in enumerate(aug[aug.evaluator == B].groupby("record_id")):
        values = dict(zip(g.question_id, g.answer))
        if rec in shown:
            values["q_pain_consistency"] = "N/A — unable to determine"
        save("T2", key[rec], page(rec, values))
        if n < 3:
            save("T3", key[rec], page(rec, values))
        save("check", key[rec], page(rec, values))
    for who in ("T1", "T2", "check"):
        save(who, "_final", dict(submitted=True, at="made-up"))
    con.commit()
    con.close()

    # made-up measures in the rerun's formats
    rng = np.random.default_rng(1)
    pe = pd.DataFrame([dict(participant=c["patient_INTERNAL"], exercise=c["exercise_key"]) for c in cases])
    kdi = pe.assign(kdi=rng.uniform(0, 3, len(pe)), rom=rng.uniform(20, 160, len(pe)), angular_deviation=rng.uniform(5, 40, len(pe)),
                    smoothness=rng.uniform(-8, -2, len(pe)), bilateral_diff=rng.uniform(0, 30, len(pe)))
    emg = pe.assign(**{f"emg__{m}__rms": rng.uniform(1e-5, 1e-4, len(pe)) for m in ("DELTOID_Affected", "BICEPS_Affected")})
    kdi.to_csv(os.path.join(tmp, "kdi.csv"), index=False)
    emg.to_csv(os.path.join(tmp, "emg.csv"), index=False)
    pts = sorted(pe.participant.unique())
    pain = pd.DataFrame({"QID2": ["question", "importId"] + [p.replace("TOLFB", "TOLF-B") for p in pts],
                         "pain1_1": ["q", "i"] + ["mild"] * len(pts), "pain2_1": ["q", "i"] + ["moderate"] * len(pts),
                         "pain3_1": ["q", "i"] + ["severe"] * len(pts),
                         "pain4": ["q", "i"] + [", ".join(str(k) for k in range(i + 1)) for i in range(len(pts) - 1)] + [""]})
    pain.to_excel(os.path.join(tmp, "pain.xlsx"), index=False)
    M = ["--kdi", os.path.join(tmp, "kdi.csv"), "--emg", os.path.join(tmp, "emg.csv"), "--pain", os.path.join(tmp, "pain.xlsx")]

    out = os.path.join(tmp, "out")
    dry = subprocess.run([sys.executable, SCRIPT, "--ratings-db", db, "--out", out], capture_output=True, text=True)
    check("dry run computes nothing and writes nothing", dry.returncode == 0 and "DRY RUN" in dry.stdout and not os.path.exists(out),
          dry.stderr[-400:])
    three = subprocess.run([sys.executable, SCRIPT, "--ratings-db", db, "--out", out + "_3", "--agreed", "SELF-TEST", "--expect", "3",
                            "--boot", "20"], capture_output=True, text=True)
    check("stops when the number of evaluators is not the agreed one", three.returncode != 0 and "STOP" in three.stderr
          and not os.path.exists(out + "_3"))
    run = subprocess.run([sys.executable, SCRIPT, "--ratings-db", db, "--out", out, "--agreed", "SELF-TEST on made-up ratings",
                          "--boot", "200", "--measures"] + M, capture_output=True, text=True)
    check("full run finishes", run.returncode == 0, run.stderr[-1500:])

    def read(name):
        return pd.read_csv(os.path.join(out, name))

    comp = read("External_Completeness.csv")
    check("only the two finally submitted, non-test evaluators are included", list(comp.evaluator) == ["ext_T1", "ext_T2"])
    check("all 24 pages counted", list(comp.exercise_pages) == [16, 16] and list(comp.patient_pages) == [8, 8])
    check("N/A answers counted, not scored", int(comp.n_a[1]) == 8 and int(comp.written_comments[0]) == 1)
    rawx = read("External_Raw_Ratings.csv")
    check("the latest save of a page is the answer", not rawx.answer.str.contains("junk").any()
          and len(rawx[rawx.evaluator == "ext_T1"]) == len(aug[aug.evaluator == A]))

    W = aug.set_index(["record_id", "question_id", "evaluator"]).answer_numeric.unstack("evaluator")
    rom = W.xs("q_rom", level="question_id")
    ag = read("Panel_Agreement.csv").set_index("scope")
    r = ag.loc["q_rom"]
    check("internal panel alpha and kappa, from the internal panel alone",
          abs(r.internal_alpha - X.alpha(rom[[A, B, C]].to_numpy(float))) < 1e-9
          and abs(r.internal_kappa - X.pair_kappa(rom[[A, B, C]].to_numpy(float))) < 1e-9)
    check("outside panel alpha and kappa, from the outside panel alone",
          abs(r.outside_alpha - X.alpha(rom[[A, B]].to_numpy(float))) < 1e-9
          and abs(r.outside_kappa - X.wkappa(rom[A].to_numpy(float), rom[B].to_numpy(float))) < 1e-9)
    co, ci = rom[[A, B]].median(axis=1), rom[[A, B, C]].median(axis=1)
    check("consensus against consensus", abs(r.consensus_mean_abs_diff - float(np.abs(co - ci).mean())) < 1e-9
          and abs(r.consensus_mean_diff - float((co - ci).mean())) < 1e-9
          and abs(r.consensus_kappa - X.wkappa(np.floor(co.to_numpy() + 0.5), np.floor(ci.to_numpy() + 0.5))) < 1e-9)
    check("restored EMG answers are in by default", int(ag.loc["q_emg_pattern"].n_items) == 16 and "restored (6 internal answers" in run.stdout)
    check("bootstrap interval is there", np.isfinite(r.outside_alpha_lo) and r.outside_alpha_lo <= r.outside_alpha_hi)
    check("no pooled alpha over the two panels", not any("with_outside" in c or "pooled" in c for c in ag.columns)
          and not any(f.startswith(("External_vs_Internal", "External_vs_LYMCARE")) for f in os.listdir(out)))
    aug_rule = subprocess.run([sys.executable, SCRIPT, "--ratings-db", db, "--out", out + "_aug", "--agreed", "SELF-TEST",
                               "--boot", "20", "--august-emg-rule"], capture_output=True, text=True)
    ag2 = pd.read_csv(os.path.join(out + "_aug", "Panel_Agreement.csv")).set_index("scope")
    check("--august-emg-rule leaves the six answers out and says so", aug_rule.returncode == 0
          and int(ag2.loc["q_emg_pattern"].n_items) == 14 and "left out (August rule" in aug_rule.stdout)
    check("internal panel reproduces the locked 0.542 under the August rule",
          abs(ag2.loc["all items (with q_confidence)"].internal_alpha - X.LOCKED_ALPHA) < 1e-4)
    meas = read("Panels_vs_Rerun_Measures.csv")
    check("part C: twelve pairs for each panel, panels apart", (meas.groupby("panel").size() == 12).all()
          and set(meas.panel) == {"internal consensus (median)", "outside consensus (median)"})
    pr = meas[(meas.measure == "pain__n_regions")]
    check("unmarked diagram is missing, not zero", (pr.n == 14).all(), str(pr.n.tolist()))
    summary = open(os.path.join(out, "summary.txt")).read()
    check("summary states the same material, no label comparison, checksums",
          "Both panels rated the same 16 exercise videos" in summary and "No comparison with the original LYMCARE labels" in summary
          and summary.count("sha256") >= 5)
    check("no participant code in any output", not any("TOLF" in open(os.path.join(out, f)).read() for f in os.listdir(out)))
    check("outputs are private", all(oct(os.stat(os.path.join(out, f)).st_mode & 0o777) == "0o600" for f in os.listdir(out)))
finally:
    if "--keep" in sys.argv:
        print("kept:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
print(f"\nALL {len(passed)} CHECKS PASSED (made-up ratings and measures only; the real ratings file was not opened)")
