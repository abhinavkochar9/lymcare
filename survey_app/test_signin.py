"""End-to-end sign-in flow through the real app script.

Covers the two things that matter most: self-registration must NOT be a way
past the access gate that protects patient media, and (since 2026-08-13, at
Dr. Lee's instruction) the first-time flow must not ask for a name.
"""
import os, sys, json, shutil, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="lymcare-signin-")
os.environ["LYMCARE_DB"] = os.path.join(TMP, "t.db")
roster = os.path.join(TMP, "roster.json")
json.dump({"tokens": {"ADMINTOK": {"id": "_admin", "name": "Study Admin",
                                   "role": "admin"}}}, open(roster, "w"))
os.environ["LYMCARE_ROSTER"] = roster
PASSCODE = "test-passcode-not-the-real-one"
os.environ["LYMCARE_SURVEY_PASSCODE"] = PASSCODE
sys.path.insert(0, HERE)

from streamlit.testing.v1 import AppTest

ok = fail = 0
def check(name, cond, extra=""):
    global ok, fail
    if cond: ok += 1; print(f"  ok    {name}")
    else:    fail += 1; print(f"  FAIL  {name} {extra}")

def app(**qp):
    at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=120)
    for k, v in qp.items():
        at.query_params[k] = v
    at.run()
    return at

def ss(at, k, d=None):
    """AppTest's session_state has no .get()."""
    try:
        return at.session_state[k]
    except (KeyError, AttributeError):
        return d

def alltext(at):
    return " ".join([str(e.value) for e in at.markdown]
                    + [str(e.value) for e in at.title]
                    + [str(e.value) for e in at.caption]
                    + [str(e.value) for e in at.error]
                    + [str(e.value) for e in at.info]
                    + [str(e.value) for e in at.success]
                    + [str(e.value) for e in at.warning])

def byname(coll, frag):
    for w in coll:
        if frag.lower() in str(getattr(w, "label", "")).lower():
            return w
    return None

def gate(at):
    at.text_input[0].set_value(PASSCODE).run()
    at.button[0].click().run()
    return at

# ---------------------------------------------------------------- gate first
at = app()
check("no credential -> passcode gate", "restricted access" in alltext(at).lower())
check("no credential -> no sign-in form", byname(at.text_input, "access code") is None
      or "passcode" in str(at.text_input[0].label).lower())
check("no credential -> no case media", not at.tabs and "Exercise 1:" not in alltext(at))

at = app()
at.text_input[0].set_value("wrong").run()
at.button[0].click().run()
check("wrong passcode stays out", "restricted access" in alltext(at).lower())

# ------------------------------------------------------- passcode -> sign-in
at = gate(app())
txt = alltext(at)
check("correct passcode -> sign-in screen",
      byname(at.button, "Get my evaluator number") is not None)
check("sign-in screen is not the survey yet", "Exercise 1:" not in txt)
check("both tabs offered", len(at.tabs) >= 2, len(at.tabs))
check("NO name is asked anywhere (Dr. Lee 2026-08-12)",
      not any("name" in str(w.label).lower() for w in at.text_input),
      str([str(w.label) for w in at.text_input]))
check("registration asks the reviewer to type NOTHING (2026-08-13)",
      all(str(getattr(w, "key", "")) in ("si_name", "si_code")
          for w in at.text_input),
      str([str(w.label) for w in at.text_input]))
check("number-vs-code explainer shown",
      "evaluator number" in txt.lower() and "access code" in txt.lower())

# ------------------------------------------------- register (code is issued)
byname(at.button, "Get my evaluator number").click().run()
check("registration signs the reviewer in", (ss(at, "_evaluator") or "").startswith("rev_"))
check("reviewer is told their number", "Evaluator 1" in alltext(at))
import re as _re
m = _re.search(r"`([2-9A-HJ-NP-Z]{4}-[2-9A-HJ-NP-Z]{4})`", alltext(at))
check("an issued access code is shown once, on the briefing", m is not None,
      alltext(at)[:400])
issued = m.group(1) if m else ""
check("registration lands on the briefing", "Begin evaluation" in alltext(at)
      or byname(at.button, "Begin evaluation") is not None)
check("resume token written to the URL", bool(at.query_params["k"] if "k" in at.query_params else None))
eid = ss(at, "_evaluator")
resume_token = at.query_params["k"] if "k" in at.query_params else None

import db
check("exactly one account created", len(db.accounts()) == 1)

# ------------------------------------------------------------- return visit
at = gate(app())
at.text_input(key="si_name").set_value("1").run()
at.text_input(key="si_code").set_value(issued).run()
byname(at.button, "Continue").click().run()
check("returning reviewer signs in by number + issued code",
      ss(at, "_evaluator") == eid)
check("no duplicate account created", len(db.accounts()) == 1)
check("the issued code is NOT re-shown on a return visit",
      issued not in alltext(at))

at = gate(app())
at.text_input(key="si_name").set_value("Evaluator 1").run()
at.text_input(key="si_code").set_value(issued).run()
byname(at.button, "Continue").click().run()
check("the words 'Evaluator 1' also work", ss(at, "_evaluator") == eid)

at = gate(app())
at.text_input(key="si_name").set_value("1").run()
at.text_input(key="si_code").set_value("WRONGCODE").run()
byname(at.button, "Continue").click().run()
check("wrong code rejected in the UI", "don't match" in alltext(at))
check("wrong code does not sign in", not ss(at, "_evaluator"))

# --------------------------------------------------------- resume by link
at = app(k=resume_token)
check("resume link signs in with no passcode", ss(at, "_evaluator") == eid)
check("resume link skips the gate entirely", "restricted access" not in alltext(at).lower())
check("resume link shows the evaluator number", "Evaluator 1" in alltext(at))

at = app(k="bogus-token-value")
check("bogus token falls back to the gate", "restricted access" in alltext(at).lower())
check("bogus token shows no media", "Exercise 1:" not in alltext(at))

# ------------------------------------------------------------------- admin
at = app(k=resume_token)
check("self-registered reviewer gets no admin toggle",
      byname(at.toggle, "Results / admin") is None)
at = app(k="ADMINTOK")
check("roster admin does get the toggle", byname(at.toggle, "Results / admin") is not None)

print(f"\n{ok} passed, {fail} failed")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if fail else 0)
