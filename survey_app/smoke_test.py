"""
Post-deploy smoke test: prove the app SCRIPT runs, not just that the port answers.

Why this exists
Fetching / from Streamlit returns 200 whenever the server process is up, because
that response is the static HTML shell - the Python script does not run until a
browser opens a session. So a curl-based deploy check passes even when app.py
raises on import. That is exactly how a schema migration sat unapplied behind a
"LIVE" report: nothing had opened a session yet.

This renders the app headlessly through the same code path a real visitor takes,
against a THROWAWAY copy of the database, and fails loudly if the script raises
or the first evaluation step does not appear.

    python smoke_test.py          # exits non-zero on failure
"""
import os
import sys
import json
import shutil
import sqlite3
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE_DB = os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare",
                       "responses.db")


def main():
    tmp = tempfile.mkdtemp(prefix="lymcare-smoke-")
    try:
        # A copy, never the live file: a smoke test must not be able to write to
        # locked clinician responses.
        db_path = os.path.join(tmp, "smoke.db")
        if os.path.exists(LIVE_DB):
            c = sqlite3.connect(LIVE_DB)
            c.execute("VACUUM INTO ?", (db_path,))
            c.close()

        roster = os.path.join(tmp, "roster.json")
        token = "SMOKETEST"
        json.dump({"tokens": {token: {"id": "_smoketest", "name": "Smoke Test",
                                      "role": "test"}}}, open(roster, "w"))

        os.environ["LYMCARE_DB"] = db_path
        os.environ["LYMCARE_ROSTER"] = roster
        os.environ.setdefault("LYMCARE_SURVEY_PASSCODE", "smoke")
        sys.path.insert(0, HERE)

        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=120)
        at.query_params["k"] = token
        at.run()

        # A reviewer with nothing locked lands on the briefing first; step past it
        # so this exercises the real evaluation screen, not the welcome page.
        briefing_shown = any("Begin evaluation" in str(b.label) for b in at.button)
        if briefing_shown:
            at.session_state["_briefed"] = True
            at.run()

        if at.exception:
            print("SMOKE FAIL — app.py raised:")
            for e in at.exception:
                print(" ", e.value)
            return 1

        text = " ".join(str(e.value) for e in at.markdown)
        checks = [
            ("first evaluation step renders", "· Exercise 1 —" in text),
            ("questions render", len(at.radio) >= 8),
            ("submit control present", len(at.button) >= 1),
            ("schema accepts the current stage names",
             _stage_check_ok(db_path)),
        ]
        bad = [name for name, ok in checks if not ok]
        for name, ok in checks:
            print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
        if bad:
            print("SMOKE FAIL — " + "; ".join(bad))
            return 1
        print("SMOKE OK — app script renders end to end")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _stage_check_ok(path):
    """The migration must have run during the app's own db.init(), not later."""
    c = sqlite3.connect(path)
    row = c.execute("SELECT sql FROM sqlite_master WHERE name='responses'").fetchone()
    has_drafts = c.execute("SELECT 1 FROM sqlite_master WHERE name='drafts'").fetchone()
    c.close()
    return (bool(row) and "'exercise'" in row[0] and "'patient'" in row[0]
            and bool(has_drafts))


if __name__ == "__main__":
    sys.exit(main())
