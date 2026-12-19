"""
Storage layer for the LYMCARE-v2 evaluation study.

The data this holds is irreplaceable: once a clinician has spent an hour rating
20 blinded cases, that hour cannot be re-run - a second pass would no longer be
blinded. So the storage rules are stricter than a normal app's.

DESIGN DECISIONS AND WHY
------------------------
1. The database lives OUTSIDE the git repository.
   The repo root (LF_Prototype) pushes to GitHub, and the project rules forbid
   committing data files. A db sitting inside the working tree is one
   `git add -A` away from clinician responses landing in a remote. Default
   path is ~/.local/share/lymcare/responses.db, overridable with $LYMCARE_DB.

2. Immutability is enforced by the DATABASE, not by the UI.
   The spec says responses are locked once submitted. Previously that was only
   a UI check (`if not done(): show form`), and the write used
   INSERT OR REPLACE - so a double-clicked submit, a second browser tab, or
   anyone selecting another evaluator's name could silently overwrite a locked
   response with no trace. Now: plain INSERT against a UNIQUE constraint, plus
   triggers that reject UPDATE and DELETE outright. A repeat submission raises
   AlreadyLocked and is written to the audit log instead of overwriting.

3. WAL + busy_timeout.
   Streamlit serves every evaluator from one threaded process and reruns the
   script on every widget interaction. The default rollback journal serializes
   readers against writers and throws "database is locked" instead of waiting.

4. Backups are automatic and separate.
   VACUUM INTO gives a consistent snapshot of a live database without stopping
   the app. See backup.py / the lymcare-backup systemd timer.

5. Reviewers own their identity (schema v4), and it is anonymous.
   Identity used to be a fixed roster of six ids picked from a dropdown, then a
   typed name. Dr. Lee (2026-08-12): "For the first time login, do not ask
   name" - so a first-time reviewer now just chooses an access code and is
   assigned the next "Evaluator N". They return with that number + code, or
   with the resume link. See the accounts table below and auth.py. The internal
   `id` written into responses is a generated opaque string, so nothing a
   reviewer types (or mistypes) can orphan an hour of locked answers.

Schema v4. Migration from v1, v2 and v3 is automatic and preserves all rows.
"""
import os
import re
import json
import hmac
import sqlite3
import getpass
import hashlib
import secrets
from datetime import datetime, timezone

SCHEMA_VERSION = 5
APP_VERSION = "2026.08.17"      # final build: flow fixes + Ex-2 copy-forward

# Every stage name the database will accept. 'stage1', 'paired' and 'compare'
# belong to retired designs and are kept ONLY so that rows already written
# under them remain readable - responses are immutable, so a migration that
# could not represent an old row would mean destroying it. 'patient' is the
# 2026-08-15 patient-level section (pain + comparison).
STAGES = ("stage1", "paired", "stage2", "exercise", "compare", "patient")

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare")
DB_PATH = os.environ.get("LYMCARE_DB", os.path.join(DEFAULT_DIR, "responses.db"))

# The v1 database, inside the repo. Migrated on first run, then left alone.
LEGACY_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "responses.db")


class AlreadyLocked(Exception):
    """A response for this (evaluator, case, stage) is already submitted."""


# --------------------------------------------------------------------------- #
# connection
# --------------------------------------------------------------------------- #
def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=15.0)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")        # concurrent readers + one writer
    c.execute("PRAGMA busy_timeout=15000")      # wait, don't throw, under contention
    c.execute("PRAGMA synchronous=FULL")        # survive a power cut mid-submission
    c.execute("PRAGMA foreign_keys=ON")
    return c


_STAGE_LIST = ",".join(f"'{s}'" for s in STAGES)

_RESPONSES_DDL = f"""
CREATE TABLE IF NOT EXISTS {{table}}(
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluator     TEXT NOT NULL,
    case_id       TEXT NOT NULL,
    stage         TEXT NOT NULL CHECK (stage IN ({_STAGE_LIST})),
    payload       TEXT NOT NULL,
    note          TEXT,
    submitted_utc TEXT NOT NULL,
    app_version   TEXT,
    schema_ver    INTEGER,
    UNIQUE (evaluator, case_id, stage)
);
"""

# Immutability, enforced below the application. Nothing in the app should ever
# need to modify or remove a submitted response; if that becomes necessary it is
# a deliberate, logged, out-of-band operation - not something a stray code path
# or a double-click can do.
_TRIGGER_DDL = """
CREATE TRIGGER IF NOT EXISTS responses_no_update
BEFORE UPDATE ON responses
BEGIN
    SELECT RAISE(ABORT, 'responses are immutable once submitted');
END;

CREATE TRIGGER IF NOT EXISTS responses_no_delete
BEFORE DELETE ON responses
BEGIN
    SELECT RAISE(ABORT, 'responses cannot be deleted');
END;
"""

DDL = _RESPONSES_DDL.format(table="responses") + _TRIGGER_DDL + """

/* Everything the app refuses to do, and every reason it refused. This is what
   lets us answer "did anyone try to overwrite a locked response?" later. */
CREATE TABLE IF NOT EXISTS audit(
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc  TEXT NOT NULL,
    event   TEXT NOT NULL,
    detail  TEXT
);

CREATE TABLE IF NOT EXISTS meta(
    key TEXT PRIMARY KEY,
    value TEXT
);

/* Self-registered reviewers (schema v4).

   `id` is opaque and generated, never the typed name: responses reference it,
   and a person who registers as "Dr Smith" and later wants "Dr J. Smith" must
   not thereby lose their answers.

   `name_key` is the normalised name and is UNIQUE - it is what stops two people
   registering the same identity and colliding on responses. `pw_hash` is
   PBKDF2-SHA256; the code itself is never stored. `token` backs the resume
   link, so it is a credential and is never exported or shown in the admin
   table. */
CREATE TABLE IF NOT EXISTS accounts(
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    name_key      TEXT NOT NULL UNIQUE,
    role          TEXT NOT NULL,
    pw_salt       TEXT NOT NULL,
    pw_hash       TEXT NOT NULL,
    pw_iters      INTEGER NOT NULL,
    token         TEXT NOT NULL UNIQUE,
    created_utc   TEXT NOT NULL,
    last_seen_utc TEXT
);

CREATE INDEX IF NOT EXISTS ix_acct_token ON accounts(token);

CREATE INDEX IF NOT EXISTS ix_resp_eval  ON responses(evaluator);
CREATE INDEX IF NOT EXISTS ix_resp_stage ON responses(stage);
""" + f"""

/* Schema v5 (2026-08-15): answers are EDITABLE until the reviewer's final
   submission (Dr. Lee's point 9 - "editable answers until final completion").
   Drafts hold the working answers and are freely upsertable; finalize() copies
   them into the immutable `responses` table in one transaction and records the
   evaluator in `finalized`, after which drafts for that evaluator are frozen.
   The integrity guarantee moves, it does not weaken: nothing that has been
   FINALLY submitted can ever be altered. */
CREATE TABLE IF NOT EXISTS drafts(
    evaluator   TEXT NOT NULL,
    case_id     TEXT NOT NULL,
    stage       TEXT NOT NULL CHECK (stage IN ({_STAGE_LIST})),
    payload     TEXT NOT NULL,
    note        TEXT,
    updated_utc TEXT NOT NULL,
    app_version TEXT,
    PRIMARY KEY (evaluator, case_id, stage)
);

CREATE TABLE IF NOT EXISTS finalized(
    evaluator TEXT PRIMARY KEY,
    ts_utc    TEXT NOT NULL
);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit(event, detail=""):
    c = connect()
    c.execute("INSERT INTO audit(ts_utc,event,detail) VALUES (?,?,?)",
              (_now(), event, detail))
    c.commit(); c.close()


def _migrate_stage_check():
    """v2 -> v3: widen the `stage` CHECK constraint to accept the 2026-08-11
    rubric's stage names.

    SQLite cannot ALTER a CHECK constraint, so the table has to be rebuilt. That
    is the one operation in this module that touches locked responses, so it is
    done carefully: rows are copied first and the old table is only dropped once
    the copy is verified to hold the same number of rows. The immutability
    triggers are dropped and recreated around it, because a table rebuild is
    exactly the deliberate out-of-band operation they are meant to permit while
    forbidding everything else.
    """
    c = connect()
    sql = c.execute("SELECT sql FROM sqlite_master WHERE type='table' "
                    "AND name='responses'").fetchone()
    if not sql or all(f"'{s}'" in sql["sql"] for s in STAGES):
        c.close()
        return                                   # already current, or no table
    before = c.execute("SELECT COUNT(*) n FROM responses").fetchone()["n"]
    c.execute("PRAGMA foreign_keys=OFF")
    try:
        c.executescript(
            "DROP TRIGGER IF EXISTS responses_no_update;"
            "DROP TRIGGER IF EXISTS responses_no_delete;"
            + _RESPONSES_DDL.format(table="responses_v3") +
            """
            INSERT INTO responses_v3
                (id,evaluator,case_id,stage,payload,note,submitted_utc,
                 app_version,schema_ver)
            SELECT id,evaluator,case_id,stage,payload,note,submitted_utc,
                   app_version,schema_ver FROM responses;
            """)
        after = c.execute("SELECT COUNT(*) n FROM responses_v3").fetchone()["n"]
        if after != before:
            raise sqlite3.IntegrityError(
                f"stage-check migration copied {after} of {before} rows; aborting")
        c.executescript(
            "DROP TABLE responses;"
            "ALTER TABLE responses_v3 RENAME TO responses;"
            + _TRIGGER_DDL +
            "CREATE INDEX IF NOT EXISTS ix_resp_eval  ON responses(evaluator);"
            "CREATE INDEX IF NOT EXISTS ix_resp_stage ON responses(stage);")
        c.execute("INSERT OR REPLACE INTO meta(key,value) "
                  "VALUES ('schema_version',?)", (str(SCHEMA_VERSION),))
        c.commit()
    except sqlite3.Error:
        c.rollback()
        c.executescript("DROP TABLE IF EXISTS responses_v3;" + _TRIGGER_DDL)
        c.commit()
        c.close()
        raise
    c.execute("PRAGMA foreign_keys=ON")
    c.close()
    audit("schema_stage_check", f"rebuilt responses, {before} rows preserved")


def init():
    """Create the schema, then migrate v1 rows if a legacy db is present."""
    fresh = not os.path.exists(DB_PATH)
    c = connect()
    c.executescript(DDL)
    prev = c.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    c.execute("INSERT OR IGNORE INTO meta(key,value) VALUES ('schema_version',?)",
              (str(SCHEMA_VERSION),))
    c.execute("INSERT OR IGNORE INTO meta(key,value) VALUES ('created_utc',?)", (_now(),))
    # v4 only ADDS the accounts table, so the DDL above is the whole migration -
    # but the recorded version has to move with it, or the next migration reads
    # a version this database no longer has.
    if prev and prev["value"] != str(SCHEMA_VERSION):
        c.execute("UPDATE meta SET value=? WHERE key='schema_version'",
                  (str(SCHEMA_VERSION),))
    c.commit(); c.close()
    if prev and prev["value"] != str(SCHEMA_VERSION):
        audit("schema_upgraded", f"v{prev['value']} -> v{SCHEMA_VERSION}")
    if fresh:
        os.chmod(DB_PATH, 0o600)                # responses are PHI-adjacent
        _migrate_legacy()
        audit("db_initialised", f"schema v{SCHEMA_VERSION} at {DB_PATH}")
    _migrate_stage_check()


def _migrate_legacy():
    """Copy any v1 rows out of the in-repo database. Never deletes the source."""
    if not os.path.exists(LEGACY_DB) or os.path.abspath(LEGACY_DB) == os.path.abspath(DB_PATH):
        return
    try:
        old = sqlite3.connect(LEGACY_DB)
        rows = old.execute(
            "SELECT evaluator, case_id, stage, payload, ts FROM responses").fetchall()
        old.close()
    except sqlite3.Error:
        return
    if not rows:
        return
    c = connect()
    n = 0
    for ev, cid, stage, payload, ts in rows:
        try:
            c.execute("""INSERT INTO responses
                         (evaluator,case_id,stage,payload,note,submitted_utc,
                          app_version,schema_ver)
                         VALUES (?,?,?,?,?,?,?,?)""",
                      (ev, cid, stage, payload, None, ts or _now(),
                       "migrated-v1", SCHEMA_VERSION))
            n += 1
        except sqlite3.IntegrityError:
            pass                                 # already migrated
    c.commit(); c.close()
    if n:
        audit("migrated_from_v1", f"{n} rows from {LEGACY_DB}")


# --------------------------------------------------------------------------- #
# accounts - self-registration and return visits (schema v4)
#
# The access code protects ONE reviewer's queue from another reviewer, and lets
# them come back to it. It is NOT what protects patient media: that is the
# study passcode / personal link checked before any of this runs (auth.py), and
# a self-registration screen sits behind it, never in front.
# --------------------------------------------------------------------------- #
PW_ITERS = 240_000
MIN_CODE = 6
_WS = re.compile(r"\s+")


def name_key(name):
    """Normalised form used for uniqueness and lookup.

    Casefolded with runs of whitespace collapsed, so "Evaluator  3" and
    "evaluator 3" are the same account returning, not a second account with an
    empty queue - which is the failure that loses a reviewer their work."""
    return _WS.sub(" ", (name or "").strip()).casefold()


def _hash(code, salt, iters=PW_ITERS):
    return hashlib.pbkdf2_hmac("sha256", code.encode("utf-8"),
                               bytes.fromhex(salt), iters).hex()


def _acct_row(row):
    """Public view of an account: no salt, no hash, no token."""
    return None if row is None else {"id": row["id"], "name": row["name"],
                                     "role": row["role"],
                                     "created_utc": row["created_utc"]}


_EVAL_N = re.compile(r"evaluator (\d+)")


def register(code, role="clinician"):
    """Create an anonymous account. Returns (record, token). Raises ValueError.

    NO NAME IS ASKED OR STORED (Dr. Lee, 2026-08-12: "For the first time login,
    do not ask name"). The account is assigned the next free "Evaluator N" -
    that number plus the chosen access code is how the reviewer returns from a
    different device, and it is how the study team refers to them without the
    database ever holding a person's name.

    `role` is a caller-supplied label for the response file (clinician or
    researcher). It is deliberately NOT trusted for privileges: admin is granted
    only by the out-of-band roster file, never by anything typed into the app."""
    if len(code or "") < MIN_CODE:
        raise ValueError(f"Access code must be at least {MIN_CODE} characters.")
    if str(role).lower() == "admin":
        role = "clinician"

    salt = secrets.token_hex(16)
    token = secrets.token_urlsafe(24)
    c = connect()
    try:
        taken = [int(m.group(1)) for r in
                 c.execute("SELECT name_key FROM accounts").fetchall()
                 if (m := _EVAL_N.fullmatch(r["name_key"]))]
        n = max(taken, default=0)
        for _ in range(20):                      # two registrations racing
            n += 1
            name = f"Evaluator {n}"
            rec = {"id": "rev_" + secrets.token_hex(5), "name": name,
                   "role": role, "created_utc": _now()}
            try:
                c.execute("""INSERT INTO accounts(id,name,name_key,role,pw_salt,
                                 pw_hash,pw_iters,token,created_utc,last_seen_utc)
                             VALUES (?,?,?,?,?,?,?,?,?,?)""",
                          (rec["id"], name, name_key(name), role, salt,
                           _hash(code, salt), PW_ITERS, token,
                           rec["created_utc"], rec["created_utc"]))
                c.commit()
                break
            except sqlite3.IntegrityError:
                continue                         # that number just got taken
        else:
            raise ValueError("Could not assign an evaluator number - try again.")
    finally:
        c.close()
    audit("account_created", f"id={rec['id']} role={role}")
    return rec, token


def who_key(who):
    """Sign-in identifier -> name_key. Accepts an evaluator number in any of the
    forms people actually type ("3", "#3", "evaluator 3", "Evaluator  3"), and
    falls back to treating the input as a name for accounts that predate
    anonymous registration."""
    k = name_key(who)
    m = re.fullmatch(r"#?\s*(?:evaluator\s*)?(\d+)", k)
    return f"evaluator {int(m.group(1))}" if m else k


def verify(who, code):
    """Return (record, token) if the identifier and code match, else
    (None, None). `who` is an evaluator number (or a legacy name)."""
    c = connect()
    row = c.execute("SELECT * FROM accounts WHERE name_key=?",
                    (who_key(who),)).fetchone()
    if row is None:
        c.close()
        # Spend the same work anyway. Otherwise an unknown name returns
        # instantly and a known one takes ~0.2s, which tells an outsider which
        # of the study's reviewers exist.
        _hash(code or "", secrets.token_hex(16))
        audit("signin_unknown_name", "")
        return None, None
    ok = hmac.compare_digest(_hash(code or "", row["pw_salt"], row["pw_iters"]),
                             row["pw_hash"])
    if ok:
        c.execute("UPDATE accounts SET last_seen_utc=? WHERE id=?",
                  (_now(), row["id"]))
        c.commit()
    c.close()
    audit("signin_ok" if ok else "signin_bad_code", f"id={row['id']}")
    return (_acct_row(row), row["token"]) if ok else (None, None)


def by_token(token):
    """Resolve a resume-link token to an account record, or None."""
    if not token:
        return None
    c = connect()
    row = c.execute("SELECT * FROM accounts WHERE token=?",
                    (token.strip(),)).fetchone()
    if row is not None:
        c.execute("UPDATE accounts SET last_seen_utc=? WHERE id=?",
                  (_now(), row["id"]))
        c.commit()
    c.close()
    return _acct_row(row)


def account(eid):
    c = connect()
    row = c.execute("SELECT * FROM accounts WHERE id=?", (eid,)).fetchone()
    c.close()
    return _acct_row(row)


def accounts():
    """All registered reviewers, oldest first. Never includes credentials."""
    c = connect()
    rows = c.execute("SELECT * FROM accounts ORDER BY created_utc").fetchall()
    c.close()
    return [_acct_row(r) for r in rows]


def set_code(eid, code):
    """Reset a reviewer's access code. For the admin screen when someone forgets
    it - there is no email channel in this study, so a reset has to be manual."""
    if len(code or "") < MIN_CODE:
        raise ValueError(f"Access code must be at least {MIN_CODE} characters.")
    salt = secrets.token_hex(16)
    c = connect()
    c.execute("UPDATE accounts SET pw_salt=?,pw_hash=?,pw_iters=? WHERE id=?",
              (salt, _hash(code, salt), PW_ITERS, eid))
    n = c.total_changes
    c.commit(); c.close()
    audit("account_code_reset", f"id={eid}")
    return n > 0


def token_of(eid):
    """The resume token, for building a personal link on the admin screen."""
    c = connect()
    row = c.execute("SELECT token FROM accounts WHERE id=?", (eid,)).fetchone()
    c.close()
    return row["token"] if row else None


# --------------------------------------------------------------------------- #
# reads / writes
# --------------------------------------------------------------------------- #
def save(evaluator, case_id, stage, answers):
    """Write one locked response. Raises AlreadyLocked if one already exists.

    The caller must treat AlreadyLocked as a normal outcome (two tabs, a
    double-click, a stale page), not an error to retry."""
    note = answers.pop("_note", None) if isinstance(answers, dict) else None
    c = connect()
    try:
        c.execute("""INSERT INTO responses
                     (evaluator,case_id,stage,payload,note,submitted_utc,
                      app_version,schema_ver)
                     VALUES (?,?,?,?,?,?,?,?)""",
                  (evaluator, case_id, stage, json.dumps(answers), note,
                   _now(), APP_VERSION, SCHEMA_VERSION))
        c.commit()
    except sqlite3.IntegrityError:
        c.close()
        audit("overwrite_rejected", f"{evaluator}/{case_id}/{stage}")
        raise AlreadyLocked(f"{evaluator} already submitted {case_id} {stage}")
    finally:
        try:
            c.close()
        except sqlite3.ProgrammingError:
            pass


# --------------------------------------------------------------------------- #
# drafts - editable until final submission (schema v5)
# --------------------------------------------------------------------------- #
def is_final(evaluator):
    c = connect()
    r = c.execute("SELECT 1 FROM finalized WHERE evaluator=?",
                  (evaluator,)).fetchone()
    c.close()
    return r is not None


def save_draft(evaluator, case_id, stage, answers):
    """Upsert one section's working answers. Refused once finalized."""
    if is_final(evaluator):
        audit("draft_after_final_rejected", f"{evaluator}/{case_id}/{stage}")
        raise AlreadyLocked(f"{evaluator} has already finally submitted")
    note = answers.pop("_note", None) if isinstance(answers, dict) else None
    c = connect()
    c.execute("""INSERT INTO drafts
                 (evaluator,case_id,stage,payload,note,updated_utc,app_version)
                 VALUES (?,?,?,?,?,?,?)
                 ON CONFLICT(evaluator,case_id,stage) DO UPDATE SET
                     payload=excluded.payload, note=excluded.note,
                     updated_utc=excluded.updated_utc,
                     app_version=excluded.app_version""",
              (evaluator, case_id, stage, json.dumps(answers), note,
               _now(), APP_VERSION))
    c.commit(); c.close()


def load_draft(evaluator, case_id, stage):
    c = connect()
    r = c.execute("""SELECT payload, note, updated_utc FROM drafts
                     WHERE evaluator=? AND case_id=? AND stage=?""",
                  (evaluator, case_id, stage)).fetchone()
    c.close()
    if not r:
        return None
    out = json.loads(r["payload"])
    out["_note"] = r["note"]
    out["_updated_utc"] = r["updated_utc"]
    return out


def last_draft(evaluator):
    """(case_id, stage) of the most recently saved draft, or None. Lets a
    returning session resume on the patient the reviewer was actually working
    on - landing them on 'the first incomplete patient' instead read as the
    survey jumping back to Patient 1 (Dr. Lee, 2026-08-15)."""
    c = connect()
    r = c.execute("""SELECT case_id, stage FROM drafts WHERE evaluator=?
                     ORDER BY updated_utc DESC LIMIT 1""",
                  (evaluator,)).fetchone()
    c.close()
    return (r["case_id"], r["stage"]) if r else None


def draft_set(evaluator):
    """All (case_id, stage) pairs this evaluator has saved - one query per
    rerun, mirroring completed_set()."""
    c = connect()
    rows = c.execute("SELECT case_id, stage FROM drafts WHERE evaluator=?",
                     (evaluator,)).fetchall()
    c.close()
    return {(r["case_id"], r["stage"]) for r in rows}


def finalize(evaluator):
    """Copy every draft into the immutable responses table and freeze the
    evaluator. One transaction: either the whole submission lands, or none of
    it. Returns the number of responses written; 0 if already finalized.

    A pre-existing locked response for the same (case, stage) - possible only
    for study-team accounts that tested the pre-draft designs - is left as it
    is and audited, never overwritten."""
    if is_final(evaluator):
        return 0
    c = connect()
    rows = c.execute("SELECT * FROM drafts WHERE evaluator=?",
                     (evaluator,)).fetchall()
    n = 0
    try:
        for r in rows:
            try:
                c.execute("""INSERT INTO responses
                             (evaluator,case_id,stage,payload,note,
                              submitted_utc,app_version,schema_ver)
                             VALUES (?,?,?,?,?,?,?,?)""",
                          (evaluator, r["case_id"], r["stage"], r["payload"],
                           r["note"], _now(), APP_VERSION, SCHEMA_VERSION))
                n += 1
            except sqlite3.IntegrityError:
                audit("finalize_skip_existing",
                      f"{evaluator}/{r['case_id']}/{r['stage']}")
        c.execute("INSERT INTO finalized(evaluator,ts_utc) VALUES (?,?)",
                  (evaluator, _now()))
        c.commit()
    except sqlite3.Error:
        c.rollback()
        c.close()
        raise
    c.close()
    audit("finalized", f"{evaluator}: {n} responses locked")
    return n


def load(evaluator, case_id, stage):
    c = connect()
    r = c.execute("""SELECT payload, note, submitted_utc FROM responses
                     WHERE evaluator=? AND case_id=? AND stage=?""",
                  (evaluator, case_id, stage)).fetchone()
    c.close()
    if not r:
        return None
    out = json.loads(r["payload"])
    out["_note"] = r["note"]
    out["_submitted_utc"] = r["submitted_utc"]
    return out


def done(evaluator, case_id, stage):
    c = connect()
    r = c.execute("""SELECT 1 FROM responses
                     WHERE evaluator=? AND case_id=? AND stage=?""",
                  (evaluator, case_id, stage)).fetchone()
    c.close()
    return r is not None


def completed_set(evaluator):
    """All (case_id, stage) pairs this evaluator has locked - one query instead
    of one per case per rerun, which Streamlit was doing 40+ times a page."""
    c = connect()
    rows = c.execute("SELECT case_id, stage FROM responses WHERE evaluator=?",
                     (evaluator,)).fetchall()
    c.close()
    return {(r["case_id"], r["stage"]) for r in rows}


def all_responses():
    c = connect()
    rows = c.execute("""SELECT evaluator, case_id, stage, submitted_utc, payload, note
                        FROM responses ORDER BY submitted_utc""").fetchall()
    c.close()
    return [dict(r) for r in rows]


def audit_log(limit=200):
    c = connect()
    rows = c.execute("SELECT ts_utc, event, detail FROM audit "
                     "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    c.close()
    return [dict(r) for r in rows]


def stats():
    c = connect()
    n = c.execute("SELECT COUNT(*) n FROM responses").fetchone()["n"]
    ev = c.execute("SELECT COUNT(DISTINCT evaluator) n FROM responses").fetchone()["n"]
    last = c.execute("SELECT MAX(submitted_utc) t FROM responses").fetchone()["t"]
    c.close()
    return {"responses": n, "evaluators": ev, "last_submission_utc": last,
            "db_path": DB_PATH,
            "size_kb": round(os.path.getsize(DB_PATH) / 1024, 1)
            if os.path.exists(DB_PATH) else 0}


# --------------------------------------------------------------------------- #
# export for analysis
# --------------------------------------------------------------------------- #
def export_long():
    """One row per (evaluator, case, stage, question) - tidy format, ready for
    agreement statistics without anyone hand-writing SQL later."""
    out = []
    for r in all_responses():
        payload = json.loads(r["payload"])
        for qid, a in payload.items():
            if qid.startswith("_") or not isinstance(a, dict):
                continue
            v = a.get("value")
            out.append({
                "evaluator": r["evaluator"], "case_id": r["case_id"],
                "stage": r["stage"], "submitted_utc": r["submitted_utc"],
                "question_id": qid, "question": a.get("label", ""),
                "answer": "; ".join(v) if isinstance(v, list) else v,
            })
        if r["note"]:
            out.append({"evaluator": r["evaluator"], "case_id": r["case_id"],
                        "stage": r["stage"], "submitted_utc": r["submitted_utc"],
                        "question_id": "_note", "question": "Free-text note",
                        "answer": r["note"]})
    return out


if __name__ == "__main__":
    init()
    s = stats()
    print(f"db        : {s['db_path']}")
    print(f"responses : {s['responses']}  evaluators: {s['evaluators']}")
    print(f"size      : {s['size_kb']} kB   last: {s['last_submission_utc']}")
    print(f"owner     : {getpass.getuser()}")
