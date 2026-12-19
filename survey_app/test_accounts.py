"""Account layer: anonymous registration, return visits, and what must NOT work.

Since 2026-08-13 no name is asked or stored (Dr. Lee): register() assigns the
next "Evaluator N" and the reviewer returns with that number + their code.
"""
import os, sys, tempfile, sqlite3

TMP = tempfile.mkdtemp()
os.environ["LYMCARE_DB"] = os.path.join(TMP, "t.db")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db

ok = fail = 0
def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1; print(f"  ok    {name}")
    else:
        fail += 1; print(f"  FAIL  {name} {extra}")

db.init()

# --- registration ---------------------------------------------------------
rec, tok = db.register("lymcare2026", "clinician")
check("register returns an opaque id", rec["id"].startswith("rev_"), rec["id"])
check("register returns a token", len(tok) > 20)
check("role stored", rec["role"] == "clinician")
check("first account is Evaluator 1", rec["name"] == "Evaluator 1", rec["name"])
rec2, tok2 = db.register("othercode1", "researcher")
check("second account is Evaluator 2", rec2["name"] == "Evaluator 2", rec2["name"])
check("distinct ids and tokens", rec2["id"] != rec["id"] and tok2 != tok)

# --- no personal data stored ----------------------------------------------
raw_all = str(sqlite3.connect(os.environ["LYMCARE_DB"]).execute(
    "SELECT * FROM accounts").fetchall())
check("accounts table holds no typed name (only Evaluator N)",
      "Evaluator 1" in raw_all and "Jane" not in raw_all)

# --- return visit, by number in every form people type ---------------------
for who in ("1", "#1", "Evaluator 1", " evaluator   1 ", "EVALUATOR 1"):
    r, t = db.verify(who, "lymcare2026")
    check(f"sign-in works for {who!r}", r and r["id"] == rec["id"] and t == tok)
check("wrong code rejected", db.verify("1", "lymcare2025")[0] is None)
check("unknown number rejected", db.verify("99", "lymcare2026")[0] is None)
check("empty code rejected", db.verify("1", "")[0] is None)
check("number 2 gets account 2, not account 1",
      (db.verify("2", "othercode1")[0] or {}).get("id") == rec2["id"])

# --- who_key normalisation --------------------------------------------------
check("who_key maps bare number", db.who_key("3") == "evaluator 3")
check("who_key maps prefixed forms",
      db.who_key("#3") == db.who_key("Evaluator 3") == "evaluator 3")
check("who_key passes legacy names through", db.who_key("Dr Jane") == "dr jane")

# --- token resume ---------------------------------------------------------
check("token resumes identity", (db.by_token(tok) or {}).get("id") == rec["id"])
check("bad token gives nothing", db.by_token("not-a-real-token") is None)
check("empty token gives nothing", db.by_token("") is None and db.by_token(None) is None)

# --- validation and privilege ----------------------------------------------
try:
    db.register("short"); check("short code refused", False)
except ValueError:
    check("short code refused", True)
radm, _ = db.register("goodcode123", "admin")
check("admin role cannot be self-assigned", radm["role"] != "admin", radm["role"])

# --- credentials never leak ----------------------------------------------
pub = str(db.accounts()) + str(db.account(rec["id"]))
check("no hash/salt/token in public records",
      tok not in pub and "pw_hash" not in pub and "pw_salt" not in pub)
raw = sqlite3.connect(os.environ["LYMCARE_DB"]).execute(
    "SELECT pw_hash, pw_salt FROM accounts WHERE id=?", (rec["id"],)).fetchone()
check("code is not stored in plaintext", "lymcare2026" not in str(raw))
check("hash is not a bare sha of the code",
      raw[0] != __import__("hashlib").sha256(b"lymcare2026").hexdigest())
h = sqlite3.connect(os.environ["LYMCARE_DB"]).execute(
    "SELECT pw_hash FROM accounts").fetchall()
check("identical codes would hash differently (salted)",
      len({x[0] for x in h}) == len(h))

# --- responses attach to the account, not the number ------------------------
db.save(rec["id"], "CASE-01", "exercise", {"q": {"value": "1"}})
check("response attributed to account id", db.done(rec["id"], "CASE-01", "exercise"))
check("other account unaffected", not db.done(rec2["id"], "CASE-01", "exercise"))

# --- code reset -----------------------------------------------------------
db.set_code(rec["id"], "brandnewcode")
check("old code stops working", db.verify("1", "lymcare2026")[0] is None)
check("new code works", (db.verify("1", "brandnewcode")[0] or {}).get("id") == rec["id"])
check("reset kept the answers", db.done(rec["id"], "CASE-01", "exercise"))
check("reset kept the resume token", db.by_token(tok) is not None)
try:
    db.set_code(rec["id"], "abc"); check("short reset refused", False)
except ValueError:
    check("short reset refused", True)

# --- audit ----------------------------------------------------------------
events = {r["event"] for r in db.audit_log(200)}
check("account events audited",
      {"account_created", "signin_ok", "signin_bad_code", "account_code_reset"} <= events,
      sorted(events))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
