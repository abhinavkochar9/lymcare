"""
Clear test responses before the real study run.

Deliberately NOT reachable from the web app. Deleting responses requires
dropping the immutability triggers, which is exactly the kind of operation that
should need someone to open a terminal, type a confirmation, and leave a record.

  python reset_db.py --dry-run              show what would go
  python reset_db.py --evaluator test_ev    remove one evaluator's rows
  python reset_db.py --all                  remove every response

A verified backup is taken first, always. The audit log is never cleared - the
record that a reset happened outlives the data it removed.
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from db import connect, audit, init                          # noqa: E402
from backup import snapshot                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluator", help="delete only this evaluator's responses")
    ap.add_argument("--all", action="store_true", help="delete ALL responses")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.all and not a.evaluator:
        ap.error("choose --all or --evaluator NAME")

    init()
    c = connect()
    where, params = ("1=1", ()) if a.all else ("evaluator=?", (a.evaluator,))
    rows = c.execute(f"SELECT evaluator, case_id, stage, submitted_utc "
                     f"FROM responses WHERE {where}", params).fetchall()
    if not rows:
        print("nothing matches - no changes"); c.close(); return
    print(f"{len(rows)} response(s) would be removed:")
    for r in rows[:20]:
        print(f"  {r['evaluator']:<14}{r['case_id']:<10}{r['stage']:<9}"
              f"{r['submitted_utc']}")
    if len(rows) > 20:
        print(f"  ... and {len(rows)-20} more")
    if a.dry_run:
        print("\n--dry-run: nothing changed"); c.close(); return

    if input(f"\nType DELETE to remove these {len(rows)} response(s): ") != "DELETE":
        print("aborted"); c.close(); return

    c.close()
    print("taking a verified backup first...")
    dest = snapshot()

    c = connect()
    c.executescript("DROP TRIGGER IF EXISTS responses_no_update;"
                    "DROP TRIGGER IF EXISTS responses_no_delete;")
    c.execute(f"DELETE FROM responses WHERE {where}", params)
    c.executescript("""
        CREATE TRIGGER responses_no_update BEFORE UPDATE ON responses
        BEGIN SELECT RAISE(ABORT,'responses are immutable once submitted'); END;
        CREATE TRIGGER responses_no_delete BEFORE DELETE ON responses
        BEGIN SELECT RAISE(ABORT,'responses cannot be deleted'); END;""")
    c.commit(); c.close()

    scope = "ALL" if a.all else a.evaluator
    audit("responses_reset", f"scope={scope} removed={len(rows)} backup={dest}")
    print(f"removed {len(rows)}. Backup: {dest}")


if __name__ == "__main__":
    main()
