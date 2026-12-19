"""
Snapshot the evaluation database.

VACUUM INTO takes a consistent copy of a LIVE SQLite database - no need to stop
the app, and unlike `cp` it cannot catch a half-written WAL. Run hourly by the
lymcare-backup systemd timer.

Retention keeps recent history dense and older history sparse: every hourly
snapshot for 48 hours, then one per day for 30 days. A clinician's afternoon of
work is therefore recoverable to within the hour, and an accident discovered a
week later is still recoverable to within a day.

Snapshots contain clinician responses and live outside the git repo, mode 0600.
"""
import os
import sys
import glob
import sqlite3
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from db import DB_PATH, connect, audit                       # noqa: E402

BACKUP_DIR = os.environ.get(
    "LYMCARE_BACKUP_DIR",
    os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare", "backups"))

KEEP_HOURLY_H = 48
KEEP_DAILY_D = 30


def snapshot():
    if not os.path.exists(DB_PATH):
        print("no database yet - nothing to back up")
        return None
    os.makedirs(BACKUP_DIR, exist_ok=True)
    os.chmod(BACKUP_DIR, 0o700)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = os.path.join(BACKUP_DIR, f"responses_{stamp}.db")

    c = connect()
    n = c.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    c.execute("VACUUM INTO ?", (dest,))
    c.close()
    os.chmod(dest, 0o600)

    # A backup nobody verified is a backup nobody has.
    v = sqlite3.connect(dest)
    ok = v.execute("PRAGMA integrity_check").fetchone()[0]
    m = v.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    v.close()
    if ok != "ok" or m != n:
        os.remove(dest)
        audit("backup_failed", f"integrity={ok} rows={m} expected={n}")
        raise RuntimeError(f"backup verification failed: integrity={ok}, "
                           f"rows {m} != {n}")
    print(f"{dest}  ({n} responses, verified)")
    return dest


def prune():
    now = datetime.now(timezone.utc)
    keep_hourly = now - timedelta(hours=KEEP_HOURLY_H)
    keep_daily = now - timedelta(days=KEEP_DAILY_D)
    seen_days = set()
    removed = 0
    for p in sorted(glob.glob(os.path.join(BACKUP_DIR, "responses_*.db")),
                    reverse=True):
        stamp = os.path.basename(p)[10:-3]
        try:
            t = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if t >= keep_hourly:
            continue                                  # dense recent history
        if t < keep_daily:
            os.remove(p); removed += 1; continue      # older than the window
        day = t.date()
        if day in seen_days:                          # one per day beyond 48 h
            os.remove(p); removed += 1
        else:
            seen_days.add(day)
    if removed:
        print(f"pruned {removed} old snapshot(s)")


if __name__ == "__main__":
    snapshot()
    prune()
