"""
Generate a personal evaluation link for each reviewer.

    python make_links.py --add "Dr. A. Example:clinician_1:clinician"
    python make_links.py --list
    python make_links.py --revoke clinician_2

The roster is written to ~/.config/lymcare/evaluators.json with mode 0600, OUTSIDE
the git repo, because the tokens are credentials. It is never committed.

`id` is written into the responses database and must stay stable for the life of
the study: renaming it orphans that person's existing answers. Re-running --add
for an existing id ISSUES A NEW TOKEN and retires the old one - the person's
progress is untouched, because progress is keyed on id, not on the token.
"""
import os
import sys
import json
import stat
import secrets
import argparse

from evaluators import ROSTER_PATH

BASE_URL = os.environ.get("LYMCARE_BASE_URL", "https://example.org")


def read():
    try:
        with open(ROSTER_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"tokens": {}}


def write(data):
    os.makedirs(os.path.dirname(ROSTER_PATH), exist_ok=True)
    tmp = ROSTER_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)          # 0600 before it is visible
    os.replace(tmp, ROSTER_PATH)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--add", action="append", default=[],
                   metavar='"Name:id:role"',
                   help="add or re-issue a token, e.g. \"Dr. Lee:clinician_1:clinician\"")
    p.add_argument("--revoke", action="append", default=[], metavar="ID",
                   help="retire every token for this evaluator id")
    p.add_argument("--list", action="store_true", help="print the current links")
    a = p.parse_args()

    if not (a.add or a.revoke or a.list):
        p.print_help(); return

    data = read()
    tokens = data.setdefault("tokens", {})

    for spec in a.add:
        parts = [s.strip() for s in spec.split(":")]
        if len(parts) != 3 or not all(parts):
            sys.exit(f'--add expects "Name:id:role", got {spec!r}')
        name, eid, role = parts
        # retire any existing token for this id; progress is keyed on id, so the
        # person keeps everything they have already submitted
        for t in [t for t, r in tokens.items() if r["id"] == eid]:
            del tokens[t]
        tokens[secrets.token_urlsafe(24)] = {"id": eid, "name": name, "role": role}
        print(f"issued token for {eid} ({name})")

    for eid in a.revoke:
        gone = [t for t, r in tokens.items() if r["id"] == eid]
        for t in gone:
            del tokens[t]
        print(f"revoked {len(gone)} token(s) for {eid}")

    if a.add or a.revoke:
        write(data)

    print(f"\nroster: {ROSTER_PATH}  (mode {oct(os.stat(ROSTER_PATH).st_mode)[-3:]})")
    print("Send each person ONLY their own line. The link is their credential.\n")
    for t, r in sorted(tokens.items(), key=lambda kv: kv[1]["id"]):
        print(f"  {r['id']:<14} {r['name']}")
        print(f"  {'':<14} {BASE_URL}/?k={t}\n")


if __name__ == "__main__":
    main()
