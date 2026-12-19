"""
Per-evaluator identity: a personal link instead of a shared passcode + dropdown.

WHY THIS EXISTS - it is a data-integrity fix, not a convenience
Identity used to be a dropdown of fixed evaluator labels guarded by one shared
passcode. Two problems follow from that:

  * Nobody knows which number they are. A clinician who picks the wrong entry
    resumes somebody else's queue and sees their locked answers.
  * Worse, if two clinicians both pick `clinician_1`, the UNIQUE (evaluator,
    case_id, stage) constraint rejects the second person's submissions as
    AlreadyLocked. Their work is silently discarded - the app tells them their
    "earlier answer" counts, when in fact it was someone else's.

Each evaluator now gets a private URL carrying a random token:

    https://<host>/?k=<32-char token>

The token identifies the person AND authorises access, so it replaces the shared
passcode for evaluators. Bookmarking that link means progress always resumes -
the queue reopens at their first unanswered step, on any device.

The roster lives OUTSIDE the git repo (~/.config/lymcare/evaluators.json, mode
0600) because tokens are credentials. Generate it with make_links.py.

Roster format:
    {"tokens": {"<token>": {"id": "clinician_1", "name": "Dr. A. Example",
                            "role": "clinician"}}}

`id` is what gets written to the database, so it must be stable for the life of
the study - renaming it orphans that person's existing responses.
"""
import os
import json

DEFAULT_ROSTER = os.path.join(os.path.expanduser("~"), ".config", "lymcare",
                              "evaluators.json")
ROSTER_PATH = os.environ.get("LYMCARE_ROSTER", DEFAULT_ROSTER)


def load_roster():
    """Return {token: {id, name, role}}. Missing or unreadable roster -> {}."""
    try:
        with open(ROSTER_PATH) as f:
            return json.load(f).get("tokens", {})
    except (OSError, ValueError):
        return {}


def by_token(token):
    """Resolve a URL token to an evaluator record, or None."""
    if not token:
        return None
    return load_roster().get(token.strip())


def known_ids():
    """Evaluator ids in roster order, for the admin progress table."""
    seen, out = set(), []
    for rec in load_roster().values():
        if rec["id"] not in seen:
            seen.add(rec["id"]); out.append(rec["id"])
    return out


def display_name(eid):
    for rec in load_roster().values():
        if rec["id"] == eid:
            return rec.get("name") or eid
    return eid
