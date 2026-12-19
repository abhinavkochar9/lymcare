"""
Access gate for the LYMCARE survey app.

The app serves identifiable patient media (exercise videos + pain maps), so it
must never be reachable without a credential - especially if it is ever fronted
by a public tunnel (Cloudflare Tunnel / ngrok / Tailscale Funnel).

Passcode is read from the environment (LYMCARE_SURVEY_PASSCODE) so it is NEVER
committed to git. Set it in the systemd unit via an EnvironmentFile that lives
outside the repo, e.g. ~/.config/lymcare/survey.env (chmod 600).

Usage in app.py:
    from auth import require_auth
    require_auth()          # halts the script unless authenticated
"""
import os
import hmac
import hashlib
import secrets
import streamlit as st

from evaluators import by_token
import db

ENV_VAR = "LYMCARE_SURVEY_PASSCODE"


def _expected():
    return os.environ.get(ENV_VAR, "")


def _client():
    """A stable, non-identifying tag for the requesting client.

    The source address is hashed rather than stored: the point of this log is to
    answer "did the same unknown client try repeatedly / did access happen when
    nobody was working", which a stable pseudonym answers as well as a raw
    address, without this file becoming another store of personal data."""
    try:
        ip = st.context.ip_address or ""
    except Exception:
        ip = ""
    if not ip:
        return "unknown"
    return hashlib.sha256(f"lymcare-client::{ip}".encode()).hexdigest()[:12]


def _log(event, detail=""):
    """Record an access event. The sign-in notice tells reviewers access is
    logged, so it has to actually be logged - and with a shared passcode that is
    deliberately guessable, this audit trail is the only way an unauthorized
    entry would ever be noticed."""
    try:
        db.audit(event, f"client={_client()} {detail}".strip())
    except Exception:
        pass                      # logging must never block a legitimate reviewer


def _once(key):
    """True the first time per session - keeps one sign-in from writing a row on
    every Streamlit rerun."""
    if st.session_state.get(key):
        return False
    st.session_state[key] = True
    return True


def _resume(rec, token):
    """Sign the visitor in and put their resume token in the URL.

    The token in the address bar is what makes this seamless: a refresh, a
    reopened laptop, or a bookmark comes straight back to their own queue
    instead of to the sign-in form. It is also why the sign-in screen warns
    against sharing the link."""
    st.session_state["_authed"] = True
    st.session_state["_evaluator"] = rec["id"]
    st.session_state["_evaluator_name"] = rec.get("name", "")
    st.session_state["_evaluator_role"] = rec.get("role", "")
    try:
        st.query_params["k"] = token
    except Exception:
        pass                      # the session still works; only the URL isn't updated


def _signin_screen():
    """Anonymous sign-in, for reviewers who were not sent a personal link.

    NO NAME IS ASKED, at Dr. Lee's instruction (2026-08-12: "For the first time
    login, do not ask name"). A first-time reviewer chooses an access code and
    is assigned the next "Evaluator N"; the number + code brings them back from
    any device, and the resume link written into the URL brings them back from
    this one. The study team maps numbers to people off-system if it ever needs
    to - the database holds no names.

    Two tabs rather than one clever form: a single box has to guess whether an
    unrecognised entry is a new reviewer or a typo by an existing one, and
    guessing wrong either creates a duplicate account or rejects somebody who
    really is new."""
    st.title("🩺 LYMCARE-v2 — Exercise Evaluation")
    st.caption("No name or email is asked — the study is anonymous. On your "
               "first visit you are assigned an **evaluator number** (your "
               "identity in the study, e.g. *Evaluator 3*) and an **access "
               "code** (the password that goes with it). Together they sign "
               "you in from any device. This is different from the study "
               "passcode you just entered, which is shared by everyone and "
               "only unlocks the site.")

    new, back = st.tabs(["First time here", "I've been here before"])

    with new:
        with st.form("register"):
            role = st.selectbox("You are evaluating as", key="reg_role",
                                options=["clinician", "researcher"])
            st.caption("Nothing else to fill in: your evaluator number and "
                       "access code are issued automatically on the next "
                       "screen. Nothing you type is stored.")
            if st.form_submit_button("Get my evaluator number", type="primary"):
                # The code is ISSUED, not chosen. Reviewers were being asked to
                # invent and confirm a code right after typing the study
                # passcode - three password boxes that Dr. Lee reported as "the
                # system asks for the code twice, in slightly different ways".
                # Issuing one removes every extra box, and removes the risk of
                # someone reusing a personal password. Unambiguous alphabet: no
                # 0/O/1/I/L, so reading it back from paper cannot go wrong.
                alphabet = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
                code = ("".join(secrets.choice(alphabet) for _ in range(4))
                        + "-"
                        + "".join(secrets.choice(alphabet) for _ in range(4)))
                try:
                    rec, token = db.register(code, role)
                except ValueError as e:
                    st.error(str(e))
                else:
                    _log("account_created", f"evaluator={rec['id']}")
                    # Shown once by issued_code_banner(); only the hash is
                    # stored, so this session is the only place it exists.
                    st.session_state["_new_code"] = code
                    _resume(rec, token)
                    st.rerun()

    with back:
        with st.form("signin"):
            who = st.text_input("Your evaluator number", key="si_name",
                                placeholder="e.g. 3")
            code = st.text_input("Your access code", key="si_code",
                                 type="password",
                                 placeholder="issued on your first visit, "
                                             "e.g. A2BC-D3EF")
            if st.form_submit_button("Continue", type="primary"):
                rec, token = db.verify(who, code)
                if rec:
                    _log("signin_ok", f"evaluator={rec['id']}")
                    _resume(rec, token)
                    st.rerun()
                st.error("That evaluator number and access code don't match. "
                         "If this is your first visit, register on the other "
                         "tab; if you've forgotten your code, contact the "
                         "study team to reset it.")

    st.caption("If you were sent a personal evaluation link, open that link "
               "instead — it signs you in automatically.")
    st.stop()


def issued_code_banner():
    """One-time display of the freshly issued credentials. Rendered by the app
    on the briefing screen (the first thing a new account sees), because the
    sign-in flow itself ends in a rerun and has nowhere to show them."""
    code = st.session_state.get("_new_code")
    if not code:
        return
    name = st.session_state.get("_evaluator_name") or "your evaluator number"
    st.success(f"**You are {name}.** Your access code is **`{code}`** — "
               "please save both now (a photo or note is fine). They sign you "
               "in from any other device. On this device, bookmarking this "
               "page is enough. This code is shown only once; if it is lost, "
               "the study team can reset it.")


def require_auth():
    """Block rendering until the visitor is authorised AND identified.

    Returns the evaluator record ({id, name, role}).

    Two doors, in this order:
      1. ACCESS to patient media - a personal roster link, or the study
         passcode. Nothing below is reachable without one of them.
      2. IDENTITY - which reviewer this is, so answers are attributed and can be
         resumed. Roster links carry it; passcode visitors sign in or register.

    Keeping them separate is what lets reviewers enrol themselves without that
    also becoming a way in: registration is offered only after door 1.
    """
    token = st.query_params.get("k")
    rec = by_token(token)
    if rec:
        if _once("_logged_token"):
            _log("access_token", f"evaluator={rec['id']}")
        _resume(rec, token)
        return rec
    # A self-registered reviewer returning on their own resume link.
    acct = db.by_token(token)
    if acct:
        if _once("_logged_acct_token"):
            _log("access_account_token", f"evaluator={acct['id']}")
        _resume(acct, token)
        return acct
    if token and _once("_logged_badtoken"):
        # A token on neither roster: a revoked link, a typo, or someone
        # guessing. Worth seeing in the log either way.
        _log("access_denied_bad_token")
    if st.session_state.get("_evaluator"):
        # Already resolved on an earlier run in this session. The name used to
        # be read only from session state here, and the token paths above never
        # stored it - so whenever the URL lost its token mid-session, the
        # sidebar fell back to the raw internal id ("the name disappears",
        # Dr. Lee 2026-08-13). The token paths now store it via _resume(), and
        # as a second net an empty name is re-fetched from the account table.
        eid = st.session_state["_evaluator"]
        name = st.session_state.get("_evaluator_name", "")
        role = st.session_state.get("_evaluator_role", "")
        if not name:
            acct = db.account(eid)
            if acct:
                name = acct.get("name", "")
                role = role or acct.get("role", "")
                st.session_state["_evaluator_name"] = name
                st.session_state["_evaluator_role"] = role
        return {"id": eid, "name": name, "role": role}

    expected = _expected()

    # Fail CLOSED: if no passcode is configured, do not serve patient media.
    if not expected:
        st.error(
            "**Access is not configured.** This application serves identifiable "
            "patient media and refuses to start without a passcode.\n\n"
            f"Set `{ENV_VAR}` in the service environment and restart."
        )
        st.stop()

    if st.session_state.get("_authed"):
        # Past the access door but not yet identified.
        return _signin_screen()

    st.title("🔒 LYMCARE-v2 Evaluation — restricted access")
    st.caption(
        "This system contains identifiable patient information and is restricted "
        "to authorized study personnel. Access is logged. Do not share this link "
        "or passcode, and do not download or redistribute any patient media."
    )
    with st.form("auth"):
        code = st.text_input("Study passcode", type="password")
        ok = st.form_submit_button("Enter", type="primary")
        st.caption("The study passcode was sent to you by the study team and "
                   "is the same for all evaluators — it only unlocks this "
                   "site. It is not your personal access code. If you were "
                   "sent a personal evaluation link, open that link instead — "
                   "it signs you in and reopens your queue where you left off.")
    if ok:
        # constant-time comparison
        if hmac.compare_digest(code.strip(), expected):
            _log("access_passcode_ok")
            st.session_state["_authed"] = True
            st.rerun()
        else:
            _log("access_passcode_failed")
            st.error("Incorrect passcode.")
    st.stop()
