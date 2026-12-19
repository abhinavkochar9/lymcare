"""
LYMCARE-v2 blinded evaluation web app.

WORKFLOW - one guided queue, no navigation (final: Dr. Lee, 2026-08-12 13:01)
The evaluator is never asked to choose what to do next. The app walks a fixed
per-patient block and always presents the first unanswered step:

    for each patient (8):
        1. ONE selected exercise (cases.json `rated` flag),
           evaluated ALONE                                  10 Q
        2. One comparison, the two exercise videos
           side by side                                      1 Q (+ optional note)

    = 16 steps, 88 required answers, ~15-20 minutes.

Her instruction, verbatim: "There are currently three sections for each case.
Please reduce this to one section only. You do not need to evaluate the second
section. Instead, add one additional question at the end of the first section
that shows the two exercises side by side and asks for a comparison, as I
requested yesterday. Also, there are currently 10 cases. Please reduce this to
8 cases, since the evaluation is too long."

WHY THE RATED EXERCISE IS STILL EVALUATED ALONE
The detailed ratings are produced against the expert reference with no sight of
the other arm, so they remain independent observations (her 2026-08-11 point).
Only the single comparison judgement - which is relative by definition - is
made side by side. Exercise 2 is seen for the first time AT the comparison.

WHICH TWO PATIENTS WERE DROPPED
cases.json carries all 10 selected patients plus an `excluded_pairs` list; the
app serves the pairs not excluded. The two excluded are those with the smallest
LYMCARE best-worst spread - the same criterion that picked the original 10, so
the cut extends the pre-registered selection rule rather than inventing a new
one. See build_cases.py.

BLINDING
The reviewer must never learn which exercise LYMCARE ranked worst, because
agreement with that ranking is the study's outcome. Case numbers in cases.json
encode that ranking, so a case identifier IS the label. Four channels are
closed:

  - the label and composite score are never rendered;
  - presentation order within a patient is the order the trials were RECORDED
    (the improvement question presumes Exercise 2 came second); the resulting
    label/order split is reported by analyze_agreement.py for the paper;
  - widget keys are hashed (see wid()). Streamlit transmits every widget key to
    the browser inside its element id, so keys built from case ids were putting
    the identifier into page state on every blinded screen - readable in devtools
    and visible to anyone handed the page;
  - the completion screen suppresses the presented_exercise_* fields, which hold
    case ids for the analysis.

Pain maps are shown from sanitized copies: the source PNGs have a burned-in
header naming the patient and stating a pain severity. See painmaps.py. Videos
are served from the de-identified set: every face is pixelated and the audio
track is removed. See ../scripts/blur_faces.py.

LAYOUT
Media on the left, questions on the right. The media column is sticky, so the
videos stay on screen while the reviewer works down 11 questions. The clips are
portrait 480x640 and st.video fills its column, so they are height-capped in
CSS - uncapped they render ~667px tall and push every question below the fold.
Videos autoplay muted on loop so the reviewer never has to press play.

Storage: see db.py - SQLite outside the git repo, WAL, immutability enforced by
database triggers rather than by this UI, hourly verified backups.

Run: /opt/conda/bin/python -m streamlit run revision/survey_app/app.py
"""
import os
import re
import json
import hashlib
import streamlit as st

from schema import (EXERCISE, EXERCISE_GROUPS, GROUP_NOTES, PATIENT_LEVEL,
                    STAGE2, STAGE2_PATIENT, EMG_CHANNELS, EVALUATORS)
from auth import require_auth, issued_code_banner
from case_data import build_payload
from viewer import render_sync_viewer
from painmaps import safe_painmap
import sensors
import thumbs
import db

HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = json.load(open(os.path.join(HERE, "cases.json")))
# Dr. Lee (2026-08-12): 8 cases, not 10. The excluded pairs stay in cases.json
# so the selection is auditable; they are simply never queued or shown.
EXCLUDED_PAIRS = set(_DATA.get("excluded_pairs", []))
CASES = [c for c in _DATA["cases"] if c["pair_id"] not in EXCLUDED_PAIRS]
CASE_BY_ID = {c["case_id"]: c for c in CASES}

# The LYMCARE reveal is a second pass, OFF by default - see schema.py. When on,
# it runs only after every blinded step is locked.
SHOW_STAGE2 = os.environ.get("LYMCARE_STAGE2", "").lower() in ("1", "true", "on", "yes")

st.set_page_config(page_title="LYMCARE Evaluation", layout="wide")

# Gate BEFORE any patient media can render. Fails closed if no passcode is set.
# Returns the evaluator when they arrived on a personal link, else None.
# BEFORE the gate: require_auth() writes access events to the audit table, so the
# schema has to exist first. It did not, and the very first access against a new
# database was therefore never logged - the one event most worth having.
db.init()

IDENTITY = require_auth()

# Only a roster entry explicitly marked role="admin" may reach the results view,
# which can export every evaluator's answers. A shared-passcode session is NOT
# admin: the passcode is handed to reviewers.
IS_ADMIN = bool(IDENTITY and str(IDENTITY.get("role", "")).lower() == "admin")

# --------------------------------------------------------------------------- #
# Layout CSS.
# Two rules matter. The video cap: patient clips are portrait 480x640 and
# st.video fills its column, so a 500px column renders a 667px-tall video and
# pushes the first question ~850px down the page. And the sticky media column:
# 11 questions are taller than the media, so without it the reviewer scrolls the
# video off screen before answering. Both target stable selectors (the bare
# <video> tag, and Streamlit's data-testid) rather than generated class names.
# The sticky rule is a progressive enhancement - if a Streamlit upgrade changes
# the DOM it simply stops applying and the page still works.
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
  video {max-height: 34vh !important; width: auto !important; margin: 0 auto;
         display: block; border-radius: 6px;}
  section.main div.block-container {padding-top: 2.2rem; padding-bottom: 4rem;}
  div[role="radiogroup"] {gap: .15rem .9rem;}
  div[role="radiogroup"] label {font-size: .88rem;}
  .qcard {background: rgba(128,160,180,.07); border: 1px solid rgba(128,160,180,.18);
          border-radius: 10px; padding: 6px 16px 2px; margin-bottom: 9px;}
  .qgroup {font-size: .74rem; text-transform: uppercase; letter-spacing: .09em;
           color: #7f9bad; margin: 14px 0 6px; font-weight: 600;}
  .stepline {font-size: .82rem; color: #8fa8b8; letter-spacing: .02em;}
  .readback {background: rgba(128,160,180,.07); border: 1px solid rgba(128,160,180,.18);
             border-radius: 10px; padding: 10px 16px; font-size: .86rem;}
  .readback b {color: #cfe0ea;}
  .caveat {font-size: .78rem; color: #9aa8b2; line-height: 1.45;}
  /* Thumbnail navigator. The images are clipped to a consistent short strip so
     ten of them fit above the fold without pushing the case off screen. */
  .navstrip + div img, div[data-testid="stHorizontalBlock"] img.navthumb
     {border-radius: 5px;}
  .navstrip ~ div [data-testid="stImage"] img {max-height: 74px; object-fit: cover;
     width: 100%; border-radius: 5px;}
  .navstrip ~ div [data-testid="stImage"] {margin-bottom: 2px;}
  .steps {font-size: .78rem; color: #8fa8b8; margin: 2px 0 10px;}
  .steps .step {padding: 2px 8px; border-radius: 999px;
     background: rgba(128,160,180,.10); border: 1px solid rgba(128,160,180,.18);}
  .steps .step.active {background: rgba(43,127,184,.20); color: #cfe6f5;
     border-color: rgba(43,127,184,.45); font-weight: 600;}
  .steps .step.done {color: #86b79a;}
  .steps .sep {padding: 0 6px; opacity: .5;}
  .pickcard {padding: 4px 2px 6px; line-height: 1.35;}
  .pickcard .small {font-size: .76rem; color: #8fa8b8;}
  /* Colour-coded progress bar: one segment per step, grouped by patient.
     Colour is never the only cue - the caption underneath states the counts,
     every segment carries a title, and the shapes differ (the current step is
     taller). That keeps it readable for a colour-blind reviewer. */
  .pbar {display: flex; gap: 7px; align-items: flex-end; margin: 2px 0 6px;}
  .pbar .grp {display: flex; gap: 2px; flex: 1;}
  .pbar i {flex: 1; height: 8px; border-radius: 2px; display: block;
     background: rgba(128,160,180,.16); border: 1px solid rgba(128,160,180,.10);}
  .pbar i.done {background: #3f9b6d; border-color: #3f9b6d;}
  .pbar i.now  {background: #2b7fb8; border-color: #6fb6e6; height: 13px;
     box-shadow: 0 0 0 1px rgba(43,127,184,.35);}
  .pbar i.part {background: rgba(63,155,109,.35); border-color: rgba(63,155,109,.5);}
  .plegend {font-size: .72rem; color: #8fa8b8; margin: -2px 0 8px;}
  .plegend b {font-weight: 600;}
  .plegend .k {display: inline-block; width: 9px; height: 9px; border-radius: 2px;
     margin: 0 4px 0 12px; vertical-align: -1px;}
  .plegend .k:first-child {margin-left: 0;}
  .k.done {background: #3f9b6d;} .k.now {background: #2b7fb8;}
  .k.todo {background: rgba(128,160,180,.22);}
  .pill {display: inline-block; font-size: .70rem; padding: 1px 7px;
     border-radius: 999px; border: 1px solid transparent;}
  .pill.done {background: rgba(63,155,109,.18); color: #86c9a3;
     border-color: rgba(63,155,109,.40);}
  .pill.part {background: rgba(214,158,46,.16); color: #e0b45f;
     border-color: rgba(214,158,46,.40);}
  .pill.todo {background: rgba(128,160,180,.12); color: #93a6b3;
     border-color: rgba(128,160,180,.25);}
  /* Keep the media beside the questions instead of scrolling away above them. */
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child
    {position: sticky; top: .5rem; align-self: flex-start;}
  /* ---------------- phone layout (Dr. Lee's team evaluates on phones too).
     Streamlit already stacks st.columns vertically below ~640px; these rules
     fix what stacking alone doesn't: the sticky media column would pin the
     videos OVER the questions, the 8-thumbnail navigator becomes eight
     screen-tall cards, and the desktop-sized radio labels are poor tap
     targets. Same stable selectors as above. ---------------- */
  @media (max-width: 704px) {
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child
      {position: static;}
    video {max-height: 38vh !important; max-width: 100% !important;}
    section.main div.block-container
      {padding-left: .7rem; padding-right: .7rem; padding-top: 1.2rem;}
    /* navigator: the only horizontal block with 8 columns is the patient
       strip. On phones its stacked thumbnails each fill the screen, so the
       strip becomes a compact 4x2 grid of patient buttons - thumbnails and
       status pills hidden (the sidebar picker carries full status). :has()
       is supported by every phone browser this study can meet. */
    div[data-testid="stHorizontalBlock"]:has(
        > div[data-testid="stColumn"]:nth-child(8))
      {display: grid !important; grid-template-columns: repeat(4, 1fr);
       gap: 4px;}
    div[data-testid="stHorizontalBlock"]:has(
        > div[data-testid="stColumn"]:nth-child(8))
        [data-testid="stImage"] {display: none;}
    div[data-testid="stHorizontalBlock"]:has(
        > div[data-testid="stColumn"]:nth-child(8)) .pill {display: none;}
    div[data-testid="stHorizontalBlock"]:has(
        > div[data-testid="stColumn"]:nth-child(8)) button
      {padding: 2px 4px; font-size: .78rem;}
    div[role="radiogroup"] label
      {font-size: .95rem; padding: 6px 2px; min-height: 34px;}
    div[role="radiogroup"] {gap: .25rem 1rem;}
    .qcard {padding: 6px 10px 4px;}
    .pbar {gap: 4px;}
    .stepline, .plegend {font-size: .70rem;}
    h3 {font-size: 1.05rem !important;}
  }
</style>
""", unsafe_allow_html=True)

load = db.load             # immutable rows - legacy renderers only


@st.cache_data(show_spinner=False, max_entries=64)
def _draft_set(ev):
    """One query per rerun instead of one per queue step. Cleared explicitly
    after every draft write - a stale entry here would mis-route navigation."""
    return db.draft_set(ev)


def done(ev, case_id, stage):
    """A section counts as done when a DRAFT exists. Drafts are only ever
    written complete (the form validates first) and stay editable until the
    reviewer's final submission - `done` here means "answered", not "locked"
    (Dr. Lee's point 9, 2026-08-15)."""
    return (case_id, stage) in _draft_set(ev)


@st.cache_data(show_spinner=False, max_entries=4)
def get_payload(case_id):
    """Build (and cache) the synchronized viewer payload. Videos are base64-inlined,
    so this is expensive - cache per case and keep only a few in memory."""
    return build_payload(CASE_BY_ID[case_id])


@st.cache_data(show_spinner=False, max_entries=64)
def get_snapshots(case_id):
    """Static sensor plots for one case. Drawn once, then read from disk - the
    figures never change, so the cost is paid by the first reviewer to reach a
    case and by nobody afterwards.

    This deliberately does NOT reuse get_payload(): that inlines both videos as
    base64 and would hold ~10 MB per case in memory for plots that need only the
    numeric series."""
    return sensors.build_all(build_payload(CASE_BY_ID[case_id]), case_id)


def _snap(path, caption):
    """One sensor snapshot with the caveat that governs how it may be read."""
    if path and os.path.exists(path):
        st.image(path, use_container_width=True)
        st.markdown(f'<div class="caveat">{caption}</div>',
                    unsafe_allow_html=True)
    else:
        st.caption("Not available for this case.")


# --------------------------------------------------------------------------- #
# the queue
# --------------------------------------------------------------------------- #
_TS = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def recorded_at(case):
    """When this trial was recorded, from the video filename. Used to order a
    patient's two exercises."""
    m = _TS.search(os.path.basename(case.get("video") or ""))
    return "".join(m.groups()) if m else ""


def build_queue():
    """The evaluation order. Each step is (kind, record_id, stage, pair_id,
    arms). THREE steps per patient (Dr. Lee's 2026-08-15 restructure): both
    exercises are rated, each against its own expert reference, then one
    patient-level section carries the post-session pain items and the
    cross-exercise comparison.

    Arms are ordered by WHEN THEY WERE RECORDED, not by the `arm` letter -
    Exercise 1/2 always mean the order the patient performed them. The old
    `rated` flags in cases.json are obsolete under this design (every arm is
    rated) and are ignored.

    Presentation order is not counterbalanced against the hidden label; the
    exact split is reported by analyze_agreement.py so it can be stated in the
    paper."""
    pairs = sorted({c["pair_id"] for c in CASES})
    arms_of = {p: sorted([c for c in CASES if c["pair_id"] == p],
                         key=lambda c: (recorded_at(c), c["arm"]))
               for p in pairs}
    q = []
    for p in pairs:
        q.append(("exercise", arms_of[p][0]["case_id"], "exercise", p, arms_of[p]))
        q.append(("exercise", arms_of[p][1]["case_id"], "exercise", p, arms_of[p]))
        q.append(("patient", p, "patient", p, arms_of[p]))
    blind = len(q)
    if SHOW_STAGE2:
        # Appended AFTER every blinded step, never interleaved: a LYMCARE reveal
        # for patient 1 must not be able to reach patient 2's blinded ratings.
        for p in pairs:
            q.append(("stage2", arms_of[p][0]["case_id"], "stage2", p, arms_of[p]))
    return q, pairs, blind, arms_of


QUEUE, PAIRS, N_BLIND, ARMS_OF = build_queue()


def _required(questions):
    """Optional free-text items do not count towards the reviewer's total - the
    progress figure should mean "answers you must give", not "boxes on screen"."""
    return len([q for q in questions if q[2] != "text"])


# BOTH exercises are rated per patient (2026-08-15), plus one patient-level
# section: 8 + 8 + 3 = 19 required answers per patient, 152 in total.
TOTAL_ANSWERS = (2 * _required(EXERCISE) + _required(PATIENT_LEVEL)) * len(PAIRS)
if SHOW_STAGE2:
    TOTAL_ANSWERS += (_required(STAGE2) + _required(STAGE2_PATIENT)) * len(PAIRS)

N_PER_ANSWER = {"exercise": _required(EXERCISE),
                "patient": _required(PATIENT_LEVEL),
                "stage2": _required(STAGE2)}


def first_open(ev, pair_id=None):
    """Index of the first step this evaluator has not answered yet.

    With `pair_id`, the first unanswered step WITHIN that patient. The
    reviewer chooses the patient; the app proposes the next step within it
    (Exercise 1, Exercise 2, then the patient-level section), and every
    answered section stays editable until final submission."""
    for i, (kind, rid, stage, pid, arms) in enumerate(QUEUE):
        if pair_id is not None and pid != pair_id:
            continue
        if not done(ev, rid, stage):
            return i
    return len(QUEUE)


def pair_status(ev, pid):
    """(locked, total) steps for one patient."""
    steps = [(rid, stage) for k, rid, stage, p, a in QUEUE if p == pid]
    return sum(1 for rid, stage in steps if done(ev, rid, stage)), len(steps)


def next_incomplete(ev, after=None):
    """The next patient with unfinished steps, wrapping from `after`."""
    order = PAIRS if after is None else (
        PAIRS[PAIRS.index(after) + 1:] + PAIRS[:PAIRS.index(after) + 1])
    for p in order:
        d, t = pair_status(ev, p)
        if d < t:
            return p
    return None


def resume_pair(ev):
    """Where a session with no navigation state should land: the patient the
    reviewer most recently worked on, IF that patient is unfinished; otherwise
    the next incomplete patient after it, in order. A fresh websocket session
    (page reload, connection drop) used to fall back to the first incomplete
    patient - so a reviewer working on Patient 3 was thrown back to Patient 1,
    which Dr. Lee reported as the survey flow being wrong (2026-08-15)."""
    last = db.last_draft(ev)
    if last:
        rid, stage = last
        pid = rid if stage == "patient" else \
            CASE_BY_ID.get(rid, {}).get("pair_id")
        if pid in PAIRS:
            d, t = pair_status(ev, pid)
            if d < t:
                return pid
            return next_incomplete(ev, pid)
    return next_incomplete(ev)


def answers_locked(ev):
    n = sum(N_PER_ANSWER[k] for k, rid, sg, p, a in QUEUE if done(ev, rid, sg))
    if SHOW_STAGE2:
        n += sum(len(STAGE2_PATIENT) for p in PAIRS if done(ev, p, "stage2_patient"))
    return n


# --------------------------------------------------------------------------- #
# form widgets
# --------------------------------------------------------------------------- #
def ask(q, prefix, current=None):
    """Render one question. Returns (label, value, required).

    Likert and short choice lists are horizontal radios: every option is visible
    and answering costs one click, which matters when a reviewer does this 150+
    times. Long option lists fall back to a vertical radio for the same reason -
    a selectbox would cost two clicks and hide the options until opened.

    `current` prefills the widget from a saved draft, so reopening an answered
    section shows the reviewer their own answers, editable."""
    key, label, qtype, opts = q
    wkey = f"{prefix}__{key}"
    if qtype in ("likert", "choice", "choice_v"):
        st.markdown(f"**{label}**")
        idx = opts.index(current) if current in opts else None
        return label, st.radio(label, opts, index=idx, key=wkey,
                               horizontal=(qtype != "choice_v"),
                               label_visibility="collapsed"), True
    if qtype == "multi":
        dflt = [v for v in (current or []) if v in opts]
        return label, st.multiselect(label, opts, default=dflt, key=wkey,
                                     max_selections=3), True
    return label, st.text_input(label, value=current or "", key=wkey), False


def render_form(groups, evaluator, case_id, stage, submit_label,
                meta=None, extra=None, extra_id=None, extra_stage=None,
                note=False, note_label=""):
    """Render one form. `groups` is [(heading, [question, ...]), ...]; a heading
    of "" renders no heading.

    `meta` is written into the stored payload after validation - it records
    things the reviewer is not asked but the analysis needs, such as which
    case_id was presented as "Exercise 1".

    `extra` is an optional block of PER-PATIENT questions saved under their own
    key, so the reviewer still submits everything in a single action.
    """
    scope = wid(evaluator, case_id, stage)
    with st.form(scope):
        answers, required = {}, {}
        for heading, questions in groups:
            if heading:
                st.markdown(f'<div class="qgroup">{heading}</div>',
                            unsafe_allow_html=True)
                # Dr. Lee: "One additional instruction should appear directly
                # above Questions 7-8" - the group note, in the form itself.
                if GROUP_NOTES.get(heading):
                    st.markdown(f'<div class="caveat">{GROUP_NOTES[heading]}'
                                '</div>', unsafe_allow_html=True)
            for q in questions:
                st.markdown('<div class="qcard">', unsafe_allow_html=True)
                label, val, req = ask(q, scope)
                answers[q[0]] = {"label": label, "value": val}
                required[q[0]] = req
                st.markdown('</div>', unsafe_allow_html=True)

        extra_answers = {}
        if extra:
            st.markdown("---")
            st.caption("Asked once for this patient, not for every exercise.")
            for q in extra:
                label, val, req = ask(q, wid(evaluator, extra_id, extra_stage))
                extra_answers[q[0]] = {"label": label, "value": val}
                required[f"x_{q[0]}"] = req

        note_txt = ""
        if note:
            note_txt = st.text_area(note_label or "Free-text comment (optional)",
                                    key=f"note_{scope}", height=80)
        submitted = st.form_submit_button(submit_label, type="primary",
                                          use_container_width=True)
    if submitted:
        missing = [a["label"] for k, a in answers.items()
                   if required.get(k) and a["value"] in (None, [], "")]
        missing += [a["label"] for k, a in extra_answers.items()
                    if required.get(f"x_{k}") and a["value"] in (None, [], "")]
        if missing:
            st.error("Please answer all required questions: "
                     + "; ".join(m.split("—")[0].strip() for m in missing[:4])
                     + (" …" if len(missing) > 4 else ""))
            return False
        if extra_answers:
            extra_answers["_note"] = note_txt
            try:
                db.save(evaluator, extra_id, extra_stage, extra_answers)
            except db.AlreadyLocked:
                pass                    # already answered for this patient - fine
            note_txt = ""               # free text belongs to the per-patient record
        if meta:
            answers.update(meta)
        answers["_note"] = note_txt
        try:
            db.save(evaluator, case_id, stage, answers)
        except db.AlreadyLocked:
            # Two tabs, a double-click, or a stale page. The stored answer wins;
            # nothing is overwritten. Show what is on record rather than an error.
            st.warning("A response for this was already submitted and locked. "
                       "Your earlier answer is what counts — nothing was changed.")
            st.rerun()
            return False
        st.rerun()
    return False


def show_locked(evaluator, case_id, stage):
    data = load(evaluator, case_id, stage) or {}
    st.caption(f"Locked {data.get('_submitted_utc','')} UTC — cannot be edited.")
    for k, v in data.items():
        # presented_exercise_* hold internal case ids, recorded for the analysis.
        # They are not answers and must not be printed back to the reviewer:
        # case numbers encode the ranking in cases.json.
        if k.startswith("presented_"):
            continue
        if k.startswith("_"):
            if k == "_note" and v:
                st.write(f"**Note:** {v}")
        elif isinstance(v, dict):
            st.write(f"**{v['label']}** → {v['value']}")


# --------------------------------------------------------------------------- #
# media
# --------------------------------------------------------------------------- #
def media(path, kind="video", play=False, end=None):
    """Videos autoplay muted on loop when `play` is set: a reviewer working
    through 20 cases should not have to press play 40 times. Browsers only allow
    autoplay when muted, and these clips carry no audio of interest.

    `end` exists because the rated exercise's video appears TWICE on the one
    patient page - in the media column and again in the side-by-side comparison.
    Streamlit derives an autoplaying video's element ID from its parameters
    (st.video has no key argument in 1.45), so two identical calls collide with
    StreamlitDuplicateElementId. Passing an end_time far beyond any clip's
    length on the comparison copy changes nothing the viewer can see (times are
    whole seconds - sub-second start offsets round back to 0) but makes the ID
    unique."""
    if path and os.path.exists(path):
        if kind == "video":
            st.video(path, loop=play, autoplay=play, muted=play, end_time=end)
        else:
            st.image(path)
    else:
        st.warning(f"{kind} not available")


# Displayed width of the pain map, in pixels. Drawn at a fixed size rather than
# at the column width: the map is a body diagram with a few shaded regions, it
# carries no fine detail that needs 500px, and at column width it made the media
# column taller than the screen. A larger view is one click away for anyone who
# wants to look closely.
DISPLAY_W = 300


def painmap(path):
    """Pain maps are shown from a sanitized copy, never the source file.

    The source PNGs carry a burned-in header naming the patient AND stating a
    pain severity - the reviewer is asked to rate how concerning the pain is, so
    the raw image hands them the answer. See painmaps.py. If a map cannot be
    sanitized it is not shown at all; the original is never a fallback."""
    safe = safe_painmap(path)
    if not safe:
        st.warning("Pain map unavailable for this case.")
        return
    st.image(safe, width=DISPLAY_W)
    with st.expander("Enlarge pain map"):
        st.image(safe, use_container_width=True)


def wid(*parts):
    """Opaque, stable widget-key component.

    Streamlit transmits every widget's key to the browser as part of its id, so
    building keys out of raw case identifiers put CASE-02 into the page state on
    every blinded screen. Case numbers in cases.json encode the ranking,
    which makes that a complete disclosure of the label to anyone reading the
    websocket frames or handed the page state. Hashing
    keeps keys stable and unique while carrying no information."""
    raw = "::".join(str(p) for p in parts)
    return hashlib.sha256(f"lymcare-widget::{raw}".encode()).hexdigest()[:14]


def _brief_instruction(text):
    """The MOVEMENT, in one line: the numbered steps plus the prescribed dose.

    Not the opening sentence - that is a lymphatic-physiology rationale ("Clasp
    and Spread stretches the shoulders and chest, promoting lymph movement…"),
    which tells a reviewer nothing about what the patient was asked to do. Q3
    asks how far the movement deviates from the reference and Q6 asks about
    consistency across repetitions, so the steps and the rep count are the part
    that has to be on screen."""
    steps, dose = [], []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if line[:1].isdigit():
            steps.append(line.split(".", 1)[-1].strip())
        elif line.lower().startswith(("repeat", "hold")):
            dose.append(line.rstrip("."))
    out = " ".join(steps)
    if dose:
        out = (out + " " if out else "") + " · ".join(dose) + "."
    return out


def expert_video_path(exercise_key):
    from case_data import EXPERT_VIDEO, GT_DIR
    name = EXPERT_VIDEO.get(exercise_key)
    return os.path.join(GT_DIR, name) if name else None


# --------------------------------------------------------------------------- #
# step screens - media left (sticky), questions right
# --------------------------------------------------------------------------- #
def _case_media(case):
    """One exercise's media column: expert + patient videos, brief instruction,
    and the sensor snapshots ONE AT A TIME in tabs. The pain map is NOT here -
    it is a post-session report and lives on the patient-level page
    (Dr. Lee's point 5, 2026-08-15). Expert reference sits first (her point 8:
    keep the reference persistent and primary)."""
    cid = case["case_id"]
    with st.container():
        v1, v2 = st.columns(2)
        with v1:
            st.caption("**Expert reference — intended performance**")
            media(expert_video_path(case["exercise_key"]), "video", play=True)
        with v2:
            st.caption("**Patient**")
            media(case["video"], "video", play=True)

        # She asked for "exercise name and brief instruction". The name is the
        # page heading; the stored instruction is a full protocol, so the movement
        # and dose go inline and the rest stays one click away.
        brief = _brief_instruction(case["instruction"])
        if brief:
            st.markdown(f'<div class="caveat"><b>Intended performance:</b> '
                        f'{brief}</div>', unsafe_allow_html=True)

        # Tabs, not a stack: one visualization at a time (Dr. Lee's point 2 -
        # four at once overwhelms and can bias one judgement with information
        # meant for another). Joint angles / Wrist path inform the Movement
        # questions; Muscle activity informs the EMG question.
        t_ang, t_wrist, t_emg = st.tabs(
            ["Joint angles", "Wrist path", "Muscle activity"])
        snaps = get_snapshots(cid)
        with t_ang:
            _snap(snaps.get("angles"),
                  "Joint angle across the trial, patient against the expert "
                  "reference. Horizontal axis is fraction of the trial, not "
                  "seconds — the streams have no shared clock, so this shows the "
                  "shape of the whole trial and not what happened at a given "
                  "moment.")
        with t_wrist:
            _snap(snaps.get("wrist"),
                  "Wrist path, centred on the mid-shoulder and scaled by shoulder "
                  "width, so it is comparable despite differences in camera "
                  "distance.")
        with t_emg:
            _snap(snaps.get("emg"),
                  "Relative muscle activation only. MVIC was not collected and "
                  "each trial is normalised to its OWN peak, so an amplitude "
                  "cannot be called high, low or abnormal, and heights cannot be "
                  "compared between this patient's two exercises or between "
                  "people. Judge only the PATTERN — when each muscle switches on "
                  "and off, and how the two sides relate — never the height of a "
                  "trace.")

        with st.expander("Full exercise instruction given to the patient"):
            st.text(case["instruction"])


def draft_form(groups, ev, rid, stage, submit_label, meta=None,
               note_label=None, seed=None):
    """One section as a form backed by an editable DRAFT (Dr. Lee's point 9:
    answers stay editable until the reviewer's final submission). Prefills
    from the saved draft, validates that every required question is answered
    (N/A counts as an answer), then upserts. Returns True when a draft was
    saved this run, so the caller can advance.

    `seed` prefills a section that has no draft of its own yet from another
    section's answers - Dr. Lee (2026-08-16): "To save time when evaluating
    the second exercise, copy the answers from the first exercise." The
    reviewer's own draft, once saved, always wins over the seed."""
    saved = db.load_draft(ev, rid, stage)
    if saved is None and seed:
        saved = seed
    saved = saved or {}
    scope = wid(ev, rid, stage)
    final = db.is_final(ev)
    with st.form(scope, border=False):
        answers, required = {}, {}
        for heading, questions in groups:
            if heading:
                st.markdown(f'<div class="qgroup">{heading}</div>',
                            unsafe_allow_html=True)
                if GROUP_NOTES.get(heading):
                    st.markdown(f'<div class="caveat">{GROUP_NOTES[heading]}'
                                '</div>', unsafe_allow_html=True)
            for q in questions:
                st.markdown('<div class="qcard">', unsafe_allow_html=True)
                cur = saved.get(q[0], {})
                label, val, req = ask(q, scope,
                                      current=cur.get("value")
                                      if isinstance(cur, dict) else None)
                answers[q[0]] = {"label": label, "value": val}
                required[q[0]] = req
                st.markdown('</div>', unsafe_allow_html=True)
        note_txt = ""
        if note_label is not None:
            note_txt = st.text_area(note_label, value=saved.get("_note") or "",
                                    key=f"note_{scope}", height=80)
        submitted = st.form_submit_button(submit_label, type="primary",
                                          use_container_width=True,
                                          disabled=final)
    if not submitted or final:
        return False
    missing = [a["label"] for k, a in answers.items()
               if required.get(k) and a["value"] in (None, [], "")]
    if missing:
        st.error("Please answer all required questions (N/A is an answer): "
                 + "; ".join(m.split("—")[0].strip() for m in missing[:4])
                 + (" …" if len(missing) > 4 else ""))
        return False
    if meta:
        answers.update(meta)
    answers["_note"] = note_txt
    try:
        db.save_draft(ev, rid, stage, answers)
    except db.AlreadyLocked:
        st.warning("Your responses have already been finally submitted — "
                   "they can no longer be edited.")
        return False
    _draft_set.clear()
    return True


def show_draft(ev, rid, stage):
    """Read-back of one saved section, mirroring show_locked for drafts."""
    data = db.load_draft(ev, rid, stage) or {}
    for k, v in data.items():
        if k.startswith("presented_"):
            continue
        if k.startswith("_"):
            if k == "_note" and v:
                st.write(f"**Note:** {v}")
        elif isinstance(v, dict):
            st.write(f"**{v['label']}** → {v['value']}")


def _compare_videos(pid, arms):
    """The two exercise videos side by side, in recording order, each labelled
    with the reference it should be judged against (Dr. Lee's point 1: label
    the exercises so nobody directly compares the motions themselves)."""
    st.caption("The patient performed TWO different exercises in this "
               "session, shown in the order they were performed. Each was "
               "rated against its OWN expert reference; the comparison "
               "question below asks about relative performance, not about "
               "comparing the movements directly.")
    c1, c2 = st.columns(2, gap="medium")
    for col, num, ex in ((c1, 1, arms[0]), (c2, 2, arms[1])):
        with col:
            st.markdown(f'**Exercise {num} — {ex["exercise"]}**')
            st.caption(f"Compare with its own {ex['exercise']} reference")
            media(ex["video"], "video", play=True)


def _compare_meta(pid, arms):
    """Which case_id was shown as which exercise is not something the reviewer
    is asked, but without it "Exercise 1" is meaningless in the exported CSV.
    The recorded times go in too, so the analysis can confirm the presentation
    order rather than trust it."""
    return {"presented_exercise_1": {"label": "Case presented as Exercise 1",
                                     "value": arms[0]["case_id"]},
            "presented_exercise_2": {"label": "Case presented as Exercise 2",
                                     "value": arms[1]["case_id"]},
            "recorded_1": {"label": "Exercise 1 recorded at",
                           "value": recorded_at(arms[0])},
            "recorded_2": {"label": "Exercise 2 recorded at",
                           "value": recorded_at(arms[1])}}


def exercise_page(ev, case, arms):
    """One exercise, rated against ITS expert reference. Both of a patient's
    exercises get this page (Dr. Lee's 2026-08-15 restructure). For the
    SECOND exercise the form starts pre-filled with the first exercise's
    answers (Dr. Lee, 2026-08-16: "copy the answers from the first exercise
    to the second exercise. Ask users to review the copied answers and modify
    them only if they observe any differences") - and the payload records the
    copy, so the analysis knows Exercise-2 ratings were anchored on
    Exercise 1's. Returns True when the section was saved this run."""
    seed = meta = None
    if (case["case_id"] == arms[1]["case_id"]
            and not done(ev, case["case_id"], "exercise")):
        first = db.load_draft(ev, arms[0]["case_id"], "exercise")
        if first:
            seed = first
            meta = {"prefilled_from": {
                "label": "Answers pre-copied from the first exercise",
                "value": arms[0]["case_id"]}}
    left, right = st.columns([1.06, 1], gap="large")
    with left:
        _case_media(case)
    with right:
        if seed:
            st.info("⏱️ **To save time, your answers from Exercise 1 have "
                    "been copied below.** Please review each answer and "
                    "modify it only if you observe a difference in this "
                    "exercise.")
        st.caption("Rate this exercise on its own, against the expert "
                   "reference shown beside it. No LYMCARE output is shown. "
                   "You can revise these answers any time before your final "
                   "submission.")
        return draft_form(EXERCISE_GROUPS, ev, case["case_id"], "exercise",
                          "Save & continue", meta=meta, seed=seed)


def patient_level_page(ev, pid, arms):
    """The once-per-patient section, after both exercises: the post-session
    pain map with its questions, and the cross-exercise comparison. Pain sits
    HERE and not under each exercise because it is one post-session report
    (Dr. Lee's point 5). Returns True when saved."""
    st.caption("These questions are about this patient's session as a whole — "
               "they are asked once, after both exercises.")
    _compare_videos(pid, arms)
    st.markdown("#### Post-session pain map")
    pc1, pc2 = st.columns([1, 2], gap="large")
    with pc1:
        painmap(arms[0]["painmap"])
    with pc2:
        st.markdown(
            '<div class="caveat">Reported ONCE, after the whole session — it '
            'applies to the session as a whole and cannot be attributed to '
            'either exercise, or to any repetition or phase. Shaded areas '
            'show where pain was reported, not how intense it was.</div>',
            unsafe_allow_html=True)
    st.markdown("")
    return draft_form([("", PATIENT_LEVEL)], ev, pid, "patient",
                      "Save this patient", meta=_compare_meta(pid, arms),
                      note_label="Anything else about this patient? (optional)")


def stage2_step(ev, case, arms):
    """Optional second pass - the LYMCARE reveal. Reached only when
    LYMCARE_STAGE2 is set and every blinded step is already locked. One reveal
    per patient (the rated exercise), so the per-patient questions ride along
    with it."""
    cid = case["case_id"]
    pid = case["pair_id"]
    ask_patient = not done(ev, pid, "stage2_patient")

    left, right = st.columns([2.6, 1], gap="large")
    with right:
        st.markdown("###### After reviewing LYMCARE")
        render_form([("", STAGE2)], ev, cid, "stage2", "Submit & lock — next",
                    extra=STAGE2_PATIENT if ask_patient else None,
                    extra_id=pid, extra_stage="stage2_patient",
                    note=ask_patient,
                    note_label="Free-text comment for this patient (optional)")
        s2 = case["stage2"]
        if s2.get("gvhmr_incam") or s2.get("gvhmr_global"):
            with st.expander("GVHMR — 3D reconstruction"):
                st.caption("Model output shown for visualisation only — GVHMR is "
                           "not a ground-truth reference and has not been "
                           "validated against one here.")
                st.caption("In-camera mesh"); media(s2.get("gvhmr_incam"), "video")
                st.caption("World-grounded"); media(s2.get("gvhmr_global"), "video")
        else:
            st.caption("GVHMR 3D reconstruction is not available for this case.")
    with left:
        with st.spinner("Loading synchronized case data…"):
            payload = get_payload(cid)
        render_sync_viewer(payload)


# --------------------------------------------------------------------------- #
# admin / results
# --------------------------------------------------------------------------- #
BASE_URL = os.environ.get("LYMCARE_BASE_URL",
                          "https://example.org").rstrip("/")


def admin_view():
    st.header("📊 Results / completion")
    import pandas as pd
    s = db.stats()
    rows = db.all_responses()

    c1, c2, c3 = st.columns(3)
    c1.metric("Locked responses", s["responses"])
    c2.metric("Evaluators started", s["evaluators"])
    c3.metric("Database", f"{s['size_kb']} kB")
    st.caption(f"`{s['db_path']}` · last submission "
               f"{s['last_submission_utc'] or '—'} UTC · hourly verified backups")

    import evaluators as ev_roster
    accts = {a["id"]: a for a in db.accounts()}
    # Everyone who could have answered: roster links, self-registrations, and
    # the retired fixed ids (which may still own rows from earlier runs).
    ids = list(dict.fromkeys(ev_roster.known_ids() + list(accts) + EVALUATORS))
    prog = [{"evaluator": e,
             "name": accts[e]["name"] if e in accts else ev_roster.display_name(e),
             "how": ("registered" if e in accts else "roster link"),
             "role": accts[e]["role"] if e in accts else "",
             "steps": f"{sum(1 for k, r, sg, p, a in QUEUE if done(e, r, sg))} / {len(QUEUE)}",
             "answers": f"{answers_locked(e)} / {TOTAL_ANSWERS}",
             "final": "✓" if db.is_final(e) else ""}
            for e in ids]
    st.caption("Progress through the guided queue — `answers` counts editable "
               "drafts; `final` marks reviewers whose responses are locked")
    st.dataframe(pd.DataFrame(prog), use_container_width=True, hide_index=True)

    # No email channel exists in this study, so a forgotten access code has to be
    # resettable by hand. Resetting the CODE only - never the answers, which are
    # immutable, and never the id, which they are attached to.
    if accts:
        with st.expander("Reviewer accounts — resume links and code resets"):
            st.caption("Resume links are credentials. Send each one only to the "
                       "person it belongs to.")
            for a in accts.values():
                st.markdown(f"**{a['name']}** · `{a['id']}` · {a['role']} · "
                            f"joined {a['created_utc'][:10]}")
                st.code(f"{BASE_URL}/?k={db.token_of(a['id'])}", language=None)
                r1, r2 = st.columns([2, 1])
                new = r1.text_input("New access code", type="password",
                                    key=f"rc_{a['id']}", label_visibility="collapsed",
                                    placeholder="new access code")
                if r2.button("Reset code", key=f"rb_{a['id']}",
                             use_container_width=True):
                    try:
                        db.set_code(a["id"], new)
                        st.success(f"Access code reset for {a['name']}.")
                    except ValueError as e:
                        st.error(str(e))
                st.divider()

    if not rows:
        st.info("No responses submitted yet.")
    else:
        df = pd.DataFrame(rows)[["evaluator", "case_id", "stage", "submitted_utc"]]
        long = pd.DataFrame(db.export_long())
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Responses (long format, one row per answer)",
                           long.to_csv(index=False), "lymcare_responses_long.csv",
                           "text/csv", use_container_width=True)
        d2.download_button("⬇ Submissions (one row per response)",
                           df.to_csv(index=False), "lymcare_submissions.csv",
                           "text/csv", use_container_width=True)
        with st.expander("Raw submissions"):
            st.dataframe(df.sort_values("submitted_utc"), use_container_width=True)

    with st.expander("Audit log — rejected overwrites, migrations, resets"):
        a = db.audit_log()
        st.dataframe(pd.DataFrame(a), use_container_width=True) if a \
            else st.caption("No audit events.")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def progress_line(i, kind, pid, arms, ev):
    """Patient position. Dr. Lee (2026-08-13, twice): each case must READ as
    one section, so nothing here mentions steps or a step count - internally
    the queue still runs exercise-then-comparison, but that is sequencing
    within the section, not structure the reviewer should see."""
    pnum = PAIRS.index(pid) + 1
    phase = "" if i < N_BLIND else "LYMCARE review · "
    return (f'{phase}Patient {pnum} of {len(PAIRS)} &nbsp;·&nbsp; '
            f'{answers_locked(ev)} of {TOTAL_ANSWERS} responses completed')


def progress_bar(ev, i):
    """Colour-coded progress across the whole evaluation.

    ONE BLOCK PER PATIENT. It used to be one segment per queue step (two per
    patient), which - however the page itself was laid out - showed reviewers a
    two-part structure and read as "two sections per case" (Dr. Lee's screenshot,
    2026-08-13). A patient's block is complete only when everything for that
    patient is locked; a half-done patient shows as partial.

    Blocks are coloured by the evaluator's ACTUAL locked state, not by
    position, because the picker lets patients be done in any order: a queue-
    position bar would show a reviewer who started at patient 7 as 0% done.

    BLINDING: a block's title says only the patient number. Exercise names are
    deliberately absent - the strip spans all the patients and would otherwise
    name an exercise the reviewer has not reached."""
    cur_pid = QUEUE[i][3] if i < len(QUEUE) else None
    blocks = []
    n_done = 0
    for pi, pid in enumerate(PAIRS, start=1):
        d, t = pair_status(ev, pid)
        if d == t:
            n_done += 1
            cls, what = "done", "complete"
        elif pid == cur_pid:
            cls, what = "now", "you are here"
        elif d:
            cls, what = "part", "in progress"
        else:
            cls, what = "", "not started"
        blocks.append(f'<div class="grp"><i class="{cls}" '
                      f'title="Patient {pi} — {what}"></i></div>')

    st.markdown('<div class="pbar">' + "".join(blocks) + '</div>'
                f'<div class="plegend"><span class="k done"></span>'
                f'<b>{n_done}</b> complete<span class="k now"></span>current patient'
                f'<span class="k todo"></span><b>{len(PAIRS) - n_done}</b> to go'
                '&nbsp; · &nbsp;one block per patient</div>',
                unsafe_allow_html=True)


def _card_case(ev, pid):
    """Which case the patient's thumbnail should depict: the first-performed
    exercise. Both arms are rated under the 2026-08-15 design, so there is
    nothing to hide - but the strip stays one card per patient."""
    return ARMS_OF[pid][0]["case_id"]


def nav_strip(ev, current_pid):
    """Thumbnail navigator across the top of the page.

    ONE CARD PER PATIENT, not one per exercise. A strip of all 20 exercises would
    put a patient's two arms side by side on every screen, which is precisely
    what the 2026-08-11 redesign removed: it makes the ratings relative, and it
    lets a reviewer anchor on the other arm's exercise TYPE, which correlates
    with the hidden label in this sample. The card therefore shows only the
    exercise the click leads to, and the step strip below masks any exercise the
    reviewer has not reached yet."""
    st.markdown('<div class="navstrip">', unsafe_allow_html=True)
    cols = st.columns(len(PAIRS))
    for col, pid in zip(cols, PAIRS):
        with col:
            n = PAIRS.index(pid) + 1
            d, t = pair_status(ev, pid)
            tp = thumbs.thumb(CASE_BY_ID[_card_case(ev, pid)])
            if tp:
                st.image(tp, use_container_width=True)
            # No step counts on the badge ("1/2" read as two sections).
            cls, mark = (("done", "✓") if d == t else
                         ("part", "◐") if d else ("todo", "○"))
            st.markdown(f'<div style="text-align:center;margin:-2px 0 3px">'
                        f'<span class="pill {cls}">{mark}</span></div>',
                        unsafe_allow_html=True)
            if st.button(f"Patient {n}", key=f"nav_{pid}",
                         use_container_width=True,
                         type="primary" if pid == current_pid else "secondary"):
                st.session_state["_nav_apply"] = pid
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)


# step_strip was removed 2026-08-13: an "Exercise › Comparison" chip pair under
# the header presented every case as two parts, which Dr. Lee read as two
# sections regardless of the page's actual layout. Within-section state is
# already visible in the section itself (the ratings lock notice and the final
# question appearing at the bottom).


def patient_nav(ev):
    """Sidebar patient picker. Returns the selected pair_id.

    The OPTIONS are pair ids, which never change; only the labels change as work
    is completed. That matters: Streamlit hashes a widget's options into its
    identity, so a picker whose options were the labels would become a different
    widget every time a tick appeared and would silently reset to the first
    patient - which is exactly the bug that used to bounce reviewers back to case
    one after every submission."""
    def label(pid):
        d, t = pair_status(ev, pid)
        mark = "✓" if d == t else ("◐" if d else "·")
        return f"Patient {PAIRS.index(pid) + 1} of {len(PAIRS)}   {mark}"

    # Move on automatically once a patient is finished, but only when the
    # reviewer has not deliberately parked on one. A session with NO state
    # (fresh tab, reconnect) resumes at the most recently worked-on patient,
    # never at "the first incomplete one" (Dr. Lee, 2026-08-15: submitting on
    # Patient 3 must not bounce the survey back to Patient 1).
    cur = st.session_state.get("navpair")
    if cur not in PAIRS:
        st.session_state["navpair"] = resume_pair(ev) or PAIRS[0]
    elif (pair_status(ev, cur)[0] == pair_status(ev, cur)[1]
          and not st.session_state.get("_nav_pinned")):
        st.session_state["navpair"] = next_incomplete(ev, cur) or PAIRS[0]

    def _pin():
        st.session_state["_nav_pinned"] = True

    st.markdown("### Patients")
    sel = st.selectbox("Go to patient", PAIRS, format_func=label, key="navpair",
                       on_change=_pin, label_visibility="collapsed")
    d, t = pair_status(ev, sel)
    state = ("complete" if d == t else
             "in progress" if d else "not started")
    st.caption(f"This patient is {state}. You may work through the patients "
               "in any order — Exercise 1, Exercise 2, then the patient-level "
               "questions — and every answer stays editable until your final "
               "submission.")
    if st.session_state.get("_nav_pinned") and next_incomplete(ev):
        if st.button("Resume where I left off", use_container_width=True):
            # Deferred via _nav_apply: `navpair` is this selectbox's own key and
            # cannot be written once the widget exists in this run - doing so
            # raised StreamlitAPIException (Dr. Lee, 2026-08-14: error on first
            # click, works on the second).
            st.session_state["_nav_apply"] = next_incomplete(ev)
            st.session_state["_nav_apply_pin"] = False
            st.rerun()
    return sel


def _step_title(kind, rid, pid):
    if kind == "patient":
        return "Patient-level assessment"
    exnum = 1 if rid == ARMS_OF[pid][0]["case_id"] else 2
    return f"Exercise {exnum} — {CASE_BY_ID[rid]['exercise']}"


def patient_review_view(ev, pid):
    """Shown when a reviewer navigates to a patient whose three sections are
    all answered. Everything stays EDITABLE until final submission (Dr. Lee's
    point 9), so each section offers its answers and an Edit button."""
    n = PAIRS.index(pid) + 1
    st.markdown(f"### Patient {n} — all sections answered")
    final = db.is_final(ev)
    if final:
        st.info("Your responses have been finally submitted and can no longer "
                "be edited.")
    else:
        st.success("You can still revise any section below until you make "
                   "your final submission.")
    steps = [(k, r, sg) for k, r, sg, p, a in QUEUE if p == pid]
    for idx, (kind, rid, stage) in enumerate(steps):
        with st.expander(_step_title(kind, rid, pid)):
            show_draft(ev, rid, stage)
            if not final and st.button("✏️  Edit this section",
                                       key=f"edit_{pid}_{idx}"):
                st.session_state["_edit"] = (pid, kind, rid, stage)
                st.rerun()
    # The NEXT patient in order after this one (wrapping), never "the first
    # incomplete from the start" - that offered Patient 1 to someone who had
    # just finished Patient 3, which read as the flow jumping backwards.
    nxt = next_incomplete(ev, pid)
    if nxt:
        if st.button(f"Go to patient {PAIRS.index(nxt) + 1} →", type="primary"):
            # Deferred via _nav_apply - writing `navpair` here, after the
            # sidebar selectbox exists, raised StreamlitAPIException on the
            # first click (Dr. Lee, 2026-08-14).
            st.session_state["_nav_apply"] = nxt
            st.session_state["_nav_apply_pin"] = False
            st.rerun()


def picker(ev):
    """The home screen: choose which case to work on.

    The guided queue is still the default path - "Continue where I left off"
    is the primary button - but a reviewer who wants to pick is not fighting the
    app to do it. Only the patient is chosen; the app still chooses the step
    within a patient, so both exercises are rated before the comparison."""
    st.markdown("### Choose a case")
    st.caption("Pick any patient, in any order. Your place is kept in each one.")

    nxt = next_incomplete(ev)
    c1, c2 = st.columns([1, 2])
    with c1:
        if nxt and st.button("▶  Continue where I left off", type="primary",
                             use_container_width=True):
            st.session_state["_nav_apply"] = nxt
            st.session_state["_show_picker"] = False
            st.rerun()
    with c2:
        d = sum(pair_status(ev, p)[0] for p in PAIRS)
        t = sum(pair_status(ev, p)[1] for p in PAIRS)
        st.caption(f"{d} of {t} sections complete · {answers_locked(ev)} of "
                   f"{TOTAL_ANSWERS} responses completed")

    st.markdown("")
    per_row = 5
    for row_start in range(0, len(PAIRS), per_row):
        cols = st.columns(per_row)
        for col, pid in zip(cols, PAIRS[row_start:row_start + per_row]):
            with col:
                n = PAIRS.index(pid) + 1
                dn, tt = pair_status(ev, pid)
                tp = thumbs.thumb(CASE_BY_ID[_card_case(ev, pid)])
                if tp:
                    st.image(tp, use_container_width=True)
                cls, state = (("done", "✓ Complete") if dn == tt else
                              ("part", f"◐ In progress {dn}/{tt}") if dn else
                              ("todo", "○ Not started"))
                st.markdown(f'<div class="pickcard"><b>Patient {n}</b><br>'
                            f'<span class="pill {cls}">{state}</span></div>',
                            unsafe_allow_html=True)
                lbl = "Review" if dn == tt else ("Resume" if dn else "Start")
                if st.button(lbl, key=f"pick_{pid}", use_container_width=True):
                    st.session_state["_nav_apply"] = pid
                    st.session_state["_show_picker"] = False
                    st.rerun()


def briefing(ev):
    """Shown once, before the first step. Structure per Dr. Lee's 2026-08-15
    restructure: both exercises rated, one patient-level section, answers
    editable until final submission."""
    st.title("🩺 LYMCARE-v2 — Exercise Evaluation")
    # A freshly self-registered reviewer sees their issued evaluator number +
    # access code here, once - this is the first screen after registration.
    issued_code_banner()
    st.markdown(f"""
Thank you for taking part in this evaluation for the revision of our LYMCARE
journal paper.

- **{len(PAIRS)} de-identified patient cases**, each with **two TOLF
  exercises**
- **{_required(EXERCISE)} questions per exercise**, each exercise judged
  against its own expert reference
- **{_required(PATIENT_LEVEL)} patient-level questions** at the end of each
  case: post-session pain, and how the two exercises compare
- Estimated time: **30–40 minutes**, in as many sittings as you like

**What you will do**

For each exercise, compare the patient's performance with the **expert
reference**, using the exercise video and the joint-angle, wrist-path and EMG
views (one at a time, in tabs). You will rate range of motion, movement
pattern, compensation, smoothness, muscle activation, overall quality,
rehabilitation concern, and your confidence. After both exercises, a short
patient-level section shows the post-session pain map and asks how the two
exercises compare — each relative to its own reference.

**Please read this before starting**

- Judge each exercise **against its own expert reference video**, not against
  the patient's other exercise. The direct comparison is one separate question
  at the patient level.
- The pain map is reported **once, after the whole session**. It applies to
  the session as a whole and cannot be attributed to either exercise.
- EMG shows **relative** activation only. Judge the timing and symmetry of
  activation, not the height of the traces — heights are not comparable between
  exercises or between people.
- **N/A is a real answer.** If the available information does not let you
  assess something, choose N/A rather than guessing.
- The videos are **de-identified**: faces are pixelated and audio is removed.
  This is deliberate and does not affect what you are asked to judge.
- Your answers **stay editable** until you make your final submission at the
  end; after that they are locked.
- Progress saves as you go; close the tab whenever you like and return to the
  same link.
- Please evaluate each case **independently** and do not discuss your ratings
  with the other evaluators.

We greatly appreciate your time and help with this study.
""")
    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("Begin evaluation", type="primary",
                     use_container_width=True):
            st.session_state["_briefed"] = True
            st.rerun()
    with b2:
        if st.button("Choose a case myself", use_container_width=True):
            st.session_state["_briefed"] = True
            st.session_state["_show_picker"] = True
            st.rerun()


def finish_view(ev):
    """Every section is answered. One editable review, then the single FINAL
    submission that locks everything (Dr. Lee's point 9: editable until final
    completion; the integrity guarantee now applies from this moment on)."""
    st.title("🩺 LYMCARE-v2 — Exercise Evaluation")
    if db.is_final(ev):
        if st.session_state.pop("_just_final", False):
            st.balloons()
        st.success(f"Final submission received — {answers_locked(ev)} "
                   "responses are locked. Thank you for your time and "
                   "expertise!")
        with st.expander("Review your submitted answers"):
            for pid in PAIRS:
                pnum = PAIRS.index(pid) + 1
                for kind, rid, stage, p, arms in QUEUE:
                    if p != pid:
                        continue
                    st.markdown(f"**Patient {pnum} — "
                                f"{_step_title(kind, rid, pid)}**")
                    show_draft(ev, rid, stage)
                    st.divider()
        return

    st.success(f"All {TOTAL_ANSWERS} responses are completed. Everything is "
               "still editable — review below, then make your final "
               "submission.")
    for pid in PAIRS:
        pnum = PAIRS.index(pid) + 1
        steps = [(k, r, sg) for k, r, sg, p, a in QUEUE if p == pid]
        with st.expander(f"Patient {pnum}"):
            for idx, (kind, rid, stage) in enumerate(steps):
                st.markdown(f"**{_step_title(kind, rid, pid)}**")
                show_draft(ev, rid, stage)
                if st.button("✏️  Edit this section",
                             key=f"fedit_{pid}_{idx}"):
                    st.session_state["_edit"] = (pid, kind, rid, stage)
                    st.rerun()
                st.divider()
    st.warning("After the final submission your answers are locked and can "
               "no longer be changed.")
    if st.button("✅  Submit all my responses — final", type="primary",
                 use_container_width=True):
        db.finalize(ev)
        _draft_set.clear()
        st.session_state["_just_final"] = True
        st.rerun()


def main():
    # A click in the thumbnail strip records its intent in _nav_apply rather than
    # writing to `navpair` directly. `navpair` is bound to the sidebar selectbox,
    # and Streamlit refuses to let a widget's value be set once that widget has
    # been created - and the strip is rendered after the sidebar. Applying it
    # here, at the top of the next run, is the one point where it is legal.
    req = st.session_state.pop("_nav_apply", None)
    pin = st.session_state.pop("_nav_apply_pin", True)
    if req in PAIRS:
        st.session_state["navpair"] = req
        # Thumbnail clicks pin (the reviewer chose a patient); "Go to patient
        # N →" / "Resume" pass pin=False so auto-advance keeps working.
        st.session_state["_nav_pinned"] = pin

    with st.sidebar:
        st.markdown("### Evaluator")
        # require_auth() always resolves an identity now - a roster link, or a
        # name the reviewer registered themselves. The old "pick your name from
        # a dropdown" fallback is gone: it was the one path where two people
        # could choose the same entry, and the second person's submissions were
        # then rejected as AlreadyLocked and silently lost.
        ev = IDENTITY["id"]
        st.markdown(f"**{IDENTITY.get('name') or ev}**")
        st.caption(f"signed in · `{ev}`")
        if ev.startswith("rev_"):
            # Self-registered (anonymous) reviewer: the number is the identity,
            # so make sure they know it is what brings them back.
            st.caption("Your evaluator number + access code signs you in from "
                       "any device. Bookmarking this page also works.")
        if st.button("Sign out", use_container_width=True):
            for k in ("_authed", "_evaluator", "_evaluator_name",
                      "_evaluator_role", "_briefed", "_new_code"):
                st.session_state.pop(k, None)
            st.query_params.clear()
            st.rerun()
        st.caption("Please do not confer with the other evaluators. "
                   "Evaluate independently.")
        st.divider()
        # The results view exports EVERY evaluator's answers. Offering it to
        # reviewers broke the independence the whole design rests on: any
        # clinician could read the other clinicians' ratings mid-queue. It is
        # now restricted to roster entries with role "admin".
        admin = (st.toggle("Results / admin", key="admin")
                 if IS_ADMIN else False)
        st.caption("Answers stay editable until your final submission.")
        st.caption(f"Progress saves automatically — {answers_locked(ev)} of "
                   f"{TOTAL_ANSWERS} responses completed. You can close this "
                   "tab and return to the same link at any time.")
        st.divider()
        nav_pair = patient_nav(ev)

    if admin:
        if not IS_ADMIN:                       # defence in depth
            st.error("The results view is restricted to study administrators.")
            return
        admin_view(); return

    # The briefing used to render only on the "choose your name" screen, which a
    # reviewer arriving on a personal link never sees - so the people the study
    # depends on were the only ones who never read the instructions.
    if answers_locked(ev) == 0 and not st.session_state.get("_briefed"):
        briefing(ev)
        return

    if st.session_state.get("_show_picker"):
        picker(ev); return

    # A section reopened for editing from a review screen takes precedence
    # over the guided queue.
    edit = st.session_state.get("_edit")
    if edit and not db.is_final(ev):
        pid, kind, rid, stage = edit
        arms = ARMS_OF[pid]
        n = PAIRS.index(pid) + 1
        st.markdown(f"### Editing — Patient {n} of {len(PAIRS)} · "
                    f"{_step_title(kind, rid, pid)}")
        if st.button("← Back without saving"):
            st.session_state.pop("_edit", None)
            st.rerun()
        saved = (exercise_page(ev, CASE_BY_ID[rid], arms)
                 if kind == "exercise"
                 else patient_level_page(ev, pid, arms))
        if saved:
            st.session_state.pop("_edit", None)
            st.rerun()
        return

    # Reviewer picks the patient; the app proposes the next step within it.
    i = first_open(ev, nav_pair)
    if nav_pair and i >= len(QUEUE) and next_incomplete(ev):
        patient_review_view(ev, nav_pair); return

    if i >= len(QUEUE):
        finish_view(ev); return

    kind, rid, stage, pid, arms = QUEUE[i]

    nav_strip(ev, pid)
    if st.button("⊞  All cases", key="open_picker"):
        st.session_state["_show_picker"] = True
        st.rerun()
    progress_bar(ev, i)
    st.markdown(f'<div class="stepline">{progress_line(i, kind, pid, arms, ev)}'
                f'</div>', unsafe_allow_html=True)

    n = PAIRS.index(pid) + 1
    if kind in ("exercise", "patient"):
        st.markdown(f"### Patient {n} of {len(PAIRS)} · "
                    f"{_step_title(kind, rid, pid)}")
        saved = (exercise_page(ev, CASE_BY_ID[rid], arms)
                 if kind == "exercise"
                 else patient_level_page(ev, pid, arms))
        if saved:
            # ALWAYS restate where the next run belongs, rather than trusting
            # `navpair` to survive the submit->rerun chain. The selectbox's
            # value is the only thing that carried the current patient across
            # a save, and if it is re-sent stale (a reconnecting socket, a
            # duplicated widget state) the next run silently reverts to an
            # earlier patient - which is what Dr. Lee saw as "after I submit
            # for Patient 3 it returns to Patient 1 and shows Patient 3's
            # first page again" (2026-08-15). Restating it makes the flow
            # depend on the SAVED DATA, not on widget state.
            d, t = pair_status(ev, pid)
            nxt = next_incomplete(ev, pid) if d == t else pid
            if nxt:
                st.session_state["_nav_apply"] = nxt
                # Keep a deliberate parking choice, but never re-pin onto a
                # patient that is now finished.
                st.session_state["_nav_apply_pin"] = (
                    d != t and bool(st.session_state.get("_nav_pinned")))
            st.rerun()
    else:
        st.markdown(f"### LYMCARE review: {CASE_BY_ID[rid]['exercise']}")
        stage2_step(ev, CASE_BY_ID[rid], arms)


if __name__ == "__main__":
    main()
