"""
Build the one-page reviewer guide (final design, 2026-08-13).

    python make_reviewer_guide.py                  # generic guide (self-registration)
    python make_reviewer_guide.py --id clinician_2 # personalised roster-link guide
    python make_reviewer_guide.py --all            # every roster entry

DISTRIBUTION MODEL
Since 2026-08-13 reviewers enrol themselves: they open the study URL, enter the
study passcode and are issued an anonymous "Evaluator N" plus an access code
(no name is asked - Dr. Lee, 2026-08-12; nothing typed - 2026-08-13). The
GENERIC guide is
therefore the default output and is what gets emailed, together with the
passcode. Personalised roster-link guides still work for anyone already sent a
personal link.

WHAT THIS DELIBERATELY DOES NOT CONTAIN
This document goes to the people whose blinded judgement is the study's
outcome, so it must not contain anything that would let them infer which
exercise LYMCARE ranked worst:

  * no mention of LYMCARE having ranked anything, or of best/worst labels;
  * no presentation-order detail;
  * no case identifiers or the odd/even pattern they follow;
  * nothing about which exercise TYPES tend to be ranked worse;
  * no patient codes.

It DOES contain the limits that govern how the evidence may be read, because a
reviewer who over-reads the pain map or the EMG produces ratings that look
quantitative and are not.

Generated files may embed a personal token or the study passcode, so they are
written outside the git repository with mode 0600 and must never be committed.
"""
import os
import stat
import html
import shutil
import argparse
import subprocess

from evaluators import load_roster
from schema import EXERCISE, PATIENT_LEVEL

OUT_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "reviewer_guides")
BASE_URL = os.environ.get("LYMCARE_BASE_URL",
                          "https://example.org")

# Terms that must never reach a reviewer-facing document. Checked before
# writing. "TOLFB"/"TOLF-B" are patient codes; bare "TOLF" is the exercise
# program's public name and appears in Dr. Lee's own reviewer text.
FORBIDDEN = ["lymcare_label", "best/worst", "best-worst", "counterbalanc",
             "odd = best", "odd=best", "CASE-0", "CASE-1", "composite",
             "ranked worst", "ranked best", "name-only", "TOLFB", "TOLF-B",
             "excluded"]

CSS = """
  @page { size: letter; margin: 15mm 14mm; }
  * { box-sizing: border-box; }
  body { font: 10.5pt/1.5 "Source Sans Pro","Segoe UI",Helvetica,Arial,sans-serif;
         color:#1a1f24; margin:0; }
  h1 { font-size:17pt; margin:0 0 2px; }
  .sub { color:#5b6771; font-size:9.5pt; margin-bottom:14px; }
  h2 { font-size:11pt; margin:16px 0 6px; padding-bottom:3px;
       border-bottom:1.5px solid #cfd8de; }
  p,li { margin:0 0 5px; }
  ul,ol { margin:0 0 8px; padding-left:18px; }
  .mono { font-family:"DejaVu Sans Mono",Consolas,monospace; }
  .link { border:1.5px solid #1f6f8b; border-radius:6px; padding:10px 14px;
          background:#f4fafc; margin:8px 0 4px; word-break:break-all; }
  .link .u { font-family:"DejaVu Sans Mono",Consolas,monospace; font-size:9pt; }
  .key { border-left:4px solid #b4531a; background:#fdf6f0; padding:9px 13px;
         margin:9px 0; }
  table { border-collapse:collapse; width:100%; margin:6px 0 10px; }
  th,td { border:1px solid #d3dbe1; padding:4px 8px; text-align:left;
          font-size:9.5pt; vertical-align:top; }
  th { background:#eef3f6; font-weight:600; }
  .small { font-size:9pt; color:#5b6771; }
"""


def _scale(opts):
    nums = [o for o in opts if o[:1].isdigit()]
    txt = f"{nums[0].split('=')[-1].strip()} → {nums[-1].split('=')[-1].strip()}"
    return txt + (" · N/A available" if len(nums) < len(opts) else "")


def _question_rows(questions):
    rows = []
    for key, label, qtype, opts in questions:
        short = label.split("—")[0].strip().rstrip("*").strip()
        rows.append(f"<tr><td>{html.escape(short)}</td>"
                    f"<td>1 {html.escape(_scale(opts))} 5</td></tr>")
    return "\n".join(rows)


def _access_block(name, token, passcode):
    if token:
        url = f"{BASE_URL}/?k={token}"
        return f"""
<h2>Your personal link</h2>
<div class="link"><span class="u">{html.escape(url)}</span></div>
<p class="small">This link signs you in and reopens your work exactly where you
stopped. It is yours: please do not forward it, since anyone using it would be
recorded as you. Bookmark it.</p>"""
    pc = (f' and the study passcode <b class="mono">{html.escape(passcode)}</b>'
          if passcode else " and the study passcode from the same email")
    return f"""
<h2>Getting in</h2>
<div class="link"><span class="u">{html.escape(BASE_URL)}</span></div>
<p>Open the address above{pc}. On your first visit you are issued an
<b>evaluator number</b> (for example <b>Evaluator&nbsp;3</b>) and an
<b>access code</b> — both appear once on screen; please save them (a photo or
note is fine). No name or email is asked, and there is nothing to fill in;
your evaluations are recorded under that number only.</p>
<p class="small">To return: reopen the same browser tab or bookmark (it
remembers you), or enter your evaluator number and access code from any other
device. If you forget the code, the study team can reset it.</p>"""


def build_html(name, token=None, passcode=None):
    return f"""<!doctype html>
<meta charset="utf-8">
<title>LYMCARE-v2 — reviewer guide{' — ' + html.escape(name) if name else ''}</title>
<style>{CSS}</style>

<h1>LYMCARE-v2 — Exercise Evaluation</h1>
<div class="sub">{('Guide for ' + html.escape(name) + ' &nbsp;·&nbsp; ') if name else ''}
about 30–40 minutes, in as many sittings as you like &nbsp;·&nbsp; laptop or
desktop strongly preferred over a phone</div>
{_access_block(name, token, passcode)}

<h2>What you will be asked to do</h2>
<p>You will see <b>8 de-identified patient cases</b>, each with <b>two TOLF
exercises</b>. Each case has three short sections:</p>
<ol>
  <li>Rate <b>Exercise 1</b> against its expert reference video —
      {len(EXERCISE)} questions</li>
  <li>Rate <b>Exercise 2</b> against its expert reference video — the same
      {len(EXERCISE)} questions</li>
  <li>A <b>patient-level section</b>: the post-session pain map with two
      questions, and one question comparing the two exercises — each relative
      to its own reference</li>
</ol>

<div class="key">
  <b>The one thing that matters most:</b> judge each exercise against its
  <b>own expert reference video</b> shown beside it — never against the
  patient's other exercise. The direct comparison is one separate question at
  the patient level. And <b>N/A is a real answer</b>: if the information does
  not let you assess something, choose N/A rather than guessing.
</div>

<h2>What is on screen</h2>
<table>
  <tr><th style="width:34%">Always visible</th><td>The <b>expert reference
      video</b> and the <b>patient's video</b>, side by side, playing on a
      loop. The exercise name and the movement the patient was asked to
      perform.</td></tr>
  <tr><th>Joint angles</th><td>Shoulder and elbow angle through the trial, with
      the expert reference overlaid — for the movement questions.</td></tr>
  <tr><th>Wrist path</th><td>The path each wrist travelled, scaled to be
      comparable regardless of camera distance — for the movement
      questions.</td></tr>
  <tr><th>Muscle activity</th><td>Surface EMG for six muscles — for the EMG
      question.</td></tr>
  <tr><th>Pain map</th><td>Shown ONCE, on the patient-level section, because it
      is a post-session report.</td></tr>
</table>
<p class="small">The visualizations are tabs beneath the videos, one at a time.
Use as many or as few as you find useful — nothing is required except answering
the questions. Patient videos are de-identified: faces are pixelated and audio
is removed. This is deliberate and does not affect what you are asked to
judge.</p>

<h2>How to read the evidence — three real limits</h2>
<ul>
  <li><b>The pain map is reported after the whole session</b>, not after a single
      exercise. The same map applies to both of a patient's exercises and cannot
      be attributed to one of them, or to any particular repetition. It shows
      <i>where</i> pain was reported, not how intense it was.</li>
  <li><b>Muscle activity is relative only.</b> A maximum-effort reference
      contraction was not collected, and each trial is scaled to its own largest
      value. Judge the <b>timing and symmetry</b> of activation, never the
      height of the traces — heights are not comparable between exercises or
      between people.</li>
  <li><b>The horizontal axis on the plots is the fraction of the trial, not
      seconds.</b> The video, movement and muscle recordings have no shared
      clock. The plots show the shape of a whole trial; they cannot tell you
      that a muscle fired at a particular moment in the movement.</li>
</ul>

<h2>The questions for each exercise</h2>
<table>
  <tr><th style="width:52%">Question</th><th>Scale</th></tr>
  {_question_rows(EXERCISE)}
</table>
<p class="small">For the performance questions, 5 always means better
performance; the concern and confidence items keep their own scales.</p>

<h2>The patient-level section</h2>
<table>
  <tr><th style="width:52%">Question</th><th>Scale</th></tr>
  {_question_rows(PATIENT_LEVEL)}
</table>
<p>The two exercise videos appear side by side — the patient performed <b>two
different exercises</b> in the session, shown in the order they were
performed. The comparison asks about <b>relative performance, each exercise
against its own reference</b> — not about comparing the movements directly,
and not about longitudinal improvement. Please use the middle of the scale
honestly rather than forcing a direction.</p>

<h2>Practical notes</h2>
<ul>
  <li><b>Your answers save as you go.</b> Close the tab whenever you like and
      come back.</li>
  <li><b>Your answers stay editable until the end.</b> Saving a section moves
      you on, but you can reopen and revise any section at any time. Only your
      single <b>final submission</b> on the last screen locks everything.</li>
  <li>You may work through the <b>patients</b> in any order — use the cards at
      the top or the list in the sidebar.</li>
  <li>Please <b>do not discuss the cases with the other reviewers</b> while the
      study is running. Independent judgements are the entire point.</li>
  <li>There are no right answers, and disagreement between reviewers is an
      expected and useful result. Please rate what you actually see.</li>
</ul>

<p class="small">Questions, or anything not loading: contact the study team. If
the site is unreachable it is briefly offline — nothing you have submitted is
ever lost.</p>
"""


def check_safe(text, who):
    low = text.lower()
    hits = [t for t in FORBIDDEN if t.lower() in low]
    if hits:
        raise SystemExit(f"REFUSING to write {who}: reviewer-facing document "
                         f"contains blinding-sensitive terms {hits}")


def _write(base, doc, chrome):
    with open(base + ".html", "w") as f:
        f.write(doc)
    os.chmod(base + ".html", stat.S_IRUSR | stat.S_IWUSR)
    if chrome:
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox",
                        "--no-pdf-header-footer",
                        f"--print-to-pdf={base}.pdf",
                        "file://" + base + ".html"],
                       capture_output=True, timeout=120)
        if os.path.exists(base + ".pdf"):
            os.chmod(base + ".pdf", stat.S_IRUSR | stat.S_IWUSR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", default=[],
                    help="personalised guide for this roster id")
    ap.add_argument("--all", action="store_true",
                    help="personalised guides for every roster entry")
    a = ap.parse_args()

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.chmod(OUT_DIR, stat.S_IRWXU)          # 0700 - these embed credentials

    if a.id or a.all:
        roster = load_roster()
        if not roster:
            raise SystemExit("No roster found. Run make_links.py first.")
        made = 0
        for token, rec in sorted(roster.items(), key=lambda kv: kv[1]["id"]):
            eid = rec["id"]
            if a.id and eid not in a.id:
                continue
            if not a.id and rec.get("role") == "admin":
                continue
            doc = build_html(rec.get("name") or eid, token=token)
            check_safe(doc, eid)
            _write(os.path.join(OUT_DIR, f"LYMCARE_guide_{eid}"), doc, chrome)
            print(f"  {eid:<12} {rec.get('name','')}")
            made += 1
        print(f"\n{made} personalised guide(s) -> {OUT_DIR}  (mode 700; each "
              f"embeds a personal token)\nSend each person ONLY their own file.")
        return

    passcode = os.environ.get("LYMCARE_SURVEY_PASSCODE", "")
    doc = build_html("", passcode=passcode)
    check_safe(doc.replace(passcode, "") if passcode else doc, "generic")
    _write(os.path.join(OUT_DIR, "LYMCARE_reviewer_guide"), doc, chrome)
    print(f"generic guide -> {OUT_DIR}/LYMCARE_reviewer_guide.pdf")
    print("It embeds the study passcode" if passcode else
          "NOTE: LYMCARE_SURVEY_PASSCODE not set - guide says 'from the same "
          "email'")
    print("Email it with the URL to each evaluator; they enrol themselves.")


if __name__ == "__main__":
    main()
