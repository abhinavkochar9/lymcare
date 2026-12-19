"""
Evaluation rubric for the LYMCARE-v2 evaluator survey app.

REVISED 2026-08-15 to Dr. Lee's methodological review (10 points + a
"Recommended final structure"): BOTH of a patient's exercises are rated with a
trimmed 8-question set; pain moves to a single PATIENT-level section; the
comparison asks for relative performance against each exercise's OWN reference
(never "improvement"); performance scales all run 1=worse 5=better; N/A is
offered where evidence can be insufficient; answers stay editable until the
reviewer's final submission.

THE STRUCTURE, AND ITS HISTORY
2026-08-08: both exercises on one paired screen (ratings not independent).
2026-08-11: each exercise its own section, numeric readback comparison.
2026-08-13: ONE exercise rated per patient + side-by-side improvement question.
2026-08-14: one page per patient, one submit.
2026-08-15 (this file): Dr. Lee's full restructure -

    per patient    8 questions on Exercise 1 (vs its expert reference)
                 + 8 questions on Exercise 2 (vs its expert reference)
                 + 3 patient-level questions (pain concern, pain-movement
                   consistency, cross-exercise comparison)

    = 19 x 8 = 152 answers per reviewer, ~30-40 minutes.

THE OUTCOME THIS IS BUILT TO PRODUCE
Per-exercise blinded quality ratings for BOTH arms of every pair, plus the
relative-performance judgement. Agreement between the reviewer's comparison
and LYMCARE's hidden per-patient ranking, as X/8 per reviewer - now backed by
the two independent per-exercise ratings, which the 2026-08-13 design did not
collect for the second arm. The LYMCARE label is never shown and never implied
by any reviewer-facing string. Presentation order is recording order; the
label/order balance is reported by analyze_agreement.py.

WHAT IS DELIBERATELY NOT ASKED
1. No question asks whether EMG shows "high effort" or abnormally elevated
   activation. EMG here is normalized to session peak and MVIC was not
   collected, so there is no reference against which an amplitude could be
   called high or abnormal. Removed on Dr. Lee's instruction.
2. No question asks the reviewer to rank patients against each other. Each
   reviewer sees only two selected exercises per patient, so a between-patient
   ranking would not be interpretable. Dropped on Dr. Lee's instruction.
3. No question attributes pain to a movement phase or repetition.

A LIMIT ON THE PAIN ITEMS THAT THE ANALYSIS MUST RESPECT
The pain map is a POST-SESSION report, one per patient. That is exactly why
the pain questions are asked ONCE, at the patient level, after both exercises
(2026-08-15): asking them under each exercise invited attributing a session-
level report to a single exercise. q_pain_consistency deliberately says
"consistent with", not "related to" - the data cannot support a causal
reading, and the screen states the limitation to the reviewer.

Each question: (key, label, type, options).
type in {likert, choice, choice_v, multi, text}.
  likert / choice  - horizontal radio, one click, all options visible
  choice_v         - vertical radio, for option lists too long to sit on one line
"""

# --------------------------------------------------------------------------- #
# PER EXERCISE - patient video + expert reference video. BOTH of a patient's
# exercises are rated (Dr. Lee's 2026-08-15 restructure), so the pain items
# moved to the PATIENT level - the pain map is one post-session report and
# repeating it under each exercise invited attributing it to that exercise.
#
# Scale direction (her point 3): every PERFORMANCE item runs 1=worse, 5=better,
# so a reviewer never has to re-read which end is good. Concern and confidence
# are different constructs and keep their own directions. N/A (her point 4) is
# offered wherever the evidence can genuinely be insufficient; the analysis
# excludes it from averages.
# --------------------------------------------------------------------------- #
NA = "N/A — unable to assess"

EXERCISE_MOVEMENT = [
    ("q_rom",
     "Range of motion — how appropriate is the patient's range of motion "
     "compared with the expert reference?", "likert",
     ["1 = Severely limited", "2 = Poor", "3 = Fair", "4 = Appropriate",
      "5 = Fully appropriate", NA]),

    ("q_movement_pattern",
     "Movement pattern — how similar is the patient's movement pattern to the "
     "expert reference?", "likert",
     ["1 = Very different", "2 = Different", "3 = Moderately similar",
      "4 = Similar", "5 = Very similar", NA]),

    ("q_compensation",
     "Compensation / asymmetry — how free is the movement from compensatory or "
     "asymmetric strategies?", "likert",
     ["1 = Severe compensation", "2 = Substantial", "3 = Moderate", "4 = Mild",
      "5 = None apparent", NA]),

    ("q_smoothness",
     "Smoothness / control — how smooth and controlled is the movement?",
     "likert",
     ["1 = Very poor", "2 = Poor", "3 = Fair", "4 = Good", "5 = Very good"]),
]

# Dr. Lee's 2026-08-11 memo forbade asking about EMG amplitude, because MVIC was
# not collected - there is no reference against which an amplitude could be
# called high or abnormal. Her final wording asks only about activation TIMING
# and BILATERAL COORDINATION, with the trace-height warning built into the
# question itself, which is consistent with that constraint.
EXERCISE_EMG = [
    ("q_emg_pattern",
     "Muscle activity — how appropriate are the **activation timing and "
     "bilateral coordination** for this exercise? Judge when muscles "
     "activate/deactivate and how the two sides coordinate. Do not compare "
     "trace height, since EMG amplitude is not directly comparable across "
     "patients or exercises.", "likert",
     ["1 = Very abnormal", "2 = Abnormal", "3 = Mixed / somewhat appropriate",
      "4 = Appropriate", "5 = Very appropriate", NA]),
]

EXERCISE_OVERALL = [
    ("q_overall_quality",
     "Overall exercise quality — how well did the patient perform compared "
     "with the expert reference?", "likert",
     ["1 = Very poor", "2 = Poor", "3 = Fair", "4 = Good", "5 = Very good"]),

    ("q_overall_concern",
     "Overall rehabilitation concern — considering the movement and EMG, how "
     "concerning is this exercise performance?", "likert",
     ["1 = None", "2 = Mild", "3 = Moderate", "4 = High", "5 = Very high"]),

    ("q_confidence",
     "Confidence — how confident are you in this evaluation?", "likert",
     ["1 = Not at all", "2 = Slightly", "3 = Moderately", "4 = Confident",
      "5 = Very confident"]),
]

EXERCISE_GROUPS = [
    ("Movement", EXERCISE_MOVEMENT),
    ("EMG", EXERCISE_EMG),
    ("Overall assessment", EXERCISE_OVERALL),
]

# Instruction rendered under a group heading, in the form itself.
GROUP_NOTES = {
    "Movement": "Judge this exercise against its own expert reference, using "
                "the video and the Joint angles / Wrist path views.",
    "EMG": "Open the Muscle activity view for this question.",
}

EXERCISE = EXERCISE_MOVEMENT + EXERCISE_EMG + EXERCISE_OVERALL

# --------------------------------------------------------------------------- #
# PER PATIENT - asked once, after both exercises, with the post-session pain
# map and both videos on screen. Pain sits here and NOT under each exercise
# because it is a single post-session report (Dr. Lee's points 5-6:
# "display pain once at the patient/session level"; "consistent with" rather
# than "related to", because a causal reading is not supported). The
# comparison (her point 1) asks for RELATIVE PERFORMANCE, each exercise
# against its OWN reference - never "improvement", which reads as longitudinal
# and is ambiguous across two different exercises.
# --------------------------------------------------------------------------- #
PATIENT_LEVEL = [
    ("q_pain_concern",
     "Post-session pain concern — considering the session as a whole, how "
     "concerning is the reported pain?", "likert",
     ["1 = None", "2 = Mild", "3 = Moderate", "4 = High", "5 = Very high"]),

    ("q_pain_consistency",
     "Consistency with movement findings — how consistent is the post-session "
     "pain distribution with the movement difficulties or compensations "
     "observed across this patient's two exercises?", "likert",
     ["1 = Not consistent", "2 = Slightly consistent",
      "3 = Moderately consistent", "4 = Strongly consistent",
      "5 = Very strongly consistent", "N/A — unable to determine"]),

    ("q_compare",
     "Considering each exercise relative to its own expert reference, how did "
     "the patient's performance in Exercise 2 compare with Exercise 1?",
     "choice_v",
     ["1 = Exercise 2 was much poorer", "2 = Exercise 2 was somewhat poorer",
      "3 = Similar performance", "4 = Exercise 2 was somewhat better",
      "5 = Exercise 2 was much better", "N/A — unable to compare"]),
]

# --------------------------------------------------------------------------- #
# RETIRED 2026-08-15: replaced by PATIENT_LEVEL's q_compare, which asks for
# relative performance against each exercise's own reference instead of
# "improvement" (Dr. Lee's point 1 - across two DIFFERENT exercises,
# "improved" invites the question "improved at what?"). Kept so rows written
# under the 2026-08-13/14 designs remain renderable.
#
# The directional improvement scale is from her 2026-08-12 rubric. The poorer-
# exercise judgement the paper needs is recoverable from it: 1-2 means Exercise
# 2 was worse, 4-5 means Exercise 1 was worse, 3 is a tie - with the added
# benefit of a magnitude.
#
# "Improvement" presumes Exercise 2 came after Exercise 1, so the queue presents
# each patient's exercises in the order they were actually recorded. See app.py
# build_queue().
# --------------------------------------------------------------------------- #
COMPARE = [
    ("q_improvement",
     "Compared with Exercise 1, how did the patient perform in Exercise 2?",
     "choice_v",
     ["1 = Much worse", "2 = Slightly worse", "3 = About the same",
      "4 = Slightly improved", "5 = Clearly improved"]),
]

# Retired 2026-08-13: Dr. Lee's final design asks exactly ONE comparison
# question, so the follow-up was dropped. Locked rows that contain it still
# render - show_locked() reads labels from the stored payload, not from here.
COMPARE_RETIRED = [
    ("q_improved_most",
     "What improved most in Exercise 2?", "choice_v",
     ["Overall movement quality", "Range of motion", "Movement pattern",
      "Reduced compensation / asymmetry", "Smoothness / control",
      "Muscle activity (EMG)", "Pain-related performance",
      "No clear improvement", "Other"]),
]

# --------------------------------------------------------------------------- #
# OPTIONAL SECOND PASS - the LYMCARE reveal.
# Not part of Dr. Lee's design and OFF by default. Kept because her 2026-08-08
# revision asked for added-value and change-of-assessment outcomes, and deleting
# the rubric would throw those away for good. If switched on (LYMCARE_STAGE2=1)
# it runs only AFTER every blinded step is locked, so it cannot contaminate the
# blinded ratings or the comparison.
# --------------------------------------------------------------------------- #
STAGE2 = [
    ("s2_agreement", "Does the LYMCARE analysis agree with your clinical assessment?",
     "likert", ["1 = Strongly disagree", "2 = Disagree", "3 = Neutral",
                "4 = Agree", "5 = Strongly agree"]),
    ("s2_added_value",
     "Does the multimodal information provide useful additional clinical information?",
     "likert", ["1 = Not at all", "2 = Slightly", "3 = Moderately",
                "4 = Considerably", "5 = A great deal"]),
    ("s2_change_assessment",
     "Would you change your original assessment after reviewing LYMCARE?",
     "choice", ["No", "Slightly", "Substantially"]),
]

STAGE2_PATIENT = [
    ("s2p_most_useful", "Which information was most useful? (choose up to 3)", "multi",
     ["Patient video", "Expert reference video", "Pain map", "Joint-angle plots",
      "Movement trajectory", "EMG activation", "3D reconstruction"]),
]

# Retired 2026-08-11. The paired-screen rubric, kept so that the three test rows
# already in the database can still be rendered by the admin view.
STAGE1 = EXERCISE
PAIRED = COMPARE

EMG_CHANNELS = ["Anterior deltoid", "Biceps", "Forearm flexors"]

EVALUATORS = ["clinician_1", "clinician_2", "clinician_3"]
