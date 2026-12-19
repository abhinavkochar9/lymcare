# Survivor pose rerun and the recomputes that depend on it: the frozen protocol

**Version 3, 18 Dec 2026. Approved by Dr. Lee on 18 Dec 2026, with the additions she listed, which are written in below.** It is committed together with the code and the recording manifest before any survivor pose is extracted, and everything is then run once. Version 2 (16 Dec) is the draft she approved; every change from it is marked "added 18 Dec".

Two rules apply throughout (Dr. Lee, 18 Dec): only the recordings and records we already have are used; where no record exists, the paper says "not documented".

## 0. Decisions

| Decision | Dr. Lee | Where |
|---|---|---|
| A. Angle units | pixel units for both groups (16 Dec) | Section 3 |
| B. Sampling | every frame at its own time; one zero-phase low-pass for both groups; then 10 Hz (16 Dec). Cutoff 3 Hz, with 2 and 4 Hz as sensitivity (18 Dec) | Sections 3, 5 |
| C. Which take | earliest take of 20 s or more; fallback; the reviewed file for the 16 cases; a manifest (16 Dec). Manifest committed with checksums only (18 Dec) | Section 2 |
| Participants 1 to 5 | by recording order, checked by the classifier, confirmed by A. Kochar before any feature is computed; a file that cannot be assigned with confidence is left out (18 Dec) | Section 2 |
| Healthy reference | 10 stand-alone recordings for the main analysis; the 25 recorded during the motion capture as one sensitivity analysis; the 4 with camera-named files left out (18 Dec) | Section 8 |
| Format follow-ups | survivors 6 to 30 also scored against the 480x640, 25 frames/s healthy copies; survivors 1 to 5 summarized separately; the healthy-only format shift reported per exercise next to its contrast (18 Dec) | Section 8 |
| Real-speed check | chosen takes that fail it are marked; the cohort result is reported again without them and without the two fallback pairs (18 Dec) | Sections 2, 7 |
| SURV-K, SURV-J | excluded from pose (16 and 18 Dec) | Section 2 |
| Vicon comparison | pixel units, with the video recorded during the capture, chosen by waveform on healthy data; one ICC implementation, named; no anatomical-plane wording (18 Dec) | Section 9 |
| EMG | 2000 Hz, band-pass, the four screening rules, SURV-A out, SURV-H in, old next to new (approved 18 Dec); one sensitivity run without SURV-G, SURV-L, SURV-D, SURV-I (18 Dec) | Section 10 |
| 3D comparison | optional, only after the 2D rerun, its own one-page protocol, stopped after three working days (18 Dec) | Section 12 |

## 1. What is kept as it is

The scoring code and every old output are in `lymcare-revision` at commit `1c78f72` (and `results_revision/` on the research machine) and are not changed or overwritten. New outputs go to `results_revision_r2/rerun/out/`. The old values are reported next to the new ones for every table that used survivor pose.

Kept from the paper's processing: MediaPipe Pose Landmarker (the same model file, video mode, one person, confidence 0.5); landmarks with visibility under 0.3 dropped and filled by linear interpolation; the repetition rule (`build_reference.segment_cycles`, unchanged, at least 5 degrees of movement); the four KDI features and how KDI is formed from them; leave-one-participant-out scoring of healthy participants; the cohort model and its participant-level bootstrap (`results_revision/01_kdi_cohort/mixed_model.fit_outcome`, imported, not copied, with its seed); Holm correction over the six exercises.

## 2. Which recordings, and the manifest

**Survivors, participants 6 to 30.** 529 original recordings named by exercise, date and start time.

- **Rule:** the earliest take, by the start time in its name, that lasts 20 s or more (length = frames / stated rate).
- **Fallback:** if no take lasts 20 s, the longest take. Two pairs. Marked in the manifest.
- **Real-speed mark (added 18 Dec):** a chosen take is marked if its wall-clock length (the time the file was last written minus the start time in its name, allowing whole-hour clock offsets of 0, ±1, 5 or 6 h as in the 16 Dec check) differs from its length by the file by more than 5%, or cannot be computed. The cohort result is reported once more without the marked takes and without the two fallback pairs.
- **The 16 evaluated cases:** the file the reviewers watched is extracted and scored with the same code (role "reviewed"). Wherever ratings are set against KDI, the KDI of the reviewed file is used.

**Survivors, participants 1 to 5 (added 18 Dec).** Phone files (1080x1920, 30 frames/s), copied from Box on 3 Dec. SURV-G's files are named by pass and exercise (`emg_left`, `emg_right`, `motion`, ACT1 to ACT6); one file named without an exercise number is left out. SURV-M to B05 are camera-named (`IMG_nnnn`).

1. All their files are listed in the manifest as candidates (checksum, length, recording time from the file's own creation tag).
2. Pose is extracted from every candidate, and the exercise classifier already in the repository (`scripts/exercise_labeler`, unchanged) gives each file a label and a confidence. No KDI feature is computed at this step.
3. Files are put in recording order. A file is **assigned** when its classifier label fits the fixed exercise order (ACT1 to ACT6: Deep Breathing, Overhead Pumping, Pushdown Pumping, Horizontal Pumping, Shoulder Roll, Clasp and Spread) within its pass, a pass ending where the order goes back to an earlier exercise, and the classifier's confidence is 0.6 or more. For SURV-G the label must also match the exercise in the name. Any other file is **left out**. *(The confidence condition was dropped on 18 Dec, before any feature of these participants was computed: amendment 4 in section 14.)*
4. A. Kochar confirms the list (the proposed file `assignment_1to5_PROPOSED.csv` becomes `assignment_1to5.csv` with his name and the date in a `confirmed_by` column; the scoring script refuses to run without it). The assignment (checksums, exercise, order, classifier label and confidence; no file names) is committed before any feature of participants 1 to 5 is computed.
5. Then the same take rule as above, among assigned files.

**Healthy.** Files are assigned to a participant by the folder they are in, not by the code in the file name (HLTH-D's folder holds a recording named for HLTH-C, Pushdown Pumping, which belongs to HLTH-D).

- Main reference: the 60 stand-alone recordings of healthy participants 1 to 10 (one per exercise, no choice of take; seven under 20 s are kept and marked).
- Format-matched reference (added 18 Dec): the 60 copies of the same recordings at 480x640, 25 frames/s (centre crop to 3:4, no stretching), made on 16 Dec.
- 25-participant reference (added 18 Dec): the six videos recorded during the motion capture (`video-motion-ACTn`) of healthy participants 1 to 25 (150 files).
- Left out: the 4 participants with camera-named files only.

**Excluded from pose analyses.** SURV-K and SURV-J (one set of videos between them). SURV-A and SURV-B are both included: the duplication was in the processed pose files, and each has its own original recordings.

**Manifest.** One row per participant, exercise and role: participant code, exercise, role, SHA-256 of the file, length, frames, frame size, frame rate, which rule chose it, and its marks. **The committed manifest holds checksums only (added 18 Dec).** The version with file names and paths stays on the research machine. Pose files are named by checksum.

## 3. The signal

1. Pose from every frame (was: every third frame).
2. Each frame at its own time as the file gives it (was: frames assumed evenly spaced).
3. Shoulder elevation is the image-plane angle of the upper arm (shoulder to elbow) from straight down, in pixel units: x times frame width, y times frame height (was: MediaPipe's 0-to-1 coordinates). Right and left separately.
4. The angle is put on an even time grid at the file's own rate, then through one zero-phase low-pass, the same for both groups: Butterworth, second order run forwards and backwards (fourth order overall). **Cutoff 3 Hz; 2 Hz and 4 Hz as sensitivity analyses (added 18 Dec).**
5. Resampled to 10 Hz by linear interpolation. All features at 10 Hz for both groups.

## 4. Features, KDI and the cohort model

Definitions unchanged: for each arm, the repetitions found by the repetition rule are time-normalized to 101 points and their median is the arm's curve; ROM is the 5th-to-95th percentile span of the angle; angular deviation is the RMS difference between the arm's curve and the reference median curve; ROM deviation is |ROM minus the reference median ROM|; smoothness is the RMS third difference times the cube of the rate, divided by the amplitude; bilateral difference is |ROM right minus ROM left|. Trial values are the mean of the two arms. KDI is the mean |z| over the four, each z against the healthy distribution of that feature for that exercise; healthy participants are scored against a reference without themselves and standardized without their own trial. Secondary outcomes as in the paper: ROM, angular deviation, bilateral difference, smoothness, repetition consistency, repetition duration (now in real seconds).

**One rule for both groups:** an arm enters a trial only if it has at least one repetition. (The paper's code applied this to healthy participants; for survivors it kept ROM-based values of arms without a repetition.) A trial with a repetition in one arm only is scored from that arm, without the bilateral difference. Trials and arms without a repetition are counted per group and exercise.

**Smoothness** is now taken from the low-passed 10 Hz signal in both groups. Its values are not comparable with the old ones; the old-next-to-new table shows that.

## 5. The low-pass cutoff, from healthy videos only

3 Hz, as justified in version 2 from the 60 healthy recordings (99% of the movement's power under 2.35 Hz in every healthy signal; the filter removes about 0.23 degrees RMS; it makes smoothness comparable across the two video formats). 2 Hz and 4 Hz are run as sensitivity analyses of the main comparison.

## 6. Format test on healthy videos only (done 16 Dec)

Results as in version 2 (`format_test_Healthy.txt`). **Added 18 Dec:** the same healthy-only format shift is computed per exercise by the committed scoring code (each healthy participant's small copy and as-recorded file, both scored against the other nine as recorded) and printed next to that exercise's survivor contrast in every Table IV output. What the test cannot cover (a different camera, lens or lighting for participants 6 to 30) is said in the paper.

## 7. Checks before any feature is looked at

From file details (done 16 Dec): square pixels in all 529 files of participants 6 to 30; frames every 0.04 s; no exact repeated frame; real speed within 5% for 451 of 529 (chosen takes that fail are marked, section 2); no phone originals for 6 to 30.

**Stretch check, after extraction, before any feature:** the ratio of shoulder width to shoulder-to-hip length in pixel units, median over frames, per recording; then per participant. The median over participants 6 to 30 is compared with the median over the phone-format recordings (participants 1 to 5 candidates and the healthy stand-alone recordings). If they differ by more than 15%, extraction stops and the result goes to Dr. Lee before anything else is computed. (On healthy videos: 0.635 as recorded, 0.638 in the small copy, 4% between participants; a 9:16 picture squeezed into 3:4 changes it by 33%.)

## 8. The comparisons that are run

All with the code committed with this protocol (`rerun_score.py`), at 3 Hz unless stated.

1. **Main:** all included survivors (1 to 30, without SURV-K and SURV-J; participants 1 to 5 as assigned) against the 10 healthy participants' stand-alone recordings. Table IV, secondary outcomes, the feature table (mean |z| per feature), trial counts (Table III), the KDI figure as a violin plot, each next to the old values.
2. **Cutoff 2 Hz and 4 Hz:** analysis 1 repeated.
3. **Without the marked takes and the two fallback pairs:** analysis 1 repeated.
4. **25-participant reference:** analysis 1 with the 25 healthy participants' videos recorded during the motion capture.
5. **Format-matched (added 18 Dec):** survivors 6 to 30 against a reference built from the 10 healthy participants' 480x640, 25 frames/s copies (healthy scored leave-one-out within the copies).
6. **Survivors 1 to 5 (added 18 Dec):** summarized separately against the 10 healthy stand-alone recordings (same format): mean KDI per exercise and the difference with a participant-level bootstrap interval; no p-value (five participants).
7. **The 16 reviewed files:** KDI of each reviewed file against the main reference, stored for the evaluator comparison (made only after the rerun, section 11).
8. **Format shift per exercise** (section 6) printed next to each contrast of 1, 4 and 5.

## 9. The Vicon comparison (added 18 Dec)

Healthy data only, the 10 participants of the paper's comparison (`lymphfit_healthy/motion`, 100 Hz markers, `vicon.trial_angles`, unchanged).

**Which video was recorded during the capture.** For each participant and exercise, each candidate video (the stand-alone recording and the `video-motion` recording) is compared with the capture: shoulder elevation from the video by section 3 (3 Hz, 10 Hz), elevation from the markers resampled to 10 Hz, and the Pearson correlation of the two at the best time shift (overlap at least 10 s), averaged over both arms. Exercises where the markers move less than 5 degrees in both arms are not used for this. A candidate is **the video recorded during the capture** for a participant if its correlation is 0.8 or more in the median over the usable exercises and higher than the other candidate's in all but at most one of them. If neither candidate qualifies, neither matches.

**The comparison.** For each participant, the video that matches is used; where neither matches, the stand-alone video is kept and the paper describes that participant's pairs as agreement between separate performances of the same exercise. ROM (5th to 95th percentile) from the video in pixel units against ROM from the markers, per exercise and overall: n, MAE, RMSE, bias, Bland-Altman limits, Pearson r and ICC. Old values next to new.

**One ICC throughout:** ICC(2,1) of Shrout and Fleiss (1979): two-way random effects, absolute agreement, single measurement; the same as McGraw and Wong's (1996) ICC(A,1). The locked 0.701 came from a formula with a different denominator in `match_and_validate.icc21`; on the same 118 pairs the standard formula gives 0.711, and that is the value reported. The paper does not describe the elevation angle in anatomical-plane terms.

## 10. EMG recompute (approved 18 Dec)

The script is committed before it runs and old values are reported next to new. The filter and thresholds were set on the healthy EMG recordings alone.

- Rate 2000 Hz, as recorded.
- SURV-A excluded (no EMG recording); SURV-H restored.
- Band-pass: zero-phase Butterworth, 20 to 450 Hz, fourth order overall, after the channel mean is removed; then the RMS envelope (100 ms) and the spectral features as before.
- Screening per channel and recording: flat; saturated (over 1% of samples at the channel's largest absolute value); mains (over 20% of raw power within 2 Hz of 60 Hz); movement (over 50% of raw power under 20 Hz). Numbers excluded by each rule are reported per group.
- Main analysis with the lab's side labels. **Sensitivity (added 18 Dec):** without SURV-G, SURV-L, SURV-D and SURV-I (no session records exist to check their sides).

## 11. What depends on the rerun, and fixed rules for it (added 18 Dec)

- **Cross-modal and ablation tables (Tables VI and VII):** rerun on the new pose and EMG values. Pain is one report per survivor, analyzed at participant level; an unmarked body diagram is missing in the main analysis and zero in one sensitivity run. The ablation uses all 16 cases (the two restored cases go back in). Video and EMG were separate recordings: the paper says the cross-modal and fusion results combine measurements from separate performances in the same session.
- **Pain variables (exact, for Section IV-I).** From the post-session survey, one report per survivor (30 reports, one each): ache severity (question pain1), swelling (pain2) and general pain (pain3), each scored none 0, very mild 1, mild 2, moderate 3, severe 4, very severe 5; and pain burden = the number of numbered regions shaded on the 46-region body diagram (pain4). Table VI uses pain burden and any pain (burden above 0); Table VII's pain block is all four. **Unanswered item or diagram with no area marked:** missing in the main analysis, zero in one sensitivity run (the old code scored them zero). Counted before any analysis: two diagrams with no area marked (one left blank, one with the word "none" written on it); severity items unanswered: 2, 5 and 4. See amendment 1 in section 14.
- **Table VI at participant level.** KDI and EMG values are first centred within exercise (value minus the survivors' mean for that exercise), then averaged per participant over the exercises that person has. KDI against pain burden and EMG (mean RMS, bilateral asymmetry) against pain burden: Spearman across participants, participant bootstrap interval (3000 resamples), Holm within the pain family. Any pain against none: difference of participant means, run only if each group has at least 3 participants; otherwise reported as not estimable with the group sizes. KDI against the seven EMG measures stays at trial level as before (exercise-adjusted Spearman, participant bootstrap, Holm), with the rerun KDI of the chosen takes and the recomputed EMG. Participants: those with both modalities (SURV-A has no EMG; SURV-K and SURV-J have no pose).
- **Table VII (ablation) blocks.** Kinematic: the rerun features of the reviewed file, i.e. the four KDI features, KDI, range of motion, repetition consistency and duration. EMG: the feature-matrix measures recomputed by `rerun_emg.py` (per-channel RMS, MAV, maximum, SD, median frequency; affected/non-affected RMS ratio per muscle). Pain: the four pain variables. Model, folds, alpha grid, metrics and seed as before (leave-one-participant-out ridge, inner alpha choice, weighted kappa and MAE, participant bootstrap). Missing values are filled with the training fold's median inside each fold. The EMG-normalization stability check (session peak, 95th percentile, session mean) is repeated on the recomputed EMG.
- **Descriptive position rows (fixed sequence section):** the per-position KDI and smoothness rows use the rerun values; positions from the video timestamps as before.
- **Table V, EMG-pattern row:** recomputed for 16 cases.
- **Outside evaluators:** the two panels are reported separately and never pooled (agreement within the outside panel; agreement between its consensus and the original consensus on the same items); both panels saw the same 16 video files and the August angle and wrist panels from the old processing; the analysis script is committed before it runs; outside ratings are set against KDI only after the rerun, using the KDI of the reviewed files.
- **Not rerun:** the language-model evaluation (out of the paper).
- **Supplement:** old-next-to-new tables only.

## 12. 3D comparison (optional)

Only after the 2D rerun is finished, with its own one-page protocol. If it is not done within three working days, it stops and the paper says the motion capture exists and was not analyzed.

## 13. What is run, once, in this order

1. Manifest built (`rerun_build_manifest.py`) and committed, checksums only, with this protocol and the code.
2. Pose extracted from every file in the manifest (`rerun_extract_pose.py`), files named by checksum.
3. Stretch check (`rerun_stretch_check.py`). Stop if it fails.
4. Participants 1 to 5: classifier and assignment (`rerun_assign_1to5.py`); A. Kochar confirms; the assignment is committed.
5. Scoring and every comparison of section 8 (`rerun_score.py`).
6. Vicon comparison (`rerun_vicon.py`).
7. EMG recompute (`rerun_emg.py`, committed with this protocol; it reads no pose and is run as soon as the commit is made).
8. The tables of section 11, each with its script committed before it runs.

Self-tests that read no survivor data were run before the commit where possible: `rerun_emg.py --selftest` (synthetic signals; all four screening rules caught their planted fault, no clean channel was screened). `rerun_score.py --selftest` (healthy small copies stand in for survivors) and the Vicon script need the healthy pose, which was extracted first, before any survivor file; if a self-test finds a fault, the fix is a separate commit made before the first survivor run, and the commit message says so.

## 14. Amendments after the commit of 18 Dec (455a668)

Each is dated, says why, and is committed before the analysis it touches is run.

1. **18 Dec, pain diagram with the word "none" written on it.** Version 3 as committed scored that one diagram as zero in the main analysis and only the blank diagram as missing. Dr. Lee's manuscript text of 18 Dec (Section IV-I) treats both as "a diagram with no area marked (two survivors)": missing in the main analysis, zero in the sensitivity run. The protocol now follows the manuscript. Because the two diagrams are not the same kind of answer, the pain-burden rows are also reported once with the written "none" as zero and the blank diagram as missing, next to the main result and labelled as such. No pain analysis had been run when this was changed.
2. **18 Dec, healthy-only self-test of `rerun_score.py` (no survivor file read).** Every comparison of section 8 ran: 60 of 60 files scored in each group, and no contrast differed from zero, as expected when the same ten people in another video format stand in for survivors. One finding: the contrast for repetition consistency could not be fitted. That measure needs at least two repetitions in a recording, and 54 of the 120 self-test recordings have fewer (none of the ten healthy Overhead Pumping recordings has a value), so the model has empty cells. Repetition consistency was not a secondary outcome of the paper (the locked table has range of motion, angular deviation, bilateral difference, smoothness and duration). **No code change.** Its contrast is reported as "could not be fitted" where that is so, and the paper's five secondary outcomes are not affected. In Table VII's kinematic block it stays a feature, with missing values filled as section 11 says, and the number of cases without a value is reported.
3. **18 Dec, rules for the section 11 tables that section 11 left open, fixed before `rerun_crossmodal.py` is committed and before it reads any study value.** The script was tested on made-up data only (13 of 13 checks).
   - *Screened EMG channels.* Each of the seven recording-level EMG measures of Table VI uses the channels kept by the screening: mean and largest RMS and mean median frequency over the kept channels; co-activation over the kept affected-side channels, and only when at least two are kept; bilateral asymmetry averaged over the muscles with both sides kept.
   - *Amplitude columns.* Mean RMS, largest RMS, co-activation and asymmetry are computed from the amplitude columns of the feature matrix, as the old code did. The old code did not use session-relative values for this table. The session-relative version of the KDI against EMG association is reported in the normalization table, next to it.
   - *Any pain against none.* When each group has at least 3 participants: difference of participant means, permutation p (10,000 permutations), participant bootstrap interval. Otherwise "not estimable", with the group sizes.
   - *Three pain rules.* The pain rows are reported under the main rule, the zero sensitivity rule, and the other reading of amendment 1. Table VII is run under the main rule and once more with unanswered pain as zero.
   - *Kinematic block of Table VII.* The four KDI features as z-scores against the healthy reference of that exercise (the values KDI averages), KDI, range of motion, repetition consistency and duration. A reviewed file that could not be scored keeps its case, with the eight values missing and filled as section 11 says; the number of such cases is reported.
   - *Target of Table VII.* The original panel's locked consensus on overall quality for the 16 cases, as before.
   - *Positions.* The rule of the old analysis (rank of the first recording time of each exercise within the participant, from the time in the file names), applied to the original files of the rerun's source folders. The old analysis used an older copy with 14 participants.
   - *Old next to new.* The old pain rows were trial-level models and are labelled so; the old ablation had 14 cases.
4. **18 Dec, participants 1 to 5: the 0.6 confidence limit is dropped.** Decided by A. Kochar on 18 Dec, after the first proposal and before any feature of participants 1 to 5 was computed. Section 2, step 3, as committed, assigned a file only when the classifier's label fitted the recording order **and** its confidence was 0.6 or more. That assigned 28 of the 98 candidate files: 12 of the 30 participant-exercise pairs, none for Deep Breathing or Shoulder Roll. A check on healthy recordings of known exercise in the same phone format (`rerun_classifier_check.py`, `out/classifier_check_healthy.txt`) showed why: the label is right in 54 of 60 recordings, but the confidence reaches 0.6 in 21, and in none of the 30 Deep Breathing, Overhead Pumping and Shoulder Roll recordings. The limit had been set without such a check. **New rule:** a file is assigned when the classifier's label fits the recording order within its pass (for SURV-G, when it equals the exercise in the file name); every other file is left out. The chosen take is picked as before. **Kept next to it:** the first proposal (`assignment_1to5_PROPOSED_first_rule.csv`), and one more comparison in the scoring run, `limit_0p6`, in which participants 1 to 5 enter only with the takes the first version of the rule would have chosen. The list still needs A. Kochar's confirmation before the scoring runs. Dr. Lee is told in the message of 18 Dec.
5. **18 Dec, a descriptive check added after the scoring run.** The scoring run (c2db88b) left 28 of the 168 survivor recordings without a score because no arm had a repetition; all 60 healthy recordings were scored. `rerun_scoreability_check.py` was written after that result was seen, and is labelled so. It reports, in aggregate, whether these recordings have no usable arm signal or a signal in which the repetition finder returns no cycle, with the signal's length and angle range. It fits no model, changes no result and selects no recording. The scoring is not repeated.
6. **18 Dec 2026, Vicon range of motion compared between the groups (asked by Dr. Lee on 18 Dec). Committed before any survivor motion-capture value is examined.** Until this commit, only the names of the survivor motion-capture files, their rate, and the share of frames in which each marker is present have been read (the check of 16 Dec, `check_Survivor_Motion_Capture.txt`). No angle has been computed from a survivor file.
   - *Question.* Does shoulder-elevation range of motion from the motion capture differ between the 30 survivors and the 30 healthy participants? All six exercises are reported in one table, with Holm correction across the six. Overhead Pumping and Pushdown Pumping are the two of interest, named here in advance. The analysis runs once and is reported whichever way it comes out.
   - *Files.* One file per participant and exercise, the exercise taken from the file name. Survivors: the lab's data folder on the research machine and, for files that are only there, the Box copy of 3 Dec (the listing of the 16 Dec check). Healthy: the folder the Vicon validation used. On record: 179 survivor files (30 participants; one has no Shoulder Roll file) and 180 healthy files (30 participants).
   - *Usable recording (the rule of the 16 Dec check).* For both arms, the shoulder marker, the elbow marker, CLAV and STRN are all present in 90% or more of the frames. By this rule 177 of the 179 survivor recordings and 174 of the 180 healthy recordings are usable; the six healthy recordings that are not are all six files of one participant.
   - *Range of motion (as in the Vicon validation: `rerun_vicon.py`, with the paper's `vicon.trial_angles` unchanged).* Shoulder elevation is the angle between the upper-arm vector (shoulder marker to elbow marker) and the downward axis of the trunk (STRN minus CLAV), at every frame of the recording (100 frames per second), unfiltered. The range of motion of an arm is the 95th minus the 5th percentile of that angle over the frames in which it is defined. The value of a recording is the mean of its two arms, as in the video analysis. The whole recording is used; no repetition finder is involved.
   - *The six healthy files whose subject name does not match their folder.* They are the six files in the folder of HLTH-F; the subject field inside them reads HLTH-A. They are not copies of HLTH-A's files (no two files on record are identical). A healthy-only look at body dimensions from the markers does not settle whether they come from another person than HLTH-A. **Main analysis: left out. One sensitivity run: included, as participant HLTH-F.**
   - *Comparison.* The paper's cohort method, unchanged (`mixed_model.fit_outcome`, as for KDI and the secondary outcomes): per exercise, the mean of the survivors minus the mean of the healthy participants; 95% interval from a participant bootstrap within group (4000 resamples, seed 20260817); p from the bootstrap standard error; Holm correction across the six exercises; effect size = the difference divided by the pooled standard deviation within the exercise. Reported per exercise and group: files on record, usable, in the analysis; the group means; the difference; the interval; the effect size; the adjusted p.
   - *Reported next to it, also fixed here.* The medians and a rank-based test (Mann-Whitney, Holm across the six); and the difference in video range of motion from the rerun (section 8), which comes from other recordings and an image-plane angle.
   - *Not done.* No comparison by affected and non-affected arm, and no other motion-capture measure.
   - *Code.* `rerun_vicon_rom_groups.py`, committed with this amendment. Tested on healthy files only, with healthy participants of odd number standing in for survivors (7 of 7 checks; `out/vicon_groups/selftest/`).
7. **18 Dec 2026, post hoc checks on the KDI outliers (asked by Dr. Lee on 18 Dec, after the scoring results were seen).** These are post hoc and labelled so wherever they are reported; the full-sample analysis of section 8 stays primary. Nothing is rescored: `rerun_posthoc_outliers.py` reads the trial values the scoring run wrote. It reports (1) the median KDI per exercise and group over all scored recordings; (2) a rank-based comparison between the groups per exercise (Mann-Whitney, two-sided), with Holm correction across the three pumping exercises, all six shown; (3) the Overhead Pumping contrast again, by the paper's method and by the rank-based test, without the survivor recordings whose KDI is above 5; (4) the share of the summed survivor KDI for Overhead Pumping that those recordings carry.
