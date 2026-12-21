# LYMCARE: A Feasibility Study of Exercise-Specific Multimodal Movement Assessment in Breast Cancer Rehabilitation

Companion repository of the manuscript of that title (IEEE Journal of Biomedical and Health
Informatics, second revision): protocol, analysis code and aggregate results.

It holds four things and nothing else:

1. the analysis protocol, committed before the analysis, with its seven dated amendments;
2. the analysis code that produced the reported results;
3. the aggregate result tables;
4. the application used for the blinded evaluation.

**No participant data are distributed.** There are no recordings, no pose or sensor files, no values
for a single participant, recording or rated case, no evaluator ratings and no lists of files.

## Layout

| Path | Content |
|---|---|
| `rerun/RERUN_PROTOCOL.md` | The protocol (version 3) and amendments 1 to 7 |
| `rerun/rerun_*.py` | Analysis scripts, one per protocol section (pose extraction, scoring and cohort comparison, sensitivity analyses, motion capture, EMG, cross-modal analyses, post hoc checks, Figure 3) |
| `rerun/out/` | Aggregate outputs of those scripts; `selftest/` folders hold the outputs of the code tests run before any survivor value was examined |
| `evaluation/` | Agreement analysis of the two evaluator panels, its self-test, the agreement functions it loads (`agreement_functions.py`), and the aggregate agreement tables |
| `format_test/` | Test of how video format alone moves the kinematic features, in healthy recordings |
| `scripts/` | Modules the analysis scripts import: motion-capture reader, repetition finder, cohort model and bootstrap, exercise classifier features |
| `survey_app/` | The blinded-evaluation application (Streamlit): rubric, sign-in, case viewer, response store, agreement analysis |

## Where each reported result comes from

| In the manuscript | File |
|---|---|
| Table II, pose against motion capture (healthy) | `rerun/out/vicon/Vicon_Agreement.csv` |
| Table III, KDI by exercise | `rerun/out/main/Table_IV.csv` |
| Table IV, sensitivity analyses | `rerun/out/cutoff_2hz/`, `cutoff_4hz/`, `limit_0p6/`, `no_marked/`, `ref25/`, `format_matched/`, `survivors_1to5/` |
| Table V, motion-capture range of motion by cohort | `rerun/out/vicon_groups/Vicon_ROM_Groups.csv` |
| Table VI, KDI by feature | `rerun/out/main/features.csv` |
| Table VII, evaluator agreement | `evaluation/Panel_Agreement.csv` |
| Table VIII, cross-modal associations | `rerun/out/crossmodal/Table_VI_KDI_EMG.csv`, `Table_VI_Pain.csv` |
| Table IX, modality ablation | `rerun/out/crossmodal/Table_VII_Ablation.csv`, `Table_VII_Paired_Differences.csv` |
| Table X, video-format test | `format_test/format_test_Healthy.txt`, `format_test_Healthy_per_feature.csv` |
| Within-trial EMG results | `rerun/out/emg/Within_Trial_EMG.csv` |
| Post hoc outlier checks | `rerun/out/posthoc_outliers/` |
| Figure 3 | drawn by `rerun/rerun_figure3.py`; its summary values are in `rerun/out/main/KDI_violin_column_values.txt` |

Output files keep the names they had when they were written. Some names carry the table number of
an earlier draft (for example `Table_IV.csv` is Table III of the manuscript); the table above gives
the current numbers.

## What differs from the code and outputs as committed

The files are the ones the analysis used, with these changes made for publication:

- **Participant study codes are replaced by placeholders** (`SURV-A`, `HLTH-B`, ...) in the protocol,
  in comments, in constants and in the labels of two output tables. The key is held by the study
  team. Identifiers of the form `TOLFB9x` in the EMG self-test are synthetic and were left.
- The lines of one output (`rerun/out/vicon/vicon_summary.txt`) that gave a value for each healthy
  participant are removed.
- The files of Figure 3 are not included, because every point in them is one recording.
- The lists of recordings used by the scripts (file names, checksums, exercise assignments) are not
  included.
- Paths that named the account on the research machine are written from the home directory (`~`).

No number in any table was changed.

## Running the code

The scripts read the study data from paths on the study's research machine and cannot be run
without those data. `rerun/rerun_common.py` defines the paths. The scripts import the modules in
`scripts/` from the study workspace (`revision/scripts/...`; `scripts/kdi_cohort/mixed_model.py`
is `revision/results_revision/01_kdi_cohort/mixed_model.py` there;
`evaluation/agreement_functions.py` holds the three functions the agreement analysis loads from
the first-revision agreement script, which is not included). The self-tests
(`--selftest`) run on healthy or synthetic data only.

Python 3 with numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, OpenCV and MediaPipe;
the application also needs Streamlit.
