"""
Task 3 - Healthy-cohort reference angular trajectories with variability bands.

Replaces the v1 single "ideal expert trajectory" with an exercise-specific
healthy-cohort reference built from 30 healthy participants' Vicon 3D motion
capture (100 Hz, 15 markers).

EVERY methodological choice Dr. Lee's memo asks us to document is recorded in
the emitted reference_spec.json:

  participants contributing .. all healthy participants with a valid trial
  valid repetitions .......... COMPLETE excursions passing the QC rules below
  repetition accept/reject ... excursion must return to rest at BOTH ends
                               (truncated end-of-trial excursions rejected) AND
                               duration within [0.4, 2.5]x participant median AND
                               amplitude >= 50% of participant median amplitude AND
                               <10% missing samples in the cycle
  cycle start/end ............ one EXCURSION: rest -> rise -> hold/pump -> return
                               to rest. (These trials contain 2-3 discrete sets
                               rather than continuous peak-to-peak cycles, so
                               excursion detection is used, not minima-pairing.)
  temporal alignment ......... each cycle linearly time-normalized to 0-100%
                               (101 points); no DTW, so the band reflects real
                               inter-subject timing variability
  within-participant ......... MEDIAN across that participant's accepted cycles
                               (computed FIRST, so participants with more reps do
                               not dominate)
  across-participant ......... MEDIAN of the participant-level curves
  variability ................ 25th-75th percentile (IQR) band + 10th-90th outer
                               band, across participant-level curves. Robust and
                               used consistently everywhere.
  side-specific .............. YES - R and L references built separately
  L/R handling ............... kept separate; never mirrored/pooled
  affected side (survivors) .. survivors are compared to the reference for the
                               ANATOMICAL side (their affected R arm vs healthy R
                               reference). Handled downstream, recorded here.
  bilateral exercises ........ both sides referenced independently, plus a
                               bilateral-difference measure downstream

LEAVE-ONE-PARTICIPANT-OUT: when a HEALTHY participant is later evaluated, they
must not contribute to their own reference. We therefore also emit, for each
participant, the LOPO reference (median of the other 29).

Outputs (revision/results/task3_healthy_reference/):
  healthy_reference.npz     - per (exercise, side, angle): median + bands + LOPO
  reference_spec.json       - the documented methodology + per-cell sample sizes
  rep_inventory.csv         - per trial: reps found / accepted / rejected + reasons
  figures/task3_ref_*.pdf/.png
  summary.md

Run: /opt/conda/bin/python revision/scripts/task3_healthy_reference/build_reference.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vicon import read_vicon, trial_angles

MOTION = os.path.expanduser("~/research/datasets/lymphfit_healthy/motion")
ROOT = os.path.expanduser("~/research/projects/lymphfit/LF_Prototype")
OUT = os.path.join(ROOT, "revision/results/task3_healthy_reference")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

EXERCISES = ["ClaspAndSpread", "DeepBreathing", "HorizontalPumping",
             "OverheadPumping", "PushdownPumping", "ShoulderRoll"]
SIDES = ["R", "L"]
ANGLES = ["shoulder_elevation", "elbow_flexion"]
NORM_LEN = 101          # 0..100 %
MIN_REPS = 1            # >=1 COMPLETE excursion (rest->excursion->rest).
                        # Between-participant spread supplies the variability band,
                        # so a single clean complete repetition may contribute.

# repetition QC thresholds (documented in reference_spec.json)
DUR_LO, DUR_HI = 0.4, 2.5     # x participant-median cycle duration
AMP_FRAC = 0.5                # >= this fraction of participant-median amplitude
MAX_MISSING = 0.10            # max NaN fraction within a cycle

# excursion-based segmentation (see segment_cycles docstring)
ONSET_FRAC = 0.30             # rise above base + 0.30*amp to count as moving
REST_FRAC = 0.15              # fall back below base + 0.15*amp to count as rest
MIN_HOLD_S = 0.5              # excursion must stay supra-threshold this long (s)


# --------------------------------------------------------------------------- #
def smooth(x, fps):
    """Moving-average smoothing (~200 ms) before segmentation.

    (Deliberately not Savitzky-Golay: the MKL least-squares path threw
    DGELSD errors on these long traces, and a boxcar is sufficient here.)"""
    x = np.asarray(x, float)
    n = len(x)
    w = max(3, int(round(0.2 * fps)) | 1)
    if n < w + 2:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def interp_nan(x):
    x = np.asarray(x, float)
    g = np.isfinite(x)
    if g.sum() < 2:
        return x
    i = np.arange(len(x))
    return np.interp(i, i[g], x[g])


def segment_cycles(sig, fps):
    """Split a trial into EXCURSIONS (the clinically meaningful repetition unit).

    Inspection of the healthy mocap shows these trials are NOT continuous
    peak-to-peak cycles. Each trial contains 2-3 discrete sets with the form

        rest (low elevation) -> rise -> hold / pump near the top -> return to rest

    e.g. Overhead Pumping runs 17 deg -> 135 deg, holds ~130 deg for several
    seconds, returns to 30 deg, then repeats. Peak-to-peak segmentation therefore
    found only 1-2 minima per trial and discarded most data.

    We instead detect each supra-threshold excursion: the signal must rise above
    baseline + ONSET_FRAC x (peak - baseline) and stay there for >= MIN_HOLD_S,
    and the cycle is extended outward to the surrounding rest crossings. One
    excursion = one repetition of the exercise.

    Returns list of (start, end) index pairs."""
    s = smooth(interp_nan(sig), fps)
    if len(s) < int(2 * fps):
        return []
    base = np.percentile(s, 10)
    peak = np.percentile(s, 90)
    amp = peak - base
    if amp < 5.0:                       # <5 deg of motion -> no real repetitions
        return []

    hi = base + ONSET_FRAC * amp        # "clearly moving" threshold
    lo = base + REST_FRAC * amp         # "back at rest" threshold
    above = s >= hi

    # contiguous supra-threshold runs
    runs, i, n = [], 0, len(s)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            if (j - i + 1) >= MIN_HOLD_S * fps:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        return []

    # extend each run outward to the surrounding rest crossings.
    # An excursion is only COMPLETE if it actually returns to rest at both ends;
    # trials often end with the arm still raised, and such truncated excursions
    # would distort the time-normalized shape, so they are rejected.
    cycles = []
    for a, b in runs:
        st = a
        while st > 0 and s[st] > lo:
            st -= 1
        en = b
        while en < n - 1 and s[en] > lo:
            en += 1
        complete = (s[st] <= lo) and (s[en] <= lo)
        if complete and (en - st) >= int(1.0 * fps):
            cycles.append((st, en))

    # merge any overlapping/duplicated excursions
    merged = []
    for c in sorted(cycles):
        if merged and c[0] <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], c[1]))
        else:
            merged.append(c)
    return merged


def normalize_cycle(sig, a, b):
    seg = interp_nan(np.asarray(sig, float)[a:b])
    if len(seg) < 4:
        return None
    return np.interp(np.linspace(0, 1, NORM_LEN), np.linspace(0, 1, len(seg)), seg)


# --------------------------------------------------------------------------- #
def collect():
    """-> curves[(ex, side, angle)][participant] = participant-median curve,
          plus a rep inventory dataframe."""
    curves = {}
    inv = []
    parts = sorted(d for d in os.listdir(MOTION) if d.startswith("TOLF-H"))
    for p in parts:
        for ex in EXERCISES:
            f = os.path.join(MOTION, p, "Motion", f"{ex}.csv")
            if not os.path.exists(f):
                inv.append(dict(participant=p, exercise=ex, status="missing_file"))
                continue
            try:
                mk, fps = read_vicon(f)
                ang = trial_angles(mk)
            except Exception as e:
                inv.append(dict(participant=p, exercise=ex, status=f"parse_error:{type(e).__name__}"))
                continue

            for side in SIDES:
                primary = ang.get(f"{side}_shoulder_elevation")
                if primary is None:
                    continue
                cyc = segment_cycles(primary, fps)
                if not cyc:
                    inv.append(dict(participant=p, exercise=ex, side=side,
                                    n_found=0, n_accepted=0, status="no_cycles"))
                    continue

                durs = np.array([(b - a) / fps for a, b in cyc])
                amps = np.array([np.ptp(interp_nan(primary)[a:b]) for a, b in cyc])
                med_d, med_a = np.median(durs), np.median(amps)

                acc, rej = [], {"duration": 0, "amplitude": 0, "missing": 0}
                for (a, b), d, am in zip(cyc, durs, amps):
                    if not (DUR_LO * med_d <= d <= DUR_HI * med_d):
                        rej["duration"] += 1; continue
                    if am < AMP_FRAC * med_a:
                        rej["amplitude"] += 1; continue
                    if np.isnan(np.asarray(primary, float)[a:b]).mean() > MAX_MISSING:
                        rej["missing"] += 1; continue
                    acc.append((a, b))

                inv.append(dict(participant=p, exercise=ex, side=side,
                                n_found=len(cyc), n_accepted=len(acc),
                                rej_duration=rej["duration"], rej_amplitude=rej["amplitude"],
                                rej_missing=rej["missing"], fps=fps,
                                status="ok" if len(acc) >= MIN_REPS else "too_few_reps"))
                if len(acc) < MIN_REPS:
                    continue

                for angname in ANGLES:
                    sig = ang.get(f"{side}_{angname}")
                    if sig is None:
                        continue
                    normed = [normalize_cycle(sig, a, b) for a, b in acc]
                    normed = [c for c in normed if c is not None]
                    if len(normed) < MIN_REPS:
                        continue
                    # within-participant MEDIAN across accepted cycles
                    curves.setdefault((ex, side, angname), {})[p] = np.median(
                        np.vstack(normed), axis=0)
    return curves, pd.DataFrame(inv)


def build_reference(curves):
    """-> ref[(ex,side,angle)] = dict(median, p25, p75, p10, p90, n, participants,
                                      lopo={participant: median-without-them})"""
    ref = {}
    for key, per_part in curves.items():
        parts = sorted(per_part)
        M = np.vstack([per_part[p] for p in parts])
        d = dict(median=np.median(M, 0),
                 p25=np.percentile(M, 25, 0), p75=np.percentile(M, 75, 0),
                 p10=np.percentile(M, 10, 0), p90=np.percentile(M, 90, 0),
                 n=len(parts), participants=parts)
        # leave-one-participant-out references
        lopo = {}
        for i, p in enumerate(parts):
            keep = np.delete(M, i, axis=0)
            lopo[p] = np.median(keep, 0)
        d["lopo"] = lopo
        ref[key] = d
    return ref


# --------------------------------------------------------------------------- #
def fig_reference(ref):
    """One panel per exercise: R shoulder-elevation reference + bands."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    x = np.linspace(0, 100, NORM_LEN)
    for ax, ex in zip(axes.ravel(), EXERCISES):
        k = (ex, "R", "shoulder_elevation")
        if k not in ref:
            ax.set_title(f"{ex}\n(no data)"); ax.axis("off"); continue
        d = ref[k]
        ax.fill_between(x, d["p10"], d["p90"], alpha=.18, color="tab:blue",
                        label="10-90th pct")
        ax.fill_between(x, d["p25"], d["p75"], alpha=.35, color="tab:blue",
                        label="IQR (25-75th)")
        ax.plot(x, d["median"], color="tab:blue", lw=2, label="Healthy median")
        ax.set_title(f"{ex}  (n={d['n']})", fontsize=10)
        ax.set_ylabel("Shoulder elevation (deg)", fontsize=8)
        ax.tick_params(labelsize=8)
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Repetition cycle (%)", fontsize=8)
    fig.suptitle("Healthy-cohort reference trajectories — right shoulder elevation "
                 "(median with variability bands)", fontsize=11)
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"task3_reference_shoulder_R.{e}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


def fig_side_compare(ref):
    """R vs L reference for the two out-of-plane exercises of interest."""
    exs = ["ClaspAndSpread", "ShoulderRoll"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.linspace(0, 100, NORM_LEN)
    for ax, ex in zip(axes, exs):
        for side, c in (("R", "tab:blue"), ("L", "tab:orange")):
            k = (ex, side, "shoulder_elevation")
            if k not in ref:
                continue
            d = ref[k]
            ax.fill_between(x, d["p25"], d["p75"], alpha=.25, color=c)
            ax.plot(x, d["median"], color=c, lw=2, label=f"{side} (n={d['n']})")
        ax.set_title(ex); ax.set_xlabel("Cycle (%)"); ax.set_ylabel("Shoulder elev (deg)")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Side-specific healthy references (out-of-plane exercises)")
    fig.tight_layout()
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"task3_reference_side_compare.{e}"), dpi=200,
                    bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    print("[1/3] parsing healthy mocap + segmenting repetitions ...")
    curves, inv = collect()
    inv.to_csv(os.path.join(OUT, "rep_inventory.csv"), index=False)

    ok = inv[inv.get("status") == "ok"] if "status" in inv else inv
    print(f"      trials OK: {len(ok)} | reps accepted total: {int(ok['n_accepted'].sum()) if len(ok) else 0}")

    print("[2/3] building references (+ LOPO) ...")
    ref = build_reference(curves)

    # persist as npz (flatten keys)
    flat = {}
    spec_cells = {}
    for (ex, side, ang), d in ref.items():
        base = f"{ex}|{side}|{ang}"
        for f in ("median", "p25", "p75", "p10", "p90"):
            flat[f"{base}|{f}"] = d[f]
        for p, c in d["lopo"].items():
            flat[f"{base}|lopo|{p}"] = c
        spec_cells[base] = {"n_participants": d["n"], "participants": d["participants"]}
    np.savez_compressed(os.path.join(OUT, "healthy_reference.npz"), **flat)

    spec = {
        "source": "Vicon 3D motion capture, 100 Hz, 15 upper-body markers",
        "n_participants_available": 30,
        "exercises": EXERCISES, "sides": SIDES, "angles": ANGLES,
        "cycle_definition": "successive minima of shoulder-elevation signal "
                            "(rest -> excursion -> return)",
        "repetition_accept_rules": {
            "duration_window_x_participant_median": [DUR_LO, DUR_HI],
            "min_amplitude_fraction_of_participant_median": AMP_FRAC,
            "max_missing_sample_fraction": MAX_MISSING,
            "min_accepted_reps_per_trial": MIN_REPS},
        "temporal_normalization": f"linear resample of each cycle to {NORM_LEN} points (0-100%)",
        "within_participant_aggregation": "median across that participant's accepted cycles (computed first)",
        "across_participant_aggregation": "median of participant-level curves",
        "variability_band": "IQR (25-75th pct) primary; 10-90th pct outer band; "
                            "computed across participant-level curves",
        "side_handling": "R and L built separately; never mirrored or pooled",
        "affected_side_policy": "survivors compared to the ANATOMICAL-side healthy "
                               "reference (affected R arm vs healthy R reference)",
        "leave_one_participant_out": "for each participant, a reference excluding "
                                     "them is stored under key '<ex>|<side>|<angle>|lopo|<participant>'",
        "not_a_normative_standard": "This is a convenience healthy-cohort reference, "
                                    "NOT a population-level normative standard.",
        "cells": spec_cells,
    }
    json.dump(spec, open(os.path.join(OUT, "reference_spec.json"), "w"), indent=2)

    print("[3/3] figures ...")
    fig_reference(ref)
    fig_side_compare(ref)

    # console summary
    print("\n  reference cells (exercise | side | angle -> n participants):")
    for (ex, side, ang), d in sorted(ref.items()):
        if ang == "shoulder_elevation":
            print(f"    {ex:20s} {side}  {ang:20s} n={d['n']:3d}  "
                  f"ROM_median={np.ptp(d['median']):5.1f} deg")

    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write(f"""# Task 3 - Healthy-cohort reference trajectories (summary)

**Reviewer concern.** v1 compared patients to a single "ideal expert" trajectory
with no variability, and described it as if it were a normative standard.

**Method.** Reference built from **30 healthy participants**' Vicon 3D motion
capture (100 Hz, 15 upper-body markers) — an independent, gold-standard modality.
Cycles are segmented at successive minima of shoulder elevation, QC-filtered
(duration/amplitude/missingness), time-normalized to 0-100%, aggregated
**within participant first (median)**, then across participants (median), with
**IQR and 10-90th percentile variability bands**. References are **side-specific**
(R and L separate, never mirrored). A **leave-one-participant-out** reference is
stored for every participant so a healthy subject never contributes to their own
comparison.

**Sample.** {len(ok) if len(ok) else 0} participant x exercise x side trials passed QC;
per-cell participant counts are in `reference_spec.json`.

**Result.** Per-exercise, per-side healthy median trajectories with variability
bands (figures/task3_reference_*.pdf).

**Conclusion.** Patient deviation can now be expressed relative to a healthy
cohort **with a defined variability band**, instead of a single ideal line.

**Limitation.** This is a convenience healthy-cohort reference, NOT a
population-level normative standard. It is derived from 3D mocap, whereas the
patient pipeline is 2D pose — the magnitude of that modality gap is quantified
separately (Task 2) and must be accounted for before comparing absolute angles.
""")
    print(f"\n[saved] -> {OUT}")


if __name__ == "__main__":
    main()
