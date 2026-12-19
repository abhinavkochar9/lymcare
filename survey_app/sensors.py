"""
Static sensor snapshots for the blinded exercise screen.

WHAT THIS IS FOR
The reviewer is asked (Q3) how different the patient's "angular or movement
trajectory" is from the reference performance. Judging that from video alone is
hard, so each exercise screen carries small static plots: joint angle over the
trial with the expert overlaid, the wrist path, and the EMG envelope.

Snapshots, not the interactive viewer: they render as images, cost nothing to
draw, and cannot be scrubbed - so they add evidence without turning a 45-minute
survey into a data-exploration session.

BLINDING
Nothing here may distinguish a LYMCARE-best case from a LYMCARE-worst one except
the data itself. So: no case identifier, no composite score, no label, and
identical styling, axes and colours for every case. Cache filenames are hashed,
because the file name reaches the browser as part of the media URL.

WHAT THE PLOTS DO AND DO NOT SUPPORT
Time is FRACTIONAL TRIAL TIME (0-1), not seconds. There is no shared clock across
video, pose and EMG (see case_data.py): the EMG index is a bare sample counter
and the pose CSVs have no timestamps, and for some trials the EMG covers a longer
window than the video. So the x-axis supports "the shape of the whole trial",
never "at this moment in the movement, that muscle fired".

EMG is normalized to EACH TRIAL'S OWN PEAK, because MVIC was not collected. Two
consequences the caption states outright: an amplitude cannot be called high or
low, and heights CANNOT be compared between a patient's two exercises or between
people, because each panel is scaled by a different divisor.
"""
import os
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare",
                         "sensor_snaps")

PATIENT_C = "#2b7fb8"
EXPERT_C = "#9aa7b0"
EMG_C = "#7b5ea7"
GRID = "#e3e8ec"
DPI = 110

EMG_LABEL = {"DELTOID_Affected": "Deltoid (affected)",
             "DELTOID_NonAffected": "Deltoid (other)",
             "BICEPS_Affected": "Biceps (affected)",
             "BICEPS_NonAffected": "Biceps (other)",
             "FOREARM_Affected": "Forearm (affected)",
             "FOREARM_NonAffected": "Forearm (other)"}


def _key(case_id, kind):
    """Hashed cache name - the file name reaches the browser in the media URL,
    and case numbers encode the LYMCARE label."""
    h = hashlib.sha256(f"lymcare-snap::{case_id}::{kind}::v2".encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{h[:20]}.png")


def _style(ax):
    ax.grid(True, color=GRID, lw=.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3cbd2")
    ax.tick_params(labelsize=7, colors="#5b6771", length=3)


def angles_snapshot(payload, case_id):
    """Four joint-angle panels, patient against expert reference."""
    ap, ae = payload.get("angles_patient"), payload.get("angles_expert")
    if not ap:
        return None
    out = _key(case_id, "angles")
    if os.path.exists(out):
        return out
    os.makedirs(CACHE_DIR, exist_ok=True)

    panels = [("R_shoulder", "Right shoulder elevation"),
              ("L_shoulder", "Left shoulder elevation"),
              ("R_elbow", "Right elbow flexion"),
              ("L_elbow", "Left elbow flexion")]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 3.3), dpi=DPI)
    for ax, (k, title) in zip(axes.ravel(), panels):
        n = len(ap[k])
        x = [i / (n - 1) for i in range(n)]
        if ae and ae.get(k):
            m = len(ae[k])
            ax.plot([i / (m - 1) for i in range(m)], ae[k], color=EXPERT_C,
                    lw=1.6, label="Reference")
        ax.plot(x, ap[k], color=PATIENT_C, lw=1.6, label="Patient")
        ax.set_title(title, fontsize=8, color="#2c3742", pad=3)
        ax.set_xlim(0, 1)
        _style(ax)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right",
                      handlelength=1.2)
    fig.supxlabel("fraction of trial", fontsize=7, color="#7f8b95")
    fig.supylabel("degrees", fontsize=7, color="#7f8b95")
    fig.tight_layout(pad=.5)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def wrist_snapshot(payload, case_id):
    """Wrist path, shoulder-centred and shoulder-width scaled."""
    wp, we = payload.get("wrist_patient"), payload.get("wrist_expert")
    if not wp:
        return None
    out = _key(case_id, "wrist")
    if os.path.exists(out):
        return out
    os.makedirs(CACHE_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), dpi=DPI)
    for ax, side, title in zip(axes, ("R", "L"), ("Right wrist path",
                                                  "Left wrist path")):
        if we and we.get(side):
            ax.plot(we[side]["x"], we[side]["y"], color=EXPERT_C, lw=1.5,
                    label="Reference")
        ax.plot(wp[side]["x"], wp[side]["y"], color=PATIENT_C, lw=1.5,
                label="Patient")
        ax.set_title(title, fontsize=8, color="#2c3742", pad=3)
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False, handlelength=1.2)
    fig.supxlabel("shoulder widths from mid-shoulder", fontsize=7, color="#7f8b95")
    fig.tight_layout(pad=.5)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def emg_snapshot(payload, case_id):
    """EMG envelopes, each trial normalized to its own peak."""
    emg = payload.get("emg")
    if not emg:
        return None
    out = _key(case_id, "emg")
    if os.path.exists(out):
        return out
    os.makedirs(CACHE_DIR, exist_ok=True)

    chans = [c for c in EMG_LABEL if c in emg]
    if not chans:
        return None
    fig, axes = plt.subplots(len(chans), 1, figsize=(6.4, .62 * len(chans) + .5),
                             dpi=DPI, sharex=True)
    axes = [axes] if len(chans) == 1 else list(axes)
    for ax, c in zip(axes, chans):
        v = emg[c]
        n = len(v)
        x = [i / (n - 1) for i in range(n)]
        ax.fill_between(x, v, color=EMG_C, alpha=.22, linewidth=0)
        ax.plot(x, v, color=EMG_C, lw=1.1)
        ax.set_ylabel(EMG_LABEL[c], fontsize=6.5, rotation=0, ha="right",
                      va="center", color="#5b6771", labelpad=6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 105)
        ax.set_yticks([])
        _style(ax)
    axes[-1].set_xlabel("fraction of trial", fontsize=7, color="#7f8b95")
    fig.tight_layout(pad=.4)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def build_all(payload, case_id):
    return {"angles": angles_snapshot(payload, case_id),
            "wrist": wrist_snapshot(payload, case_id),
            "emg": emg_snapshot(payload, case_id)}
