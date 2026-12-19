"""
Parser for the healthy-cohort Vicon 3D motion-capture exports.

File layout (Vicon "Trajectories" CSV):
  row 1 : "Trajectories"
  row 2 : sample rate (Hz), e.g. 100
  row 3 : marker names, one per 3-column group -> "<subject>:RSHO",,,...
  row 4 : "Frame,Sub Frame,X,Y,Z,X,Y,Z,..."
  row 5 : units ( mm )
  row 6+: data

Marker set (15): RSHO RELB RARM RWRISTLATERAL RWRISTMEDIAL
                 LSHO LELB LARM LWRISTLATERAL LWRISTMEDIAL
                 CLAV STRN LBAK UBAK RBAK

This is GOLD-STANDARD 3D data and is used two ways in the revision:
  * Task 3 - build the healthy-cohort reference angular trajectories.
  * Task 2 - serve as the INDEPENDENT reference against which the 2D-pose and
    GVHMR measurements are validated (Dr. Lee's memo explicitly permits
    "validated 3D motion capture" as the reference; GVHMR may not be the truth).
"""
import numpy as np
import pandas as pd

MARKERS = ["RSHO", "RELB", "RARM", "RWRISTLATERAL", "RWRISTMEDIAL",
           "LSHO", "LELB", "LARM", "LWRISTLATERAL", "LWRISTMEDIAL",
           "CLAV", "STRN", "LBAK", "UBAK", "RBAK"]


def read_vicon(path):
    """-> (dict marker -> (T,3) array in mm, fps). Missing samples are NaN."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        lines = f.read().splitlines()
    fps = float(lines[1].split(",")[0])

    names = lines[2].split(",")
    # marker name appears at the first column of each XYZ triple
    idx = {}
    for i, nm in enumerate(names):
        nm = nm.strip()
        if not nm:
            continue
        short = nm.split(":")[-1]
        if short in MARKERS:
            idx[short] = i

    data = pd.read_csv(path, skiprows=5, header=None, encoding="utf-8-sig",
                       on_bad_lines="skip", low_memory=False)
    out = {}
    for m, c in idx.items():
        blk = data.iloc[:, c:c + 3].apply(pd.to_numeric, errors="coerce").values
        out[m] = blk.astype(float)
    return out, fps


# --------------------------------------------------------------------------- #
# joint angles from markers
# --------------------------------------------------------------------------- #
def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n < 1e-9, 1e-9, n)


def _ang(a, b):
    """angle (deg) between two (T,3) vector arrays."""
    d = (_unit(a) * _unit(b)).sum(-1)
    return np.degrees(np.arccos(np.clip(d, -1, 1)))


def trunk_axis(mk):
    """Superior (up) axis of the trunk: mid-shoulder -> ... using CLAV/STRN.

    CLAV (clavicle, superior) minus STRN (sternum, inferior) points UP along the
    trunk, giving a subject-referenced vertical that is robust to lab alignment."""
    return mk["CLAV"] - mk["STRN"]


def shoulder_elevation(mk, side):
    """Humeral elevation (deg) relative to the trunk's inferior direction.

    0 deg  = arm hanging down along the trunk
    90 deg = arm horizontal
    180 deg= arm fully overhead
    Computed as the angle between the upper-arm vector (SHO->ELB) and the DOWN
    axis of the trunk, so it is invariant to how the subject faces the cameras."""
    sho = mk[f"{side}SHO"]
    elb = mk[f"{side}ELB"]
    down = -trunk_axis(mk)
    return _ang(elb - sho, down)


def elbow_flexion(mk, side):
    """Elbow flexion (deg): 0 = fully extended, larger = more flexed.

    Upper-arm vector (SHO->ELB) and forearm vector (ELB->WR) are COLLINEAR when
    the arm is straight, so the angle between them is already the anatomical
    flexion angle (0 deg at full extension). No 180-x inversion."""
    sho, elb = mk[f"{side}SHO"], mk[f"{side}ELB"]
    wl, wm = mk[f"{side}WRISTLATERAL"], mk[f"{side}WRISTMEDIAL"]
    wr = (wl + wm) / 2.0
    return _ang(elb - sho, wr - elb)


def wrist_center(mk, side):
    return (mk[f"{side}WRISTLATERAL"] + mk[f"{side}WRISTMEDIAL"]) / 2.0


ANGLES = {
    "shoulder_elevation": shoulder_elevation,
    "elbow_flexion": elbow_flexion,
}


def trial_angles(mk):
    """-> dict like {'R_shoulder_elevation': (T,), 'L_elbow_flexion': (T,), ...}"""
    out = {}
    for side in ("R", "L"):
        for name, fn in ANGLES.items():
            try:
                out[f"{side}_{name}"] = fn(mk, side)
            except KeyError:
                pass
    return out
