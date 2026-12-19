"""Stretch check, after extraction and before any feature (RERUN_PROTOCOL.md section 7).

Per recording: the ratio of shoulder width to shoulder-to-hip length in pixel units,
median over frames with both shoulders and both hips found. Per participant: the
median over her recordings. Compared: participants 6 to 30 (480x640 files) against
the phone-format recordings (participants 1 to 5 candidates, healthy stand-alone).
If the two medians differ by more than 15%, STOP: nothing else is computed and the
result goes to Dr. Lee first. A squeezed 9:16 picture would change the ratio by 33%.

    /opt/conda/bin/python rerun_stretch_check.py   -> out/stretch_check.txt ; exit code 1 if it fails
"""
import collections, os, sys
import numpy as np
from rerun_common import MIN_VIS, OUT, PRIVATE_MANIFEST, load_pose, read_csv


def ratio(z):
    xy, ex, vis = z["xy"].astype(float), z["extra"].astype(float), z["vis"].astype(float)
    w, h = float(z["width"]), float(z["height"])
    ok = (vis[:, 0] >= MIN_VIS) & (vis[:, 1] >= MIN_VIS) & (ex[:, 1, 2] >= MIN_VIS) & (ex[:, 2, 2] >= MIN_VIS)
    if ok.sum() < 10:
        return np.nan
    sw = np.hypot((xy[:, 0, 0] - xy[:, 1, 0]) * w, (xy[:, 0, 1] - xy[:, 1, 1]) * h)
    ms = (xy[:, 0, :] + xy[:, 1, :]) / 2; mh = (ex[:, 1, :2] + ex[:, 2, :2]) / 2
    trunk = np.hypot((ms[:, 0] - mh[:, 0]) * w, (ms[:, 1] - mh[:, 1]) * h)
    return float(np.nanmedian(sw[ok] / trunk[ok]))


groups = {"survivors 6-30 (480x640)": ("survivor_take", "survivor_reviewed"),
          "phone format: survivors 1-5": ("candidate_1to5",),
          "phone format: healthy stand-alone": ("healthy_main",)}
per = {g: collections.defaultdict(list) for g in groups}
seen = set()
for r in read_csv(PRIVATE_MANIFEST):
    for g, roles in groups.items():
        if r["role"] in roles and (g, r["sha256"]) not in seen:
            seen.add((g, r["sha256"]))
            z = load_pose(r["sha256"])
            if z is not None:
                v = ratio(z)
                if np.isfinite(v):
                    per[g][r["participant"]].append(v)
lines = ["Stretch check (protocol section 7): shoulder width / shoulder-to-hip length, pixel units"]
med = {}
for g, d in per.items():
    pm = np.array([np.median(v) for v in d.values()])
    med[g] = float(np.median(pm)) if len(pm) else np.nan
    lines.append(f"  {g}: participants {len(pm)}, recordings {sum(len(v) for v in d.values())}, "
                 f"median of participant medians {med[g]:.3f}" + (f" (lowest {pm.min():.3f}, highest {pm.max():.3f})" if len(pm) else ""))
phone = np.median([np.median(v) for g in list(groups)[1:] for v in per[g].values()])
diff = med["survivors 6-30 (480x640)"] / phone - 1
lines.append(f"  phone format, all: median {phone:.3f}")
lines.append(f"  survivors 6-30 against phone format: {100 * diff:+.1f}%  (limit 15%; a squeezed 9:16 picture: +33%)")
passed = abs(diff) <= 0.15
lines.append("  RESULT: " + ("passed, the scoring may run" if passed else "FAILED: STOP, nothing else is computed; to Dr. Lee first"))
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "stretch_check.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if passed else 1)
