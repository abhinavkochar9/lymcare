"""Build the recording manifest of the rerun (RERUN_PROTOCOL.md section 2).

Two files:
  manifest_private.csv  (research machine only: with paths and file names)
  manifest.csv          (committed: participant, exercise, role, SHA-256, length, frames,
                         size, rate, rule, marks; no file name, no path, no date)

Roles
  survivor_take       participants 6-30: the earliest take of 20 s or more (rule "first_20s"),
                      else the longest take (rule "fallback_longest"); SURV-K, SURV-J left out
  survivor_reviewed   the file the August reviewers watched (16 cases)
  candidate_1to5      every video file of participants 1-5 (assigned later, section 2)
  healthy_main        healthy participants 1..10 stand-alone recordings, participant = folder
  healthy_small       the 480x640, 25 frames/s copies of those recordings, made 16 Dec
  healthy_capture25   videos recorded during the motion capture (video-motion-ACTn), healthy participants 1..25
Marks
  real_speed_fail     chosen survivor take whose wall-clock length is off by more than 5%, or unknown
  under_20s           any file shorter than 20 s

    python rerun_build_manifest.py
"""
import collections, datetime, glob, hashlib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from rerun_common import HOME, LF, DATA, PRIVATE_MANIFEST, MANIFEST, ACT, write_csv

FFPROBE = os.path.join(HOME, "miniconda3/envs/smolvla/bin/ffprobe")
RAW = os.path.join(HOME, "research/projects/lymphfit/Lymphfit_all/Lympfit_Class_Models/Breast Cancer Patient Data")
BOX_B = os.path.join(HOME, "research/datasets/lymphfit_box_2026-12/Breast Cancer Patient Data")
BOX_H = os.path.join(HOME, "research/datasets/lymphfit_box_2026-12/Healthy Participant Data")
HEALTHY = os.path.join(HOME, "research/datasets/lymphfit_healthy/videos")
SMALL = os.path.join(HOME, "research/datasets/lymphfit_rerun_pose/healthy_format_test/videos_480x640_25")
SITE = os.path.join(HOME, "lymphfit-site")
NAME = re.compile(r"^(?P<ex>.+)_(?P<d>\d{4}-\d{2}-\d{2})_(?P<t>\d{2}-\d{2}-\d{2})\.mp4$")
EXCLUDED = {"SURV-K", "SURV-J"}
COLS_PUBLIC = ["participant", "exercise", "role", "sha256", "length_s", "frames", "width", "height", "rate", "rule", "marks"]


EXNAME = {"Deep Breath": "DeepBreathing", "Overhead Pumping": "OverheadPumping", "Pushdown Pumping": "PushdownPumping",
          "Horizontal Pumping": "HorizontalPumping", "Shoulder Roll": "ShoulderRoll", "Clasp and Spread": "ClaspAndSpread"}


def canon(ex):
    return EXNAME.get(ex, ex.replace(" ", ""))


def code(folder):                       # TOLF-Bnn -> TOLFBnn ; TOLF-Hnn -> TOLF-Hnn
    m = re.match(r"TOLF-?B(\d+)", folder)
    return f"TOLFB{int(m.group(1)):02d}" if m else folder


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def probe(p):
    j = json.loads(subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets", "-print_format", "json",
                                   "-show_streams", "-show_format", p], capture_output=True, text=True, timeout=300).stdout)
    s = j["streams"][0]; num, den = s.get("avg_frame_rate", "0/1").split("/")
    rate = float(num) / float(den) if float(den) else 0.0
    frames = int(s.get("nb_read_packets") or s.get("nb_frames") or 0)
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        rot = int(sd.get("rotation", rot) or rot)
    rot = int(s.get("tags", {}).get("rotate", rot) or rot)
    w, h = int(s["width"]), int(s["height"])
    if abs(rot) in (90, 270):           # displayed size (phone files store landscape with a rotation)
        w, h = h, w
    created = (s.get("tags", {}).get("creation_time") or j.get("format", {}).get("tags", {}).get("creation_time")
               or j.get("format", {}).get("tags", {}).get("com.apple.quicktime.creationdate") or "")
    return dict(frames=frames, rate=round(rate, 3), length_s=round(frames / rate, 3) if rate else 0.0, width=w, height=h,
                created=created)


def info(p):
    d = probe(p); d["sha256"] = sha(p); d["path"] = p
    return d


rows = []


def add(participant, exercise, role, d, rule="", marks=(), extra=None):
    m = list(marks)
    if d["length_s"] < 20 and "under_20s" not in m:
        m.append("under_20s")
    r = dict(participant=participant, exercise=exercise, role=role, rule=rule, marks=";".join(m), **d)
    r.update(extra or {})
    rows.append(r)


def many(paths):
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(paths, ex.map(info, paths)))


# ------------------------------------------------------------------ survivors 6 to 30
takes = collections.defaultdict(list)
for d in sorted(glob.glob(os.path.join(RAW, "TOLF-B*"))):
    pid = code(os.path.basename(d))
    if not (6 <= int(pid[5:]) <= 30) or pid in EXCLUDED:
        continue
    for p in glob.glob(os.path.join(d, "Video*", "*.mp4")):
        m = NAME.match(os.path.basename(p))
        if m:
            start = datetime.datetime.strptime(m["d"] + " " + m["t"], "%Y-%m-%d %H-%M-%S")
            takes[(pid, canon(m["ex"]))].append((start, p))
I = many([p for v in takes.values() for _, p in v])


def real_speed(start, p, length):
    wall = (datetime.datetime.fromtimestamp(os.path.getmtime(p)) - start).total_seconds()
    for shift in (0, 3600, -3600, 5 * 3600, 6 * 3600):        # the clock offsets allowed in the 16 Dec check
        w = wall - shift
        if 3 <= w <= 600 and length > 0:
            return w / length
    return None


for (pid, ex), v in sorted(takes.items()):
    v = sorted(v)
    long_enough = [(s, p) for s, p in v if I[p]["length_s"] >= 20]
    if long_enough:
        (s, p), rule = long_enough[0], "first_20s"
    else:
        (s, p), rule = max(v, key=lambda sp: I[sp[1]]["length_s"]), "fallback_longest"
    ratio = real_speed(s, p, I[p]["length_s"])
    marks = [] if ratio is not None and abs(ratio - 1) <= 0.05 else ["real_speed_fail"]
    add(pid, ex, "survivor_take", I[p], rule, marks, dict(take_rank=[q for _, q in v].index(p) + 1, n_takes=len(v),
                                                         real_speed_ratio="" if ratio is None else round(ratio, 4)))

# ------------------------------------------------------------------ the 16 reviewed files
key = json.load(open(os.path.join(SITE, "private/survey_key.json")))
cl = json.load(open(os.path.join(LF, "revision/survey_app/cases.json")))
cl = cl if isinstance(cl, list) else cl.get("cases", list(cl.values()))
served = [c for c in cl if c["case_id"] in key]
for c in served:
    p = str(c["video"])
    pid = code(re.sub(r"TOLFB(\d+)", r"TOLF-B\1", c["patient_INTERNAL"]))
    raw = [t for d in glob.glob(os.path.join(RAW, re.sub(r"TOLFB(\d+)", r"TOLF-B\1", pid), "Video*"))
           for t in glob.glob(os.path.join(d, "*.mp4")) if os.path.basename(t) == os.path.basename(p)]
    src = raw[0] if raw else p
    d = info(src)
    m = NAME.match(os.path.basename(src))
    add(pid, canon(m["ex"]) if m else c.get("exercise_key", c["exercise"]), "survivor_reviewed", d, "reviewed_file",
        extra=dict(case_id=c["case_id"], same_as_take=any(r["sha256"] == d["sha256"] and r["role"] == "survivor_take" for r in rows)))

# ------------------------------------------------------------------ participants 1 to 5: every file is a candidate
for n in range(1, 6):
    for d in glob.glob(os.path.join(BOX_B, f"TOLF-B{n:02d}")):
        files = sorted(p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True)
                       if p.lower().endswith((".mov", ".mp4", ".m4v")))
        for p, i in many(files).items():
            nm = os.path.basename(p)
            m = re.search(r"-video-(?:(emg_left|emg_right|motion)-)?(ACT\d)\.", nm)
            add(f"TOLFB{n:02d}", ACT.get(m.group(2), "") if m else "", "candidate_1to5", i, "pending_assignment",
                extra=dict(pass_in_name=(m.group(1) or "") if m else "", created=i["created"]))

# ------------------------------------------------------------------ healthy
H = sorted(glob.glob(os.path.join(HEALTHY, "TOLF-H*", "*-video-ACT?.mov")))
for p, i in many(H).items():
    pt = os.path.basename(os.path.dirname(p)); ex = ACT[p.rsplit("-", 1)[-1][:4]]
    add(pt, ex, "healthy_main", i, "only_file")
    s = os.path.join(SMALL, f"{pt}-video-{p.rsplit('-', 1)[-1][:4]}.mp4")
    if os.path.exists(s):
        add(pt, ex, "healthy_small", info(s), "copy_480x640_25", extra=dict(source_sha256=i["sha256"]))
C = sorted(p for p in glob.glob(os.path.join(BOX_H, "TOLF-H*", "Videos", "*-video-motion-ACT?.mov")))
for p, i in many(C).items():
    pt = os.path.basename(os.path.dirname(os.path.dirname(p)))
    add(pt, ACT[p.rsplit("-", 1)[-1][:4]], "healthy_capture25", i, "only_file")

# ------------------------------------------------------------------ write
os.makedirs(DATA, exist_ok=True)
priv_cols = COLS_PUBLIC + ["path", "created", "take_rank", "n_takes", "real_speed_ratio", "case_id", "same_as_take", "pass_in_name", "source_sha256"]
write_csv(PRIVATE_MANIFEST, rows, priv_cols)
pub = [{k: r.get(k, "") for k in COLS_PUBLIC} for r in rows]
write_csv(MANIFEST, pub, COLS_PUBLIC)

c = collections.Counter(r["role"] for r in rows)
print("manifest rows by role:", dict(c))
print("survivor takes by rule:", dict(collections.Counter(r["rule"] for r in rows if r["role"] == "survivor_take")))
print("survivor takes marked real_speed_fail:", sum("real_speed_fail" in r["marks"] for r in rows if r["role"] == "survivor_take"))
print("reviewed files that are also the chosen take:", sum(1 for r in rows if r["role"] == "survivor_reviewed" and r.get("same_as_take")))
print("distinct files:", len({r["sha256"] for r in rows}))
print("candidates 1-5 per participant:", dict(collections.Counter(r["participant"] for r in rows if r["role"] == "candidate_1to5")))
print("healthy per role and participant count:", {k: len({r['participant'] for r in rows if r['role'] == k}) for k in ("healthy_main", "healthy_small", "healthy_capture25")})
