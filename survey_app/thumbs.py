"""
Poster frames for the navigation strip.

One frame per case, taken from the patient video, cached to disk. Used by the
thumbnail navigator at the top of the evaluation page.

BLINDING
Cache filenames are hashed. The file name reaches the browser inside Streamlit's
media URL, and case numbers in cases.json encode the ranking, so a
name like CASE-04.png would hand over the label. Every thumbnail is rendered at
identical size, so size carries no information either.

The frame is taken at 35% of the clip rather than frame 0: the first frame is
often the patient standing still before the movement starts, which makes every
thumbnail look the same and useless for navigation.
"""
import os
import hashlib

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare",
                         "thumbs")
WIDTH = 190
AT_FRACTION = 0.35


def _key(case_id, video_path):
    """Cache key. The SOURCE VIDEO is part of the key: when the cases moved to
    the de-identified (face-pixelated) video set, a key of case_id alone kept
    serving thumbnails cut from the ORIGINAL videos - unblurred patient faces,
    from a cache nothing ever invalidated."""
    try:
        mtime = int(os.path.getmtime(video_path)) if video_path else 0
    except OSError:
        mtime = 0
    h = hashlib.sha256(f"lymcare-thumb::{case_id}::{video_path}::{mtime}::"
                       f"{WIDTH}::{AT_FRACTION}".encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{h[:20]}.jpg")


def thumb(case):
    """Return a path to this case's poster frame, or None if it cannot be made."""
    path = case.get("video")
    out = _key(case["case_id"], path)
    if os.path.exists(out):
        return out
    if not path or not os.path.exists(path):
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * AT_FRACTION))
        okf, frame = cap.read()
        if not okf:                       # seek failed on a variable-rate file
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            okf, frame = cap.read()
        cap.release()
        if not okf or frame is None:
            return None
        h, w = frame.shape[:2]
        scale = WIDTH / float(w)
        frame = cv2.resize(frame, (WIDTH, max(1, int(round(h * scale)))),
                           interpolation=cv2.INTER_AREA)
        os.makedirs(CACHE_DIR, exist_ok=True)
        cv2.imwrite(out, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return out if os.path.exists(out) else None
    except Exception:
        return None


def build_all(cases):
    made, missing = 0, []
    for c in cases:
        if thumb(c):
            made += 1
        else:
            missing.append(c["case_id"])
    return made, missing


if __name__ == "__main__":
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    cases = json.load(open(os.path.join(here, "cases.json")))["cases"]
    n, missing = build_all(cases)
    print(f"{n}/{len(cases)} thumbnails -> {CACHE_DIR}")
    for m in missing:
        print("  could not build:", m)
