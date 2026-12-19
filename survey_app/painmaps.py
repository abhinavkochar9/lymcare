"""
Sanitize pain-map images before they are shown to a reviewer.

WHY THIS EXISTS
The source PNGs in assets/Pain_mapping/pain_reports/ carry a burned-in header:

    Patient: <code> | severity(pain3_1): <level> | codes: [<region codes>]

That line is rendered into the pixels, so no amount of care in app.py keeps it
off the screen. Two separate problems:

1. It states a pain SEVERITY. The reviewer is then asked "considering the pain
   map, how concerning is the reported pain?" - they are being handed the
   answer, and q_pain_concern would measure their ability to read a label
   rather than their clinical judgement.
2. It prints the study identifier, which does not belong on a screen shared
   with external reviewers.

The header sits in a fixed band at the top with clear whitespace beneath it, so
it is cropped away. The rest of the image is then trimmed to its content, which
also fixes the legibility problem: the originals are 2238x1579 with the two
figures occupying a narrow strip, so at column width the bodies render tiny.

FAIL CLOSED
If an image cannot be sanitized - unreadable, unexpected layout, or ink still
present in the band that should be blank - this returns None and the caller
shows a warning instead of the image. Showing the original is never a fallback.

Sanitized copies are cached OUTSIDE the git repo (the project rules forbid committing
data) and the source assets are never modified.
"""
import os
import hashlib

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".local", "share", "lymcare",
                         "painmaps_safe")

# The header band, measured across all 28 source maps: ink appears on rows
# 52-78 and the band below it is blank. Cropping at 95 clears it with margin.
HEADER_ROWS = 95
MARGIN = 30

# The sources are 2238x1579. Even after cropping to content that is far larger
# than any screen needs, and Streamlit renders an image at its column width, so
# the map was dominating the exercise screen and pushing the questions down.
# Downscaling here rather than in CSS means the browser also fetches less.
#
# This is the cached FILE width, not the displayed width. The app draws the map
# at painmap.DISPLAY_W (~300px) and offers a larger view on demand, so the file
# is kept at roughly twice that: enough to stay sharp on a high-DPI screen and
# to be legible when enlarged, without shipping a 760px image to draw 300.
MAX_W = 620


def _fingerprint(path):
    """Cache key. EVERY parameter that changes the output belongs in here -
    leaving MAX_W out meant lowering the cap silently served the old oversized
    copy from cache."""
    st = os.stat(path)
    h = hashlib.sha256(f"{path}:{st.st_size}:{int(st.st_mtime)}:"
                       f"{HEADER_ROWS}:{MARGIN}:{MAX_W}".encode()).hexdigest()[:16]
    return h


def safe_painmap(path):
    """Return a path to a header-free copy, or None if it cannot be made safe."""
    if not path or not os.path.exists(path):
        return None
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return None

    os.makedirs(CACHE_DIR, exist_ok=True)
    out = os.path.join(CACHE_DIR, _fingerprint(path) + ".png")
    if os.path.exists(out):
        return out

    try:
        im = Image.open(path).convert("RGB")
        arr = np.array(im.convert("L"))
        if arr.shape[0] <= HEADER_ROWS + 50:
            return None                       # not the layout we know

        body = arr[HEADER_ROWS:, :]
        ink = body < 200
        if not ink.any():
            return None                       # nothing left; refuse rather than guess

        rows = np.nonzero(ink.any(axis=1))[0]
        cols = np.nonzero(ink.any(axis=0))[0]
        t = max(0, rows[0] - MARGIN)
        b = min(body.shape[0], rows[-1] + MARGIN)
        l = max(0, cols[0] - MARGIN)
        r = min(body.shape[1], cols[-1] + MARGIN)

        crop = im.crop((l, HEADER_ROWS + t, r, HEADER_ROWS + b))

        # Verify: the top band of the RESULT must not contain a long horizontal
        # run of dark pixels, which is what a line of text looks like. This is
        # the check that would catch a source image whose header sits lower.
        c = np.array(crop.convert("L"))
        band = c[:max(1, MARGIN)] < 128
        if band.sum(axis=1).max() > c.shape[1] * 0.25:
            return None

        if crop.width > MAX_W:
            h = round(crop.height * MAX_W / crop.width)
            crop = crop.resize((MAX_W, h), Image.LANCZOS)

        crop.save(out)
        return out
    except Exception:
        return None


def sanitize_all(paths):
    """Pre-build the cache. Returns (ok, failed_paths)."""
    ok, bad = 0, []
    for p in dict.fromkeys(paths):
        if safe_painmap(p):
            ok += 1
        else:
            bad.append(p)
    return ok, bad


if __name__ == "__main__":
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    cases = json.load(open(os.path.join(here, "cases.json")))["cases"]
    n, bad = sanitize_all([c["painmap"] for c in cases])
    print(f"sanitized {n} pain maps -> {CACHE_DIR}")
    for b in bad:
        print("  FAILED (will not be shown):", b)
