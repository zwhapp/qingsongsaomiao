"""Offline validation of profile-based right-edge detection for book-spine gutter.

Goal: given a warped-source gray image, detect the right boundary where the
main page ends (before the dark gutter / adjacent page), and compare against
WPS-derived ground truth where available.
"""
import cv2
import numpy as np
import sys


def paper_column_profile(gray):
    h, w = gray.shape
    y0, y1 = int(h * 0.12), int(h * 0.88)
    step = max(1, (y1 - y0) // 48)
    out = np.zeros(w, dtype=np.float32)
    for x in range(w):
        vals = np.sort(gray[y0:y1:step, x].astype(np.float32))
        out[x] = vals[min(len(vals) - 1, int(len(vals) * 0.9))]
    return out


def smooth(prof, rad=6):
    w = len(prof)
    out = np.zeros(w, dtype=np.float32)
    for x in range(w):
        s = ws = 0.0
        for d in range(-rad, rad + 1):
            xx = x + d
            if 0 <= xx < w:
                wt = np.exp(-(d * d) / 8.0)
                s += prof[xx] * wt
                ws += wt
        out[x] = s / ws
    return out


def detect_right_edge(gray, debug=False):
    """Return x of the paper's right boundary (gutter onset), or -1."""
    h, w = gray.shape
    prof = smooth(paper_column_profile(gray))
    # paper interior reference = median of profile over mid-page columns
    interior = np.median(prof[int(w * 0.30):int(w * 0.70)])
    # scan from rightmost toward left, find first x where profile rises back
    # to >= 0.90*interior AND stays there (paper-to-gutter transition)
    thr = interior * 0.90
    right_zone = prof[int(w * 0.75):]
    # gutter columns are those below threshold near the right
    below = right_zone < thr
    if not below.any():
        return -1, prof, interior
    # leftmost below-threshold column in right zone = gutter onset
    gx = int(w * 0.75) + int(np.argmax(below))
    if debug:
        print("  interior=%.1f thr=%.1f gutter onset x=%d (%.1f%%)" %
              (interior, thr, gx, 100.0 * gx / w))
    return gx, prof, interior


if __name__ == "__main__":
    for path in sys.argv[1:]:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print("skip", path)
            continue
        gx, prof, interior = detect_right_edge(gray, debug=True)
        h, w = gray.shape
        print("%s: %dx%d right_edge=%d (%.1f%%) interior=%.1f" %
              (path.split("/")[-1], w, h, gx, 100.0 * gx / w if gx >= 0 else -1, interior))
