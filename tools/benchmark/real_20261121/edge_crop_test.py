"""Validate slanted paper-edge crop on the warped (pre-enhance) image.

The warped page has a straight slanted right edge. Near that edge the paper
darkens into the book gutter; Sauvola then paints it black and it swallows the
last characters. Fix: detect the slanted edge from the gray image per row band
and crop/whiten a strip just inside it BEFORE binarization.

Strategy: for each of N horizontal bands, scan from the right looking for the
first column where a *sustained bright* run (>= 15px) begins -- i.e. the border
fill (255) after the paper edge. The edge x = start of that bright run.
Fit a line through the band edges -> slanted crop boundary.
"""
import cv2
import numpy as np


def detect_slanted_right_edge(gray, debug=False):
    h, w = gray.shape
    n_bands = 9
    edges = []
    for bi in range(n_bands):
        ya = int(h * (0.08 + 0.84 * bi / n_bands))
        yb = int(h * (0.08 + 0.84 * (bi + 1) / n_bands))
        band = gray[ya:yb]
        # median over band -> suppress text strokes
        col = np.median(band, axis=0).astype(np.float32)
        col = cv2.GaussianBlur(col.reshape(1, -1), (1, 9), 0).ravel()
        # border fill is >=250 and sustained; find leftmost x in right 25% where
        # the next 20 columns are all >=250
        start_scan = int(w * 0.75)
        edge = -1
        for x in range(start_scan, w - 20):
            if col[x] >= 248 and col[x + 15] >= 248:
                edge = x
                break
        if edge < 0:
            edge = w  # no border found in this band
        edges.append(((ya + yb) // 2, edge))
    E = np.array(edges, float)
    # keep bands that actually found an edge (< w)
    valid = E[E[:, 1] < w * 0.999]
    if len(valid) < 3:
        return None, E
    A = np.polyfit(valid[:, 0], valid[:, 1], 1)
    if debug:
        print("  bands:", E.astype(int).tolist())
        print("  fit x=%.5f*y+%.1f" % (A[0], A[1]))
    return A, E


def apply_crop(gray, A, inset_px=20):
    h, w = gray.shape
    out = gray.copy()
    for y in range(h):
        edge = A[0] * y + A[1] - inset_px
        edge = int(max(w * 0.5, min(w, edge)))
        if edge < w:
            out[y, edge:] = 255
    return out


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        print("===", path, gray.shape)
        A, E = detect_slanted_right_edge(gray, debug=True)
        if A is None:
            print("  no edge")
            continue
        out = apply_crop(gray, A, inset_px=25)
        cv2.imwrite(path.replace(".png", "_crop.png"), out)
