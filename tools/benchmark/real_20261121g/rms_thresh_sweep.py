#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""rms 对二值化阈值的敏感性：定位 NEW 的 rms 是否由二值化阈值不稳造成。
若 NEW 随阈值剧烈波动、WPS 平稳 → 根因是二值化对比度/墨色不均。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
CASES = [('OLD', 'up2_up2_out.png', 3213),
         ('NEW', 'lac6_rawangle_angtable_p2_out.png', 3218),
         ('WPS', 'wps_pair_wps.jpg', 1610)]


def topline(img, y0, y1, thr, x0r=0.05, x1r=0.78):
    h, w = img.shape
    x0, x1 = int(w * x0r), int(w * x1r)
    roi = img[y0:y1, x0:x1]
    bw = cv2.threshold(roi, thr, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0:
            continue
        if not (0.35 <= ww / hh <= 3.2):
            continue
        if not (15 <= hh <= 80):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh + y0))
    pts.sort()
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs, ys = xs[m], ys[m]
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    return np.degrees(np.arctan(c[0])), float(np.sqrt((r ** 2).mean())), len(xs)


THRS = [90, 110, 130, 150, 170, 190, 210]
print('thr  ' + '  '.join('%4d' % t for t in THRS))
for tag, fn, cy in CASES:
    im = cv2.imread(os.path.join(D, fn), 0)
    row = []
    for t in THRS:
        r = topline(im, cy - 50, cy + 50, t)
        row.append('%4.1f' % r[1] if r else '  --')
    print('%-4s %s' % (tag, ' '.join(row)))
