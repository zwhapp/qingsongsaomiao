#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""实验：在最终二值图上做轻量形态学桥接，把被切碎的字连回单连通域，
用可信量尺测 rms 下降量。关键约束：不能把相邻的字连起来（字间距 >> 笔画间隙）。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))


def topline(img, y0, y1, thr=150, x0r=0.05, x1r=0.78):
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


def bridge(ink, k):
    """ink: 墨=255。用矩形核闭运算桥接同字碎片。"""
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    return cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kern)


cases = [('OLD', 'up2_up2_out.png', 3213),
         ('NEW', 'lac6_rawangle_angtable_p2_out.png', 3218),
         ('WPS', 'wps_pair_wps.jpg', 1610)]
KS = [0, 2, 3, 4, 5, 6, 7]
print('=== 闭运算核尺寸 vs rms（只报 NEW 全图桥接后，行带重测） ===')
for tag, fn, cy in cases:
    g = cv2.imread(os.path.join(D, fn), 0)
    row = []
    for k in KS:
        if k == 0:
            gg = g
        else:
            ink = (g < 150).astype(np.uint8) * 255
            ink2 = bridge(ink, k)
            gg = 255 - ink2
        r = topline(gg, cy - 50, cy + 50)
        row.append('%4.1f' % r[1] if r else '  --')
    print('%-4s %s' % (tag, ' '.join(row)))
print('KS =', KS)
