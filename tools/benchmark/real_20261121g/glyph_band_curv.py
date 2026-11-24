#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""逐行带只取完整汉字连通域，测字顶线性 rms / 二次 rms / 弧度。

口径：与 rms_truth.py 相同的单字筛选 + 字顶=top+0.06*hh，
但剔除标点/碎片（hh>=40 且 area>=300），并在每行带内重新线性/二次拟合。
用于判断真实几何弧度在全页的分布，而非被标点污染的 rms。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))


def band_stats(img, cy, half=50, glyph_only=True):
    h, w = img.shape
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = img[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 25 or hh <= 0:
            continue
        if not (0.35 <= ww / hh <= 3.2):
            continue
        if not (15 <= hh <= 80):
            continue
        if glyph_only and (hh < 40 or a < 300):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh + y0, hh, a))
    pts.sort()
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi)
    xs, ys = xs[m], ys[m]
    if len(xs) < 6:
        return None
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    A2 = np.vstack([xs ** 2, xs, np.ones_like(xs)]).T
    c2 = np.linalg.lstsq(A2, ys, rcond=None)[0]
    r2 = ys - A2 @ c2
    return dict(n=len(xs), ang=np.degrees(np.arctan(c[0])),
                lin=float(np.sqrt((r ** 2).mean())),
                quad=float(np.sqrt((r2 ** 2).mean())),
                curv=float(c2[0]),
                sag=float(c2[0] * ((xs.max() - xs.min()) / 2) ** 2))


def scan(tag, fn, centers):
    im = cv2.imread(os.path.join(D, fn), 0)
    if im is None:
        print(tag, 'MISSING', fn)
        return
    print('\n=== %s %s ===' % (tag, im.shape))
    for cy in centers:
        s = band_stats(im, cy)
        if s is None:
            print('  y=%4d  --' % cy)
        else:
            print('  y=%4d n%2d ang%+.2f lin%5.2f quad%5.2f sag%+6.1f' %
                  (cy, s['n'], s['ang'], s['lin'], s['quad'], s['sag']))


if __name__ == '__main__':
    # NEW 输出 4020 高，WPS 2564 高；按页面比例取相同相对位置
    new_y = [int(4020 * r) for r in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.85)]
    wps_y = [int(2564 * r) for r in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.85)]
    scan('NEW', 'lac6_rawangle_angtable_p2_out.png', new_y)
    scan('NEW_R2', 'rounds2_angtable_p2_out.png', new_y)
    scan('WPS', 'wps_pair_wps.jpg', wps_y)
    scan('OLD', 'up2_up2_out.png', [int(4020 * r) for r in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.80, 0.85)])
