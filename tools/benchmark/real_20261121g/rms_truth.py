#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""用户连线法可信量尺（复刻产生 OLD15.0/NEW14.4/WPS5.3 的原脚本）。
只用画面左侧 5%~78% 避开右侧装订暗块；固定阈值150；单字连通域；
字顶=bbox顶+6%字高；最小二乘拟合；rms=残差std。
新增：--viz 输出每字顶散点+拟合线，--dump 打印每字明细。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
CASES = [
    ('OLD', 'up2_up2_out.png', 3213),
    ('V4', 'angtable4_angtable_p2_out.png', 3209),
    ('NEW', 'lac6_rawangle_angtable_p2_out.png', 3218),
    ('WPS', 'wps_pair_wps.jpg', 1610),
]


def topline(img, y0, y1, x0r=0.05, x1r=0.78, thr=150, dump=False, tag=''):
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
        pts.append((x + ww / 2, y + 0.06 * hh + y0, hh, ww, area))
    pts.sort()
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi)
    xs, ys = xs[m], ys[m]
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    ang = np.degrees(np.arctan(c[0]))
    rms = float(np.sqrt((r ** 2).mean()))
    if dump:
        print('  [%s] chars=%d kept=%d hh_med=%.1f area_med=%.0f' %
              (tag, len(pts), len(xs), np.median([p[2] for p in pts]),
               np.median([p[4] for p in pts])))
        order = np.argsort(np.abs(r))[::-1][:8]
        for k in order:
            print('    x=%6.0f top=%6.1f resid=%+6.1f  (hh=%d ww=%d a=%d)' %
                  (xs[k], ys[k], r[k], pts[k][2], pts[k][3], pts[k][4]))
    return ang, rms, len(xs), (xs, ys, c, r)


viz = '--viz' in sys.argv
for tag, fn, cy in CASES:
    im = cv2.imread(os.path.join(D, fn), 0)
    if im is None:
        print(tag, 'MISSING', fn)
        continue
    ret = topline(im, cy - 50, cy + 50, dump='--dump' in sys.argv, tag=tag)
    if not ret:
        print(tag, 'none')
        continue
    ang, rms, n, detail = ret
    print('%-4s ang=%+.2f° rms=%.2f n=%d' % (tag, ang, rms, n))
    if viz:
        xs, ys, c, r = detail
        crop = im[cy - 50:cy + 50, :]
        v = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        for x, y, rr in zip(xs, ys, r):
            col = (0, 0, 255) if abs(rr) > 12 else ((0, 160, 0) if abs(rr) < 6 else (0, 200, 255))
            cv2.circle(v, (int(x), int(y - (cy - 50))), 3, col, -1)
        for x in [xs[0], xs[-1]]:
            yy = c[0] * x + c[1] - (cy - 50)
            cv2.circle(v, (int(x), int(yy)), 5, (255, 0, 0), -1)
        x0 = xs.min(); x1 = xs.max()
        p0 = (int(x0), int(c[0] * x0 + c[1] - (cy - 50)))
        p1 = (int(x1), int(c[0] * x1 + c[1] - (cy - 50)))
        cv2.line(v, p0, p1, (255, 0, 0), 2)
        cv2.putText(v, '%s ang=%+.2f rms=%.1f' % (tag, ang, rms), (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        cv2.imwrite(os.path.join(D, 'rms_truth_%s.png' % tag), v)
print('done' if not viz else 'wrote rms_truth_*.png')
