#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""从二值输出自身拟合右侧黑楔边界：取每行右侧最后一段连续黑run的起点，
稳健拟合斜线，线右涂白。只用最终输出，不依赖未导出的二值化输入。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))


def rightmost_runs(binimg):
    h, w = binimg.shape
    ink = binimg < 128
    xlo = int(w * 0.86)
    pts = []
    for y in range(h):
        row = ink[y, xlo:]
        # 找所有长度>=6的连续黑run
        d = np.diff(np.r_[False, row, False].astype(np.int8))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        runs = [(s, e) for s, e in zip(starts, ends) if e - s >= 6]
        if runs:
            s, e = runs[-1]
            pts.append((y, xlo + s, e - s))
    return pts


def robust_line(pts):
    if len(pts) < 20:
        return None
    ys = np.array([p[0] for p in pts], float)
    xs = np.array([p[1] for p in pts], float)
    # 只保留 x 在 90%~99.5% 的候选，排除普通正文行末
    lo, hi = np.percentile(xs, [60, 99])
    m = (xs >= lo) & (xs <= hi)
    if m.sum() < 10:
        return None
    ys2, xs2 = ys[m], xs[m]
    sl = [(xs2[j] - xs2[i]) / (ys2[j] - ys2[i])
          for i in range(len(ys2)) for j in range(i + 1, len(ys2))
          if abs(ys2[j] - ys2[i]) > 20]
    if not sl:
        return None
    slope = float(np.median(sl))
    inter = float(np.median(xs2 - slope * ys2))
    resid = xs2 - (slope * ys2 + inter)
    keep = np.abs(resid - np.median(resid)) < 25
    if keep.sum() >= 10:
        y3, x3 = ys2[keep], xs2[keep]
        slope = float(np.median([(x3[j] - x3[i]) / (y3[j] - y3[i])
                                 for i in range(len(y3)) for j in range(i + 1, len(y3))
                                 if abs(y3[j] - y3[i]) > 20]))
        inter = float(np.median(x3 - slope * y3))
    return slope, inter, int(keep.sum())


if __name__ == '__main__':
    im = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_out.png'), 0)
    pts = rightmost_runs(im)
    print('rows with right runs =', len(pts))
    line = robust_line(pts)
    print('line =', line)
    if line:
        s, b, n = line
        h, w = im.shape
        print('x@0=%.0f x@h=%.0f' % (b, s * h + b))
        out = im.copy()
        for y in range(h):
            x = int(round(s * y + b)) - 1
            x = max(0, min(w, x))
            out[y, x:] = 255
        cv2.imwrite(os.path.join(D, 'right_wedge_v2_fixed.png'), out)
        cv2.imwrite(os.path.join(D, 'right_wedge_v2_ab.png'), np.hstack([im, out]))
        print('ink%% %.2f -> %.2f' %
              (100 * np.mean(im < 128), 100 * np.mean(out < 128)))
