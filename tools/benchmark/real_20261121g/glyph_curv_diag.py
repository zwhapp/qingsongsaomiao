#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""弧度真值（稳健口径）：单字连通域中心按行聚类，逐行拟合二次 y=c0+c1*x+c2*x²。

复刻 glyphSlopesK 的字形筛选，但多拟合一个二次项。输出每行的
c2（弧度，归一化 x∈[-1,1] 的端点落差 px）与斜率，对比 raw/NEW/WPS。
"""
import cv2
import numpy as np


def glyph_curv(gray, verbose=False):
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    gx, gy = [], []
    for i in range(1, n):
        x, y, bwI, bh, area = stats[i]
        if bh <= 0:
            continue
        ar = bwI / bh
        if area < 8 or ar < 0.35 or ar > 3.0:
            continue
        if bh < 5 or bh > 30:
            continue
        if y <= h * 0.05 or y + bh >= h * 0.98:
            continue
        gx.append(cents[i][0]); gy.append(cents[i][1])
    if len(gx) < 20:
        return []
    order = np.argsort(gy)
    xs = np.array(gx)[order]; ys = np.array(gy)[order]
    groups = []
    st = 0
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] > 8.0:
            groups.append(list(range(st, k))); st = k
    groups.append(list(range(st, len(ys))))
    out = []
    for g in groups:
        if len(g) < 8:
            continue
        gx_ = xs[g]; gy_ = ys[g]
        xmin, xmax = gx_.min(), gx_.max()
        if xmax - xmin < w * 0.32:
            continue
        xn = (gx_ - gx_.mean()) / ((xmax - xmin) / 2.0)
        co = np.polyfit(xn, gy_, 2)
        c2, c1 = co[0], co[1]
        slope = c1 / ((xmax - xmin) / 2.0)
        out.append({'r': gy_.mean() / (h - 1.0), 'c2': c2,
                    'slope': slope, 'n': len(g)})
    return out


def report(name, gray):
    sl = glyph_curv(gray)
    print('\n=== %s (rows=%d) ===' % (name, len(sl)))
    for d in sl:
        print('  r=%.3f c2=%+7.3f slope=%+.4f n=%d' %
              (d['r'], d['c2'], d['slope'], d['n']))
    up = [d['c2'] for d in sl if d['r'] < 0.5]
    dn = [d['c2'] for d in sl if d['r'] > 0.6]
    print('  >> up c2 med=%+.3f(n=%d) | dn c2 med=%+.3f(n=%d)' %
          (np.median(up) if up else float('nan'), len(up),
           np.median(dn) if dn else float('nan'), len(dn)))
    return sl


def main():
    raw = cv2.imread('dump_p64_dwgray.png', 0)
    new = cv2.resize(cv2.imread('v45d_p64_out.png', 0),
                     (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    wps = cv2.resize(cv2.imread('wps_work.png', 0),
                     (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_AREA)
    report('RAW', raw)
    report('NEW gain1.5', new)
    report('WPS', wps)


if __name__ == '__main__':
    main()
