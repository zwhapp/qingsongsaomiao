#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""可信量尺 V2（去标点/去碎片，跨分辨率可比）。

V1 (rms_truth.py) 的缺陷：把所有连通域都当字顶，导致引号(-18/-22)、
逗号(+33) 等标点被算进去，NEW rms 虚高到 14.4。

V2 口径：
  1) 候选连通域：area>=25, 0.35<=ww/hh<=3.5, 10<=hh<=0.05*图高
  2) 取候选字高的上四分位 H（完整汉字总是最高的一群；中位数会被
     数量更多的标点拉偏，故不用中位）—— 相对量，跨分辨率可比
  3) 只保留"完整汉字"：0.80H<=hh<=1.25H 且 area>=0.15*H^2
     —— 排除标点(矮/小) 与被切成上下两块的碎片(约半高)
  4) 去首尾5%，字顶=top+0.06*hh，最小二乘线性拟合，rms=残差std
  额外输出二次 rms / sag 供曲率分析。

用法：py rms_char.py            跑内置 CASE
      py rms_char.py --dump    打印每字明细
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
# cy 是内容对齐后"最后一段第一行"的中心，各版本不同（手工定位）
CASES = [
    ('OLD',    'up2_up2_out.png',                 3213),
    ('V4',     'angtable4_angtable_p2_out.png',    3209),
    ('NEW',    'lac6_rawangle_angtable_p2_out.png',3218),
    ('R2',     'rounds2_angtable_p2_out.png',      3218),
    ('WPS',    'wps_pair_wps.jpg',                 1610),
]


def measure(img, cy, half=50, dump=False, tag=''):
    h, w = img.shape
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = img[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw)
    cand = []
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if a < 25 or hh <= 0:
            continue
        ar = ww / hh
        if not (0.35 <= ar <= 3.5):
            continue
        if not (10 <= hh <= 0.05 * h):
            continue
        cand.append((x + ww / 2, y + 0.06 * hh + y0, hh, ww, a))
    if len(cand) < 8:
        return None
    H = float(np.percentile([c[2] for c in cand], 75))
    # 完整汉字筛选（相对口径）
    chars = [c for c in cand
             if 0.80 * H <= c[2] <= 1.25 * H and c[4] >= 0.15 * H * H]
    if len(chars) < 6:
        return None
    chars.sort()
    xs = np.array([c[0] for c in chars])
    ys = np.array([c[1] for c in chars])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi)
    xs, ys = xs[m], ys[m]
    if len(xs) < 6:
        return None
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    lin = float(np.sqrt((r ** 2).mean()))
    A2 = np.vstack([xs ** 2, xs, np.ones_like(xs)]).T
    c2 = np.linalg.lstsq(A2, ys, rcond=None)[0]
    r2 = ys - A2 @ c2
    quad = float(np.sqrt((r2 ** 2).mean()))
    sag = float(c2[0] * ((xs.max() - xs.min()) / 2) ** 2)
    ang = float(np.degrees(np.arctan(c[0])))
    if dump:
        print('  [%s] H=%.1f cand=%d chars=%d kept=%d' %
              (tag, H, len(cand), len(chars), len(xs)))
        order = np.argsort(np.abs(r))[::-1][:6]
        for k in order:
            print('    x=%6.0f top=%7.1f resid=%+6.1f (hh=%.0f ww=%.0f a=%d)' %
                  (xs[k], ys[k], r[k], chars[k][2], chars[k][3], chars[k][4]))
    return dict(H=H, ang=ang, lin=lin, quad=quad, sag=sag,
                n=len(xs), detail=(xs, ys, c, r))


def main():
    dump = '--dump' in sys.argv
    print('%-5s %6s %7s %7s %7s %7s %5s %7s' %
          ('tag', 'H', 'ang', 'lin', 'quad', 'sag', 'n', 'lin/H'))
    for tag, fn, cy in CASES:
        im = cv2.imread(os.path.join(D, fn), 0)
        if im is None:
            print(tag, 'MISSING', fn)
            continue
        res = measure(im, cy, dump=dump, tag=tag)
        if res is None:
            print(tag, 'none')
            continue
        print('%-5s %6.1f %+7.2f %7.2f %7.2f %+7.1f %5d %7.3f' %
              (tag, res['H'], res['ang'], res['lin'], res['quad'],
               res['sag'], res['n'], res['lin'] / res['H']))


if __name__ == '__main__':
    main()
