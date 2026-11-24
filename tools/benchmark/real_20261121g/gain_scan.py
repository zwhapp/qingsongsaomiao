#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""增益扫描实验：对全页线性场 (s0,s1) 乘 gain，用两种口径测量上下半页残余。

口径A: 单字连通域斜率（nlfield_proto.glyph_slopes）——正文可信区。
口径B: 下半页表格横线 Hough 角度（真值锚点）。
基线 field: s0=0.0754, s1=-0.1789 (v80 全页场，未限幅)。
"""
import cv2, numpy as np, os
from nlfield_proto import glyph_slopes
D = os.path.dirname(os.path.abspath(__file__))

S0, S1 = 0.0754, -0.1789


def apply_linear(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = s0 + s1 * r
    dy = np.clip(s * (xx - w / 2.0), -h * 0.10, h * 0.10)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def hough_table_angles(gray):
    """下半页长横线（表格框线）Hough 角度，取中位数。"""
    h, w = gray.shape
    lo = int(h * 0.5)
    band = gray[lo:h, :]
    edges = cv2.Canny(band, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80,
                            minLineLength=int(w * 0.25), maxLineGap=6)
    angs = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1 or abs(dy) > abs(dx):
                continue
            angs.append(np.degrees(np.arctan2(float(dy), float(dx))))
    return sorted(angs)


def main():
    gray = cv2.imread(os.path.join(D, 'fp_current_dwgray.png'), 0)
    h, w = gray.shape
    print('input %dx%d' % (w, h))
    for gain in [0.0, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8]:
        out = apply_linear(gray, S0 * gain, S1 * gain)
        gl = glyph_slopes(out)
        up = [v for y, v in gl if 0.15 < y < 0.45]
        dn = [v for y, v in gl if y > 0.62]
        ha = hough_table_angles(out)
        hm = np.median(ha) if ha else float('nan')
        print('gain=%.1f glyph-up-med=%+.4f n=%d glyph-dn-med=%+.4f n=%d '
              'hough-lower-med=%+.2fdeg n=%d' % (
                  gain, np.median(up), len(up), np.median(dn), len(dn), hm, len(ha)))


if __name__ == '__main__':
    main()
