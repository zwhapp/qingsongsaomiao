#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B 原型：逐行局部拉直（cubic sheet 逐 span 思想）。

对每一行文字，用字中心拟合二次基线 y=c0+c1*xn+c2*xn²，
然后仅在每行带内施加反向位移把该行拉直。与整页二次场的区别：
每行的 c2 独立估计，不假设 c2(r) 有平滑规律。
"""
import cv2, numpy as np, sys
sys.path.insert(0, '.')
from glyph_curv_diag import glyph_curv


def glyph_rows(gray):
    """返回 [(y_center, c0,c1,c2, xs, ys), ...]，口径同 glyph_curv"""
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    gx, gy = [], []
    for i in range(1, n):
        x, y, bwI, bh, area = stats[i]
        if bh <= 0: continue
        ar = bwI / bh
        if area < 8 or ar < 0.35 or ar > 3.0: continue
        if bh < 5 or bh > 30: continue
        if y <= h * 0.05 or y + bh >= h * 0.98: continue
        gx.append(cents[i][0]); gy.append(cents[i][1])
    if len(gx) < 20: return []
    order = np.argsort(gy)
    xs = np.array(gx)[order]; ys = np.array(gy)[order]
    groups, st = [], 0
    for k in range(1, len(ys)):
        if ys[k] - ys[k-1] > 8.0:
            groups.append(list(range(st, k))); st = k
    groups.append(list(range(st, len(ys))))
    out = []
    for g in groups:
        if len(g) < 8: continue
        gx_ = xs[g]; gy_ = ys[g]
        if gx_.max() - gx_.min() < w * 0.32: continue
        out.append((gy_.mean(), gx_, gy_))
    return out


def linewise_straighten(gray, gain=1.0):
    """对每行独立拉直：dy = gain*c2*xn² + gain*c1*xn（消掉该行的斜+弯）"""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy_field = np.zeros((h, w), np.float32)
    rows = glyph_rows(gray)
    for yc, gx_, gy_ in rows:
        xmin, xmax = gx_.min(), gx_.max()
        half = (xmax - xmin) / 2.0
        c0, c1, c2 = np.polyfit((gx_ - gx_.mean())/half, gy_, 2)
        # 该行的 y 影响范围：字高 + 行距，取 ~1.5*平均字高
        band = 18.0
        mask = np.exp(-((yy - yc) / band) ** 2)
        xn = (xx - gx_.mean()) / half
        dy_line = gain * (c1 * xn + c2 * xn * xn) * mask
        dy_field += dy_line
    dy_field = np.clip(dy_field, -h*0.05, h*0.05)
    return cv2.remap(gray, xx, np.clip(yy+dy_field, 0, h-1).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), rows


if __name__ == '__main__':
    g = cv2.imread('up2_up2_dwgray.png', 0)
    h, w = g.shape
    W, H = 760, 420
    items = []
    for gain in [0.0, 0.5, 1.0]:
        im, rows = linewise_straighten(g, gain)
        items.append(('gain=%.1f' % gain, im))
        cv2.imwrite('up2_linewise_%02d.png' % int(gain*100), im)
    can = np.full((len(items)*(H+34), W, 3), 245, np.uint8)
    for j, (lab, im) in enumerate(items):
        band = cv2.resize(im[int(h*0.42):int(h*0.85), :], (W, H), interpolation=cv2.INTER_AREA)
        can[j*(H+34):j*(H+34)+H, :] = np.dstack([band]*3)
        cv2.putText(can, lab, (8, j*(H+34)+26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30,20,220), 2)
    cv2.imwrite('up2_linewise_ab.png', can)
    print('rows detected:', len(glyph_curv(g)), 'saved')
