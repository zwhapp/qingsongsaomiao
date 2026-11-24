#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""用户连线法的精确复现 + 污染分离。

目标行 = 下方最后一段第一行（“凡人为善，不当望报”为中华传统慈善…）
面板来自 lac6_lower_ab.png（OLD|NEW|WPS，各 1200 宽）。
三面板该行 y 不同，故各自人工定带；测量口径严格按用户：
  ① 首末字墨色连线斜率（度）
  ② 行内其余字顶相对该连线的 rms

对比三种 robustness：
  raw   列级字顶原值（会被竖线/断裂污染）
  medf  列级字顶中值滤波（剔除竖线尖峰）
  glyph 字符级字顶（连通域 bbox 顶，天然免疫列级噪声）
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
im = cv2.imread(os.path.join(D, 'lac6_lower_ab.png'), cv2.IMREAD_GRAYSCALE)
assert im is not None
H, W = im.shape
PW = W // 3
# (band_top, band_bot, x_lo, x_hi) —— 依 diag_grid_* 肉眼定位
BANDS = {
    'OLD': (278, 320, 130, 1000),
    'NEW': (286, 320, 150, 1000),
    'WPS': (326, 358, 380, 1200),
}


def top_profile(g, y0, y1, x0, x1, thr=100):
    strip = g[y0:y1, x0:x1]
    ink = strip < thr
    top = np.full(strip.shape[1], np.nan)
    for c in range(strip.shape[1]):
        ys = np.where(ink[:, c])[0]
        if len(ys):
            top[c] = y0 + ys[0]
    return x0 + np.arange(strip.shape[1], dtype=float), top


def line_rms(xs, ys):
    v = ~np.isnan(ys)
    xs, ys = xs[v], ys[v]
    if len(xs) < 20:
        return None
    i0, i1 = 0, -1
    x0, x1 = xs[i0], xs[i1]
    if x1 - x0 < 10:
        return None
    y0, y1 = ys[i0], ys[i1]
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    line = y0 + (y1 - y0) / (x1 - x0) * (xs - x0)
    dev = ys - line
    return ang, float(np.sqrt(np.mean(dev ** 2))), float(np.abs(dev).max()), len(xs)


def glyph_tops(g, y0, y1, x0, x1):
    bw = (g[y0:y1, x0:x1] < 100).astype(np.uint8) * 255
    # 只闭合同行笔画，不跨字：3x3
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n, lab, st, cent = cv2.connectedComponentsWithStats(bw, 8)
    out = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if hh < 4 or hh > (y1 - y0) or ww < 3 or ww > 40 or area < 12:
            continue
        if ww / hh < 0.30 or ww / hh > 3.2:
            continue
        out.append((x0 + cent[i][0], y0 + y))
    if not out:
        return None, None
    out.sort()
    return np.array([p[0] for p in out]), np.array([p[1] for p in out], dtype=float)


for i, nm in enumerate(['OLD', 'NEW', 'WPS']):
    p = im[:, i * PW:(i + 1) * PW]
    y0, y1, x0, x1 = BANDS[nm]
    xs, top = top_profile(p, y0, y1, x0, x1)
    # 找最长连续有效段（排除行间空白）
    good = np.where(~np.isnan(top))[0]
    if len(good) == 0:
        print(nm, 'NO INK'); continue
    segs, st = [], good[0]
    for k in range(1, len(good)):
        if good[k] - good[k - 1] > 4:
            segs.append((st, good[k - 1])); st = good[k]
    segs.append((st, good[-1]))
    a, b = max(segs, key=lambda s: s[1] - s[0])
    xs, top = xs[a:b + 1], top[a:b + 1]
    v = ~np.isnan(top)
    xs, top = xs[v], top[v]

    t8 = np.clip(top, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(t8.reshape(1, -1), 21).ravel().astype(float)
    gx, gt = glyph_tops(p, y0, y1, x0, x1)

    def fmt(m):
        return 'ang=%+.2f° rms=%.1f max=%.1f n=%d' % m if m else '-'

    print('\n=== %s  band y=%d..%d x=%d..%d ===' % (nm, y0, y1, x0, x1))
    print('  raw   %s' % fmt(line_rms(xs, top)))
    print('  med21 %s' % fmt(line_rms(xs, med)))
    if gx is not None:
        print('  glyph %s' % fmt(line_rms(gx, gt)))
        # 竖线位置：raw 与 med 偏差最大的列
        dev = np.abs(top - med)
        k = int(np.argmax(dev))
        print('  worst spike x=%.0f top=%.0f med=%.0f dev=%.0f' %
              (xs[k], top[k], med[k], dev[k]))
