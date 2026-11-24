#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""精确复刻 estimateFullPageTwist 的中间量，逐页打印三重闸门判定。

口径与 Kotlin 完全一致：
  glyphSlopesK: 单字连通域 -> 按 y 聚类成行 -> 线性拟合 slope(像素域 dy/dx)
  lineSlopes:   投影法第一行墨 -> 线性拟合
  gate1: gap = glyphRMax - projRMax >= 0.30
  gate2: |s1| >= 0.15 (全页 OLS, |s|<0.5 剔除)
  gate3: 上/下半 medSlope 反号且各 >=0.008
"""
import cv2, numpy as np, os, sys

FPG_MIN_RGAP = 0.30
FPG_MIN_GRAD = 0.15
FPG_MIN_HALF_SLOPE = 0.008
FPG_MIN_UNDERFIX = 0.010
FPG_TARGET_SLOPE = 0.0022
FPG_MAX_GAIN = 1.5
FPG_MAX_SHIFT_RATIO = 0.06


def glyph_slopes(gray):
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
        k = np.polyfit(gx_, gy_, 1)[0]
        out.append((gy_.mean() / (h-1.0), k))
    return out


def proj_slopes(gray):
    # 近似 lineSlopes: 逐列第一行墨 -> 中值平滑 -> OLS
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    first = np.full(w, np.nan)
    for x in range(w):
        ys = np.where(bw[:, x] > 0)[0]
        if len(ys): first[x] = ys[0]
    valid = ~np.isnan(first)
    if valid.sum() < w * 0.3: return []
    xs = np.where(valid)[0].astype(float)
    ys = first[valid]
    # 中值平滑
    k = 21
    ys_s = np.array([np.median(ys[max(0,i-k//2):i+k//2+1]) for i in range(len(ys))])
    # 分段 OLS (近似)
    try:
        slope = np.polyfit(xs, ys_s, 1)[0]
    except Exception:
        return []
    if abs(slope) > 0.5: return []
    return [(0.5, slope)]


def diagnose(name, f):
    g = cv2.imread(f, 0)
    if g is None:
        print('%-10s MISSING' % name); return
    h, w = g.shape
    proj = proj_slopes(g)
    glyph = glyph_slopes(g)
    if not proj or not glyph:
        print('%-10s proj=%d glyph=%d' % (name, len(proj), len(glyph))); return
    projRMax = max(p[0] for p in proj)
    glyphRMax = max(p[0] for p in glyph)
    gap = glyphRMax - projRMax
    good = [(r,s) for r,s in glyph if abs(s) < 0.5]
    if len(good) < 8:
        print('%-10s good=%d' % (name, len(good))); return
    rr = np.array([p[0] for p in good]); ss = np.array([p[1] for p in good])
    s1 = np.polyfit(rr, ss, 1)[0]
    s0 = ss.mean() - s1 * rr.mean()
    upper = [s for r,s in good if r < 0.5]
    lower = [s for r,s in good if r > 0.6]
    medU = float(np.median(upper)) if upper else float('nan')
    medL = float(np.median(lower)) if lower else float('nan')
    g1 = gap >= FPG_MIN_RGAP
    g2 = abs(s1) >= FPG_MIN_GRAD
    g3 = (not np.isnan(medU)) and (not np.isnan(medL)) and abs(medU)>=FPG_MIN_HALF_SLOPE and abs(medL)>=FPG_MIN_HALF_SLOPE and ((medU>0)!=(medL>0))
    # gain
    gain = 1.0
    if abs(medL) >= FPG_MIN_UNDERFIX:
        gain = min(abs(medL)/FPG_TARGET_SLOPE, FPG_MAX_GAIN)
    s0g, s1g = s0*gain, s1*gain
    smax = max(abs(s0g), abs(s0g+s1g))
    lim = FPG_MAX_SHIFT_RATIO * h
    if smax*w/2 > lim:
        f2 = lim/(smax*w/2); s0g*=f2; s1g*=f2
    print('%-10s gap=%+.3f(%s) s1=%+.4f(%s) medU=%+.4f medL=%+.4f(%s) gain=%.2f s0g=%+.4f s1g=%+.4f shift=%.1f/%s'%(
        name, gap, 'OK' if g1 else 'X', s1, 'OK' if g2 else 'X',
        medU, medL, 'OK' if g3 else 'X', gain, s0g, s1g, smax*w/2, round(lim,1)))


FILES = [
 ('p64',     'dump_p64_dwgray.png'),
 ('user_p2', 'up2_up2_dwgray.png'),
 ('p36',     '../real_20261120c/fp_p36_p36_dwgray.png'),
 ('p46',     '../real_20261120c/fp_p46_p46_dwgray.png'),
 ('p47',     '../real_20261120c/fp_p47_p47_dwgray.png'),
 ('p48',     '../real_20261120c/fp_p48_p48_dwgray.png'),
 ('p58',     '../real_20261120c/fp_p58_p58_dwgray.png'),
 ('p59',     '../real_20261120c/fp_p59_p59_dwgray.png'),
]

if __name__ == '__main__':
    for n, f in FILES:
        diagnose(n, f)
