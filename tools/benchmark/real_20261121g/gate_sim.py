#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三重闸门逐页模拟：p36/p46/p47/p48/p58/p59/p60/p64，看新逻辑是否误触发。

口径复刻 glyph_slopes（单字法）+ 投影法 rMax 近似。若某页闸门=PASS，则报告
old/new 场及上下半页残余斜率变化，判断误伤风险。
"""
import cv2, numpy as np, os, glob
from nlfield_proto import glyph_slopes
D = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(D, '..', 'real_20261120c')

FPG_MIN_RGAP = 0.30
FPG_MIN_GRAD = 0.15
FPG_MIN_HALF_SLOPE = 0.008


def proj_line_slopes(gray):
    """近似 Kotlin lineSlopes：投影法逐行带测斜率，返回 rMax。"""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 行带：按水平投影找文字行
    proj = bw.sum(axis=1).astype(np.float32)
    thr = proj.max() * 0.15
    bands, inside, start = [], False, 0
    for y in range(h):
        if proj[y] > thr and not inside:
            inside, start = True, y
        elif proj[y] <= thr and inside:
            inside = False
            if y - start >= 4: bands.append((start, y))
    if inside: bands.append((start, h))
    # 剔除过高行带（表格/图块）：>10%H 跳过，与 Kotlin 一致的精神
    rmax = 0.0
    for (y0, y1) in bands:
        if (y1 - y0) > 0.10 * h: continue
        seg = bw[y0:y1]
        firsts = []
        for x in range(w):
            col = seg[:, x]
            idx = np.where(col > 0)[0]
            if len(idx): firsts.append(y0 + idx[0])
        # 需要横跨宽度足够
        if len(firsts) < int(w * 0.5): continue
        xs = np.arange(len(firsts))
        k = np.polyfit(xs, firsts, 1)[0]
        rmax = max(rmax, (y0 + y1) / 2.0 / (h - 1.0))
    return rmax


def gate(gray):
    h, w = gray.shape
    gl = glyph_slopes(gray)
    if len(gl) < 8: return None, gl, 0.0
    prmax = proj_line_slopes(gray)
    grmax = max(r for r, s in gl)
    gap = grmax - prmax
    good = [(r, s) for r, s in gl if abs(s) < 0.5]
    if len(good) < 8: return None, gl, prmax
    rs = np.array([r for r, s in good]); ss = np.array([s for r, s in good])
    s1, s0 = np.polyfit(rs, ss, 1)
    if abs(s1) < FPG_MIN_GRAD: return None, gl, prmax
    upper = [s for r, s in good if r < 0.5]
    lower = [(r, s) for r, s in good if r > 0.6]
    if not upper or not lower: return None, gl, prmax
    mu, ml = np.median(upper), np.median([s for r, s in lower])
    if abs(mu) < FPG_MIN_HALF_SLOPE or abs(ml) < FPG_MIN_HALF_SLOPE: return None, gl, prmax
    if (mu > 0) == (ml > 0): return None, gl, prmax
    pass_ = gap >= FPG_MIN_RGAP
    return ('PASS' if pass_ else 'gap-fail(%s)' % round(gap, 3)), gl, prmax


def apply(gray, s0, s1):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    dy = np.clip((s0 + s1 * r) * (xx - w / 2.0), -h * 0.12, h * 0.12)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def resid(gray):
    sl = glyph_slopes(gray)
    up = [v for r, v in sl if 0.15 < r < 0.45]
    dn = [v for r, v in sl if r > 0.62]
    return (np.median(up), len(up), np.median(dn), len(dn))


def main():
    files = []
    for p in ['p36', 'p46', 'p47', 'p48', 'p58', 'p59']:
        f = os.path.join(C, 'fp_%s_%s_dwgray.png' % (p, p))
        if os.path.exists(f): files.append((p, f))
    files.append(('p60', os.path.join(D, '..', 'real_20261120e', 'v69_p60_p60_dwgray.png')))
    files.append(('p64', os.path.join(D, 'fp_current_dwgray.png')))
    for name, f in files:
        gray = cv2.imread(f, 0)
        if gray is None:
            print('%s: missing %s' % (name, f)); continue
        res, gl, prmax = gate(gray)
        h, w = gray.shape
        print('== %s (%dx%d) glyph-rows=%d proj-rMax=%.3f' % (name, w, h, len(gl), prmax))
        if res is None:
            print('   gate: n/a (insufficient evidence)'); continue
        print('   gate:', res)
        if res == 'PASS':
            rs = np.array([r for r, s in gl if abs(s) < 0.5])
            ss = np.array([s for r, s in gl if abs(s) < 0.5])
            s1, s0 = np.polyfit(rs, ss, 1)
            smax = max(abs(s0), abs(s0 + s1)); lim = 0.06 * h
            ms = smax * w / 2.0
            if ms > lim: g = lim / ms; s0 *= g; s1 *= g
            print('   old field s0=%.4f s1=%.4f' % (s0, s1))
            b0 = resid(gray); ba = resid(apply(gray, s0, s1))
            print('   raw up=%+.4f(dn=%+.4f) old-applied up=%+.4f(n=%d) dn=%+.4f(n=%d)' % (
                b0[0], b0[2], ba[0], ba[1], ba[2], ba[3]))


if __name__ == '__main__':
    main()
