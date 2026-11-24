#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""稳健的"文字行碗状下凹"测量。

旧脚本缺陷：固定 y 条带内混入表格线/空白/多行 -> 重心乱跳 -> 数值失真。
本脚本：先检测真实文字行带，再在单个行带内逐列求墨迹垂直重心，
用左右 25% 连线作为基准，测中段相对基准的偏移 c（正=中段下凹=碗状）。

同一页的多种输出各自检测行带，按归一化 y 匹配后比较，口径一致。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
H = 1400
X0, X1 = 0.10, 0.90


def load(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(path)
    return cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H),
                      interpolation=cv2.INTER_AREA)


def detect_bands(ink):
    """返回文字行带 [(a,b), ...]。ink: bool (True=墨)."""
    h, w = ink.shape
    x0, x1 = int(X0 * w), int(X1 * w)
    proj = ink[:, x0:x1].sum(axis=1).astype(np.float64)
    # 轻度平滑
    k = np.ones(3) / 3.0
    proj = np.convolve(proj, k, mode='same')
    thr = max(4.0, proj.max() * 0.12)
    on = proj > thr
    bands = []
    i = 0
    while i < h:
        if not on[i]:
            i += 1
            continue
        a = i
        while i < h and on[i]:
            i += 1
        b = i
        bands.append([a, b])
    # 合并近距离段（行内断裂，gap<8）
    merged = []
    for a, b in bands:
        if merged and a - merged[-1][1] < 8:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        ht = b - a
        if ht < 5 or ht > 90:      # 太薄噪声 / 太厚（表格块或连片）
            continue
        cov = ink[a:b, x0:x1].mean()
        if cov > 0.72:             # 整片黑（表格粗线/连片），排除
            continue
        out.append((a, b))
    return out


def bowl_of_band(ink, band):
    """单个行带的碗状下凹 c（px@H1400），正=中段更靠下。"""
    h, w = ink.shape
    a, b = band
    x0, x1 = int(X0 * w), int(X1 * w)
    sub = ink[a:b, x0:x1]
    mass = sub.sum(axis=0)
    cols = np.where(mass >= 2)[0]
    if len(cols) < int(0.4 * (x1 - x0)):
        return None
    ys = np.arange(a, b, dtype=np.float64)
    cen = (sub[:, cols] * ys[:, None]).sum(axis=0) / mass[cols]
    xs = cols.astype(np.float64) + x0
    # 三段中位数
    lo, hi = xs.min(), xs.max()
    r1 = (xs < lo + 0.25 * (hi - lo))
    r3 = (xs > lo + 0.75 * (hi - lo))
    r2 = (~r1) & (~r3)
    if r1.sum() < 5 or r3.sum() < 5 or r2.sum() < 5:
        return None
    xl, yl = np.median(xs[r1]), np.median(cen[r1])
    xr, yr = np.median(xs[r3]), np.median(cen[r3])
    xm, ym = np.median(xs[r2]), np.median(cen[r2])
    ypred = yl + (ym * 0 + 1) * ((yr - yl) / (xr - xl)) * (xm - xl)
    return float(ym - ypred)


def measure(path):
    im = load(path)
    ink = im < 150
    bands = detect_bands(ink)
    prof = []
    for bd in bands:
        c = bowl_of_band(ink, bd)
        if c is not None:
            prof.append(((bd[0] + bd[1]) / 2.0 / H, c))
    return np.array(sorted(prof))


def main():
    cases = [
        ('旧版app', 'app.jpg'),
        ('新v79', 'user_new_v79.jpg'),
        ('WPS', 'wps.jpg'),
    ]
    if len(sys.argv) > 1:
        cases = [(os.path.basename(p), p) for p in sys.argv[1:]]
    profs = {}
    for name, f in cases:
        p = measure(os.path.join(D, f))
        profs[name] = p
        up = p[p[:, 0] < 0.5, 1]
        dn = p[p[:, 0] >= 0.5, 1]
        fm = lambda a: np.mean(a) if len(a) else 0.0
        fa = lambda a: np.mean(np.abs(a)) if len(a) else 0.0
        print('%-10s rows=%2d  c_up=%+7.2f  c_dn=%+7.2f  |c|dn=%6.2f  |c|all=%6.2f'
              % (name, len(p), fm(up), fm(dn), fa(dn), fa(p[:, 1])))
    # 按 y 对齐比较（最近邻，±0.02）
    if len(profs) >= 2:
        names = list(profs.keys())
        base = profs[names[0]]
        for other in names[1:]:
            o = profs[other]
            pairs = []
            for y, c in base:
                j = np.argmin(np.abs(o[:, 0] - y))
                if abs(o[j, 0] - y) < 0.02:
                    pairs.append((c, o[j, 1]))
            if pairs:
                a = np.array(pairs)
                print('\n%s vs %s 对齐 %d 行: %s |c|=%.2f -> %s |c|=%.2f'
                      % (names[0], other, len(a), names[0], np.mean(np.abs(a[:, 0])),
                         other, np.mean(np.abs(a[:, 1]))))
                for i, (y, c) in enumerate(base):
                    if y >= 0.5:
                        j = np.argmin(np.abs(o[:, 0] - y))
                        if abs(o[j, 0] - y) < 0.02:
                            print('   y=%.2f  %s c=%+6.2f  %s c=%+6.2f'
                                  % (y, names[0], c, other, o[j, 1]))


if __name__ == '__main__':
    main()
