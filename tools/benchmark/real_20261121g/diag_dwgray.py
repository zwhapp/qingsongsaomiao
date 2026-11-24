#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在端侧 dwgray 上复刻曲率/行基线估计，定位第一程为何没降曲率。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape
print(f"dwgray {w}x{h}")


def curvature_score(gray):
    """复刻 lineCurvatureScore：每行顶端轮廓二次拟合系数的中位。"""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    H, W = bw.shape
    proj = (bw > 0).sum(axis=1)
    thr = max(3.0, W * 0.003)
    scores = []
    y = 0
    while y < H:
        if proj[y] <= thr:
            y += 1
            continue
        y0 = y
        while y < H and proj[y] > thr:
            y += 1
        bh = y - y0
        if bh < 8 or bh > H * 0.10:
            continue
        sub = bw[y0:y, :] > 0
        any_ink = sub.any(axis=0)
        if not any_ink.any():
            continue
        top = np.full(W, -1, dtype=np.int32)
        top[any_ink] = sub.argmax(axis=0)[any_ink]
        xs = np.where(top >= 0)[0]
        if len(xs) == 0:
            continue
        x0, x1 = int(xs[0]), int(xs[-1])
        if x1 - x0 < W * 0.30:
            continue
        span = x1 - x0
        mid = (x0 + x1) / 2.0
        half = span / 2.0
        rad = max(1, int(span / 80))
        xl, vl = [], []
        for x in range(x0, x1 + 1):
            vv = top[max(x0, x-rad):min(x1+1, x+rad+1)]
            vv = vv[vv >= 0]
            if len(vv) == 0:
                continue
            xl.append(x)
            vl.append(float(np.median(vv)))
        if len(xl) < 40:
            continue
        xx = np.array(xl, dtype=float)
        vv = np.array(vl, dtype=float)
        u = (xx - mid) / half
        A = np.vstack([np.ones_like(u), u, u*u]).T
        coef = np.linalg.lstsq(A, vv, rcond=None)[0]
        # 代码里取 top（墨迹顶端），二次系数 / w
        scores.append((abs(coef[2]) / W, (y0+y)/2.0, coef[2]/W))
    if not scores:
        return 0.0, []
    vals = sorted(s[0] for s in scores)
    return vals[len(vals)//2], scores


curv, rows = curvature_score(G)
print(f"全页曲率 score={curv*100:.3f}%  行数={len(rows)} (代码口径 Otsu)")
# 上下半页分别
for frac, sel in [('上半', [r for r in rows if r[1] < h*0.5]),
                  ('下半', [r for r in rows if r[1] >= h*0.5])]:
    if sel:
        v = sorted(s[0] for s in sel)
        print(f"  {frac}: n={len(sel)} 曲率中位={v[len(v)//2]*100:.3f}%")

# 用 lineInkMask 口径再看一次
from analyze2 import ink_mask
ink = ink_mask(G) > 0
proj = ink.sum(axis=1)
thr = max(4.0, w*0.012)
bands = []
y = 0
while y < h:
    if proj[y] > thr:
        y0 = y
        while y < h and proj[y] > thr:
            y += 1
        if 6 <= y-y0 <= h*0.10:
            bands.append((y0, y))
    else:
        y += 1
print(f"lineInkMask 口径行数={len(bands)}: {bands}")
