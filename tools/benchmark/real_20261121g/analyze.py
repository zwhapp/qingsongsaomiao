#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测量三图文字行的斜率与二次曲率沿纵向的分布，定位下半页弧度来源。"""
import cv2, numpy as np, os, sys

D = os.path.dirname(os.path.abspath(__file__))


def measure(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    proj = (bw > 0).sum(axis=1)
    thr = max(3.0, w * 0.003)
    bands = []
    y = 0
    while y < h:
        if proj[y] > thr:
            y0 = y
            while y < h and proj[y] > thr:
                y += 1
            if 8 <= y - y0 <= h * 0.10:
                bands.append((y0, y))
        else:
            y += 1
    rows = []
    for (y0, y1) in bands:
        sub = bw[y0:y1, :] > 0
        any_ink = sub.any(axis=0)
        first = sub.argmax(axis=0).astype(np.int32)
        top = np.full(w, -1, dtype=np.int32)
        top[any_ink] = first[any_ink]
        xs = np.where(top >= 0)[0]
        if len(xs) == 0:
            continue
        x0, x1 = int(xs[0]), int(xs[-1])
        span = x1 - x0
        if span < w * 0.30:
            continue
        rad = max(1, span // 80)
        xl, vl = [], []
        for x in range(x0, x1 + 1):
            lo, hi = max(x0, x - rad), min(x1 + 1, x + rad + 1)
            vv = top[lo:hi]
            vv = vv[vv >= 0]
            if len(vv) == 0:
                continue
            xl.append(x)
            vl.append(float(np.median(vv)))
        if len(xl) < 40:
            continue
        xx = np.array(xl, dtype=float)
        vv = np.array(vl, dtype=float)
        mid = (x0 + x1) / 2.0
        half = span / 2.0
        u = (xx - mid) / half
        A = np.vstack([np.ones_like(u), u, u * u]).T
        coef = np.linalg.lstsq(A, vv, rcond=None)[0]
        slope = coef[1] / span          # dy/dx 线性项
        quad = coef[2] / w              # 归一化二次曲率
        rows.append(((y0 + y1) / 2.0, slope, quad, x0, x1))
    return img, rows


def stats(rows, h, tag):
    print(f"\n=== {tag}  h={h}  行数={len(rows)} ===")
    # 分 5 段纵向统计
    for seg in range(5):
        lo, hi = seg * h / 5.0, (seg + 1) * h / 5.0
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            print(f"  段{seg+1} y[{lo:.0f},{hi:.0f}): 无行")
            continue
        slopes = [r[1] for r in sel]
        quads = [r[2] for r in sel]
        print(f"  段{seg+1} y[{lo:.0f},{hi:.0f}): n={len(sel):3d} "
              f"斜率中位={np.median(slopes):+.5f} ({np.degrees(np.arctan(np.median(slopes))):+.2f}°) "
              f"|斜率|中位={np.median(np.abs(slopes)):.5f} "
              f"曲率中位={np.median(quads):+.5f} |曲率|中位={np.median(np.abs(quads)):.5f}")
    # 下半页 (y>0.5h) 明细：最大曲率行
    lower = [r for r in rows if r[0] > 0.5 * h]
    lower.sort(key=lambda r: -abs(r[2]))
    print(f"  下半页 |曲率| 最大 6 行 (y, 斜率°, 曲率):")
    for r in lower[:6]:
        print(f"    y={r[0]:7.1f}  {np.degrees(np.arctan(r[1])):+6.2f}°  {r[2]:+.5f}")


if __name__ == '__main__':
    for name in ['wps', 'app', 'orig']:
        p = os.path.join(D, name + '.jpg')
        img, rows = measure(p)
        stats(rows, img.shape[0], name)
