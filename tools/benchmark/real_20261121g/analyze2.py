#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 DocumentGeometry.lineInkMask 口径预处理后，测三图行斜率/曲率的纵向分布。"""
import cv2, numpy as np, os
D = os.path.dirname(os.path.abspath(__file__))


def ink_mask(gray):
    h, w = gray.shape
    shorter = min(h, w)
    sigma = max(3.0, shorter * 0.02)
    bg = cv2.GaussianBlur(gray, (0, 0), sigma)
    norm = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1) * 255, 0, 255).astype(np.uint8)
    block = max(21, int(shorter * 0.045))
    if block % 2 == 0:
        block += 1
    ink = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, 12)
    # 去细长直条（竖线/横线）
    n, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    for i in range(1, n):
        cw, ch = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if ch > h * 0.25 and cw <= max(6, w * 0.012) or cw > w * 0.5 and ch <= max(4, h * 0.006):
            ink[labels == i] = 0
    return ink


def measure(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    ink = ink_mask(img) > 0
    proj = ink.sum(axis=1)
    thr = max(4.0, w * 0.012)
    bands = []
    y = 0
    while y < h:
        if proj[y] > thr:
            y0 = y
            while y < h and proj[y] > thr:
                y += 1
            if 6 <= y - y0 <= h * 0.10:
                bands.append((y0, y))
        else:
            y += 1
    rows = []
    for (y0, y1) in bands:
        sub = ink[y0:y1, :]
        any_ink = sub.any(axis=0)
        if not any_ink.any():
            continue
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
            vv = top[max(x0, x - rad):min(x1 + 1, x + rad + 1)]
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
        u = (xx - mid) / (span / 2.0)
        A = np.vstack([np.ones_like(u), u, u * u]).T
        coef = np.linalg.lstsq(A, vv, rcond=None)[0]
        rows.append(((y0 + y1) / 2.0, coef[1] / span, coef[2] / w, x0, x1))
    return img, rows


def stats(rows, h, tag):
    print(f"\n=== {tag} h={h} 行数={len(rows)} ===")
    for seg in range(5):
        lo, hi = seg * h / 5.0, (seg + 1) * h / 5.0
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            print(f"  段{seg+1}: 无行")
            continue
        print(f"  段{seg+1} y[{lo:.0f},{hi:.0f}): n={len(sel):3d} "
              f"斜率中位={np.degrees(np.arctan(np.median([r[1] for r in sel]))):+.2f}° "
              f"|斜率|中位={np.median(np.abs([r[1] for r in sel])):.5f} "
              f"曲率中位={np.median([r[2] for r in sel]):+.5f} "
              f"|曲率|中位={np.median(np.abs([r[2] for r in sel])):.5f}")
    lower = [r for r in rows if r[0] > 0.5 * h]
    lower.sort(key=lambda r: -abs(r[2]))
    print("  下半页 |曲率| 最大 5 行 (y, 斜率°, 曲率):")
    for r in lower[:5]:
        print(f"    y={r[0]:7.1f} {np.degrees(np.arctan(r[1])):+6.2f}° {r[2]:+.5f}")


if __name__ == '__main__':
    for name in ['wps', 'app', 'orig']:
        img, rows = measure(os.path.join(D, name + '.jpg'))
        stats(rows, img.shape[0], name)
