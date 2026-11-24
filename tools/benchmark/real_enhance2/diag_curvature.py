# -*- coding: utf-8 -*-
"""比较原图与 app 输出的文字行弯曲程度（基线曲率）。

对每个文字行段：取每列最上方墨像素（行顶轮廓），中值滤波后拟合二次曲线
y = a·u² + b·u + c（u 为归一化列坐标 -1..1），用 |a| 作为弯曲强度，
并换算成"行两端相对中点的抬升像素"便于直观比较。
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rows_of(gray, min_ink_ratio=0.003):
    # 输出图已是二值图（0/255），原图是灰阶照片：统一用 Otsu 取墨
    if len(np.unique(gray)) > 16:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bw = np.where(gray < 128, 255, 0).astype(np.uint8)
    ink = (bw > 0).astype(np.uint8)
    h, w = ink.shape
    proj = ink.sum(1)
    thr = max(3, int(w * min_ink_ratio))
    mask = proj > thr
    rows, y = [], 0
    while y < h:
        if mask[y]:
            y0 = y
            while y < h and mask[y]:
                y += 1
            if 8 <= y - y0 <= h * 0.10:
                rows.append((y0, y))
        else:
            y += 1
    return ink, rows


def curvature(gray, name):
    ink, rows = rows_of(gray)
    h, w = ink.shape
    vals = []
    for y0, y1 in rows:
        seg = ink[y0:y1]
        cols = np.where(seg.any(0))[0]
        if len(cols) < w * 0.3:
            continue
        x0, x1 = cols.min(), cols.max()
        if x1 - x0 < w * 0.25:
            continue
        tops = []
        xs = []
        for x in range(x0, x1 + 1):
            ys = np.where(seg[:, x])[0]
            if len(ys) == 0:
                continue
            tops.append(ys[0])
            xs.append(x)
        tops = np.array(tops, float)
        xs = np.array(xs, float)
        if len(xs) < 50:
            continue
        # 中值滤波压掉上下结构的锯齿（手写窗口，避开 medianBlur 的 float 限制）
        k = max(3, (len(tops) // 40) | 1)
        half = k // 2
        tops = np.array([np.median(tops[max(0, i - half):i + half + 1]) for i in range(len(tops))])
        u = (xs - (x0 + x1) / 2.0) / ((x1 - x0) / 2.0)
        A = np.vstack([u * u, u, np.ones_like(u)]).T
        coef, *_ = np.linalg.lstsq(A, tops, rcond=None)
        a = coef[0]
        lift = abs(a)  # u=±1 时相对中点的抬升像素
        vals.append((lift, y0, y1, x0, x1))
    if not vals:
        print("%s: 未找到可用文字行" % name)
        return
    lifts = np.array([v[0] for v in vals])
    print("== %s  %dx%d  行数=%d" % (name, w, h, len(vals)))
    print("   端点抬升(px) 中位=%.1f 均值=%.1f P90=%.1f 最大=%.1f"
          % (np.median(lifts), lifts.mean(), np.percentile(lifts, 90), lifts.max()))
    print("   归一化(占行宽%%) 中位=%.2f%%" % (100.0 * np.median(lifts) / w))
    worst = sorted(vals, reverse=True)[:4]
    for lift, y0, y1, x0, x1 in worst:
        print("     行 y=%d..%d x=%d..%d 抬升 %.0fpx" % (y0, y1, x0, x1, lift))


if __name__ == "__main__":
    args = sys.argv[1:] or ["orig36.jpg", "p36.jpg"]
    for p in args:
        g = cv2.imread(os.path.join(HERE, p) if not os.path.isabs(p) else p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            print("missing", p)
            continue
        curvature(g, os.path.basename(p))
