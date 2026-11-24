#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""正确口径：前向追踪同一批字。

1. 在 RAW 上检测字中心 + 行聚类（固定，不再变）
2. 对每行拟合 c2_raw（弧度真值）
3. 施加场 dy(x,y) 后，用同一 remap 公式算这些字的**新位置** y'
4. 在新位置上按原行归属重新拟合 c2' —— 与原始同一批字，可比

场形式：
  线性剪切 dy_lin = (s0+s1*r)·(x-w/2)
  二次薄片 dy_q   = Q(r)·xn²，xn=(x-w/2)/(w/2)
                   Q(r) = -(a+b·r)·q_gain   （c2' = c2 + Q）
"""
import cv2
import numpy as np

A, B = 39.343, -98.640
S0, S1 = 0.0754 * 1.5, -0.1789 * 1.5


def detect_glyph_rows(gray):
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    gx, gy = [], []
    for i in range(1, n):
        x, y, bwI, bh, area = stats[i]
        if bh <= 0:
            continue
        ar = bwI / bh
        if area < 8 or ar < 0.35 or ar > 3.0 or bh < 5 or bh > 30:
            continue
        if y <= h * 0.05 or y + bh >= h * 0.98:
            continue
        gx.append(cents[i][0]); gy.append(cents[i][1])
    order = np.argsort(gy)
    xs = np.array(gx)[order]; ys = np.array(gy)[order]
    groups, st = [], 0
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] > 8.0:
            groups.append(list(range(st, k))); st = k
    groups.append(list(range(st, len(ys))))
    rows = []
    for g in groups:
        if len(g) < 8:
            continue
        gx_, gy_ = xs[g], ys[g]
        if gx_.max() - gx_.min() < w * 0.32:
            continue
        rows.append((gx_, gy_))
    return rows, h, w


def fit_row(gx, gy):
    xn = (gx - gx.mean()) / ((gx.max() - gx.min()) / 2.0)
    co = np.polyfit(xn, gy, 2)
    # c2 是 xn∈[-1,1] 的二次系数；slope 是原始像素斜率
    return co[0], co[1] / ((gx.max() - gx.min()) / 2.0)


def warp_points(gx, gy, h, w, q_gain, lin_gain, r0=0.0):
    r = gy / (h - 1.0)
    xn = (gx - w / 2.0) / (w / 2.0)
    # 前向映射：源点 (x,y) 的内容被搬到 (x, y+dy)
    # 我们用输出坐标拟合，需反解：字在输出 y' 满足 y'_src = y' + dy(y',x)
    # 简化一阶：y' ≈ y - dy(y,x)（dy 小时成立；这里 q 引入最多 ~10px，可迭代）
    def dy_at(yv):
        rv = yv / (h - 1.0)
        Q = -q_gain * (A + B * (rv - r0))
        return Q * xn * xn + (S0 * lin_gain + S1 * lin_gain * rv) * (gx - w / 2.0)
    yp = gy.copy()
    for _ in range(6):
        yp = gy - dy_at(yp)
    return gx, yp


def summarize(rows, h, w, q_gain, lin_gain):
    c2s, slopes = [], []
    for gx, gy in rows:
        _, yp = warp_points(gx, gy, h, w, q_gain, lin_gain)
        c2, sl = fit_row(gx, yp)
        r = gy.mean() / (h - 1.0)
        c2s.append((r, c2)); slopes.append((r, sl))
    up = [c for r, c in c2s if r < 0.5]
    dn = [c for r, c in c2s if r > 0.6]
    usl = [c for r, c in slopes if r < 0.5]
    dsl = [c for r, c in slopes if r > 0.6]
    m = lambda v: np.median(v) if v else float('nan')
    return m(up), m(dn), m(usl), m(dsl)


def main():
    raw = cv2.imread('dump_p64_dwgray.png', 0)
    rows, h, w = detect_glyph_rows(raw)
    print('rows=%d  w=%d h=%d' % (len(rows), w, h))
    print('%-20s %8s %8s %8s %8s' % ('case', 'up_c2', 'dn_c2', 'up_sl', 'dn_sl'))
    for qg, lg in [(0, 0), (0, 1), (0.3, 1), (0.5, 1), (0.7, 1),
                   (1.0, 1), (1.0, 0), (0.5, 0)]:
        u, d, us, ds = summarize(rows, h, w, qg, lg)
        print('q=%.1f lin=%.1f       %+8.3f %+8.3f %+8.4f %+8.4f' %
              (qg, lg, u, d, us, ds))


if __name__ == '__main__':
    main()
