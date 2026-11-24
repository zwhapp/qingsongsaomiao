#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P2 决定性合成真值实验（修正版，用完整图）：口径能否测出二次曲率？

对同一张底图施加已知斜率场，再用唯一可信口径(glyphSlopesK)测量+拟合，
看能否恢复真值。这是量尺的黄金标准：
  1) 线性真值 b=0.05  → deg1 应恢复、deg2 的 s2 应≈0
  2) 二次真值         → deg2 应显著优于 deg1
  3) 平图             → 估计场应≈0（平图不变性）

施加幅度取真实观测量级，避免过大破坏行聚类。
"""
import cv2
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))
from p2_quad_diag import glyph_slopes, robust_fit, residual_stats


def apply_true_field(gray, a, b, c, clip=0.06):
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = a + b * r + c * r * r
    dy = s * (xx - w / 2.0)
    lim = clip * h
    peak = float(np.max(np.abs(dy)))
    if peak > lim:
        dy *= lim / peak
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def fit(warp, tag):
    pts = glyph_slopes(warp)
    if len(pts) < 6:
        print("  [%s] too few (%d)" % (tag, len(pts))); return
    r = np.array([p[0] for p in pts]); s = np.array([p[1] for p in pts])
    line = "  [%s] n=%2d " % (tag, len(pts))
    for deg in (1, 2):
        coef, wt = robust_fit(r, s, deg)
        rms, mad = residual_stats(coef, r, s, wt)
        line += "| deg%d %s RMS=%.5f " % (deg, np.round(coef, 3), rms)
    print(line)


def main():
    # 底图用 p2（近水平、11行清晰）——比 p64 干净，适合做真值载体
    base = cv2.imread(os.path.join(HERE, "up2_up2_dwgray.png"), 0)
    print("base:", base.shape if base is not None else None)
    cases = [
        ("FLAT      ", 0.00, 0.00, 0.00),
        ("LINEAR b=.05", 0.00, 0.05, 0.00),
        ("QUAD c=.12 ", 0.00, -0.12, 0.12),   # 对称碗形(先降后升)
        ("QUAD c=-.12", 0.00, 0.12, -0.12),   # 对称弓形(先升后降)
        ("QUAD asym  ", 0.00, -0.20, 0.24),   # p64 型(升-降-翻)
    ]
    for tag, a, b, c in cases:
        warp = apply_true_field(base, a, b, c)
        fit(warp, tag)
    print("\n判读：deg2 的 s2(polyfit 首位) 应随真值 c 变化；")
    print("      若 QUAD 真值下 deg2 RMS 未显著小于 deg1 → 口径测不出二次 → 无法估计")


if __name__ == '__main__':
    main()
