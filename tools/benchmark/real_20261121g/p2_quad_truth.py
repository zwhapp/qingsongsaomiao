#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P2 二次场决定性实验：合成真值恢复 + 平图不变性（可信单字口径）。

实验A（合成恢复）：
  拿一张本来水平的图，施加已知二次斜率场 s(r)=a+b*r+c*r²，
  用 glyphSlopesK 口径测量 → 拟合，看能否恢复真值系数。
  线性场只能恢复一次部分，二次项 c 被吸收 → 残留结构弯曲。

实验B（上半页干净区）：
  p64 只取 r<0.55 的干净正文点（避开下半页表格误检），
  重新对比线性/二次拟合残差，判断二次项是否真实存在。

实验C（平图不变性）：
  对水平图，估计场应为≈0（不能无中生有引入弯曲）。
"""
import cv2
import numpy as np
import os

HERE = os.path.dirname(os.path.abspath(__file__))
from p2_quad_diag import glyph_slopes, robust_fit, residual_stats


def apply_true_field(gray, a, b, c):
    """施加已知二次场 dy=s(r)*(x-w/2)，与端侧 remap 同号同域。"""
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = yy / (h - 1.0)
    s = a + b * r + c * r * r
    dy = s * (xx - w / 2.0)
    mapy = np.clip(yy + dy, 0, h - 1).astype(np.float32)
    return cv2.remap(gray, xx, mapy, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def fit_report(gray, tag, deg_list=(1, 2)):
    pts = glyph_slopes(gray)
    if len(pts) < 6:
        print("  [%s] too few (%d)" % (tag, len(pts))); return
    r = np.array([p[0] for p in pts]); s = np.array([p[1] for p in pts])
    print("  [%s] rows=%d" % (tag, len(pts)))
    for deg in deg_list:
        coef, w = robust_fit(r, s, deg)
        rms, mad = residual_stats(coef, r, s, w)
        # polyfit 序: deg2=[c,b,a] deg1=[b,a]
        print("    deg%d coef=%s RMS=%.5f MAD=%.5f" % (deg, np.round(coef, 4), rms, mad))


def exp_A():
    """合成真值：二次场能否被恢复。"""
    print("\n########## 实验A：合成已知二次场恢复 ##########")
    # 用 p2 图上半部一片水平文字区作为"平图"底
    base = cv2.imread(os.path.join(HERE, "up2_up2_dwgray.png"), 0)
    if base is None:
        print("no base"); return
    h, w = base.shape
    # 取上半页（当前已近水平）——作为近水平基底
    flat = base[:int(h * 0.45), :].copy()
    # 归一化域要覆盖整页比例：把这块当作 r∈[0,1] 的合成域
    cases = [
        ("linear-truth", 0.00, 0.06, 0.00),    # 纯线性真值
        ("quad-truth ", 0.00, -0.20, 0.24),    # 二次真值(先降后升弧形)
        ("quad-mild  ", 0.00, 0.12, -0.10),    # 温和二次
        ("flat       ", 0.00, 0.00, 0.00),     # 平图不变性
    ]
    for tag, a, b, c in cases:
        warp = apply_true_field(flat, a, b, c)
        print("\n  truth %s: a=%.2f b=%.2f c=%.2f" % (tag, a, b, c))
        fit_report(warp, tag)


def exp_B():
    """p64 上半页干净区二次项是否真实。"""
    print("\n########## 实验B：p64 上半页干净区(r<0.55) ##########")
    gray = cv2.imread(os.path.join(HERE, "dump_p64_dwgray.png"), 0)
    pts = glyph_slopes(gray)
    clean = [(r, s) for r, s in pts if r < 0.55]
    dirty = [(r, s) for r, s in pts if r >= 0.55]
    print("  clean rows=%d (r<0.55), dirty rows=%d (r>=0.55 表格区)" % (len(clean), len(dirty)))
    for label, data in [("clean-only", clean), ("all", pts)]:
        r = np.array([x[0] for x in data]); s = np.array([x[1] for x in data])
        print("\n  --- %s (n=%d) ---" % (label, len(r)))
        for deg in (1, 2):
            coef, w = robust_fit(r, s, deg)
            rms, mad = residual_stats(coef, r, s, w)
            print("    deg%d coef=%s RMS=%.5f MAD=%.5f" % (deg, np.round(coef, 4), rms, mad))


def main():
    exp_A()
    exp_B()


if __name__ == '__main__':
    main()
