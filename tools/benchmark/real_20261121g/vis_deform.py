#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可视化真实图的畸变场：把图分成 x 条带，每个条带独立检测文字行垂直位置，
画出"行位置 vs x"以直观看到碗状/压缩形态。以视觉判断为准。"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'user_new_v79.jpg'
    im = cv2.imread(os.path.join(D, path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape
    ink = (im < 150).astype(np.uint8)
    print('%s  %dx%d' % (path, w, h))

    # 在图上画网格：x 每 1/12，y 每 1/20
    vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    nx, ny = 13, 21
    xs = [int(w * i / (nx - 1)) for i in range(nx)]
    ys = [int(h * j / (ny - 1)) for j in range(ny)]
    for x in xs:
        cv2.line(vis, (x, 0), (x, h), (0, 0, 255), 1)
    for y in ys:
        cv2.line(vis, (0, y), (w, y), (255, 0, 0), 1)

    # 对每个 x 条带中心 ±band，计算每行 y 的墨迹密度，找局部峰（文字行）
    # 输出每个 x 位置的"文字行 y 列表"用于观察偏移
    band = max(6, w // 80)
    xcenters = np.linspace(0.08 * w, 0.92 * w, 11).astype(int)
    row_profiles = {}
    for xc in xcenters:
        col = ink[:, max(0, xc - band):xc + band].sum(axis=1).astype(float)
        col = np.convolve(col, np.ones(5) / 5, mode='same')
        row_profiles[xc] = col
    # 用上半页（y<0.5h）的峰作为参考行，看下半页同一行的偏移
    # 直接输出密度曲面：对每个 x，平滑密度
    cv2.imwrite(os.path.join(D, 'vis_grid_' + path + '.png'), vis)

    # 生成"垂直重心随 x"的伪彩色图：每个 (x,y) 局部窗口的墨迹重心偏移
    # 横轴 x，纵轴 y，颜色=该处文字行相对水平的中段偏移估计
    Hh = 900
    small = cv2.resize(im, (int(w * Hh / h), Hh), interpolation=cv2.INTER_AREA)
    ink2 = (small < 150).astype(np.uint8)
    sw, sh = ink2.shape[1], ink2.shape[0]
    # 对每个 y，计算墨迹的水平"下凹"：用左右半区的重心 y 差
    out = np.full((sh, sw), 128, dtype=np.uint8)
    step = 16
    for y0 in range(0, sh - step, step):
        strip = ink2[y0:y0 + step, :]
        mass = strip.sum(axis=0)
        cols = np.where(mass > 1)[0]
        cols = cols[(cols > 0.08 * sw) & (cols < 0.92 * sw)]
        if len(cols) < 30:
            continue
        idx = np.arange(y0, y0 + step, dtype=float)
        cen = (strip[:, cols] * idx[:, None]).sum(axis=0) / np.maximum(1, mass[cols])
        xx = cols.astype(float)
        # 二次拟合 cen ~ x
        A = np.vstack([np.ones_like(xx), xx / sw, (xx / sw) ** 2]).T
        co, *_ = np.linalg.lstsq(A, cen, rcond=None)
        c_mid = -co[2] / 4.0  # 中段相对两端连线偏移（近似）
        val = int(np.clip(128 + c_mid * 6, 0, 255))
        out[y0:y0 + step, :] = val
    cv2.imwrite(os.path.join(D, 'vis_bowl_' + path + '.png'), out)
    print('saved vis_grid / vis_bowl。vis_bowl: 128=平直, >128=中段下凹(暖色), <128=中段上凸')


if __name__ == '__main__':
    main()
