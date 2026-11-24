#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""底部贴边暗块清理原型。

观察：扫描输出的页面下缘之外常留背景暗块（书页弯曲/相邻页），它们在
二值图里是**不贴画幅边**的近方形连通域，现有 removeBorderBands 的
topArc/bottomArc（只管贴边薄弧）和 innerArc（要求宽≥20%画幅）都漏掉。

规则（先在 Python 上量化，再回写 Kotlin）：
1. 连通域统计，取"典型字高" medH = 字块高度中位数（面积过滤后的块）；
2. 字块判据：宽高都在 medH 的 [0.4, 2.6] 倍内且 fill 0.15~0.85；
3. 行投影找最后一个"文本行带"：墨迹行占比 ≥ 0.35% 且连续 ≥ 0.5·medH；
4. 清掉 y0 超出该行带下沿 + 0.45·medH 且不属于字块的连通域。
"""
import cv2
import numpy as np
import sys


def clean_bottom(gray, debug=False):
    h, w = gray.shape
    ink = (gray < 128).astype(np.uint8) * 255
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)

    # 典型字高：面积 ≥ 60px 且高在 0.4%~8%H 的块（排除大暗块和噪点）
    hs = []
    for i in range(1, n):
        x, y, cw, ch, a = st[i]
        if a < 60 or ch < h * 0.004 or ch > h * 0.08:
            continue
        hs.append(ch)
    if len(hs) < 12:
        return ink, [], 0
    medH = float(np.median(hs))

    # 页面下缘外的暗块形态：宽或高 ≥ 1.5 倍字高（单个汉字 0.8~1.3 倍）、
    # 非实心（fill ≤ 0.6）、面积 ≥ 0.02% 画幅、位于底部 15% 区域。
    # WPS 黄金页页码块均为 1.0~1.3 倍字高，不受影响。
    remove = []
    for i in range(1, n):
        x, y0, cw, ch, a = st[i]
        if y0 < h * 0.85:
            continue
        if max(cw, ch) < 1.5 * medH or ch < 1.0 * medH:
            continue
        fill = a / max(1, cw * ch)
        if fill > 0.60 or a < 0.0002 * h * w:
            continue
        remove.append(i)
    out = ink.copy()
    for i in remove:
        out[lab == i] = 0
    if debug:
        print(f"  medH={medH:.0f} remove={len(remove)}")
        for i in remove:
            x, y0, cw, ch, a = st[i]
            print(f"    rm area={a} x={x} y={y0} {cw}x{ch} fill={a/(cw*ch):.2f}")
    return out, remove, medH


def main():
    paths = sys.argv[1:] or [
        'emu/p36_out.png', 'emu/p46_out.png',
        'wps_ref/wps36.jpg', 'wps_ref/wps46.jpg',
        '../../text_photo_full.jpg', '../../train/evalout_v3/tri_text_photo_full.jpg',
    ]
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            print('MISS', p)
            continue
        before = (g < 128).mean() * 100
        out, rm, medH = clean_bottom(g, debug=True)
        after = (out > 0).mean() * 100
        print(f"{p:46s} {g.shape[1]}x{g.shape[0]} 墨迹 {before:.3f}% → {after:.3f}% "
              f"(清 {len(rm)} 块)")


if __name__ == '__main__':
    main()
