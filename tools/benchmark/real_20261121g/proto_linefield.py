#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证：改进行带切分后，行基线场能否测到下半页曲率并纠正。"""
import cv2, numpy as np, os
from analyze2 import ink_mask

D = os.path.dirname(os.path.abspath(__file__))
G = cv2.imread(os.path.join(D, 'dump_p64_dwgray.png'), cv2.IMREAD_GRAYSCALE)
h, w = G.shape


def bands_loose(ink, min_len=6, rel_thr=0.9):
    """允许长带：投影阈值取局部谷值的比例，先把整块连续区切成带。"""
    proj = ink.sum(axis=1).astype(float)
    # 平滑
    sm = cv2.GaussianBlur(proj.reshape(-1, 1), (1, 9), 0).ravel()
    mx = sm.max()
    # 用绝对阈值（代码口径）找连续块
    thr_abs = max(4.0, w * 0.012)
    blocks = []
    y = 0
    while y < h:
        if sm[y] > thr_abs:
            y0 = y
            while y < h and sm[y] > thr_abs:
                y += 1
            blocks.append((y0, y))
        else:
            y += 1
    # 对每个长块，用局部低谷再切（谷值 < 块内均值*rel）
    out = []
    for (y0, y1) in blocks:
        seg = sm[y0:y1]
        if y1 - y0 <= h * 0.10:
            out.append((y0, y1))
            continue
        # 找谷点
        avg = seg.mean()
        valley_thr = avg * rel_thr
        cut = [y0]
        for yy in range(y0 + 2, y1 - 2):
            if sm[yy] <= valley_thr and sm[yy] <= sm[yy-1] and sm[yy] <= sm[yy+1]:
                if yy - cut[-1] >= 6:
                    cut.append(yy)
        cut.append(y1)
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a >= min_len:
                out.append((a, b))
    return out


def measure_cen(ink, bands, strips=18):
    n = len(bands)
    edges = [int(w*j/strips) for j in range(strips+1)]
    cen = np.full((n, strips), np.nan)
    for i, (y0, y1) in enumerate(bands):
        bh = y1 - y0
        if bh < 6:
            continue
        for j in range(strips):
            sx0, sw = edges[j], edges[j+1]-edges[j]
            if sw < 8:
                continue
            rs = ink[y0:y1, sx0:sx0+sw].sum(axis=1)
            total = rs.sum()
            if total >= 0.05*sw*bh:
                cen[i, j] = (rs*np.arange(bh)).sum()/total + y0
    return cen


if __name__ == '__main__':
    ink = ink_mask(G) > 0
    # 代码口径 bands
    proj = ink.sum(axis=1)
    thr = max(4.0, w*0.012)
    strict = []
    y = 0
    while y < h:
        if proj[y] > thr:
            y0 = y
            while y < h and proj[y] > thr:
                y += 1
            if 6 <= y-y0 <= h*0.10:
                strict.append((y0, y))
        else:
            y += 1
    print('strict bands:', strict)
    for rel in [0.5, 0.4, 0.3]:
        bands = bands_loose(ink, rel_thr=rel)
        print(f'\nloose rel={rel} bands n={len(bands)}: {bands}')
        cen = measure_cen(ink, bands)
        base = np.nanmedian(cen, axis=1)
        # 下半页有中心的行数
        lower = [i for i,(a,b) in enumerate(bands) if a > h*0.45]
        ok_lower = sum(1 for i in lower if np.isfinite(base[i]))
        print(f'  下半页带 n={len(lower)} 有基线 n={ok_lower}')
