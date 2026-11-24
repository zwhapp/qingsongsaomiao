#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""离线原型：清理 app 二值输出右侧的黑色斜楔（书页外暗区），不碰正文。
用横向带统计列白度找纸/暗分界，稳健拟合斜线，线右强制白。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'lac6_rawangle_angtable_p2_out.png')


def find_edge(binimg):
    h, w = binimg.shape
    paper = (binimg > 127).astype(np.uint8)
    band_h = max(41, h // 60)
    pts = []
    for yc in range(band_h // 2, h, band_h):
        ya, yb = max(0, yc - band_h // 2), min(h, yc + band_h // 2)
        if yb - ya < band_h // 2:
            continue
        colwhite = paper[ya:yb, :].mean(axis=0)
        sm = cv2.GaussianBlur(colwhite.reshape(1, -1).astype(np.float32), (1, 31), 0).ravel()
        start = int(w * 0.60)
        edge = None
        for x in range(start, w - 40):
            if sm[x] > 0.55:
                continue
            # 后 40px 必须持续暗（排除单字竖笔）
            if sm[x:x + 40].mean() < 0.30:
                edge = x
                break
        if edge is not None:
            pts.append((yc, edge))
    if len(pts) < 5:
        return None, pts
    # Theil-Sen 斜率
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dy = pts[j][0] - pts[i][0]
            if abs(dy) > 1e-6:
                slopes.append((pts[j][1] - pts[i][1]) / dy)
    slope = float(np.median(slopes))
    inter = float(np.median([x - slope * y for y, x in pts]))
    resid = np.array([x - (slope * y + inter) for y, x in pts])
    good = np.abs(resid - np.median(resid)) < 30
    if good.sum() >= 5:
        yy = np.array([p[0] for p in pts])[good]
        xx = np.array([p[1] for p in pts])[good]
        slope = float(np.median([(xx[j] - xx[i]) / (yy[j] - yy[i])
                                 for i in range(len(yy)) for j in range(i + 1, len(yy))
                                 if abs(yy[j] - yy[i]) > 1e-6]))
        inter = float(np.median(xx - slope * yy))
    return (slope, inter), pts


def apply_fix(binimg, line, inset=2):
    out = binimg.copy()
    h, w = out.shape
    slope, inter = line
    for y in range(h):
        x = int(round(slope * y + inter)) - inset
        x = max(0, min(w, x))
        if x < w:
            out[y, x:] = 255
    return out


if __name__ == '__main__':
    im = cv2.imread(SRC, 0)
    line, pts = find_edge(im)
    print('edge pts=%d' % len(pts), 'line=', line)
    if line:
        print('  x@top=%.1f x@bottom=%.1f' % (line[1], line[0] * im.shape[0] + line[1]))
        out = apply_fix(im, line)
        cv2.imwrite(os.path.join(D, 'right_wedge_fixed.png'), out)
        vis = np.hstack([im, out])
        cv2.imwrite(os.path.join(D, 'right_wedge_ab.png'), vis)
        before = 100.0 * np.mean(im[int(im.shape[0] * 0.2):] < 128)
        after = 100.0 * np.mean(out[int(out.shape[0] * 0.2):] < 128)
        print('  ink%% lower 80%%: %.3f -> %.3f' % (before, after))
