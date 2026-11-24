#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""扫迟滞闭包迭代轮数：短轮数应保留字内1~3px断笔桥接，
但阻止弱阈值区沿纸面灰度长距离传播成右侧黑楔。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png')
g = cv2.imread(SRC, 0)
g32 = g.astype(np.float32)
h, w = g.shape
win = 61
mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
std = np.sqrt(np.maximum(meanSq - mean * mean, 0))
R = 128.0


def th(k):
    return mean * (1 - k) + mean * std * (k / R)


strong = (g32 < th(0.34)).astype(np.uint8) * 255
weak = (g32 < th(0.08)).astype(np.uint8) * 255
kern = np.ones((3, 3), np.uint8)


def topline(paper):
    y0, y1 = 3160, 3260
    x0, x1 = int(w * 0.05), int(w * 0.78)
    roi = paper[y0:y1, x0:x1]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw, 8)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0 or not (0.35 <= ww / hh <= 3.2) or not (15 <= hh <= 80):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh, hh))
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min()); hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs, ys = xs[m], ys[m]
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    r = ys - A @ c
    return float(np.sqrt((r ** 2).mean())), len(xs), sum(1 for p in pts if p[2] < 30)


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 4:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


ell3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
rect4 = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
moireK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

print('%6s %7s %7s %7s %7s %7s' % ('rounds', 'rmsB3', 'rmsB4', 'ink%', 'wedge%', 'chars'))
for rounds in [2, 4, 6, 8, 12, 16, 24, 32, 64]:
    seed = strong.copy(); prev = -1; actual = 0
    for i in range(rounds):
        grown = cv2.min(cv2.dilate(seed, kern), weak)
        cnt = int(cv2.countNonZero(grown)); seed = grown; actual = i + 1
        if cnt == prev:
            break
        prev = cnt
    ink = remove_small(seed)
    paper = 255 - ink
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, moireK)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, moireK)
    ink2 = 255 - paper
    b3 = remove_small(cv2.morphologyEx(ink2, cv2.MORPH_CLOSE, ell3))
    b4 = remove_small(cv2.morphologyEx(ink2, cv2.MORPH_CLOSE, rect4))
    r3 = topline(255 - b3); r4 = topline(255 - b4)
    wedge = 100.0 * np.mean(ink2[int(h * 0.35):, int(w * 0.90):int(w * 0.975)] > 0)
    inkpct = 100.0 * np.mean(b3 > 0)
    print('%6d %7.2f %7.2f %7.3f %7.3f %7d' %
          (actual, r3[0] if r3 else -1, r4[0] if r4 else -1, inkpct, wedge,
           r3[1] if r3 else 0))
