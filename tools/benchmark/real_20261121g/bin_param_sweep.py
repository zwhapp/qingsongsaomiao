#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""在目标行带内扫 Sauvola 双阈值 + 桥接核，找能自然连接碎字的参数。
只用于离线诊断；不直接写 Kotlin。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png')
HAPPY = 4020
CY = 3218
SY = 4000.0 / HAPPY
Y0, Y1 = int((CY - 70) * SY), int((CY + 70) * SY)
X0, X1 = int(2368 * 0.03), int(2368 * 0.82)
R = 128.0
MIN_AREA = 4

gray = cv2.imread(SRC, 0)[Y0:Y1, X0:X1]
g32 = gray.astype(np.float32)
win = 61
mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
std = np.sqrt(np.maximum(meanSq - mean * mean, 0))


def threshold(k):
    return mean * (1 - k) + mean * std * (k / R)


def topline(paper):
    roi = paper[20:-20, int(gray.shape[1] * 0.02):int(gray.shape[1] * 0.92)]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw, 8)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0:
            continue
        if not (0.35 <= ww / hh <= 3.2):
            continue
        if not (15 <= hh <= 80):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh, hh))
    pts.sort()
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min())
    hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs2, ys2 = xs[m], ys[m]
    A = np.vstack([xs2, np.ones_like(xs2)]).T
    c = np.linalg.lstsq(A, ys2, rcond=None)[0]
    r = ys2 - A @ c
    return (np.degrees(np.arctan(c[0])), float(np.sqrt((r ** 2).mean())),
            len(xs2), sum(1 for p in pts if p[2] < 30))


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= MIN_AREA:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def closure(strong, weak):
    seed = strong.copy(); prev = -1
    for _ in range(64):
        grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
        cnt = int(cv2.countNonZero(grown)); seed = grown
        if cnt == prev:
            break
        prev = cnt
    return seed


ell3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
rect4 = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
moireK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

print('%-7s %-7s %7s %7s %7s %7s %7s %7s' %
      ('kStr', 'kWeak', 'ink%', 'rmsB3', 'rmsB4', 'nchar3', 'frag3', 'frag4'))
for ks in [0.34, 0.30, 0.26]:
    ts = threshold(ks)
    strong = (g32 < ts).astype(np.uint8) * 255
    for kw in [0.22, 0.18, 0.14, 0.10, 0.08, 0.05]:
        tw = threshold(kw)
        weak = (g32 < tw).astype(np.uint8) * 255
        ink = remove_small(closure(strong, weak))
        paper = 255 - ink
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, moireK)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, moireK)
        ink2 = 255 - paper
        b3 = remove_small(cv2.morphologyEx(ink2, cv2.MORPH_CLOSE, ell3))
        b4 = remove_small(cv2.morphologyEx(ink2, cv2.MORPH_CLOSE, rect4))
        r3 = topline(255 - b3); r4 = topline(255 - b4)
        inkpct = 100.0 * cv2.countNonZero(b3) / b3.size
        print('%-7.2f %-7.2f %7.2f %7.2f %7.2f %7d %7d %7d' %
              (ks, kw, inkpct, r3[1] if r3 else -1, r4[1] if r4 else -1,
               r3[2] if r3 else 0, r3[3] if r3 else 0, r4[3] if r4 else 0))
