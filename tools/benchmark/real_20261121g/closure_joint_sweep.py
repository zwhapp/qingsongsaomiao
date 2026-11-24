#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""联合扫 kWeak × 闭包轮数（固定矩形4×4桥接），找 rms 与右黑楔的折中。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
g = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png'), 0)
g32 = g.astype(np.float32)
h, w = g.shape
win = 61
mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
std = np.sqrt(np.maximum(meanSq - mean * mean, 0))


def th(k):
    return mean * (1 - k) + mean * std * (k / 128.0)


strong = (g32 < th(0.34)).astype(np.uint8) * 255
kern = np.ones((3, 3), np.uint8)
ell3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
rect4 = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
moireK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 4:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def topline(paper):
    roi = paper[3160:3260, int(w * 0.05):int(w * 0.78)]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw, 8)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0 or not (0.35 <= ww / hh <= 3.2) or not (15 <= hh <= 80):
            continue
        pts.append((x + ww / 2, y + 0.06 * hh))
    if len(pts) < 6:
        return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    lo = xs.min() + 0.05 * (xs.max() - xs.min()); hi = xs.max() - 0.05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs, ys = xs[m], ys[m]
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    return float(np.sqrt(((ys - A @ c) ** 2).mean()))


print('%6s %6s %7s %7s %7s' % ('kWeak', 'rounds', 'rmsB4', 'ink%', 'wedge%'))
for kw in [0.22, 0.18, 0.14, 0.10, 0.08]:
    weak = (g32 < th(kw)).astype(np.uint8) * 255
    for rounds in [2, 4, 8, 64]:
        seed = strong.copy(); prev = -1
        for _ in range(rounds):
            grown = cv2.min(cv2.dilate(seed, kern), weak)
            cnt = int(cv2.countNonZero(grown)); seed = grown
            if cnt == prev:
                break
            prev = cnt
        ink = remove_small(seed)
        paper = cv2.morphologyEx(255 - ink, cv2.MORPH_OPEN, moireK)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, moireK)
        b4 = remove_small(cv2.morphologyEx(255 - paper, cv2.MORPH_CLOSE, rect4))
        r = topline(255 - b4)
        wedge = 100.0 * np.mean(b4[int(h * 0.35):, int(w * 0.90):int(w * 0.975)] > 0)
        inkpct = 100.0 * np.mean(b4 > 0)
        print('%6.2f %6d %7.2f %7.3f %7.3f' % (kw, rounds, r if r else -1, inkpct, wedge))
