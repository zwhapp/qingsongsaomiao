#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""逐阶段测目标行 rms / 连通域数，定位碎片是迟滞、摩尔纹滤波还是桥接引入。"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png')
CY = 3218
X0R, X1R = 0.05, 0.78
Y0, Y1 = CY - 50, CY + 50


def topline(gray_full, sy):
    h, w = gray_full.shape
    y0, y1 = int(Y0 * sy), int(Y1 * sy)
    x0, x1 = int(w * X0R), int(w * X1R)
    roi = gray_full[y0:y1, x0:x1]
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
        pts.append((x + ww / 2, y + 0.06 * hh, hh, ww, area))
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


def remove_small(ink, min_area=4):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def stroke_width(ink):
    longest = max(ink.shape)
    f = min(1.0, 800.0 / longest)
    small = cv2.resize(ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else ink.copy()
    _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)
    if cv2.countNonZero(small) == 0:
        return 10.0
    dist = cv2.distanceTransform(small, cv2.DIST_L2, 3)
    return float(dist[small > 0].mean() * 4.0)


gray = cv2.imread(SRC, 0)
g32 = gray.astype(np.float32)
h, w = gray.shape
longest = max(w, h)
win = min(201, max(15, longest // 65))
if win % 2 == 0:
    win += 1
mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
std = np.sqrt(np.maximum(meanSq - mean * mean, 0))
R = 128.0


def th(k):
    return mean * (1 - k) + mean * std * (k / R)


strong = (g32 < th(0.34)).astype(np.uint8) * 255
weak = (g32 < th(0.22)).astype(np.uint8) * 255
seed = strong.copy(); prev = -1
for i in range(64):
    grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
    cnt = int(cv2.countNonZero(grown)); seed = grown
    if cnt == prev:
        break
    prev = cnt
sy = h / 4020.0
stages = [('strong=ink', strong), ('weak=ink', weak), ('closure', seed)]
cc = remove_small(seed); stages.append(('cc4', cc))
sw = stroke_width(cc); mk = min(6, max(1, min(max(3, longest // 1000), int(sw - 1))))
paper = 255 - cc
if mk >= 3:
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kern)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kern)
    moire_ink = 255 - paper
else:
    moire_ink = cc.copy()
stages.append(('moire', moire_ink))
bridge = cv2.morphologyEx(moire_ink, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
bridge = remove_small(bridge)
stages.append(('bridge3', bridge))
rect4 = remove_small(cv2.morphologyEx(moire_ink, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))))
stages.append(('bridge4rect', rect4))

print('moireK=%d strokeW=%.2f' % (mk, sw))
print('%-14s %8s %6s %6s %8s' % ('stage', 'rms', 'ang', 'nchar', 'frags'))
for name, ink in stages:
    paperimg = 255 - ink
    r = topline(paperimg, sy)
    print('%-14s %8.2f %+6.2f %6d %8d' % (name, r[1], r[0], r[2], r[3]) if r else (name, 'none'))

# 输出各阶段目标行小图供肉眼
for name, ink in stages:
    y0 = int(Y0 * sy); y1 = int(Y1 * sy)
    crop = 255 - ink[y0:y1, int(w * X0R):int(w * X1R)]
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(D, 'binstage_%s.png' % name), crop)
