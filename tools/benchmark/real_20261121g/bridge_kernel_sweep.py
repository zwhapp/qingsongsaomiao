#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""扫桥接核：在修碎片(rms)与不把相邻字粘成一团(CC)之间找折中。"""
import cv2
import numpy as np
import os

HERE = os.path.dirname(__file__)
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
P2 = os.path.join(HERE, 'lac6_rawangle_angtable_p2_preenh.png')
JVM = [
    (os.path.join(ROOT, 'train', '_bin_v2', 'gray_text_photo.png'), 'text_photo', 1419),
    (os.path.join(ROOT, 'train', '_bin_v2', 'gray_screen.png'), 'screen', 768),
]


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 4:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def core(g, rounds, kw, bridge_kern):
    g32 = g.astype(np.float32)
    h, w = g.shape
    win = min(201, max(15, max(w, h) // 65))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
    meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(meanSq - mean * mean, 0))
    def th(k): return mean * (1 - k) + mean * std * (k / 128.0)
    strong = (g32 < th(0.34)).astype(np.uint8) * 255
    weak = (g32 < th(kw)).astype(np.uint8) * 255
    seed = strong.copy(); prev = -1
    for _ in range(rounds):
        grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
        cnt = int(cv2.countNonZero(grown)); seed = grown
        if cnt == prev: break
        prev = cnt
    ink = remove_small(seed)
    mk = min(6, max(1, min(max(3, max(w, h) // 1000), 4)))
    paper = 255 - ink
    if mk >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, k)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, k)
    return remove_small(cv2.morphologyEx(255 - paper, cv2.MORPH_CLOSE, bridge_kern))


def rms(paper):
    h, w = paper.shape
    roi = paper[3160:3260, int(w * 0.05):int(w * 0.78)]
    bw = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY_INV)[1]
    n, lab, st, ce = cv2.connectedComponentsWithStats(bw, 8)
    pts = []
    for i in range(1, n):
        x, y, ww, hh, area = st[i]
        if area < 25 or hh <= 0 or not (0.35 <= ww / hh <= 3.2) or not (15 <= hh <= 80): continue
        pts.append((x + ww / 2, y + 0.06 * hh))
    if len(pts) < 6: return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    lo = xs.min() + .05 * (xs.max() - xs.min()); hi = xs.max() - .05 * (xs.max() - xs.min())
    m = (xs >= lo) & (xs <= hi); xs, ys = xs[m], ys[m]
    A = np.vstack([xs, np.ones_like(xs)]).T
    c = np.linalg.lstsq(A, ys, rcond=None)[0]
    return float(np.sqrt(((ys - A @ c) ** 2).mean())), len(xs)


KERNS = {
    'ell3': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    'rect3': cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    'rect4': cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4)),
    'diag3': np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], np.uint8),
    'diagx': np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], np.uint8),
    'plusdiag': np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], np.uint8),
}
p2 = cv2.imread(P2, 0)
jvmgs = [(cv2.imread(p, 0), n, e) for p, n, e in JVM]
print('%-9s %-7s %7s %7s %7s %8s %8s' % ('kernel', 'rounds', 'rms', 'nchar', 'wedge%', 'tpCC', 'scCC'))
for name, kern in KERNS.items():
    for rounds in [64, 2]:
        out = core(p2, rounds, 0.08, kern)
        r = rms(255 - out)
        wedge = 100 * np.mean(out[int(p2.shape[0]*.35):, int(p2.shape[1]*.90):int(p2.shape[1]*.975)] > 0)
        ccs = []
        for g, n, e in jvmgs:
            o = core(g, rounds, 0.22, kern)
            ccs.append(cv2.connectedComponents((o > 0).astype(np.uint8), 8)[0] - 1)
        print('%-9s %-7d %7.2f %7d %7.2f %8d %8d' %
              (name, rounds, r[0] if r else -1, r[1] if r else 0, wedge, ccs[0], ccs[1]))
