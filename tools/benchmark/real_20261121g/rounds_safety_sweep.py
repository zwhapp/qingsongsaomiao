#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""在 jvmcheck 灰页样本上扫闭包轮数，找不破坏 CC 基线的最小轮数。"""
import cv2
import numpy as np
import os

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
FILES = [
    (os.path.join(ROOT, 'train', '_bin_v2', 'gray_text_photo.png'), 'text_photo', 1419),
    (os.path.join(ROOT, 'train', '_bin_v2', 'gray_screen.png'), 'screen', 768),
    (os.path.join(os.path.dirname(__file__), 'lac6_rawangle_angtable_p2_preenh.png'), 'p2', None),
]


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 4:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def binarize(g, rounds, bridge_k=4, bridge_shape=cv2.MORPH_RECT):
    g32 = g.astype(np.float32)
    h, w = g.shape
    win = min(201, max(15, max(w, h) // 65))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
    meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(meanSq - mean * mean, 0))
    kw = 0.22   # jvmcheck 默认调用（非清晰页口径）
    strong = (g32 < (mean * 0.66 + mean * std * 0.34 / 128)).astype(np.uint8) * 255
    weak = (g32 < (mean * (1 - kw) + mean * std * kw / 128)).astype(np.uint8) * 255
    seed = strong.copy(); prev = -1
    for _ in range(rounds):
        grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
        cnt = int(cv2.countNonZero(grown)); seed = grown
        if cnt == prev:
            break
        prev = cnt
    ink = remove_small(seed)
    paper = 255 - ink
    mk = min(6, max(1, min(max(3, max(w, h) // 1000), 4)))
    if mk >= 3:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kern)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kern)
    bk = cv2.getStructuringElement(bridge_shape, (bridge_k, bridge_k))
    out = remove_small(cv2.morphologyEx(255 - paper, cv2.MORPH_CLOSE, bk))
    return out


ROUNDS = [2, 4, 6, 8, 12, 16, 24, 32, 64]
print('%-12s %s' % ('sample', ' '.join('%6d' % r for r in ROUNDS)))
for path, name, expect in FILES:
    g = cv2.imread(path, 0)
    if g is None:
        print(name, 'MISSING', path)
        continue
    vals = []
    for r in ROUNDS:
        out = binarize(g, r)
        n = cv2.connectedComponents((out > 0).astype(np.uint8), 8)[0] - 1
        vals.append(n)
    line = '%-12s %s' % (name, ' '.join('%6d' % v for v in vals))
    if expect:
        line += '   expect=%d ±20%%' % expect
    print(line)
