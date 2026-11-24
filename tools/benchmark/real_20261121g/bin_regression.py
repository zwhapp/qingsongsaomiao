#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""对已有 preenh 样本对比当前二值化 vs 候选修复的黑占比/连通域，检查是否过度变化。"""
import cv2
import numpy as np
import os
import glob

D = os.path.dirname(os.path.abspath(__file__))
FILES = sorted(glob.glob(os.path.join(D, '*preenh.png')))


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 4:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def binarize(g, kw, rounds, bridge_k, bridge_shape):
    g32 = g.astype(np.float32)
    h, w = g.shape
    win = min(201, max(15, max(w, h) // 65))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
    meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(meanSq - mean * mean, 0))

    def th(k):
        return mean * (1 - k) + mean * std * (k / 128.0)

    strong = (g32 < th(0.34)).astype(np.uint8) * 255
    weak = (g32 < th(kw)).astype(np.uint8) * 255
    seed = strong.copy(); prev = -1
    for _ in range(rounds):
        grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
        cnt = int(cv2.countNonZero(grown)); seed = grown
        if cnt == prev:
            break
        prev = cnt
    ink = remove_small(seed)
    longest = max(w, h)
    resK = min(6, max(3, longest // 1000))
    sw_est = 5.0  # 用固定核近似，只做相对比较
    mk = min(6, max(1, min(resK, int(sw_est - 1))))
    paper = 255 - ink
    if mk >= 3:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kern)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kern)
    bk = cv2.getStructuringElement(bridge_shape, (bridge_k, bridge_k))
    out = remove_small(cv2.morphologyEx(255 - paper, cv2.MORPH_CLOSE, bk))
    return out


for f in FILES:
    g = cv2.imread(f, 0)
    if g is None:
        continue
    cur = binarize(g, 0.08, 64, 3, cv2.MORPH_ELLIPSE)
    cand = binarize(g, 0.08, 2, 4, cv2.MORPH_RECT)
    def stats(im):
        n, lab, st, ce = cv2.connectedComponentsWithStats((im > 0).astype(np.uint8), 8)
        return 100.0 * np.mean(im > 0), n - 1
    ci, cn = stats(cur); pi, pn = stats(cand)
    print('%-42s ink %5.2f->%5.2f (%+.2f)  CC %6d->%6d (%+.1f%%)' %
          (os.path.basename(f), ci, pi, pi - ci, cn, pn,
           100.0 * (pn - cn) / max(1, cn)))
