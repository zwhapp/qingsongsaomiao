#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""复刻 ScanEnhancer.binarizeBlackWhite 的中间阶段，定位目标行碎片是哪一步产生的。
对照 app 输出 lac6_rawangle_angtable_p2_out.png，逐阶段保存二值图与 CC 统计。
"""
import cv2
import numpy as np
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png')
APP = os.path.join(D, 'lac6_rawangle_angtable_p2_out.png')

K_STRONG = 0.34
R = 128.0
MIN_AREA = 4


def cc_stats(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    areas = st[1:, cv2.CC_STAT_AREA]
    return n - 1, int(areas.sum()), int((areas >= MIN_AREA).sum())


def remove_small(ink, min_area=MIN_AREA):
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


def run(k_weak):
    gray = cv2.imread(SRC, cv2.IMREAD_GRAYSCALE)
    g32 = gray.astype(np.float32)
    h, w = gray.shape
    longest = max(w, h)
    win = min(201, max(15, longest // 65))
    if win % 2 == 0:
        win += 1
    mean = cv2.boxFilter(g32, cv2.CV_32F, (win, win))
    meanSq = cv2.boxFilter(g32 * g32, cv2.CV_32F, (win, win))
    std = np.sqrt(np.maximum(meanSq - mean * mean, 0))

    def threshold(k):
        return mean * (1.0 - k) + mean * std * (k / R)

    strong = (g32 < threshold(K_STRONG)).astype(np.uint8) * 255
    weak = (g32 < threshold(k_weak)).astype(np.uint8) * 255
    seed = strong.copy()
    prev = -1
    # ★ 必须与 app ScanEnhancer.binarizeBlackWhite 对齐：v1.5.47 起固定 2 轮。
    #   旧复刻写 64 轮会把右侧装订纸灰传播成墨，与 app 输出不符。
    CLOSURE_ROUNDS = 2
    for i in range(CLOSURE_ROUNDS):
        grown = cv2.dilate(seed, np.ones((3, 3), np.uint8))
        grown = cv2.min(grown, weak)
        cnt = int(cv2.countNonZero(grown))
        seed = grown
        if cnt == prev:
            break
        prev = cnt
    print('k_weak=%.2f closure rounds=%d (app v1.5.47: 2)' % (k_weak, i + 1))
    paper = 255 - seed
    ink = remove_small(seed)
    paper = 255 - ink
    print('  after closure+CC: ink_ratio=%.3f%% CC=%d' %
          (100.0 * cv2.countNonZero(ink) / ink.size, cc_stats(ink)[0]))

    sw = stroke_width(ink)
    resK = min(6, max(3, longest // 1000))
    moireK = min(6, max(1, min(resK, int(sw - 1))))
    print('  strokeW=%.2f resK=%d moireK=%d' % (sw, resK, moireK))
    if moireK >= 3:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (moireK, moireK))
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kern)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kern)
        print('  after moire: ink_ratio=%.3f%% CC=%d' %
              (100.0 * cv2.countNonZero(255 - paper) / paper.size, cc_stats(255 - paper)[0]))

    bridgeInk = 255 - paper
    kern3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridgeInk = cv2.morphologyEx(bridgeInk, cv2.MORPH_CLOSE, kern3)
    bridgeInk = remove_small(bridgeInk)
    final = 255 - bridgeInk
    print('  final: ink_ratio=%.3f%% CC=%d' %
          (100.0 * cv2.countNonZero(bridgeInk) / bridgeInk.size, cc_stats(bridgeInk)[0]))

    tag = ('%g' % k_weak).replace('.', 'p')
    for name, im in [('strong', strong), ('weak', weak), ('closure', seed),
                     ('cc', ink), ('moire', 255 - paper), ('final', final)]:
        cv2.imwrite(os.path.join(D, 'binrep_%s_%s.png' % (tag, name)), im)

    app = cv2.imread(APP, cv2.IMREAD_GRAYSCALE)
    sy, sx = h / app.shape[0], w / app.shape[1]
    yc = int(3218 * sy)
    x0, x1 = int(w * 0.05), int(w * 0.78)
    band = slice(max(0, yc - 45), min(h, yc + 45))
    crop_final = final[band, x0:x1]
    crop_app = app[int(3218 * app.shape[0] / 4020) - 45:int(3218 * app.shape[0] / 4020) + 45,
                   int(app.shape[1] * 0.05):int(app.shape[1] * 0.78)]
    crop_app = cv2.resize(crop_app, (crop_final.shape[1], crop_final.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    diff = np.mean(crop_final != crop_app) * 100
    print('  crop mismatch vs app = %.2f%% pixels' % diff)
    cv2.imwrite(os.path.join(D, 'binrep_%s_cmp.png' % tag),
                np.hstack([crop_app, crop_final]))


if __name__ == '__main__':
    for kw in [float(x) for x in (sys.argv[1:] or ['0.22'])]:
        run(kw)
