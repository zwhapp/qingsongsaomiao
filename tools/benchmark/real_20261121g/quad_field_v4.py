#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""二次场 v4（正式原型）：修正中值平滑错位 + 复用完整二值化管线。

关键修复：v1~v3 的中值平滑 ext[i:i+k] 索引错位，把 y 末尾 -29 的
幅值前移，导致需要 g=1.8 才压平（过大 g 使字形糊）。修正后 g≈1.0。

流程：
  preenh 灰度 → 测每行带完整汉字 sag(y)（rms_char 口径）
              → 中值平滑(修正) → mapY=y-g·sag(y)·(1-u²), u∈[-1,1]
              → remap(INTER_CUBIC) → 完整二值化(bin_replica 管线, 闭包2轮)
  → 用 rms_char 量尺评估 + 肉眼 A/B 图。

边界：mapY clamp 到图像内，BORDER_REPLICATE（避免 remap 引入外部黑边）。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))
K_STRONG, R, MIN_AREA = 0.34, 128.0, 4


def load_rms_char():
    ns = {'__file__': 'rms_char.py', '__name__': 'tmp'}
    exec(open(os.path.join(D, 'rms_char.py')).read().split('def main()')[0], ns)
    return ns


def detect_bands(img):
    h, w = img.shape
    ink = (img[:, int(w * .05):int(w * .78)] < 150).astype(np.float32)
    row = ink.mean(axis=1)
    sm = cv2.GaussianBlur(row.reshape(-1, 1).astype(np.float32), (1, 15), 0).ravel()
    thr = max(sm.mean() * .35, .002)
    bands, inb, st = [], False, 0
    for y, v in enumerate(sm):
        if v > thr and not inb:
            st = y; inb = True
        elif v <= thr and inb:
            if y - st >= 10:
                bands.append((st, y))
            inb = False
    return bands


def measure_sag(img, rc, min_y=1400):
    ys, sags = [], []
    for a, b in detect_bands(img):
        cy = (a + b) // 2
        if cy < min_y:
            continue
        # 复用 rms_char.measure 的 sag，但传 half
        res = rc['measure'](img, cy, half=max(45, (b - a) // 2 + 10))
        if res and res['n'] >= 8 and -45 < res['sag'] < 10:
            ys.append(cy); sags.append(res['sag'])
    return np.array(ys, np.float32), np.array(sags, np.float32)


def median_smooth(sags, k=5):
    """修正版：中心对齐窗口。"""
    if len(sags) < k:
        return sags.copy()
    pad = k // 2
    ext = np.r_[np.repeat(sags[0], pad), sags, np.repeat(sags[-1], pad)]
    return np.array([np.median(ext[i:i + k]) for i in range(len(sags))], np.float32)


def remove_small(ink):
    n, lab, st, ce = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    keep = np.zeros(n, np.int32)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= MIN_AREA:
            keep[i] = 255
    return keep[lab].astype(np.uint8)


def binarize_full(gray):
    """app binarizeBlackWhite 的完整复刻（闭包2轮，含 CC/moire/桥接）。"""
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
    weak = (g32 < threshold(0.08)).astype(np.uint8) * 255
    seed = strong.copy()
    for i in range(2):
        grown = cv2.min(cv2.dilate(seed, np.ones((3, 3), np.uint8)), weak)
        seed = grown
    ink = remove_small(seed)
    paper = 255 - ink
    # moire
    longest = max(w, h)
    f = min(1.0, 800.0 / longest)
    small = cv2.resize(ink, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else ink.copy()
    _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)
    if cv2.countNonZero(small) == 0:
        sw = 10.0
    else:
        dist = cv2.distanceTransform(small, cv2.DIST_L2, 3)
        sw = float(dist[small > 0].mean() * 4.0)
    resK = min(6, max(3, longest // 1000))
    moireK = min(6, max(1, min(resK, int(sw - 1))))
    if moireK >= 3:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (moireK, moireK))
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kern)
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kern)
    bridgeInk = 255 - paper
    kern3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridgeInk = cv2.morphologyEx(bridgeInk, cv2.MORPH_CLOSE, kern3)
    return 255 - remove_small(bridgeInk)


def main():
    rc = load_rms_char()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_preenh.png'), 0)
    h, w = src.shape
    x0, x1 = int(w * .05), int(w * .78)
    cx, half = (x0 + x1) / 2., (x1 - x0) / 2.
    ys, sags = measure_sag(src, rc)
    sm = median_smooth(sags, 5)
    print('sag points', len(ys))
    for y, s, t in zip(ys, sags, sm):
        print('  y%4d raw%+6.1f smooth%+6.1f' % (y, s, t))

    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((xx - cx) / half, -1, 1)
    sg = np.interp(yy, ys, sm).astype(np.float32)

    print('\ntag      lin   quad   sag    ang')
    base = binarize_full(src)
    for tag, g in [('base', 0.0), ('g0.5', 0.5), ('g0.8', 0.8),
                   ('g1.0', 1.0), ('g1.2', 1.2)]:
        if g == 0:
            out = base
        else:
            my = np.clip(yy - g * sg * (1 - u * u), 0, h - 1)
            warped = cv2.remap(src, xx, my, cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
            out = binarize_full(warped)
        cv2.imwrite(os.path.join(D, 'qfield_%s.png' % tag), out)
        # rms_char 用输出坐标 cy≈3218*outH/4020
        cy = int(3218 * out.shape[0] / 4000)
        res = rc['measure'](out, cy)
        if res:
            print('%-7s %5.2f %6.2f %+6.1f %+6.2f' %
                  (tag, res['lin'], res['quad'], res['sag'], res['ang']))
        # 目标行放大
        cv2.imwrite(os.path.join(D, 'qfield_%s_line.png' % tag),
                    cv2.resize(out[3180:3260, x0:x1], None, fx=2, fy=4,
                               interpolation=cv2.INTER_NEAREST))


if __name__ == '__main__':
    main()
