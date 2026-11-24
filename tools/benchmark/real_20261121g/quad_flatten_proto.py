#!/usr/bin/env py
# -*- coding: utf-8 -*-
"""受控二次场展平原型：只改写 y 坐标，不动 x。
用完整汉字字顶在每行带拟合出的 sag(y)（sag<0 表示中间比两端低 -sag 像素），
平滑插值后做 remap: mapY = y - sag(y)*(1-u^2), u=(x-cx)/halfW。
即中间上抬、两端不动，把下凹字线拉平。
"""
import cv2
import numpy as np
import os

D = os.path.dirname(os.path.abspath(__file__))


def load_core():
    ns = {'__file__': 'glyph_band_curv.py', '__name__': 'tmp'}
    exec(open(os.path.join(D, 'glyph_band_curv.py')).read().split('def scan(')[0], ns)
    return ns['band_stats']


def detect_bands(img, thr_frac=0.35, min_h=10):
    h, w = img.shape
    ink = (img[:, int(w * .05):int(w * .78)] < 150).astype(np.float32)
    row = ink.mean(axis=1)
    sm = cv2.GaussianBlur(row.reshape(-1, 1).astype(np.float32), (1, 15), 0).ravel()
    thr = max(sm.mean() * thr_frac, 0.002)
    bands = []
    inb = False
    st = 0
    for y, v in enumerate(sm):
        if v > thr and not inb:
            st = y
            inb = True
        elif v <= thr and inb:
            if y - st >= min_h:
                bands.append((st, y))
            inb = False
    return bands


def measure_sag(img, band_stats, min_y=1400):
    ys, sags = [], []
    for a, b in detect_bands(img):
        cy = (a + b) // 2
        if cy < min_y:
            continue
        s = band_stats(img, cy, half=max(45, (b - a) // 2 + 10))
        if s and s['n'] >= 8 and -45 < s['sag'] < 10:
            ys.append(cy)
            sags.append(s['sag'])
    return np.array(ys, np.float32), np.array(sags, np.float32)


def smooth_series(ys, sags, k=5):
    """中值滤波（奇数窗口），保持端点。"""
    n = len(sags)
    if n < k:
        return sags
    pad = k // 2
    ext = np.r_[sags[:pad][::-1], sags, sags[-pad:][::-1]]
    return np.array([np.median(ext[i:i + k]) for i in range(n)], np.float32)


def flatten(img, ys, sags, gain=1.0):
    h, w = img.shape
    cx = w / 2.0
    half = w / 2.0
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = (xx - cx) / half
    sag = np.interp(yy, ys, sags).astype(np.float32)
    map_y = yy - gain * sag * (1.0 - u * u)
    return cv2.remap(img, xx, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def report(tag, img, band_stats, targets=(2416, 3222, 3354, 3488, 3622)):
    print('\n=== %s ===' % tag)
    for y in targets:
        s = band_stats(img, y, half=60)
        print('  y%4d %s' % (y, '--' if s is None else
              'n%2d ang%+.2f lin%5.2f quad%5.2f sag%+6.1f' %
              (s['n'], s['ang'], s['lin'], s['quad'], s['sag'])))


if __name__ == '__main__':
    bs = load_core()
    src = cv2.imread(os.path.join(D, 'lac6_rawangle_angtable_p2_out.png'), 0)
    ys, sags = measure_sag(src, bs)
    sm = smooth_series(ys, sags, 5)
    print('measured sag points:', len(ys))
    for y, s, t in zip(ys, sags, sm):
        print('  y=%4d sag=%+6.1f smooth=%+6.1f' % (y, s, t))
    report('before', src, bs)
    for g in (0.5, 0.8, 1.0):
        out = flatten(src, ys, sm, g)
        cv2.imwrite(os.path.join(D, 'qflat_g%.1f.png' % g), out)
        report('after gain=%.1f' % g, out, bs)
        crop = out[3520:3690, int(src.shape[1] * 0.03):int(src.shape[1] * 0.80)]
        cv2.imwrite(os.path.join(D, 'qflat_g%.1f_line.png' % g),
                    cv2.resize(crop, None, fx=2, fy=4, interpolation=cv2.INTER_NEAREST))
